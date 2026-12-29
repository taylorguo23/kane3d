"""Independent transport, analytic limits and thermal-integration regressions."""

from dataclasses import replace

import numpy as np
import pytest

from kane3d.discovery import get_canonical_discovery_configs
from kane3d.discovery.oracle import (
    ReciprocalColumn, Spectrum, ThermalSettings, ValleyControls,
    integrate_reciprocal, resolve_oracle_precision_policy, valley_bond_operator,
)
from kane3d.discovery.oracle import comparator as ref
from kane3d.discovery.oracle.thermal import (
    _EMBEDDED, _NODES, _WEIGHTS, _initial_edges, _integrate,
)


def _column(parity=1, ctrl=ValleyControls(), **kw):
    cfg = replace(get_canonical_discovery_configs(lz=6, seed=0)["A2"],
                  biplane_step_parity=parity, **kw)
    real = ref._assemble_matched_column_realization(
        cfg, resolve_oracle_precision_policy("cpu-ci"), valley_controls=ctrl,
    )
    return cfg, real


def _dense_scattering(cfg, real, e):
    """Independent check with one dense inverse in the original valley basis."""
    assert cfg.nx == cfg.ny == 1
    n = 8 * cfg.lz
    h = np.zeros((n, n), complex)
    for z in range(cfg.lz):
        i = z * 8
        h[i:i+8, i:i+8] = real["h_slices"][z]
        if z:
            h[i-8:i, i:i+8] = real["v_forward"][z - 1]
            h[i:i+8, i-8:i] = real["v_backward"][z - 1]
    lead = np.sqrt(real["gamma_lead_eV"])
    w = [lead * np.eye(n)[:8], lead * np.eye(n)[-8:]]
    controls = real["valley_controls"]
    gam = real["scattering"]["gamma_ph_eV"] * controls.probe_scale
    iv = controls.fraction(cfg.temperature_K)
    sigma = np.sqrt(gam**2 + (1.5 * ref.KB_EV_PER_K * cfg.temperature_K)**2 + 1.e-8)
    for z in range(1, cfg.lz - 1):
        sl = slice(z*8, z*8+8)
        # The four valley diagonals have equal weights in every Hadamard mode.
        levels = h[sl, sl].diagonal().real.reshape(2, 4).mean(axis=1)
        rate = gam * np.exp(-0.5 * np.minimum(140., ((e-levels) / sigma)**2))
        w_sym = np.zeros((2, n))
        w_sym[:, sl] = np.kron(np.diag(np.sqrt(rate * (1 - iv))), np.full((1, 4), 0.5))
        w_all = np.zeros((8, n))
        w_all[:, sl] = np.diag(np.repeat(np.sqrt(rate * iv), 4))
        w += [w_sym, w_all]
    width = np.concatenate(w)
    g = np.linalg.inv(e * np.eye(n) - h + 0.5j * width.T @ width)
    scattering = np.eye(len(width)) - 1j * width @ g @ width.T
    np.testing.assert_allclose(scattering.conj().T @ scattering, np.eye(len(width)), atol=2.e-11)
    bins = np.cumsum([0, *(len(x) for x in w[:-1])])
    powers = np.add.reduceat(np.add.reduceat(abs(scattering)**2, bins, axis=0), bins, axis=1)
    np.fill_diagonal(powers, 0.)
    lap = np.diag(powers.sum(axis=1)) - powers
    volts = np.linalg.solve(lap[2:, 2:], powers[2:, 0])
    return powers[1, 0] + powers[1, 2:] @ volts


@pytest.mark.parametrize("parity", [0, 1])
def test_probe_solution_vs_dense_scattering(parity):
    cfg, real = _column(parity, nx=1, ny=1, lz=4)
    energies = np.array([-.401, .291, .3761, .395, .4132])
    spec = ReciprocalColumn(cfg, real).spectrum(energies, chunk_size=2)
    exact = [_dense_scattering(cfg, real, e) for e in energies]
    np.testing.assert_allclose(spec.transmission, exact, atol=1.e-26, rtol=1.e-9)
    assert np.all(spec.coherent <= spec.transmission + 1.e-15)


@pytest.mark.parametrize("material,ctrl", [
    ("PbSe", ValleyControls()),
    ("PbS", ValleyControls(intervalley_fraction=0)),
    ("PbSe", ValleyControls(probe_scale=0)),
    ("PbS", ValleyControls(intervalley_fraction=1, leakage=0.1)),
])
def test_spectrum_against_general_comparator(material, ctrl):
    cfg, real = _column(ctrl=ctrl, material=material)
    e = np.r_[np.linspace(-.44, -.36, 9), .25, np.linspace(.30, .43, 23)]
    spec = ReciprocalColumn(cfg, real).spectrum(e)
    baseline = ref._solve_oracle_q_cbr_transport(cfg, real, e)
    assert baseline["voltage_probe_fallback"] is None
    np.testing.assert_allclose(spec.transmission, baseline["transmission_curve"],
                               rtol=5.e-9, atol=1.e-30)
    assert max(spec.unitarity, spec.probe_balance, spec.reciprocity,
               spec.occupation_violation) < 1.e-10


def test_bond_and_chain_limits():
    u = np.full(4, 0.5)
    p = np.outer(u, u)
    d = np.diag([1, -1, 1, -1])
    ideal = ValleyControls(leakage=0.)
    t = valley_bond_operator(1, ideal)
    np.testing.assert_array_equal(t, p @ d)
    np.testing.assert_array_equal(t @ t, np.zeros((4, 4)))
    np.testing.assert_array_equal(t @ t.conj().T, p)
    for eps in (0., .045, .5, 1.):
        ctrl = ValleyControls(leakage=eps)
        odd, even = (valley_bond_operator(k, ctrl) for k in (1, 0))
        np.testing.assert_allclose(abs(odd), abs(even))
        np.testing.assert_allclose(odd @ odd, eps * (p + d @ p @ d)
                                   + eps**2 * (np.eye(4) - p - d @ p @ d), atol=1.e-15)
        assert abs(u @ odd @ odd @ u - eps) < 1.e-14
    # Rotating the intermediate propagator couples orthogonal modes.
    assert np.linalg.norm(t @ d @ t) == pytest.approx(1.)


@pytest.mark.parametrize("nx,ny", [(1, 1), (2, 1), (2, 2), (3, 2)])
def test_finite_reach_and_coherent_leakage(nx, ny):
    def transmission(lz, leakage):
        ctrl = ValleyControls(leakage=leakage, splitting=0, probe_scale=0)
        cfg, real = _column(ctrl=ctrl, nx=nx, ny=ny, lz=lz)
        return ReciprocalColumn(cfg, real).spectrum(np.array([.315])).transmission[0]
    assert transmission(nx+ny, 0.) > 1.e-17
    for excess in [1, 2, 3, 4]:
        length = nx + ny + excess
        assert transmission(length, 0.) < 1.e-40
        exponent = np.log10(transmission(length, 1.e-3)/transmission(length, 1.e-4))
        assert exponent == pytest.approx(2 * ((excess+1)//2), abs=0.01)


def test_phase_disabled_and_unitary_gauge_controls():
    e = np.linspace(.30, .39, 17)
    for controls in [ValleyControls(phase_enabled=False),
                     ValleyControls(leakage=1.0, probe_scale=0.)]:
        qs = [ReciprocalColumn(*_column(p, ctrl=controls)).spectrum(e) for p in (0, 1)]
        np.testing.assert_allclose(qs[0].transmission, qs[1].transmission, rtol=1.e-10)


def test_reject_unsupported_configs_and_invalid_inputs():
    with pytest.raises(ValueError, match="zero field"):
        ReciprocalColumn(*_column(magnetic_field_T=0.01))
    cfg, r = _column()
    r["h_slices"][1][0, 4] = r["h_slices"][1][4, 0] = 1.
    with pytest.raises(ValueError, match="disjoint"):
        ReciprocalColumn(cfg, r)
    for bad in [dict(leakage=np.nan), dict(probe_scale=-1.), dict(intervalley_fraction=1.2)]:
        with pytest.raises(ValueError):
            ValleyControls(**bad)
    solver = ReciprocalColumn(*_column())
    for invalid in [np.array([np.nan]), np.zeros((2, 2)), np.array([])]:
        with pytest.raises(ValueError):
            solver.spectrum(invalid)
    with pytest.raises(ValueError):
        solver.spectrum(np.array([.3]), chunk_size=0)


def test_polynomial_exactness_and_stable_thermal_windows():
    for rule, degree in [(_WEIGHTS, 23), (_EMBEDDED, 13)]:
        for d in range(degree + 1):
            assert abs(rule @ (_NODES**d) - (1 + (-1)**d) / (1+d)) < 2.e-15
    settings = ThermalSettings(rtol=1.e-10)
    def constant(e):
        t = np.full_like(e, .23)
        return Spectrum(t, t, 0., 0., 0., 0.)
    for bias in (.04, 0., -.04):
        edges = _initial_edges(.25, bias, .006, [], settings)
        q = _integrate(constant, ef=.25, bias=bias, kt=.006, spin=.5, area=1.,
                       channels=4, edges=edges, settings=settings)
        assert q.converged
        assert q.conductance_G0 == pytest.approx(.115, rel=1.e-12)
        assert q.secant_G0 == pytest.approx(.115, rel=1.e-12)
        assert q.current_A == pytest.approx(.115*bias*ref.G0_CONDUCTANCE_SI, rel=1.e-12)
        assert np.all(np.diff(q.energy_eV) > 0)
        assert q.weights_eV.sum() == pytest.approx(edges[-1] - edges[0])


def test_refinement_and_budget_gate():
    cfg, real = _column(nx=1, ny=1, lz=4)
    with pytest.raises(ValueError, match="budget"):
        integrate_reciprocal(cfg, real, settings=ThermalSettings(max_evaluations=15))
    loose = integrate_reciprocal(cfg, real, settings=ThermalSettings(
        rtol=1.e-12, near_panel_kT=4., max_evaluations=600))
    assert not loose.converged
    data = integrate_reciprocal(cfg, real)
    assert data.converged and data.refinements > 0 and data.conductance_G0 > 0
    np.testing.assert_allclose(data.contributions_G0.sum(axis=0),
                               [data.conductance_G0, data.secant_G0], rtol=1.e-12)
    weight = ref._fermi_derivative_weight(data.energy_eV, cfg.fermi_energy_eV,
                                          ref.KB_EV_PER_K * cfg.temperature_K)
    assert (weight * data.transmission) @ data.weights_eV == pytest.approx(
        data.conductance_G0, rel=1.e-12)


@pytest.mark.parametrize("material", ["PbSe", "PbS", "HgTe", "CsPbBr3"])
def test_onsager_with_frozen_disorder_and_traps(material):
    config = replace(get_canonical_discovery_configs(lz=4, seed=101)["A2"],
                     material=material, nx=1, ny=1, dot_diameter_nm=5.8, neck_ratio=.55,
                     sigma_e_eV=.03, p_intact=1., throat_trap_fraction=.5,
                     throat_trap_energy_eV=.03, unpassivated_surface_fraction=.5,
                     biplane_step_parity=0, temperature_K=77., fermi_energy_eV=.22,
                     bias_V=0., fluence_uJ_cm2=0., polaron_reorg_eV=.02)
    z = np.random.default_rng(2026).standard_normal(ref.disorder_vector_dimension(1, 1, 4))
    spinless = material in ("PbSe", "PbS")
    opts = dict(z_disorder_vector=z, valley_controls=ValleyControls(probe_scale=0. if spinless else 1.))
    policy = resolve_oracle_precision_policy("cpu-ci")
    conductances, matrices = [], []
    for field in (2., -2., 0.):
        cfg = replace(config, magnetic_field_T=field)
        r = ref._assemble_matched_column_realization(cfg, policy, **opts)
        d = r["d_slice"]
        h = np.zeros((4*d, 4*d), complex)
        for j, block in enumerate(r["h_slices"]):
            here, prev = slice(j*d, (j+1)*d), slice((j-1)*d, j*d)
            h[here, here] = block
            if j:
                h[here, prev], h[prev, here] = r["v_backward"][j-1], r["v_forward"][j-1]
        matrices.append(h)
        with pytest.warns(UserWarning, match="Screening grid"):
            conductances.append(ref.compare_quantum_classical(cfg, **opts).quantum_conductance_G0)
    hp, hm, h0 = matrices
    u = np.eye(len(hp)) if spinless else np.kron(np.eye(len(hp)//2), [[0, 1], [-1, 0]])
    np.testing.assert_allclose(u @ hp.conj() @ u.T, hm, atol=1.e-15, rtol=0)
    np.testing.assert_allclose(np.linalg.eigvalsh(hp), np.linalg.eigvalsh(hm), atol=1.e-12, rtol=0)
    gp, gm, g0 = conductances
    assert gp > 0 and abs(gp - gm) <= 1.e-12 * max(gp, gm, 1.e-30)
    assert not np.array_equal(hp, h0) and not np.isclose(gp, g0, atol=0, rtol=1.e-8)
