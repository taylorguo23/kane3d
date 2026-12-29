"""Refined comparator checks, including the public eight-dot energy example."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest
from scipy.special import expit

from kane3d.cli.main import main
from kane3d.discovery import ColumnDisorderConfig, get_canonical_discovery_configs
from kane3d.discovery.oracle import comparator as comp, refined


def supplied_02():
    return ColumnDisorderConfig(
        material="PbSe", nx=1, ny=1, lz=8, dot_diameter_nm=6.49284, neck_ratio=.55887,
        sigma_e_eV=.023454, p_intact=.9962, throat_trap_fraction=.00054,
        throat_trap_energy_eV=.026735, unpassivated_surface_fraction=.01949,
        biplane_step_parity=1, temperature_K=112.425, fermi_energy_eV=.303602, bias_V=.04221,
        magnetic_field_T=.4461, fluence_uJ_cm2=9.9767, polaron_reorg_eV=.022164, seed=369421217,
        card_sha256="3a1beaa429cb27415da96d5396a376e62fa9dd922be721044b9e588e0558ec67",
    )


def test_frozen_screening_and_weighted_probe_rebalance(monkeypatch):
    # Finite-field reference with the transverse valley moment. Independently
    # solve both sets of probe currents by Levenberg-Marquardt. Each
    # row is one integration grid, each column one set of probe potentials.
    expected = np.array([[1.4993598014334223e-6, 9.16218700189751e-6],
                         [1.5196848750719069e-6, 8.725726667442184e-6]])
    cfg = supplied_02()
    records = []
    integrate = comp._integrate_q_transport

    def capture(config, realization, e, *args, **kwargs):
        output = integrate(config, realization, e, *args, **kwargs)
        records.append((e, kwargs["weights_eV"], kwargs["terminals"], output["probe_potentials_eV"]))
        return output

    monkeypatch.setattr(comp, "_integrate_q_transport", capture)
    with pytest.warns(UserWarning, match="base 48.*48/384.*0.1%.*--refined"):
        screen = comp.compare_quantum_classical(cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fine = comp.evaluate_oracle_comparison(cfg, refined=True)
    assert screen.extra_observables["hamiltonian_sha256"] == fine.extra_observables["hamiltonian_sha256"]
    assert screen.classical_conductance_G0 == fine.classical_conductance_G0
    assert screen.quantum_conductance_G0 == pytest.approx(expected[0, 0], rel=1.e-8, abs=0.)
    assert fine.quantum_conductance_G0 == pytest.approx(expected[1, 1], rel=1.e-8, abs=0.)
    extra = fine.extra_observables
    history = extra["refinement"]
    assert extra["grid_convergence_checked"] and extra["refined"]
    assert extra["energy_rule_sha256"] == history[-1]["rule_sha256"]
    assert [row["order"] for row in history] == [6, 8]
    assert history[-1]["drift"] < 2.e-4
    assert all(max(row["residuals"].values()) < 1.e-10 for row in history)
    assert extra["current_probe_model"] == "integrated_voltage_probes"
    assert extra["conductance_definition"] == "finite_bias_secant"
    assert len(records) == 3
    ef, bias = cfg.fermi_energy_eV, cfg.bias_V
    kt = comp.KB_EV_PER_K * cfg.temperature_K
    left, right = ef + bias/2, ef - bias/2
    grids = [records[0], records[-1]]
    matrix = np.empty((2, 2))
    for i, (e, w, tx, _) in enumerate(grids):
        for j, (_, _, _, mu) in enumerate(grids):
            ref = expit((right-e)/kt)
            direct = tx["direct"] * (expit((left-e)/kt) - ref)
            via = tx["to_right"] * (expit((mu-e[:, None])/kt) - ref[:, None])
            spectral = (direct + via.sum(axis=1))/bias
            trap = np.trapezoid(spectral, e)
            matrix[i, j] = trap if w is None else w @ spectral
    np.testing.assert_allclose(matrix, expected, rtol=1.e-8, atol=0.)
    # Substituting trapezoids on the *same* Gauss nodes must break this fixture.
    assert not np.isclose(trap, expected[1, 1], rtol=1.e-4, atol=0.)


def test_narrow_lorentzian_and_moments():
    lo, hi, center, width = -.22, .25, .0630071, 1.2e-8
    cells = refined.design(np.array([center-1j*width]), lo, hi, .009, 1.25, 1.15)
    e, w = refined.quadrature(cells, 10)
    for p in range(6):
        expected = (hi**(p+1) - lo**(p+1))/(p+1)
        assert w @ (e**p) == pytest.approx(expected, rel=2.e-13, abs=1.e-17)
    exact = np.arctan((hi-center)/width) - np.arctan((lo-center)/width)
    normalized = width/((e-center)**2 + width**2)
    assert w @ normalized == pytest.approx(exact, rel=2.e-8)
    assert abs(np.trapezoid(normalized, e)/exact - 1.) > 1.e-4


@pytest.mark.parametrize("extra", [[], ["--energy-grid-n", "47"], ["--energy-grid-n", "48"],
                                    ["--energy-grid-n", "49"], ["--refined"],
                                    ["--energy-grid-n", "64"], ["--energy-grid-n", "65"]])
def test_discover_json_modes(extra, capsys):
    args = ["discover", "--zone", "A2", "--lz", "3", "--skip-minimax", "--json", *extra]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert main(args) == 0
    out, err = capsys.readouterr()
    report = json.loads(out)
    is_refined = "--refined" in extra
    zone = report["zones"][0]
    assert report["refined"] == zone["refined"] == zone["grid_convergence_checked"] == is_refined
    assert zone["energy_grid_mode"] == report["scope"] == ("refined" if is_refined else "screening")
    assert len(zone["energy_rule_sha256"]) == 64
    assert bool(zone["refinement"]) == is_refined
    assert not err
    assert sum("48/384" in str(w.message) for w in caught) == int(not is_refined and "65" not in extra)


def test_discover_actual_stderr():
    # In-process pytest intercepts warnings before the default stderr handler.
    env = dict(os.environ, PYTHONWARNINGS="always",
               PYTHONPATH=str(Path(comp.__file__).resolve().parents[3]))
    run = subprocess.run(
        [sys.executable, "-B", "-m", "kane3d.cli.main", "discover", "--zone", "A2",
         "--lz", "3", "--skip-minimax", "--json"],
        text=True, capture_output=True, check=True, env=env,
    )
    assert json.loads(run.stdout)["scope"] == "screening"
    assert "UserWarning: Screening grid" in run.stderr and "48/384" in run.stderr


@pytest.mark.parametrize("base", [1, 47, 48, np.int64(49), 64, 65])
def test_api_screening_warnings_and_wrappers(base, monkeypatch):
    calls = []

    def fake(config, tier, **options):
        calls.append(options)

    monkeypatch.setattr(comp, "_compare_column", fake)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        comparator = comp.OracleComparator(energy_grid_n=base)
        comparator(None)
        comparator.evaluate(None)
        comparator.evaluate_batch([None, None])
        comp.compare_quantum_classical(None, energy_grid_n=base)
        comp.batch_compare_quantum_classical([None, None], energy_grid_n=base)
        comp.evaluate_oracle_comparison(None, energy_grid_n=base)
    assert len(caught) == (6 if base <= 64 else 0)
    assert all(w.category is UserWarning and w.filename == __file__ for w in caught)
    assert all("At base 48" in str(w.message) and "48/384" in str(w.message) for w in caught)
    assert len(calls) == 8 and all(x["energy_grid_n"] == base and not x["refined"] for x in calls)
    calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fine = comp.QuantumClassicalComparator(refined=True)
        fine(None)
        fine.evaluate(None)
        fine.evaluate_batch([None])
        comparator(None, refined=True)
        comparator.evaluate_batch([None], refined=True)
        comp.compare_quantum_classical(None, refined=True)
        comp.evaluate_oracle_comparison(None, refined=True)
        comp.batch_compare_quantum_classical([None], refined=True)
    assert len(calls) == 8 and all(x["refined"] for x in calls)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "48", None])
def test_invalid_bases_precede_solver_and_warnings(bad):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="positive integer"):
            comp.compare_quantum_classical(None, energy_grid_n=bad)
        with pytest.raises(ValueError, match="positive integer"):
            comp.OracleComparator(energy_grid_n=bad)
        with pytest.raises(ValueError, match="positive integer"):
            comp.batch_compare_quantum_classical([], energy_grid_n=bad, refined=True)


@pytest.mark.parametrize("e,w", [
    ([0, 1], [1]), ([0, 1], [1, 0]), ([0, 1], [-1, 1]), ([0, 1], [1, np.nan]),
    ([1, 0], [1, 1]), ([1, 1], [1, 1]), ([1, np.inf], [1, 1]), ([[0], [1]], [1, 1]),
])
def test_invalid_weights_precede_solver(e, w):
    with pytest.raises(ValueError, match="weights"):
        comp._solve_oracle_q_cbr_transport(None, {}, e, weights_eV=w)


def test_cli_diagnostics(capsys):
    assert main(["discover", "--refined", "--zone", "A1", "--json"]) == 2
    assert "--zone A0" in capsys.readouterr().err
    assert main(["discover", "--energy-grid-n", "0", "--json"]) == 2
    assert "positive integer" in capsys.readouterr().err


def test_dense_reference_and_weighted_dephasing():
    cfg = replace(get_canonical_discovery_configs(lz=3)["A2"], magnetic_field_T=1.1,
                  fermi_energy_eV=.16, bias_V=.012)
    r = comp._assemble_matched_column_realization(cfg, comp.resolve_oracle_precision_policy("cpu-ci"))
    m = refined.modal(cfg, r)
    kt = cfg.temperature_K * comp.KB_EV_PER_K
    ef = cfg.fermi_energy_eV
    e = ef + np.array([-.021, -.004, .003, .012, .031])
    w = np.array([.001, .035, .003, .007, .006])
    tx, idx, flux = refined.table(cfg, r, e, chunk=2)
    assert flux < 1.e-10 and list(idx) == m["dots"]
    transmission = []
    noise = []
    for i, energy in enumerate(e):
        t = refined.full_inverse(m, energy)
        for k, expected in (("direct", t[1, 0]), ("between", t[2:, 2:]), ("from_left", t[2:, 0]),
                            ("from_right", t[2:, 1]), ("to_left", t[0, 2:]), ("to_right", t[1, 2:])):
            np.testing.assert_allclose(tx[k][i], expected, rtol=1.e-9, atol=1.e-14)
        a = np.diag(t[2:].sum(axis=1)) - t[2:, 2:]
        via = t[1, 2:] @ np.linalg.solve(a, t[2:, 0])
        transmission.append(t[1, 0] + via)
        amps = m["amps"] * refined.envelope(m, energy)
        green = np.linalg.inv(np.diag(energy + .5j*amps.sum(axis=0)) - m["H"])
        block = np.sqrt(amps[1][:, None] * amps[0][None, :]) * green
        transmission_eigs = np.linalg.svd(block, compute_uv=False)**2
        segments = max(1., cfg.lz / max(1., r["scattering"]["coherence_length_dots"]))
        noise.append(np.sum(transmission_eigs*(1.-transmission_eigs)) + via/(1.+.85*segments))
    values = comp._solve_oracle_q_cbr_transport(cfg, r, e, weights_eV=w)
    assert values["current_probe_model"] == "energy_resolved_dephasing"
    assert values["conductance_definition"] == "thermal_derivative_at_fixed_profile"
    spin = r["channel_spin_weight"]
    df = expit((ef-e)/kt) * expit((e-ef)/kt)/kt
    assert values["conductance_G0"] == pytest.approx(spin*(w @ (transmission*df)), rel=2.e-10, abs=0.)
    assert not np.isclose(values["conductance_G0"], spin*np.trapezoid(transmission*df, e),
                          rtol=1.e-3, atol=0.)

    def window(temp):
        k = temp*comp.KB_EV_PER_K
        return expit((ef+cfg.bias_V/2-e)/k) - expit((ef-cfg.bias_V/2-e)/k)

    delta = window(cfg.temperature_K)
    current = w @ (transmission * delta)
    area = r["n_perp"] * (r["micro"]["pitch_nm"]*1.e-7)**2
    assert values["j_dark_A_cm2"] == pytest.approx(spin*comp.G0_CONDUCTANCE_SI*current/area, rel=2.e-10)
    assert values["fano_factor"] == pytest.approx((w @ (noise*delta))/current, rel=2.e-10)
    lo, hi = .94*cfg.temperature_K, 1.06*cfg.temperature_K
    ratio = (w @ (transmission*window(lo))) / (w @ (transmission*window(hi)))
    activation = -comp.KB_EV_PER_K * np.log(ratio)/(1./lo - 1./hi)
    assert values["arrhenius_activation_eV"] == pytest.approx(activation, abs=1.e-12)


@pytest.mark.parametrize("fault,message", [
    ("change", "model changed"), ("fallback", "fall back"), ("drift", "exhausted"),
    ("terminal", "conservation"), ("probe", "conservation"), ("flux", "conservation"),
])
def test_failure_gates(monkeypatch, fault, message):
    monkeypatch.setattr(refined, "modal", lambda *args: {})
    monkeypatch.setattr(refined, "rule_grid", lambda *args: (np.arange(2), np.ones(2), 1, 1))
    seen = []

    def fake(config, realization, e, *, weights_eV):
        seen.append(realization)
        changed = len(seen) == 2 and fault == "change"
        return dict(
            conductance_G0=1. + (len(seen)*.001 if fault == "drift" else 0.),
            current_probe_model="integrated_voltage_probes" if changed else "energy_resolved_dephasing",
            voltage_probe_fallback="stalled_newton" if fault == "fallback" else None,
            unitarity_residual=1.e-10 if fault == "flux" else 0.,
            buttiker_probe_current_residual=np.nan if fault == "probe" else 0.,
            terminal_residual=1.e-10 if fault == "terminal" else 0., conservation_defect=0.,
        )

    monkeypatch.setattr(comp, "_solve_oracle_q_cbr_transport", fake)
    r = {}
    with pytest.raises(ArithmeticError, match=message):
        refined.solve(None, r)
    assert seen and all(realization is r for realization in seen)
    if fault == "drift":
        assert len(seen) == 4


def test_unsupported_and_inactive_columns():
    cfg = supplied_02()
    with pytest.raises(ValueError, match="PbS or PbSe"):
        comp.compare_quantum_classical(replace(cfg, material="HgTe"), refined=True)
    with pytest.raises(ValueError, match="1x1 or 2x2"):
        comp.compare_quantum_classical(replace(cfg, nx=3), refined=True)
    with pytest.raises(ValueError, match="active interior probes"):
        comp.compare_quantum_classical(cfg, refined=True, valley_controls=comp.ValleyControls(probe_scale=0.))
    with pytest.raises(ValueError, match="connected"):
        comp.compare_quantum_classical(cfg, refined=True, broken_slice_gaps=[1])


def test_detect_reordered_terminal_channels(monkeypatch):
    # Two reservoirs share a dot, so validating only dot ids would miss this.
    def fake(config, realization, e, *, terminal_table_only):
        return dict(direct=np.ones(1), from_left=np.ones((1, 2)), from_right=np.ones((1, 2)),
                    to_left=np.ones((1, 2)), to_right=np.ones((1, 2)), between=np.zeros((1, 2, 2)),
                    dot_index=[1, 1], probe_channels=[2, 8] if e[0] == 0 else [8, 2], unitarity=0.)

    monkeypatch.setattr(comp, "_solve_oracle_q_cbr_transport", fake)
    with pytest.raises(ArithmeticError, match="ordering changed"):
        refined.table(None, {}, [0., 1.], chunk=1)


def test_failed_voltage_solver_cannot_change_model(monkeypatch):
    cfg = supplied_02()
    r = comp._assemble_matched_column_realization(cfg, comp.resolve_oracle_precision_policy("cpu-ci"))
    from types import SimpleNamespace
    monkeypatch.setattr(comp, "solve_voltage_probes",
                        lambda **kwargs: SimpleNamespace(converged=False, reason="stalled_newton"))
    with pytest.raises(ArithmeticError, match="stalled_newton"):
        comp._solve_oracle_q_cbr_transport(cfg, r, np.array([.284, .307]), weights_eV=np.array([.02, .01]))


@pytest.mark.parametrize("base", range(48, 65))
def test_direct_screening_builder(base):
    cfg = get_canonical_discovery_configs(lz=3)["A1"]
    r = comp._assemble_matched_column_realization(cfg, comp.resolve_oracle_precision_policy("cpu-ci"))
    with pytest.warns(UserWarning, match="Screening grid") as record:
        grid = comp._build_composite_energy_grid(cfg, r, n_base=base)
    assert len(record) == 1 and "--refined" not in str(record[0].message)
    with pytest.warns(UserWarning):
        np.testing.assert_array_equal(grid, comp._build_composite_energy_grid(cfg, r))


def test_cli_screening_advice_and_paired_refinement(capsys, tmp_path):
    with pytest.warns(UserWarning, match="Screening grid") as record:
        assert main(["discover", "--lz", "3", "--skip-minimax", "--json"]) == 0
    assert all("--refined" not in str(w.message) and "refined=True" not in str(w.message) for w in record)
    assert "--energy-grid-n" in str(record[0].message)
    capsys.readouterr()
    with pytest.warns(UserWarning, match="Screening grid"):
        assert main(["paired", "--nx", "1", "--ny", "1", "--lz", "3",
                     "--refined", "--out", str(tmp_path)]) == 0
    result = json.loads((tmp_path / "pair.json").read_text(encoding="utf8"))
    for key in ("even", "odd"):
        assert result[key]["refined_G_Q_G0"] == result[key]["refinement"][-1]["conductance_G0"]
