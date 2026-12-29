"""Regression checks on precision, voltage probes and predictive cohorts."""
from __future__ import annotations

from dataclasses import replace
import json
import numpy as np
import pytest

from kane3d.discovery import get_canonical_discovery_configs
from kane3d.discovery.hunter.mdl_distiller import (
    BarePrimitiveMDLDistiller, partition_train_and_ood_holdout,
)
from kane3d.discovery.hunter.prediction import prediction_metrics, stream_identity
from kane3d.discovery.oracle import comparator as c
from kane3d.discovery.oracle.anchors import closed_spectrum_eV, compare_anchor_records
from kane3d.discovery.oracle.voltage import solve_voltage_probes
from kane3d.discovery.schemas import ColumnDisorderConfig
from kane3d.cli.main import main


def test_stored_spectrum_vs_dense_eigensolver():
    cfg = get_canonical_discovery_configs(lz=5, seed=0)["A1"]
    r = c._assemble_matched_column_realization(cfg, c.resolve_oracle_precision_policy("cpu-ci"))
    d = r["d_slice"]
    h = np.zeros((d*cfg.lz, d*cfg.lz), complex)
    for z in range(cfg.lz):
        sl = slice(z*d, z*d+d)
        h[sl, sl] = r["h_slices"][z]
        if z:
            h[sl, (z-1)*d:z*d] = r["v_backward"][z-1]
            h[(z-1)*d:z*d, sl] = r["v_forward"][z-1]
    np.testing.assert_allclose(closed_spectrum_eV(r), np.linalg.eigvalsh(h), atol=5.e-14)


def test_weak_voltage_probe_regression():
    """This historical case switched models on Windows in only one precision."""
    cfg = ColumnDisorderConfig(
        material="HgTe", nx=2, ny=2, lz=13, dot_diameter_nm=5.82677,
        neck_ratio=.63709, sigma_e_eV=.012923, p_intact=.8759,
        throat_trap_fraction=.01627, throat_trap_energy_eV=-.035263,
        unpassivated_surface_fraction=.24285, temperature_K=92.364,
        fermi_energy_eV=.298369, bias_V=.02093, magnetic_field_T=1.537,
        fluence_uJ_cm2=8.2478, polaron_reorg_eV=.008262, seed=1056662035,
        card_sha256="dad88888f8bf815f2f3604856c739db00ba2d67b031a3280700015a3b64b7af2",
    )
    cert = c.certify_c64_vs_c128_anchor(cfg, tier="cpu-ci", orbital_field="legacy_v24")
    assert cert["anchor_parity_passed"] and cert["energy_drift_meV"] < .05
    assert cert["current_probe_models"] == ["integrated_voltage_probes"] * 2
    assert cert["max_raw_observable_rel_drift"] < 1.e-5
    for row in [cert["c64_result"], cert["c128_result"]]:
        assert row.quantum_conductance_G0 == pytest.approx(.07752675, rel=1.e-5)
        extra = row.extra_observables
        assert extra["voltage_probe_fallback"] is None
        assert extra["voltage_probe_terminal_mismatch_eV"] < 1.e-10
        assert extra["integrated_probe_residual_eV"] < 1.e-12
        assert extra["voltage_probe_relative_residual"] < 1.e-10
    wrong = cert["c128_result"].to_dict()
    with pytest.raises(ValueError, match="complex64"):
        compare_anchor_records(wrong, wrong)
    wrong["extra_observables"]["current_probe_model"] = "energy_resolved_dephasing"
    assert not compare_anchor_records(cert["c64_result"].to_dict(), wrong)["passed"]


@pytest.mark.parametrize("voltage", [.02, -.02, 0.])
def test_voltage_probe_linear_chain_has_analytic_current(voltage):
    # Two uncoupled probes of wildly different strengths, both equidistant
    # from the reservoirs. A constant transmission yields exactly linear I-V.
    e = np.linspace(-.6, .6, 1201)
    w = np.full_like(e, .001)
    w[[0, -1]] /= 2
    t = np.broadcast_to(np.array([[.4, 1.e-46]]), (len(e), 2))
    sol = solve_voltage_probes(
        energies=e, weights=w, mu_left=voltage/2, mu_right=-voltage/2, kt=.007,
        initial=np.array([voltage/2, -voltage/2]), from_left=t, from_right=t,
        to_left=t, to_right=t, between=np.zeros((len(e), 2, 2)), direct=np.full_like(e, .1),
    )
    np.testing.assert_allclose(sol.potentials_eV, 0., atol=1.e-12)
    assert sol.current_eV == pytest.approx(.3 * voltage, abs=1.e-12)
    assert sol.terminal_mismatch_eV < 1.e-12 and sol.converged


def test_predictive_metrics_and_partitions_have_no_score_feedback():
    assert prediction_metrics([2., 2.], [2., 2.]) == dict(
        n=2, scale="log", r2=None, median_relative_error=0.,
        undefined_reason="constant_target", passed=False)
    assert not prediction_metrics([1., 3.], [1., 0.])["passed"]
    assert prediction_metrics([1., 3.], [1., 3.])["passed"]
    with pytest.raises(ValueError):
        prediction_metrics([1., 2.], [np.nan, 2.])
    cfg = replace(get_canonical_discovery_configs(lz=4, seed=0)["A2"], nx=1, ny=1)
    point = c.compare_quantum_classical(cfg)
    sample = [replace(point, config=replace(cfg, seed=i, biplane_step_parity=p),
                      j_anomaly_score=float(i+p)) for i in range(12) for p in (0, 1)]
    train, held = partition_train_and_ood_holdout(sample)
    scrambled = [replace(r, j_anomaly_score=1.0) for r in reversed(sample)]
    _, new = partition_train_and_ood_holdout(scrambled)
    assert {stream_identity(r) for r in new} == {stream_identity(r) for r in held}
    assert {stream_identity(r) for r in held}.isdisjoint(stream_identity(r) for r in train)
    with pytest.raises(ValueError, match="Requested split"):
        partition_train_and_ood_holdout(sample, holdout_lz_min=100)
    with pytest.raises(ValueError, match="disjoint"):
        partition_train_and_ood_holdout(sample[:2]*4)
    with pytest.raises(ValueError, match="at least four"):
        partition_train_and_ood_holdout(sample[:3])
    distiller = BarePrimitiveMDLDistiller()
    for invalid in [[], train[:2]]:
        with pytest.raises(ValueError):
            distiller.distill_zone_law("A2", train, invalid)


def test_cli_labels_backend_and_unassessed_prediction(tmp_path):
    path = tmp_path/"a3.json"
    assert main(["discover", "--zone", "A3", "--lz", "4", "--seed", "7",
                 "--tier", "local-rtx4060-smoke", "--skip-minimax", "--out", str(path)]) == 0
    data = json.loads(path.read_text(encoding="utf8"))
    r = data["zones"][0]
    assert data["scope"] == "screening" and data["seed"] == r["config"]["seed"] == 7
    assert (r["material"], r["temperature_K"]) == ("HgTe", 70.)
    assert r["backend"] == "numpy-scipy-cpu"
    assert r["grid_storage_dtype"] == "complex64" and not r["grid_convergence_checked"]
    assert r["prediction_audit"] == "not_assessed_single_case"
    assert r["hermiticity_residual"] < 1.e-10 and r["monomer_limit_residual"] < 1.e-10
    assert get_canonical_discovery_configs()["A4"].temperature_K == 15.
