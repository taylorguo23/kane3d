"""Verification suite for unified 3D CQD superlattice electrical & IR optics engine (v1.0.0)."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

import kane3d
import kane3d.solvers.cqd_superlattice_transport as cqd
from kane3d.cli.main import main as kane3d_cli_main
import kane3d.solvers as solvers_pkg
from kane3d.solvers.cqd_superlattice_transport import (
    SUPPORTED_CQD_MATERIALS,
    SUPPORTED_CQD_TOPOLOGIES,
    TRANSPORT_REGIMES,
    SuperlatticeQualitySpec,
    assemble_disordered_superlattice_tb,
    compute_cqd_scattering_time_fs,
    compute_spherical_local_field_factor_sq,
    get_cqd_material_baseline,
    solve_bruggeman_dielectric,
    solve_cqd_superlattice_transport,
    solve_kirchhoff_miller_abrahams_network,
    verify_peierls_optical_f_sum_rule,
)


def test_version_and_solver_exports() -> None:
    assert kane3d.__version__ == "1.0.0"
    for sym in (
        "SuperlatticeQualitySpec",
        "SuperlatticeTransportReport",
        "PeierlsFSumReport",
        "KirchhoffPercolationReport",
        "solve_cqd_superlattice_transport",
        "verify_peierls_optical_f_sum_rule",
        "solve_bruggeman_dielectric",
        "solve_kirchhoff_miller_abrahams_network",
    ):
        assert hasattr(solvers_pkg, sym), f"Missing export {sym} in kane3d.solvers"


def test_material_baselines_and_paired_negative_controls() -> None:
    for mat_name in SUPPORTED_CQD_MATERIALS:
        card = get_cqd_material_baseline(mat_name.lower())
        assert card.name == mat_name
        assert card.a0_nm > 0.5
        assert card.eps_static > card.eps_inf > 10.0
        tau_300 = compute_cqd_scattering_time_fs(mat_name, 6.0, 300.0)
        tau_77 = compute_cqd_scattering_time_fs(mat_name, 6.0, 77.0)
        assert 4.0 <= tau_300 <= 18.0
        assert tau_77 > tau_300

    # Paired negative controls: reject unsupported materials, topologies, NaN/Inf, out-of-bounds
    for bad_kwargs in (
        {"material": "InAs"},
        {"material": "CdSe"},
        {"lattice_topology": "fcc_3d"},
        {"core_diameter_nm": 0.4},
        {"core_diameter_nm": float("nan")},
        {"neck_diameter_nm": -0.1},
        {"neck_diameter_nm": 6.0, "core_diameter_nm": 6.0},
        {"size_polydispersity_frac": -0.01},
        {"size_polydispersity_frac": 0.65},
        {"broken_neck_fraction": 1.2},
        {"broken_neck_fraction": -0.1},
        {"trap_density_cm3": -1.0},
        {"trap_depth_from_cbm_frac": 0.0},
        {"trap_depth_from_cbm_frac": 1.0},
        {"kappa_matrix": 0.0},
        {"temperature_K": 0.0},
        {"scattering_time_fs": -2.0},
        {"supercell_shape": (0, 2, 2)},
        {"n_disorder_realizations": 0},
        {"n_k_twist": 0},
        {"override_gap_eV": -0.2},
    ):
        with pytest.raises(ValueError):
            SuperlatticeQualitySpec(**bad_kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        SuperlatticeQualitySpec.from_dict({"material": "HgTe", "unknown_extra_field": 1})

    spec_ok = SuperlatticeQualitySpec(
        material="HgTe",
        supercell_shape=(2, 2, 1),
        lattice_topology="square_2d",
        n_disorder_realizations=1,
    )
    with pytest.raises(ValueError):
        solve_cqd_superlattice_transport(
            spec_ok,
            photon_energy_grid_eV=np.array([0.1, 0.2, float("nan"), 0.4]),
        )


def test_bruggeman_and_local_field_limits() -> None:
    eps_d, eps_m = 15.2, 2.5
    assert math.isclose(float(solve_bruggeman_dielectric(0.0, eps_d, eps_m)), eps_m, rel_tol=1e-14)
    assert math.isclose(float(solve_bruggeman_dielectric(1.0, eps_d, eps_m)), eps_d, rel_tol=1e-14)

    for f in (0.15, 1.0 / 3.0, 0.52, 0.78):
        ee = float(solve_bruggeman_dielectric(f, eps_d, eps_m))
        assert eps_m < ee < eps_d
        res = f * (eps_d - ee) / (eps_d + 2.0 * ee) + (1.0 - f) * (eps_m - ee) / (eps_m + 2.0 * ee)
        assert abs(res) < 1.0e-14

    # Bulk f=1 -> |F_LF|^2 == 1; dilute f->0 -> Maxwell-Garnett / Lorentz sphere factor
    assert math.isclose(compute_spherical_local_field_factor_sq(eps_d, eps_d), 1.0, rel_tol=1e-14)
    lf_dilute = compute_spherical_local_field_factor_sq(eps_d, eps_m)
    expected_dilute = (3.0 * eps_m / (eps_d + 2.0 * eps_m)) ** 2
    assert math.isclose(lf_dilute, expected_dilute, rel_tol=1e-14)

    # Complex metallic passive branch check
    ee_c = complex(solve_bruggeman_dielectric(0.4, -8.0 + 0.3j, 2.5 + 0.05j))
    assert ee_c.imag >= 0.0
    res_c = 0.4 * ((-8.0 + 0.3j) - ee_c) / ((-8.0 + 0.3j) + 2.0 * ee_c) + 0.6 * ((2.5 + 0.05j) - ee_c) / ((2.5 + 0.05j) + 2.0 * ee_c)
    assert abs(res_c) < 1.0e-13

    with pytest.raises(ValueError):
        solve_bruggeman_dielectric(1.2, eps_d, eps_m)


def test_isolated_dot_limit_and_peierls_f_sum_exactness() -> None:
    for p_break in (0.0, 1.0):
        spec_iso = SuperlatticeQualitySpec(
            material="HgTe",
            lattice_topology="simple_cubic_3d",
            core_diameter_nm=6.5,
            neck_diameter_nm=1.5,
            broken_neck_fraction=p_break,
            size_polydispersity_frac=0.0,
            neck_width_disorder_frac=0.0,
            trap_density_cm3=0.0,
            doping_cm3=0.0,
            supercell_shape=(2, 2, 2),
            n_disorder_realizations=1,
            n_k_twist=2,
            override_t_c_eV=0.0,
            override_t_v_eV=0.0,
        )
        rep = solve_cqd_superlattice_transport(spec_iso)
        assert rep.conduction_miniband_width_eV < 1.0e-13
        assert rep.valence_miniband_width_eV < 1.0e-13
        assert rep.dc_conductivity_S_m == 0.0
        assert rep.effective_mobility_cm2_Vs == 0.0
        assert rep.hopping_conductivity_S_m == 0.0
        assert rep.peak_absorption_cm1 > 2000.0
        assert rep.peierls_f_sum.passed
        assert rep.peierls_f_sum.rel_err < 1.0e-5


def test_3d_cyclic_supercell_permutation_symmetry_and_kirchhoff_conservation() -> None:
    spectra = []
    for shape in ((4, 3, 3), (3, 4, 3), (3, 3, 4)):
        spec = SuperlatticeQualitySpec(
            material="PbSe",
            lattice_topology="simple_cubic_3d",
            core_diameter_nm=5.7,
            neck_diameter_nm=2.8,
            size_polydispersity_frac=0.0,
            broken_neck_fraction=0.0,
            neck_width_disorder_frac=0.0,
            trap_density_cm3=0.0,
            doping_cm3=2.0e18,
            supercell_shape=shape,
            n_disorder_realizations=1,
            n_k_twist=1,
        )
        tb = assemble_disordered_superlattice_tb(spec, realization_index=0)
        h0, _, mx0, _ = tb.evaluate_bloch((0.0, 0.0, 0.0))
        assert float(np.max(np.abs(h0 - h0.conj().T))) < 1.0e-13
        assert float(np.max(np.abs(mx0 - mx0.conj().T))) < 1.0e-13
        spectra.append(np.linalg.eigvalsh(h0))

        kirch = solve_kirchhoff_miller_abrahams_network(tb, fermi_level_eV=-4.0, eps_eff_static=25.0)
        assert kirch.detailed_balance_max_asym_S < 1.0e-15
        assert kirch.joule_vs_flux_rel_err < 1.0e-12
        assert kirch.max_nodal_kcl_residual_A < 1.0e-12

    assert np.allclose(spectra[0], spectra[1], atol=1.0e-12)
    assert np.allclose(spectra[0], spectra[2], atol=1.0e-12)


@pytest.mark.parametrize("topology", SUPPORTED_CQD_TOPOLOGIES)
@pytest.mark.parametrize(
    "material,diameter,neck",
    [
        ("HgTe", 6.5, 2.0),
        ("PbSe", 5.7, 3.2),
        ("PbS", 5.0, 2.4),
    ],
)
def test_all_materials_and_topologies_f_sum_and_physics(
    material: str,
    diameter: float,
    neck: float,
    topology: str,
) -> None:
    shape = (2, 2, 2) if topology == "simple_cubic_3d" else (2, 2, 1)
    spec = SuperlatticeQualitySpec(
        material=material,
        lattice_topology=topology,
        core_diameter_nm=diameter,
        neck_diameter_nm=neck,
        size_polydispersity_frac=0.04,
        broken_neck_fraction=0.05,
        trap_density_cm3=1.0e16,
        doping_cm3=2.0e17,
        supercell_shape=shape,
        n_disorder_realizations=2,
        n_k_twist=2,
        seed=17,
    )
    rep = solve_cqd_superlattice_transport(spec)
    assert rep.effective_gap_eV > 0.05
    assert rep.cutoff_wavelength_um > 0.5
    assert rep.peak_absorption_cm1 > 1000.0
    assert 5.0 <= rep.urbach_energy_meV <= 150.0
    assert rep.effective_mobility_cm2_Vs > 0.0
    assert rep.charge_neutrality_residual_e < 1.0e-11
    assert rep.max_hermiticity_err_H_eV < 1.0e-12
    assert rep.max_hermiticity_err_Mx_eV_nm2 < 1.0e-12
    assert rep.kirchhoff_joule_vs_flux_rel_err < 1.0e-11
    assert rep.transport_regime in TRANSPORT_REGIMES
    assert rep.peierls_f_sum.passed
    assert rep.peierls_f_sum.rel_err < 1.0e-4


def test_quality_monotonicity_polydispersity_percolation_necking_traps() -> None:
    base: dict[str, Any] = dict(
        material="HgTe",
        lattice_topology="square_2d",
        core_diameter_nm=6.0,
        neck_diameter_nm=2.0,
        supercell_shape=(3, 3, 1),
        n_disorder_realizations=2,
        n_k_twist=2,
        seed=42,
    )

    # 1. Polydispersity: mobility and resolved edge broadening, not E_U, are monotonic.
    poly_reps = [
        solve_cqd_superlattice_transport(SuperlatticeQualitySpec(**{**base, "size_polydispersity_frac": p}))
        for p in (0.0, 0.04, 0.09)
    ]
    assert all(b.effective_mobility_cm2_Vs < a.effective_mobility_cm2_Vs for a, b in zip(poly_reps, poly_reps[1:]))
    assert poly_reps[0].resolved_interband_edge_std_eV < poly_reps[1].resolved_interband_edge_std_eV
    assert poly_reps[1].resolved_interband_edge_std_eV < poly_reps[2].resolved_interband_edge_std_eV

    # 2. Broken-neck percolation: DC conductivity & mobility decrease monotonically across fine + coarse grid
    break_reps = [
        solve_cqd_superlattice_transport(SuperlatticeQualitySpec(**{**base, "broken_neck_fraction": bf}))
        for bf in (0.0, 0.1, 0.3, 0.6, 0.9, 1.0)
    ]
    assert all(b.dc_conductivity_S_m <= a.dc_conductivity_S_m for a, b in zip(break_reps, break_reps[1:]))
    assert all(b.effective_mobility_cm2_Vs <= a.effective_mobility_cm2_Vs for a, b in zip(break_reps, break_reps[1:]))
    assert break_reps[-1].effective_mobility_cm2_Vs < 0.10 * break_reps[0].effective_mobility_cm2_Vs

    # 3. Epitaxial neck diameter: miniband widths & mobility increase, optical gap redshifts,
    #    reaching coherent_miniband at wide neck & low disorder
    neck_base = {
        **base,
        "size_polydispersity_frac": 0.01,
        "broken_neck_fraction": 0.0,
        "neck_width_disorder_frac": 0.02,
        "trap_density_cm3": 0.0,
        "doping_cm3": 5.0e17,
    }
    neck_reps = [
        solve_cqd_superlattice_transport(SuperlatticeQualitySpec(**{**neck_base, "neck_diameter_nm": dn}))
        for dn in (0.0, 0.9, 1.8, 2.6, 3.4)
    ]
    assert all(b.conduction_miniband_width_eV > a.conduction_miniband_width_eV for a, b in zip(neck_reps, neck_reps[1:]))
    assert all(b.valence_miniband_width_eV > a.valence_miniband_width_eV for a, b in zip(neck_reps, neck_reps[1:]))
    assert all(b.effective_mobility_cm2_Vs > a.effective_mobility_cm2_Vs for a, b in zip(neck_reps, neck_reps[1:]))
    assert all(b.effective_gap_eV < a.effective_gap_eV for a, b in zip(neck_reps, neck_reps[1:]))
    assert neck_reps[0].transport_regime == "percolative_hopping"
    assert neck_reps[-1].transport_regime == "coherent_miniband"

    # 4. Narrow-gap HgTe acceptors: electrons remain monotonic through 1e20, while
    #    deep-acceptor hole compensation turns over above 1e19.
    trap_reps = [
        solve_cqd_superlattice_transport(
            SuperlatticeQualitySpec(**{**base, "doping_cm3": 2.0e17, "trap_density_cm3": nt})
        )
        for nt in (0.0, 1.0e15, 5.0e16, 5.0e17, 1.0e19, 1.0e20)
    ]
    assert all(b.electron_density_cm3 < a.electron_density_cm3 for a, b in zip(trap_reps, trap_reps[1:]))
    assert all(b.electron_mobility_cm2_Vs < a.electron_mobility_cm2_Vs for a, b in zip(trap_reps, trap_reps[1:]))
    assert all(
        b.trap_drift_factor < a.trap_drift_factor and b.effective_mobility_cm2_Vs < a.effective_mobility_cm2_Vs
        for a, b in zip(trap_reps[:5], trap_reps[1:5])
    )
    assert trap_reps[-1].trap_drift_factor > trap_reps[-2].trap_drift_factor
    assert trap_reps[-1].transport_regime == "trap_pinned_insulator"

    # Wider-gap PbS has no compensation turnover in this range.
    pbs_reps = [
        solve_cqd_superlattice_transport(
            SuperlatticeQualitySpec(**{**base, "material": "PbS", "doping_cm3": 2.0e17, "trap_density_cm3": nt})
        )
        for nt in (0.0, 1.0e15, 5.0e16, 5.0e17, 1.0e19, 1.0e20)
    ]
    assert all(b.trap_drift_factor < a.trap_drift_factor for a, b in zip(pbs_reps, pbs_reps[1:]))
    assert all(b.effective_mobility_cm2_Vs < a.effective_mobility_cm2_Vs for a, b in zip(pbs_reps, pbs_reps[1:]))


def test_cli_predict_superlattice_and_cqd_ir_sim_handoff(tmp_path: Path) -> None:
    spec_yaml = tmp_path / "hgte_mwir_spec.yaml"
    spec_yaml.write_text(
        yaml.safe_dump(
            {
                "material": "HgTe",
                "lattice_topology": "simple_cubic_3d",
                "core_diameter_nm": 8.2,
                "neck_diameter_nm": 2.4,
                "size_polydispersity_frac": 0.04,
                "broken_neck_fraction": 0.05,
                "trap_density_cm3": 5.0e15,
                "doping_cm3": 1.0e17,
                "supercell_shape": [2, 2, 2],
                "n_disorder_realizations": 2,
                "n_k_twist": 2,
                "seed": 101,
            }
        ),
        encoding="utf-8",
    )
    out_report = tmp_path / "full_report.json"
    out_handoff = tmp_path / "handoff.json"

    rc = kane3d_cli_main(
        [
            "predict-superlattice",
            "--spec",
            str(spec_yaml),
            "--out-json",
            str(out_report),
            "--handoff-json",
            str(out_handoff),
        ]
    )
    assert rc == 0
    assert out_report.is_file()
    assert out_handoff.is_file()

    handoff = json.loads(out_handoff.read_text(encoding="utf-8"))
    assert handoff["schema_version"] == "kane3d.cqd_ir_sim_handoff.v1.0.0"
    assert handoff["kane3d_version"] == "1.0.0"
    assert handoff["material"] == "HgTe"
    assert handoff["lattice_topology"] == "simple_cubic_3d"
    # 8.2 nm HgTe necked CQD superlattice operates in the MWIR (3-5 um) window
    assert 2.8 <= handoff["dielectric_and_ir_optics"]["cutoff_wavelength_um"] <= 6.0
    assert handoff["dielectric_and_ir_optics"]["peierls_f_sum_rel_err"] < 1.0e-4

    # Paired CLI negative control
    rc_bad = kane3d_cli_main(["predict-superlattice", "--material", "GaAs"])
    assert rc_bad == 2


# Wave 3A adversarial regressions: independent physical oracles, not implementation mirrors.
def _small_spec(**overrides: Any) -> SuperlatticeQualitySpec:
    base: dict[str, Any] = dict(
        material="HgTe",
        supercell_shape=(2, 2, 2),
        n_disorder_realizations=1,
        n_k_twist=2,
        trap_density_cm3=0.0,
    )
    base.update(overrides)
    return SuperlatticeQualitySpec(**base)


def _bruggeman_residual(f: float, ed: complex, em: complex, ee: complex) -> complex:
    return f * (ed - ee) / (ed + 2.0 * ee) + (1.0 - f) * (em - ee) / (em + 2.0 * ee)


def test_wave3a_bruggeman_physical_residual_symmetry_and_exact_values() -> None:
    assert solve_bruggeman_dielectric(0.5, 16.0, 2.5) == 7.347145593286582
    assert compute_spherical_local_field_factor_sq(16.0, 7.347145593286582) == pytest.approx(0.5156613531, abs=1e-10)
    for f in (0.0, 0.01, 0.2, 0.5, 0.83, 1.0):
        for ed, em, tol in ((16.0, 2.5, 1e-14), (1.0e8, 2.5, 1e-14), (0.4, 16.0 + 0.2j, 1e-13)):
            ee = complex(solve_bruggeman_dielectric(f, ed, em))
            assert abs(_bruggeman_residual(f, complex(ed), complex(em), ee)) < tol
            swapped = solve_bruggeman_dielectric(1.0 - f, em, ed)
            if f in (0.0, 0.5, 1.0):
                assert ee == swapped
            else:
                # The independent Vieta evaluation can differ by one ulp after phase exchange.
                assert abs(ee - swapped) <= 2.0 * np.finfo(float).eps * max(1.0, abs(ee))
    # A separate lossy high-contrast pair exercises the complex quadratic branch.
    for f in (0.05, 0.35, 0.65, 0.95):
        ee = solve_bruggeman_dielectric(f, 16.0 + 0.2j, 2.5 + 0.1j)
        assert abs(_bruggeman_residual(f, 16.0 + 0.2j, 2.5 + 0.1j, ee)) < 1e-13


def test_wave3a_bruggeman_passive_metal_and_maxwell_garnett_derivative() -> None:
    ed, em = -8.0 + 0j, 2.5 + 0j
    assert solve_bruggeman_dielectric(1.0e-8, ed, em).real == pytest.approx(2.5, abs=1e-6)
    assert solve_bruggeman_dielectric(0.35, ed, em).imag >= 0.0
    with pytest.raises(ValueError):
        solve_bruggeman_dielectric(0.4, -8.0 - 0.1j, 2.5 + 0.1j)
    with pytest.raises(ValueError):
        solve_bruggeman_dielectric(0.4, 16.0 + 0.1j, 2.5 - 0.1j)
    for ed_v, em_v in ((16.0, 2.5), (1.0e8, 0.4), (0.4, 16.0 + 0.2j)):
        em_c = complex(em_v)
        h = 1.0e-6
        derivative = (solve_bruggeman_dielectric(h, ed_v, em_v) - em_c) / h
        expected = 3.0 * em_c * (complex(ed_v) - em_c) / (complex(ed_v) + 2.0 * em_c)
        assert abs(derivative - expected) < 2.0e-5 * max(1.0, abs(expected))


@pytest.mark.parametrize("doping", [1.0e22, -1.0e22])
def test_wave3a_charge_capacity_fails_closed(doping: float) -> None:
    spec = _small_spec(doping_cm3=doping)
    rep = solve_cqd_superlattice_transport(spec)
    assert rep.neutrality_satisfied is False
    assert abs(rep.unrepresented_charge_e) > 2.0e4
    assert rep.charge_neutrality_residual_e == abs(rep.unrepresented_charge_e)
    assert "charge_neutrality_out_of_capacity" in rep.validity_flags
    with pytest.raises(ValueError):
        rep.to_cqd_ir_sim_handoff()
    with pytest.raises(ValueError):
        solve_cqd_superlattice_transport(_small_spec(doping_cm3=doping, strict_neutrality=True))


@pytest.mark.parametrize("temperature", [4.0, 10.0])
@pytest.mark.parametrize("doping", [0.0, 1.0e13, -1.0e13])
def test_wave3a_deep_freezeout_neutrality(temperature: float, doping: float) -> None:
    rep = solve_cqd_superlattice_transport(_small_spec(temperature_K=temperature, doping_cm3=doping))
    assert rep.neutrality_satisfied is True
    assert rep.charge_neutrality_residual_e < 1.0e-10
    assert math.isfinite(rep.fermi_level_eV)
    assert math.isfinite(rep.electron_density_cm3) and math.isfinite(rep.hole_density_cm3)
    assert rep.electron_density_cm3 >= 0.0 and rep.hole_density_cm3 >= 0.0


@pytest.mark.parametrize("species", ["acceptor", "donor"])
def test_wave3a_defects_independent_of_dopant_sign(species: str) -> None:
    reports = [
        solve_cqd_superlattice_transport(_small_spec(doping_cm3=d, trap_density_cm3=2.0e18, trap_species=species))
        for d in (-1.0e10, 0.0, 1.0e10)
    ]
    assert len({r.trap_energy_eV.hex() for r in reports}) == 1
    assert abs(reports[0].fermi_level_eV - reports[1].fermi_level_eV) < 1.0e-4
    assert abs(reports[2].fermi_level_eV - reports[1].fermi_level_eV) < 1.0e-4


@pytest.mark.parametrize("coupling", ["conduction", "valence", "symmetric"])
def test_wave3a_trap_host_coupling(coupling: str) -> None:
    tb = assemble_disordered_superlattice_tb(_small_spec(trap_density_cm3=2.0e18, trap_host_coupling=coupling))
    assert tb.n_trap_orbitals > 0
    assert tb.trap_host_coupling == coupling
    h0 = tb.evaluate_bloch()[0]
    assert np.all(np.isfinite(h0))
    # Trap-host hybridization must actually depend on the requested projector.
    clean = assemble_disordered_superlattice_tb(_small_spec(trap_host_coupling=coupling))
    assert np.max(np.abs(h0[: 2 * tb.n_dots, 2 * tb.n_dots :])) > 0.0
    assert clean.n_trap_orbitals == 0


@pytest.mark.parametrize("species", ["acceptor", "donor"])
def test_wave3a_trap_threshold_and_clean_replication(species: str) -> None:
    base = _small_spec(trap_species=species, trap_density_cm3=0.0, size_polydispersity_frac=0.0, broken_neck_fraction=0.0, neck_width_disorder_frac=0.0)
    tb0 = assemble_disordered_superlattice_tb(base)
    threshold = tb0.degeneracy_factor / tb0.cell_volume_nm3 * 1.0e21
    below = assemble_disordered_superlattice_tb(replace(base, trap_density_cm3=threshold - 1.0e6))
    above = assemble_disordered_superlattice_tb(replace(base, trap_density_cm3=threshold + 1.0e6))
    assert below.n_trap_orbitals == 0
    assert above.n_trap_orbitals == 1
    small = assemble_disordered_superlattice_tb(base)
    large = assemble_disordered_superlattice_tb(replace(base, supercell_shape=(4, 2, 2)))
    assert large.n_dots == 2 * small.n_dots
    assert large.nominal_trap_energy_eV == small.nominal_trap_energy_eV
    assert cqd._compute_periodic_x_winding_coupling_eV(large) == cqd._compute_periodic_x_winding_coupling_eV(small)


@pytest.mark.parametrize("doping,zero_carrier,zero_channel", [(1.0e18, "hole", "hole"), (-1.0e18, "electron", "electron")])
def test_wave3a_carrier_resolved_zero_leakage(doping: float, zero_carrier: str, zero_channel: str) -> None:
    rep = solve_cqd_superlattice_transport(_small_spec(material="PbS", temperature_K=10.0, doping_cm3=doping))
    assert getattr(rep, f"{zero_carrier}_density_cm3") == 0.0
    assert getattr(rep, f"{zero_channel}_hopping_conductivity_S_m") == 0.0
    assert getattr(rep, f"{zero_channel}_mobility_cm2_Vs") == 0.0


def test_wave3a_minority_hopping_is_below_roundoff_at_100K() -> None:
    rep = solve_cqd_superlattice_transport(_small_spec(material="PbS", temperature_K=100.0, doping_cm3=1.0e17))
    assert rep.hole_density_cm3 > 0.0
    assert 0.0 < rep.hole_hopping_conductivity_S_m < 1.0e-30


def test_wave3a_conserving_carrier_transport_algebra() -> None:
    rep = solve_cqd_superlattice_transport(_small_spec(doping_cm3=1.5e18, trap_density_cm3=2.0e18))
    e = cqd.E_CHARGE_C
    for carrier in ("electron", "hole"):
        sigma = getattr(rep, f"{carrier}_dc_conductivity_S_m")
        n_free = getattr(rep, f"{carrier}_density_cm3")
        n_total = n_free + getattr(rep, f"trapped_{carrier}_density_cm3")
        mu_free = getattr(rep, f"free_{carrier}_mobility_cm2_Vs")
        mu_drift = getattr(rep, f"drift_{carrier}_mobility_cm2_Vs")
        assert 0.01 * sigma == pytest.approx(e * n_free * mu_free, rel=1e-13, abs=1e-15)
        assert 0.01 * sigma == pytest.approx(e * n_total * mu_drift, rel=1e-13, abs=1e-15)
    assert rep.dc_conductivity_S_m == rep.electron_dc_conductivity_S_m + rep.hole_dc_conductivity_S_m
    assert rep.effective_mobility_cm2_Vs == pytest.approx(rep.trap_drift_factor * rep.free_carrier_mobility_cm2_Vs, rel=1e-13)
    assert rep.kirchhoff_detailed_balance_max_log_asym < 1e-12
    assert rep.kirchhoff_normalized_kcl_residual < 1e-12


def test_wave3a_unnecked_invariance_and_zero_bandwidth() -> None:
    fields = ("dc_conductivity_S_m", "coherent_conductivity_S_m", "hopping_conductivity_S_m", "effective_mobility_cm2_Vs", "fermi_level_eV", "trap_energy_eV")
    reps = [solve_cqd_superlattice_transport(_small_spec(neck_diameter_nm=0.0, broken_neck_fraction=b)) for b in (0.0, 0.35, 1.0)]
    for field_name in fields:
        assert len({getattr(r, field_name).hex() for r in reps}) == 1, field_name
    zero = solve_cqd_superlattice_transport(_small_spec(override_t_c_eV=0.0, override_t_v_eV=0.0, size_polydispersity_frac=0.10))
    assert zero.conduction_miniband_width_eV == 0.0
    assert zero.valence_miniband_width_eV == 0.0
    assert zero.winding_coupling_c_eV == 0.0
    assert zero.winding_coupling_v_eV == 0.0
    assert zero.dc_conductivity_S_m == 0.0


def test_wave3a_electron_hole_reflection_symmetry() -> None:
    base = dict(material="PbS", size_polydispersity_frac=0.0, override_t_c_eV=0.02, override_t_v_eV=0.02, trap_density_cm3=1.0e18)
    n_type = solve_cqd_superlattice_transport(_small_spec(**base, doping_cm3=1.0e17, trap_species="acceptor"))
    p_type = solve_cqd_superlattice_transport(_small_spec(**base, doping_cm3=-1.0e17, trap_species="donor"))
    assert n_type.electron_mobility_cm2_Vs == pytest.approx(p_type.hole_mobility_cm2_Vs, rel=1e-12)
    assert n_type.hole_mobility_cm2_Vs == pytest.approx(p_type.electron_mobility_cm2_Vs, rel=1e-12)
    assert n_type.dc_conductivity_S_m == pytest.approx(p_type.dc_conductivity_S_m, rel=1e-12)


def test_wave3a_periodic_winding_requires_wrapping_bonds() -> None:
    tb = assemble_disordered_superlattice_tb(_small_spec(size_polydispersity_frac=0.0, override_t_c_eV=0.05, override_t_v_eV=0.05))
    assert cqd._compute_periodic_x_winding_coupling_eV(tb) > 0.0
    severed = replace(tb, bonds=[replace(b, t_c_eV=0.0, t_v_eV=0.0) if b.disp_nm[0] != 0.0 else b for b in tb.bonds])
    assert any(b.disp_nm[0] != 0.0 and b.t_c_eV == 0.0 for b in severed.bonds)
    assert any(b.disp_nm[0] == 0.0 and b.t_c_eV > 0.0 for b in severed.bonds)
    assert cqd._compute_periodic_x_winding_coupling_eV(severed) == 0.0


@pytest.mark.parametrize("topology,shape", [("square_2d", (2, 2, 1)), ("honeycomb_2d", (2, 2, 1)), ("simple_cubic_3d", (2, 2, 2))])
def test_wave3a_bloch_hermiticity_finite_differences_and_time_reversal(topology: str, shape: tuple[int, int, int]) -> None:
    tb = assemble_disordered_superlattice_tb(_small_spec(lattice_topology=topology, supercell_shape=shape, trap_density_cm3=2.0e18))
    k = np.array([0.177, 0.224, -0.055])
    h, j, curvature, j_inter = tb.evaluate_bloch(k)
    hm, jm, km, jim = tb.evaluate_bloch(-k)
    for matrix in (h, j, curvature, j_inter):
        assert matrix.dtype == np.complex128
        assert np.all(np.isfinite(matrix))
        assert np.max(np.abs(matrix - matrix.conj().T)) < 1e-12
    step = 1.0e-5
    hp = tb.evaluate_bloch(k + np.array([step, 0.0, 0.0]))[0]
    hn = tb.evaluate_bloch(k - np.array([step, 0.0, 0.0]))[0]
    assert np.max(np.abs((hp - hn) / (2.0 * step) - j)) < 1e-7
    assert np.max(np.abs((hp - 2.0 * h + hn) / step**2 - curvature)) < 2e-6
    assert np.max(np.abs(hm - h.conj())) == 0.0
    assert np.max(np.abs(km - curvature.conj())) == 0.0
    assert np.max(np.abs(jm + j.conj())) == 0.0
    assert np.max(np.abs(jim + j_inter.conj())) == 0.0


@pytest.mark.parametrize("topology,shape", [("honeycomb_2d", (2, 2, 1)), ("simple_cubic_3d", (2, 2, 2))])
def test_wave3a_degenerate_ipr_rotation_invariance(topology: str, shape: tuple[int, int, int]) -> None:
    tb = assemble_disordered_superlattice_tb(_small_spec(lattice_topology=topology, supercell_shape=shape, trap_density_cm3=2.0e18, size_polydispersity_frac=0.0, broken_neck_fraction=0.0, neck_width_disorder_frac=0.0))
    k = (0.0, 0.0, 0.0)
    h0 = tb.evaluate_bloch(k)[0]
    evals, evecs = np.linalg.eigh(h0)
    rotated = evecs.copy()
    rng = np.random.default_rng(2026)
    i = 0
    n_degenerate_blocks = 0
    while i < evals.size:
        j = i + 1
        while j < evals.size and abs(evals[j] - evals[i]) < cqd.DEG_TOL_EV:
            j += 1
        if j - i > 1:
            n_degenerate_blocks += 1
            z = rng.normal(size=(j - i, j - i)) + 1j * rng.normal(size=(j - i, j - i))
            q, _ = np.linalg.qr(z)
            rotated[:, i:j] = evecs[:, i:j] @ q
        i = j
    assert n_degenerate_blocks > 0
    original = cqd._partition_eigenstates_with_character(tb, k, evals, evecs)
    transformed = cqd._partition_eigenstates_with_character(tb, k, evals, rotated)
    assert np.max(np.abs(original[3] - transformed[3])) < 1e-14
    assert original[4] == transformed[4]


def test_wave3a_production_mesh_fsum_gate_and_refinement() -> None:
    spec = _small_spec(neck_diameter_nm=3.6, temperature_K=10.0, trap_density_cm3=1.0e16)
    coarse = solve_cqd_superlattice_transport(spec)
    assert coarse.f_sum_converged is False
    assert coarse.peierls_f_sum.passed is False
    assert coarse.peierls_f_sum.n_realizations_evaluated == 1
    assert len(coarse.peierls_f_sum.per_realization_rel_err) == 1
    assert "peierls_f_sum_unconverged" in coarse.validity_flags
    with pytest.raises(ValueError):
        coarse.to_cqd_ir_sim_handoff()
    refined = verify_peierls_optical_f_sum_rule(spec, n_k_x=48)
    assert refined.passed is True
    assert refined.rel_err < 1e-4
    fine = solve_cqd_superlattice_transport(replace(spec, n_k_twist=8))
    assert fine.f_sum_converged is True


def test_wave3a_separated_optical_channels_and_low_energy_exclusion() -> None:
    rep = solve_cqd_superlattice_transport(_small_spec(doping_cm3=1.5e18, trap_density_cm3=2.0e18))
    channels = [np.asarray(x) for x in (rep.alpha_interband_spectrum_cm1, rep.alpha_trap_spectrum_cm1, rep.alpha_intramanifold_spectrum_cm1, rep.alpha_drude_spectrum_cm1)]
    assert np.allclose(np.asarray(rep.alpha_spectrum_cm1), np.sum(channels, axis=0), rtol=1e-13, atol=1e-10)
    low = np.asarray(rep.photon_energy_grid_eV) < 0.05
    assert np.max(channels[0][low]) < 1e-12
    assert np.max(channels[1][low]) > 0.0
    assert np.max(channels[2][low]) > 0.0


def test_wave3a_disorder_free_sech_urbach_matches_homogeneous_width() -> None:
    gamma = 0.011
    energies = np.linspace(0.05, 1.2, 2400)
    # A single disorder-free transition: no additional Gaussian width is introduced.
    _, _, sigma = cqd._evaluate_bare_ac_conductivity_on_grid(energies, 0.0, np.array([0.8]), np.array([1.0]), 0.01, gamma, 1000.0)
    fit = cqd.extract_urbach_and_cutoff_honest(energies, sigma)[4]
    assert fit.fit_succeeded
    assert fit.urbach_energy_meV == pytest.approx(1000.0 * gamma, rel=2e-3)
    assert fit.r_squared > 0.9999


def test_wave3a_honest_urbach_analytic_and_adversarial_controls() -> None:
    energies = np.linspace(0.001, 1.6, 2400)
    eu = 0.035
    analytic = 1.0e5 * np.minimum(1.0, np.exp((energies - 0.8) / eu))
    _, edge, _, _, fit = cqd.extract_urbach_and_cutoff_honest(energies, analytic)
    assert fit.fit_succeeded and fit.urbach_energy_meV == pytest.approx(1000.0 * eu, rel=1e-10)
    assert fit.r_squared > 0.9999 and fit.slope_se_inv_eV < 1e-10
    assert fit.fit_window_eV is not None and 0.0 < fit.fit_window_eV[0] < fit.fit_window_eV[1] < 0.8
    assert fit.dynamic_range_decades > 1.0
    assert 0.5 < edge < 0.9
    assert cqd.extract_urbach_and_cutoff_honest(energies, np.zeros_like(energies))[4].urbach_energy_meV is None
    assert cqd.extract_urbach_and_cutoff_honest(energies, np.ones_like(energies))[4].urbach_energy_meV is None
    # A weak, broad low-energy parasite contaminates the monotonic sub-gap tail.
    parasite = analytic + 0.1 * analytic.max() * np.exp(-0.5 * ((energies - 0.65) / 0.03) ** 2)
    assert cqd.extract_urbach_and_cutoff_honest(energies, parasite)[4].urbach_energy_meV is None
    comb = np.zeros_like(energies)
    for center, amplitude in ((0.25, 1.0e4), (0.5, 3.0e4), (0.8, 1.0e5)):
        comb += amplitude * np.exp(-0.5 * ((energies - center) / 0.01) ** 2)
    assert cqd.extract_urbach_and_cutoff_honest(energies, comb)[4].urbach_energy_meV is None


def test_wave3a_log_space_detailed_balance_and_reversed_bonds() -> None:
    tb = assemble_disordered_superlattice_tb(_small_spec(material="PbS", temperature_K=10.0, size_polydispersity_frac=0.10))
    center = float(np.mean(tb.dot_ec_eV))
    shift = 45.0 * cqd.KB_EV_K * 10.0
    for ef in (center - shift, center + shift):
        report = cqd.solve_kirchhoff_miller_abrahams_network(tb, ef, 25.0)
        assert report.detailed_balance_max_log_asym < 1e-12
        assert report.joule_vs_flux_rel_err < 1e-12
        assert report.normalized_kcl_residual < 1e-12
    reversed_tb = replace(tb, bonds=[replace(b, dot_i=b.dot_j, dot_j=b.dot_i, disp_nm=tuple(-x for x in b.disp_nm)) for b in reversed(tb.bonds)])
    a = cqd.solve_kirchhoff_miller_abrahams_network(tb, center, 25.0)
    b = cqd.solve_kirchhoff_miller_abrahams_network(reversed_tb, center, 25.0)
    assert a.hopping_conductivity_S_m == pytest.approx(b.hopping_conductivity_S_m, rel=1e-13)


def test_wave3a_disconnected_and_high_dynamic_range_kirchhoff() -> None:
    # Seven finite bridges and one severed closing bond: no x winding, finite KCL solve.
    u = np.arange(8)
    v = (u + 1) % 8
    emf = np.zeros(8)
    emf[-1] = 0.006
    disconnected = cqd._solve_linear_kirchhoff_from_log_conductances(8, u, v, np.r_[np.zeros(7), -np.inf], emf, 0.001, 1000.0)
    assert disconnected["conductivity_S_m"] == 0.0
    assert all(math.isfinite(disconnected[k]) for k in ("conductivity_S_m", "joule_vs_flux_rel_err", "normalized_kcl_residual"))
    assert disconnected["normalized_kcl_residual"] < 1e-12
    # One 1 S/m winding link in series with a 1e30 S/m ring remains conservative.
    ring = cqd._solve_linear_kirchhoff_from_log_conductances(8, u, v, np.log(np.r_[np.full(7, 1e30), 1.0]), emf, 0.001, 1000.0)
    assert ring["conductivity_S_m"] > 0.0
    assert ring["dynamic_range"] > 0.99e30
    assert ring["joule_vs_flux_rel_err"] < 1e-12
    assert ring["normalized_kcl_residual"] < 1e-12


def test_wave3a_uniform_kirchhoff_benchmark_and_field_validation() -> None:
    tb = assemble_disordered_superlattice_tb(_small_spec(material="PbS", override_t_c_eV=0.05, override_t_v_eV=0.05))
    u = np.array([b.dot_i for b in tb.bonds])
    v = np.array([b.dot_j for b in tb.bonds])
    emf = 0.001 * np.array([b.disp_nm[0] for b in tb.bonds])
    conductance = 1.0e9
    result = cqd._solve_linear_kirchhoff_from_log_conductances(tb.n_dots, u, v, np.full(u.size, math.log(conductance)), emf, 0.001, tb.cell_volume_nm3)
    assert result["conductivity_S_m"] == pytest.approx(1.0e9 * conductance / tb.pitch_nm, rel=1e-12)
    for bad_field in (0.0, float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            cqd.solve_kirchhoff_miller_abrahams_network(tb, -4.0, 25.0, applied_field_V_per_nm=bad_field)


def test_wave3a_exact_constants_gap_separation_and_nonlinear_sampling() -> None:
    assert cqd.H_PLANCK_SI == 6.62607015e-34
    assert cqd.KB_SI == 1.380649e-23
    assert cqd.HBAR_SI == cqd.H_PLANCK_SI / (2.0 * math.pi)
    rep = solve_cqd_superlattice_transport(_small_spec(size_polydispersity_frac=0.09))
    assert rep.single_dot_quasiparticle_gap_eV > rep.single_dot_optical_gap_eV
    assert rep.single_dot_quasiparticle_gap_eV - rep.single_dot_optical_gap_eV == pytest.approx(rep.single_dot_exciton_binding_eV, rel=1e-14)
    assert rep.quasiparticle_gap_eV > rep.optical_gap_eV
    tb = assemble_disordered_superlattice_tb(_small_spec(size_polydispersity_frac=0.09))
    mat = cqd.get_cqd_material_baseline(tb.spec.material)
    for diameter, ec, ev in zip(tb.dot_diameters_nm, tb.dot_ec_eV, tb.dot_ev_eV):
        expected = cqd._single_dot_energies_detailed(mat, float(diameter), tb.spec.temperature_K)
        assert ec - ev == pytest.approx(expected["e_c_qp_eV"] - expected["e_v_qp_eV"], abs=1e-14)


def test_wave3a_dilute_packing_and_wkb_cap_flag() -> None:
    rep = solve_cqd_superlattice_transport(_small_spec(core_diameter_nm=2.0, ligand_length_nm=10.0, neck_diameter_nm=0.0, ligand_barrier_eV=10.0))
    assert rep.dot_packing_fraction == pytest.approx(4.0 * math.pi / 3.0 / 12.0**3, rel=1e-14)
    assert rep.dot_packing_fraction < 0.005
    assert "wkb_attenuation_underflow_capped" in rep.validity_flags
    assert "wkb_attenuation_underflow_capped" in rep.active_caps_and_floors


def test_wave3a_band_inversion_precedes_partition_and_blocks_handoff() -> None:
    rep = solve_cqd_superlattice_transport(_small_spec(override_gap_eV=0.20, override_t_c_eV=0.05, override_t_v_eV=0.05))
    assert rep.band_overlap_or_inversion is True
    assert rep.quasiparticle_gap_eV < 0.0
    assert "band_overlap_or_inversion" in rep.validity_flags
    assert rep.out_of_domain is True
    with pytest.raises(ValueError):
        rep.to_cqd_ir_sim_handoff()


def test_wave3a_near_contact_neck_cap_blocks_handoff() -> None:
    rep = solve_cqd_superlattice_transport(_small_spec(core_diameter_nm=6.0, neck_diameter_nm=5.7, neck_width_disorder_frac=0.4))
    assert "neck_diameter_near_contact_capped" in rep.validity_flags
    assert "neck_diameter_near_contact_capped" in rep.active_caps_and_floors
    assert rep.active_caps_and_floors["neck_diameter_near_contact_capped"]["out_of_domain"] is True
    with pytest.raises(ValueError):
        rep.to_cqd_ir_sim_handoff()
