"""Loop-3 Cross-Code, Experimental Anchor, Web Workbench, CLI UI & CI Verification Tests."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pytest
import yaml

from kane3d.cli.main import build_parser
from kane3d.geometry.fields import generate_composition_field
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
from kane3d.materials.database import (
    CDTE_BEUGELING_2026,
    CDTE_NOVIK_2005,
    HGTE_BEUGELING_2026,
    HGTE_NOVIK_2005,
    Kane8Material,
    hgte_bandgap_T,
)
from kane3d.schema.spec import GeometrySpec, SimulationSpec
from kane3d.solvers.pw_solvers import solve_pw_dense_k
from kane3d.web.app import run_workbench_simulation

REPO_ROOT = Path(__file__).resolve().parent.parent
HC_EV_UM = 1.239841984


def _alloy_mat(core: Kane8Material, wall: Kane8Material, x_cd: float, name: str) -> Kane8Material:
    lerp = lambda a, b: (1.0 - x_cd) * float(a) + x_cd * float(b)
    return Kane8Material(
        name=name,
        eg_eV=lerp(core.eg_eV, wall.eg_eV),
        ev_eV=lerp(core.ev_eV, wall.ev_eV),
        delta_so_eV=lerp(core.delta_so_eV, wall.delta_so_eV),
        ep_eV=lerp(core.ep_eV, wall.ep_eV),
        F=lerp(core.F, wall.F),
        gamma1=lerp(core.gamma1, wall.gamma1),
        gamma2=lerp(core.gamma2, wall.gamma2),
        gamma3=lerp(core.gamma3, wall.gamma3),
        kappa=lerp(core.kappa, wall.kappa),
        a0_A=lerp(core.a0_A, wall.a0_A),
        C11_GPa=lerp(core.C11_GPa, wall.C11_GPa),
        C12_GPa=lerp(core.C12_GPa, wall.C12_GPa),
        C44_GPa=lerp(core.C44_GPa, wall.C44_GPa),
        ac_eV=lerp(core.ac_eV, wall.ac_eV),
        av_eV=lerp(core.av_eV, wall.av_eV),
        b_eV=lerp(core.b_eV, wall.b_eV),
        d_eV=lerp(core.d_eV, wall.d_eV),
    )


def _qw_e1_minus_h1(d_nm: float, core: Kane8Material, barrier: Kane8Material, strain: bool) -> float:
    cf = generate_composition_field(
        GeometrySpec(morphology="1d_qw", a_nm=26.0, qw_well_nm=d_nm, w_inter_nm=0.1, grid_n=48)
    )
    model = PlaneWaveKane8(
        cf,
        core,
        barrier,
        M=24,
        ordering="burt_foreman",
        include_strain=strain,
        strain_mode="epitaxial_001" if strain else "none",
    )
    res = solve_pw_dense_k(
        model, (0.0, 0.0, 0.0), num_bands=14, sigma=-0.02, e_window=(-0.35, 0.30), precision="c128"
    )
    ow = model.orbital_weights(res.eigenvectors)
    doublets = [
        (float(res.energies[i]), float(ow["g6"][i]), float(ow["g8_hh"][i]))
        for i in range(0, len(res.energies), 2)
    ]
    h1 = max([d for d in doublets if d[2] > 0.95], key=lambda x: x[0])
    e1 = max([d for d in doublets if d[1] > 0.35], key=lambda x: x[1])
    return e1[0] - h1[0]


def _qd_gap_300k(D_nm: float, temperature_K: float = 300.0, M: int = 4) -> tuple[float, float, float]:
    from dataclasses import replace

    a_nm = max(D_nm + 5.0, 1.55 * D_nm)
    deg_c = hgte_bandgap_T(temperature_K, 0.0) - hgte_bandgap_T(0.0, 0.0)
    deg_w = hgte_bandgap_T(temperature_K, 1.0) - hgte_bandgap_T(0.0, 1.0)
    core = replace(HGTE_NOVIK_2005, eg_eV=HGTE_NOVIK_2005.eg_eV + deg_c, temperature_K=temperature_K)
    wall = replace(CDTE_NOVIK_2005, eg_eV=CDTE_NOVIK_2005.eg_eV + deg_w, temperature_K=temperature_K)
    cf = generate_composition_field(
        GeometrySpec(
            morphology="spherical_qd", a_nm=a_nm, qd_radius_nm=0.5 * D_nm, w_inter_nm=0.35, grid_n=36
        )
    )
    model = PlaneWaveKane8(
        cf, core, wall, M=M, ordering="burt_foreman", include_strain=True, strain_mode="eshelby_3d"
    )
    res = solve_pw_dense_k(
        model, (0.0, 0.0, 0.0), num_bands=36, sigma=0.05, e_window=(-0.45, 1.25), precision="c64_ritz128"
    )
    ow = model.orbital_weights(res.eigenvectors)
    doublets = [
        (i, float(res.energies[i]), float(ow["g6"][i]), float(ow["g8"][i]))
        for i in range(0, len(res.energies), 2)
    ]
    c1 = min([d for d in doublets if d[2] > 0.35], key=lambda x: x[1])
    h1 = max([d for d in doublets if d[3] > 0.70 and d[1] < c1[1]], key=lambda x: x[1])
    eg = c1[1] - h1[1]
    lam_um = HC_EV_UM / eg
    hk = model.high_k_weights(res.eigenvectors, (0.0, 0.0, 0.0))["outer_shell"]
    edge_hk = float(max(hk[h1[0]], hk[c1[0]]))
    return eg, lam_um, edge_hk


# ---------------------------------------------------------------------------
# (a) Anchor 1: 1D HgTe/Hg0.3Cd0.7Te QW topological critical thickness dc
# ---------------------------------------------------------------------------


@pytest.mark.loop3
def test_anchor1_1d_qw_critical_thickness_matches_konig_novik_kdotpy() -> None:
    """Critical thickness dc in [6.0, 6.7] nm for Novik 2005 & Beugeling 2026 kdotpy."""
    bar_nov = _alloy_mat(HGTE_NOVIK_2005, CDTE_NOVIK_2005, 0.7, "Hg0.3Cd0.7Te")
    bar_beu = _alloy_mat(HGTE_BEUGELING_2026, CDTE_BEUGELING_2026, 0.7, "Hg0.3Cd0.7Te_kdotpy")

    for label, core, bar, strain in [
        ("Novik 2005 strained", HGTE_NOVIK_2005, bar_nov, True),
        ("Novik 2005 unstrained", HGTE_NOVIK_2005, bar_nov, False),
        ("Beugeling 2026 kdotpy strained", HGTE_BEUGELING_2026, bar_beu, True),
    ]:
        g_lo = _qw_e1_minus_h1(5.8, core, bar, strain)
        g_hi = _qw_e1_minus_h1(6.8, core, bar, strain)
        assert g_lo > 0.0, f"{label}: expected normal order at 5.8 nm, got gap={g_lo:.4f} eV"
        assert g_hi < 0.0, f"{label}: expected inverted order at 6.8 nm, got gap={g_hi:.4f} eV"
        dc = 5.8 + (6.8 - 5.8) * g_lo / (g_lo - g_hi)
        assert 6.0 <= dc <= 6.7, f"{label}: dc={dc:.3f} nm outside [6.0, 6.7] nm (ref 6.3 nm)"


# ---------------------------------------------------------------------------
# (b) Anchor 2: 3D spherical HgTe QD quantum confinement & SWIR-MWIR range
# ---------------------------------------------------------------------------


@pytest.mark.loop3
def test_anchor2_spherical_hgte_qd_confinement_and_swir_mwir_300k() -> None:
    """3D spherical HgTe/CdTe QD gap decreases monotonically with D and spans SWIR-MWIR at 300 K."""
    diameters = [4.0, 5.5, 7.5, 10.0]
    gaps = []
    wavelengths = []
    for D in diameters:
        eg, lam_um, edge_hk = _qd_gap_300k(D, temperature_K=300.0, M=4)
        gaps.append(eg)
        wavelengths.append(lam_um)
        assert eg > 0.0, f"Expected positive optical gap at D={D} nm, got {eg}"
        assert edge_hk < 0.02, f"Band-edge high-k weight {100*edge_hk:.2f}% >= 2% at D={D} nm"

    # Strict monotonic quantum confinement law: Eg(D1) > Eg(D2) for D1 < D2
    for i in range(len(gaps) - 1):
        assert gaps[i] > gaps[i + 1], (
            f"Quantum confinement violated: Eg({diameters[i]} nm)={gaps[i]:.4f} eV "
            f"<= Eg({diameters[i+1]} nm)={gaps[i+1]:.4f} eV"
        )

    # SWIR-MWIR operating wavelengths at 300 K:
    # D = 4.0 nm sits in SWIR (~1.4-2.0 um), D = 5.5-10.0 nm sits squarely in 2-6 um!
    assert 1.2 <= wavelengths[0] <= 2.2, f"D=4.0 nm 300K wavelength {wavelengths[0]:.2f} um out of SWIR"
    assert 2.0 <= wavelengths[1] <= 3.0, f"D=5.5 nm 300K wavelength {wavelengths[1]:.2f} um outside [2, 3] um"
    assert 2.0 <= wavelengths[2] <= 4.5, f"D=7.5 nm 300K wavelength {wavelengths[2]:.2f} um outside [2, 4.5] um"
    assert 3.5 <= wavelengths[3] <= 6.0, f"D=10.0 nm 300K wavelength {wavelengths[3]:.2f} um outside [3.5, 6] um"

    # Anomalous HgTe temperature shift dEg/dT > 0: Eg(300 K) > Eg(0 K) at D = 7.5 nm
    eg_0k, _, _ = _qd_gap_300k(7.5, temperature_K=0.0, M=4)
    assert gaps[2] > eg_0k + 0.04, (
        f"Expected HgTe positive dEg/dT blue-shift at D=7.5 nm: Eg(300K)={gaps[2]:.4f}, Eg(0K)={eg_0k:.4f}"
    )


# ---------------------------------------------------------------------------
# (c) Web workbench backend helper (headless, no streamlit/plotly required)
# ---------------------------------------------------------------------------


@pytest.mark.loop2
def test_workbench_backend_executes_and_passes_loop2_gates() -> None:
    out = run_workbench_simulation(
        {
            "material_preset": "hgte_cdte_novik_2005",
            "morphology": "200_cage",
            "a_nm": 14.0,
            "xbar": 0.25,
            "w_inter_nm": 0.6,
            "pw_cutoff_M": 4,
            "ordering": "burt_foreman",
            "include_strain": True,
            "precision": "c64_ritz128",
            "grid_n": 32,
            "num_bands": 16,
            "k_path_labels": ["Γ", "X", "M"],
            "k_path_points": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]],
            "points_per_segment": 3,
            "workers": 1,
        }
    )

    for key in ("spec", "spec_yaml", "structure", "bands", "optics", "audit"):
        assert key in out

    audit = out["audit"]
    assert audit["ellipticity_core"]["is_elliptic"] is True
    assert audit["ellipticity_wall"]["is_elliptic"] is True
    assert audit["loop2_passed"] is True, f"Loop-2 gate failed: {audit}"
    assert audit["max_spurious_weight"] < 0.02
    assert audit["max_kramers_eV"] < 1e-5
    assert audit["max_residual"] <= audit["residual_limit"]
    assert audit["equilibrium_residual"] < 1e-12

    bands = out["bands"]
    assert bands["direct_gap_eV"] == pytest.approx(0.1947, abs=0.005)
    assert bands["energies_eV"].shape == (5, 16)
    assert np.all(out["optics"]["alpha_total_cm1"] >= 0.0)
    assert out["structure"]["field_x_slice_xy"].shape == (32, 32)

    # Exported YAML spec must round-trip cleanly into SimulationSpec
    parsed = yaml.safe_load(out["spec_yaml"])
    rt_spec = SimulationSpec.from_dict(parsed)
    assert rt_spec.geometry.morphology == "200_cage"
    assert rt_spec.solver.pw_cutoff_M == 4
    assert rt_spec.solver.ordering == "burt_foreman"


# ---------------------------------------------------------------------------
# (d) CLI `kane3d --help` exposes `ui` subcommand cleanly
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_cli_help_shows_ui_subcommand() -> None:
    parser = build_parser()
    help_text = parser.format_help()
    assert "ui" in help_text

    proc = subprocess.run(
        [sys.executable, "-m", "kane3d.cli.main", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "ui" in proc.stdout

    proc_ui = subprocess.run(
        [sys.executable, "-m", "kane3d.cli.main", "ui", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ui.returncode == 0
    assert "--port" in proc_ui.stdout


# ---------------------------------------------------------------------------
# (e) GitHub Actions CI workflow is valid YAML with required gates
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_github_ci_workflow_is_valid_yaml() -> None:
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), f"Missing CI workflow: {ci_path}"
    data = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    # Note: PyYAML parses unquoted 'on' key as boolean True under YAML 1.1
    triggers = data.get("on", data.get(True))
    assert triggers is not None
    assert "push" in triggers and "pull_request" in triggers

    jobs = data.get("jobs", {})
    assert len(jobs) >= 1
    job = next(iter(jobs.values()))
    py_versions = job["strategy"]["matrix"]["python-version"]
    assert "3.11" in py_versions and "3.12" in py_versions

    all_runs = "\n".join(str(step.get("run", "")) for step in job.get("steps", []))
    assert "uv" in all_runs
    assert "pytest" in all_runs
    assert "kane3d presets" in all_runs
    assert "kane3d benchmark" in all_runs
    assert "kane3d audit" in all_runs
