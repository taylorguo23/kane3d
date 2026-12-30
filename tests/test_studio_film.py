"""Tests for the live, CPU-only disordered-film spectrum."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from kane3d.web.structure_scene import PRESET_SYSTEMS, build_parametric_scene
from kane3d.web.studio_film import build_film_stencil, solve_film


@pytest.fixture(autouse=True)
def _one_thread():
    with threadpool_limits(limits=1):
        yield


@pytest.mark.parametrize(("preset", "params"), [
    ("disordered_cqd_film", {}),
    ("disordered_cqd_film", {"pair": "CdSe/ZnS", "seed": 11, "vacuum_pores": False}),
    ("trap_qd_supercrystal", {"trap_dot_scale": 1.46}),
])
def test_film_matches_scene_and_has_bond_strain(preset, params):
    defaults = next(p["defaults"] for p in PRESET_SYSTEMS if p["id"] == preset)
    mask, st = build_film_stencil(preset, {**defaults, **params})
    scene = build_parametric_scene(preset, params)
    assert mask.n_active_atoms == st.n_active_atoms == scene["atoms"]["count_active_exact"]
    assert st.n_active_dofs == scene["physics_card"]["hilbert_dim_active"]
    assert st.has_strain and np.any(st.bond_strain_q)
    assert st.passivation_anion_shift_eV == st.passivation_cation_shift_eV == 0
    if preset == "trap_qd_supercrystal":
        assert len(mask.trap_atom_indices) == scene["physics_card"]["trap_atoms_count"] > 0


def _run(preset, **params):
    progress = []
    result = solve_film(preset, {"n": 6, "n_dots_per_axis": 2, **params},
                        lambda pct, msg: progress.append(pct))
    json.dumps(result, allow_nan=False)
    assert len(progress) >= 4 and sorted(progress) == progress
    assert result["diagnostics"]["backend"] == "cpu"
    assert "levels_eV" not in result and "density" not in result
    assert not any("gap" in metric["label"].lower() for metric in result["metrics"])
    energies = np.asarray(result["dos"]["energy_eV"])
    values = np.asarray(result["dos"]["values"])
    assert energies.shape == values.shape and np.all(np.diff(energies) > 0)
    assert values.min() >= 0 and values.max() > 0
    assert np.trapezoid(values, x=energies) == pytest.approx(10.0, rel=1e-3)
    diag = result["diagnostics"]
    assert diag["resolution_eV"] == pytest.approx(np.pi * np.ptp(energies) / (2 * diag["moments"]))
    return result


def test_disorder_seed_repeatability_and_response():
    preset = "disordered_cqd_film"
    first = _run(preset, seed=19, core_diameter_nm=1.2)
    repeat = _run(preset, seed=19, core_diameter_nm=1.2)
    changed = _run(preset, seed=20, core_diameter_nm=1.2)
    np.testing.assert_allclose(first["dos"]["values"], repeat["dos"]["values"], atol=1e-11)
    assert not np.allclose(first["dos"]["values"], changed["dos"]["values"])


def test_trap_geometry_and_dos():
    result = _run("trap_qd_supercrystal", trap_dot_scale=1.45)
    assert result["diagnostics"]["trap_core_atoms"] > 0
    assert result["diagnostics"]["neck_strain"] == 0.004


def test_invalid_preset_and_excessive_box():
    with pytest.raises(ValueError, match="Unsupported"):
        _run("unknown")
    with pytest.raises(ValueError, match="16 cells"):
        _run("disordered_cqd_film", n=100)
