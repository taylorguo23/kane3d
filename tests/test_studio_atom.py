"""Numerical checks of the live CPU adapter against Kane3D's packed stencils."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from kane3d.web.studio_atom import _build, _matrix, _positions, solve_atom
from kane3d.web.structure_scene import PRESET_SYSTEMS, build_parametric_scene


@pytest.fixture(autouse=True)
def _one_thread():
    with threadpool_limits(limits=1):
        yield


def _run(preset, **changes):
    progress = []
    result = solve_atom(preset, changes, lambda pct, msg: progress.append(pct))
    json.dumps(result, allow_nan=False)
    assert len(progress) >= 5 and progress == sorted(progress)
    assert result["diagnostics"]["max_residual_eV"] < 1e-6
    levels = np.asarray(result["levels_eV"])
    assert np.all(np.diff(levels) >= 0)
    np.testing.assert_allclose(levels[::2], levels[1::2], atol=1e-7)
    density = np.asarray(result["density"]["values"])
    assert density.ndim == 2 and max(density.shape) <= 100 and density.min() >= 0
    assert density.sum() == pytest.approx(1.0)
    return result


def test_necked_scene_controls_change_the_cell_and_not_by_display_tiling():
    preset = "qdsl_3d_necked"
    result = _run(preset)
    scene = build_parametric_scene(preset)
    diag = result["diagnostics"]
    assert scene["atoms"]["count_active_exact"] == 8 * diag["active_atoms"]
    assert diag["supercell_n"] == scene["physics_card"]["supercell_n"]
    assert diag["occupation_matched"]
    gap = result["metrics"][0]["value"]
    assert result["transitions"][0]["energy_eV"] == pytest.approx(gap)
    assert result["transitions"][0]["strength"] > 0
    np.testing.assert_allclose(_run(preset, tile_copies=1)["levels_eV"], result["levels_eV"])
    narrower = _run(preset, neck_diameter_nm=0.6)
    assert narrower["diagnostics"]["active_atoms"] < diag["active_atoms"]
    assert narrower["metrics"][0]["value"] != pytest.approx(gap)


def test_no_gap_or_optical_assignment_when_inertia_disagrees_with_filling():
    result = _run("qdsl_3d_necked", neck_diameter_nm=2.0)
    assert not result["diagnostics"]["occupation_matched"]
    assert "transitions" not in result
    assert not any("gap" in metric["label"].lower() for metric in result["metrics"])


def test_small_dot_edges_match_full_diagonalization_of_the_original_stencil():
    preset = "single_qd_hgte"
    params = dict(material="HgTe", core_diameter_nm=1.4, shape="truncated_octahedron", n=6)
    result = _run(preset, **params)
    mask, st, _ = _build(preset, params)
    ix = np.flatnonzero(np.repeat(st.active_atom_mask_cpu().ravel(), st.local_dim))
    basis = np.zeros((len(ix), st.dimension), complex)
    basis[np.arange(len(ix)), ix] = 1
    exact, states = np.linalg.eigh(st.matvec_batch_cpu(basis)[:, ix].T)
    filled = 8 * mask.counts["active_anions"]
    gap = exact[filled] - exact[filled - 1]
    assert result["diagnostics"]["levels_below_target"] == filled
    assert result["metrics"][0]["value"] == pytest.approx(gap, abs=1e-8)
    for energy in result["levels_eV"]:
        assert np.min(abs(exact - energy)) < 1e-8
    # For an isolated dot, the position commutator gives an independent check
    # on the velocity matrix elements, including degenerate-state summation.
    xyz = _positions(mask, st, np.flatnonzero(st.active_atom_mask_cpu()))
    valence = states[:, abs(exact - exact[filled - 1]) < 1e-7]
    conduction = states[:, abs(exact - exact[filled]) < 1e-7]
    strength = gap**2 / 3 * sum(
        np.linalg.norm(conduction.conj().T @ (x[:, None] * valence))**2
        for x in np.repeat(xyz, st.local_dim, axis=0).T
    )
    assert result["transitions"][0]["strength"] == pytest.approx(strength, rel=1e-7)


@pytest.mark.parametrize(("preset", "changes"), [
    ("core_shell_cdse_zns", dict(core_diameter_nm=1.4, shell_thickness_nm=0.3)),
    ("qdsl_3d_necked", dict(material="PbTe", core_diameter_nm=1.6)),
    ("qdsl_2d_square", dict(material="PbSe", core_diameter_nm=1.4)),
    ("qdsl_2d_honeycomb", dict(material="HgTe", buckling_nm=0.1, core_diameter_nm=1.4)),
])
def test_active_matrix_matches_packed_matvec(preset, changes):
    defaults = next(p["defaults"] for p in PRESET_SYSTEMS if p["id"] == preset)
    mask, st, _ = _build(preset, {**defaults, **changes})
    if preset == "core_shell_cdse_zns":
        assert st.has_strain and np.any(st.bond_strain_q) and st.has_two_anions
    active = np.flatnonzero(st.active_atom_mask_cpu())
    matrix = _matrix(mask, st, active, _positions(mask, st, active))
    rng = np.random.default_rng(92)
    v = rng.standard_normal(st.dimension) + 1j * rng.standard_normal(st.dimension)
    exact = st.matvec_cpu(v).reshape(-1, st.local_dim)[active].ravel()
    np.testing.assert_allclose(matrix @ v.reshape(-1, st.local_dim)[active].ravel(), exact, atol=1e-11)


def test_large_and_unsupported_problems_are_rejected():
    with pytest.raises(ValueError, match="CPU limit"):
        _run("single_qd_hgte", shape="cube", n=12, core_diameter_nm=4.8)
    with pytest.raises(ValueError, match="box size"):
        _run("core_shell_cdse_zns", n=6)
    with pytest.raises(ValueError, match="Unsupported"):
        _run("unknown")
