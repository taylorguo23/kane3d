"""Real spin-orbit eigensolves of the same masks used by the Studio viewer."""
import json

import numpy as np
import pytest

from kane3d.web import studio_perovskite
from kane3d.web.structure_scene import build_parametric_scene


@pytest.mark.parametrize(
    "shape,params,gap",
    [
        ("cube", {}, 3.186431),
        ("sl", {}, 3.421488),
        ("cube", {"n_uc": 3, "termination": "pb_terminated"}, 4.088459),
        ("cube", {"n_uc": 3, "termination": "pb_terminated", "material": "CsPbI3"}, 3.4515),
        # Removing all necks recovers the isolated 3×3×3 Pb-terminated cube gap.
        ("sl", {"cube_n_pb": 3, "gap_cells": 2, "neck_width_cells": 0}, 4.088459),
    ],
)
def test_perovskite_solve_matches_displayed_mask(shape, params, gap):
    preset = f"perovskite_cspbbr3_{shape}"
    scene = build_parametric_scene(preset, params)
    card = scene["physics_card"]
    progress = []
    result = studio_perovskite.solve_perovskite(
        preset, params, lambda p, text: progress.append(p),
    )
    json.dumps(result, allow_nan=False)
    assert progress and progress == sorted(progress)
    checks = result["diagnostics"]
    assert checks["atomic_soc"] and checks["occupation_matched"]
    assert checks["active_dimension"] == card["hilbert_dim_active"]
    assert checks["active_atoms"] == card["n_active_bx3_atoms"]
    assert checks["levels_below_target"] == card["stoichiometric_n_occ"]
    assert checks["max_residual_eV"] < 1e-6
    levels = np.asarray(result["levels_eV"])
    assert np.all(np.diff(levels) >= 0)
    split = np.searchsorted(levels, checks["target_eV"])
    assert levels[split] - levels[split-1] == pytest.approx(gap, abs=1e-4)
    assert result["metrics"][0]["value"] == pytest.approx(gap, abs=1e-4)
    image = np.asarray(result["density"]["values"])
    assert image.ndim == 2 and max(image.shape) <= 100
    assert image.min() >= 0 and image.sum() == pytest.approx(1)
    assert max(line["strength"] for line in result["transitions"]) > 0
    if params.get("gap_cells") == 2:
        assert checks["gap_cells"] == 5  # Same block alignment as the viewer.
        np.testing.assert_allclose(image[:16], image[16:])
        np.testing.assert_allclose(image[:, :16], image[:, 16:])


def test_uncertain_occupation_has_no_gap_or_optical_assignment(monkeypatch):
    real_spectrum = studio_perovskite._spectrum

    def unassigned(*args):
        levels, vectors, _ = real_spectrum(*args)
        return levels, vectors, None

    monkeypatch.setattr(studio_perovskite, "_spectrum", unassigned)
    result = studio_perovskite.solve_perovskite(
        "perovskite_cspbbr3_cube", {"n_uc": 2}, lambda *_: None,
    )
    assert result["levels_eV"] and not result["diagnostics"]["occupation_matched"]
    assert "transitions" not in result
    assert all("gap" not in metric["label"].lower() for metric in result["metrics"])


@pytest.mark.parametrize("shape,params", [("cube", {"n_uc": 8}), ("sl", {"cube_n_pb": 5})])
def test_perovskite_limits(shape, params):
    with pytest.raises(ValueError, match="Pb planes"):
        studio_perovskite.solve_perovskite(f"perovskite_cspbbr3_{shape}", params, lambda *_: None)
