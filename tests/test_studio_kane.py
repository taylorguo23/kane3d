"""Studio continuum solves against the real dense Kane backend."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from kane3d.web import studio_kane


def test_studio_kane_dispersion_density_and_absorption(monkeypatch):
    calls = []
    progress = []
    dense = studio_kane.solve_pw_dense_k

    def record_solve(model, k, **options):
        solution = dense(model, k, **options)
        calls.append((model, solution))
        return solution

    monkeypatch.setattr(studio_kane, "solve_pw_dense_k", record_solve)
    result = studio_kane.solve_kane(
        {"pw_cutoff_M": 3}, lambda percent, message: progress.append((percent, message)),
    )
    json.dumps(result, allow_nan=False)
    assert all(0 < p <= 100 and text for p, text in progress)
    assert all(a[0] < b[0] for a, b in zip(progress, progress[1:]))
    assert len(calls) == len({tuple(r.k_frac) for _, r in calls}) == 12
    bands = result["bands"]
    assert bands["k_labels"][::3] == ["Γ", "X", "M", "R", "Γ"]
    assert len(bands["k_labels"]) == len(bands["k_frac"]) == 13
    assert np.all(np.diff(bands["k_dist"]) > 0)
    energies = np.asarray(bands["energies_eV"])
    assert energies.shape == (13, 16)
    assert np.all(np.diff(energies, axis=1) >= 0)
    assert not np.allclose(energies[0], energies[3])
    assert bands["energies_eV"][0] == result["levels_eV"] == bands["energies_eV"][-1]
    diagnostics = result["diagnostics"]
    assert diagnostics["n_pw"] == 123
    assert diagnostics["gap_gamma_eV"] == pytest.approx(0.192836, abs=2e-6)
    assert diagnostics["max_residual_eV"] < 1e-5
    assert diagnostics["max_spurious_weight"] > 0.02
    assert not diagnostics["loop2_passed"]
    assert any("high-k weight" in text for text in result["notes"])

    # Check the cell-centered density in physical units by a direct Fourier sum
    # at one voxel, independent of the adapter's IFFT and normalization.
    model, gamma = calls[0]
    section = result["density"]
    values = np.asarray(section["values"])
    assert values.shape == (48, 48)
    assert section["extent_nm"] == [-7, 7, -7, 7]
    assert values.min() >= 0 and np.ptp(values) > 0
    ix, iy = 7, 16
    point = (np.array([ix, iy, 24]) + 0.5) / 48 - 0.5
    phase = np.exp(2j * np.pi * (model.n_vecs @ point))
    assert section["level_indices"] == [10, 11]
    coeff = gamma.eigenvectors[:, 10:12].reshape(model.n_pw, 8, 2)
    psi = np.einsum("g,gos->os", phase, coeff)
    rho = np.sum(abs(psi)**2, axis=0).mean() / model.a_nm**3
    assert values[iy, ix] == pytest.approx(rho, rel=1e-10)

    optics = result["optics"]
    assert len(optics["energy_eV"]) == len(optics["values"]) > 1
    assert np.all(np.diff(optics["energy_eV"]) > 0)
    assert min(optics["values"]) >= 0 and max(optics["values"]) > 0
    assert diagnostics["n_allowed_transitions"] > 0


def test_studio_kane_selected_well_and_material():
    result = studio_kane.solve_kane(
        {"pw_cutoff_M": 2, "a_nm": 12, "morphology": "1d_qw", "xbar": 0.35,
         "material_preset": "hgte_cdte_beugeling_2026"},
        lambda *_: None,
    )
    assert result["diagnostics"]["basis_mode"] == "1d_z"
    assert result["diagnostics"]["n_pw"] == 5
    assert result["diagnostics"]["gap_gamma_eV"] == pytest.approx(0.316295, abs=2e-6)
    assert result["density"]["extent_nm"] == [-6, 6, -6, 6]
    assert np.ptp(result["density"]["values"]) < 1e-12


@pytest.mark.parametrize("cutoff", [0, 1, 3.5, 5, 100])
def test_studio_kane_rejects_invalid_cutoff_before_solving(cutoff):
    with pytest.raises(ValueError, match="pw_cutoff_M"):
        studio_kane.solve_kane({"pw_cutoff_M": cutoff}, lambda *_: pytest.fail("started"))


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("KANE3D_RUN_STUDIO_M4") != "1", reason="Set KANE3D_RUN_STUDIO_M4=1")
def test_studio_kane_14nm_cage_reference():
    """Reproduce examples/hgte_cdte_14nm_cage.yaml and the README's Γ gap."""
    result = studio_kane.solve_kane({"grid_n": 48, "pw_cutoff_M": 4}, lambda *_: None)
    diagnostics = result["diagnostics"]
    assert diagnostics["grid_n"] == 48
    assert diagnostics["n_pw"] == 257
    assert diagnostics["hamiltonian_dim"] == 2056
    assert diagnostics["gap_gamma_eV"] == pytest.approx(0.194721, abs=2e-6)
    assert diagnostics["loop2_passed"]
