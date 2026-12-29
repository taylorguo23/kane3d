"""Matching the A2 screen and paired audit requires the same stream."""
from dataclasses import replace
import json
import numpy as np
import pytest
from kane3d.cli.main import main
from kane3d.discovery import get_canonical_discovery_configs
from kane3d.discovery.oracle import comparator as core
from kane3d.discovery.paired import (
    array_digest, discovery_disorder, standard_disorder, write_example,
)


@pytest.mark.parametrize("material, nx, ny, lz, seed", [
    ("PbSe", 2, 2, 6, 101), ("PbS", 1, 1, 2, 0), ("PbSe", 1, 3, 10, 2026),
])
def test_discovery_stream_preserves_all_active_arrays(material, nx, ny, lz, seed):
    cfg = replace(get_canonical_discovery_configs(lz=lz, seed=seed)["A2"],
                  material=material, nx=nx, ny=ny)
    z = discovery_disorder(cfg)
    other = standard_disorder(cfg)
    assert z.shape == other.shape and np.isfinite(z).all()
    assert array_digest(z) != array_digest(other)
    if seed == 101:
        # Preserve the pre-existing paired sample exactly.
        assert array_digest(other) == "d4d31b8e57570410fbf9261e2b8a98421de5e96026fd181ff64d8717f1145894"
    for parity in [0, 1]:
        sample = replace(cfg, biplane_step_parity=parity)
        np.testing.assert_array_equal(discovery_disorder(sample), z)
        policy = core.resolve_oracle_precision_policy("cpu-ci")
        native = core._assemble_matched_column_realization(sample, policy)
        explicit = core._assemble_matched_column_realization(sample, policy, z_disorder_vector=z)
        for key in ("h_slices", "v_forward", "v_backward", "dot_h_list",
                    "dot_rotations_so3", "dot_positions_nm", "trap_active_mask",
                    "surf_active_mask", "lead_indices_left", "lead_indices_right",
                    "phi_dots_hamiltonian_V", "phi_film_3d_V"):
            assert array_digest(native[key]) == array_digest(explicit[key]), key
        assert native["gamma_lead_eV"] == explicit["gamma_lead_eV"]


def test_cli_compare_paired_audit_to_discovery_screen(tmp_path):
    screen, pair = tmp_path/"screen.json", tmp_path/"audit"
    assert main(["discover", "--zone", "A2", "--seed", "101", "--lz", "3",
                 "--tier", "cpu-ci", "--json", "--skip-minimax", "--out", str(screen)]) == 0
    assert main(["paired", "--seed", "101", "--lz", "3", "--stream", "discover",
                 "--out", str(pair)]) == 0
    result = json.loads((pair/"pair.json").read_text(encoding="utf8"))
    odd = result["odd"]
    row, = json.loads(screen.read_text(encoding="utf8"))["zones"]
    assert result["disorder_stream"] == row["disorder_stream"] == "discover"
    assert result["pair"]["accepted"] and row["conservation_gates_passed"]
    assert odd["config"] == row["config"]
    assert odd["hamiltonian_sha256"] == row["hamiltonian_sha256"]
    assert odd["screen_points"] == row["energy_grid_points"]
    np.testing.assert_allclose(odd["screen_G_Q_G0"], row["quantum_conductance_G0"], rtol=2.e-10, atol=1.e-22)
    np.testing.assert_allclose(odd["G_C_G0"], row["classical_conductance_G0"], rtol=2.e-10, atol=1.e-22)
    with np.load(pair/"odd.npz", allow_pickle=False) as raw:
        assert array_digest(raw["disorder"]) == odd["disorder_vector_sha256"]


def test_stream_conversion_boundaries(tmp_path):
    cfg = get_canonical_discovery_configs()["A2"]
    for kwargs in ({"p_intact": .9}, {"throat_trap_fraction": .1}, {"material": "HgTe"}):
        with pytest.raises(ValueError, match="intact"):
            discovery_disorder(replace(cfg, **kwargs))
    with pytest.raises(ValueError, match="stream"):
        write_example(tmp_path/"invalid", stream="invalid")
    assert not (tmp_path/"invalid").exists()
