"""Independent v1 serialization, raw positivity and solver integration checks."""
from dataclasses import replace
import hashlib
import json

from scipy.constants import c, epsilon_0
import numpy as np
import pytest

from kane3d import __version__
from kane3d.cli.main import main
from kane3d.gpu_tb.kubo_optical_gpu import exact_kubo_optical_conductivity_dense
from kane3d.solvers.atom_to_pixel_handoff import (
    build_handoff_from_kubo_and_superlattice, export_atom_to_pixel_handoff,
)
from kane3d.solvers.cqd_superlattice_transport import (
    SuperlatticeQualitySpec, solve_cqd_superlattice_transport,
)


@pytest.fixture
def inputs():
    return dict(
        meta=dict(material="PbS", target_wavelength_um=1.5, dot_diameter_nm=5., gap_match_mode="optical",
                  sigma_d_pct=4., f_broken_pct=1., temperature_K=300., n_box_atoms=400,
                  n_active_atoms=380, block_size_B=4, disorder_seed=103),
        optical_kubo_meta=dict(kpm_moments_M=512, n_random_vectors=4, window_at_tmax=.001,
                               max_negative_ratio=.005, positivity_gate_passed=True, e_g_core_eV=.9,
                               e_u_urbach_meV=10., e_exciton_binding_eV=.02),
        transport_miniband=dict(eps_eff_optical=4., eps_eff_static=6., effective_gap_eV=.8,
                                m_e_eff=.085, m_h_eff=.085, electron_mobility_cm2_Vs=4.,
                                hole_mobility_cm2_Vs=3.),
        provenance=dict(kane3d_version=__version__, git_commit="a"*40, wheel_sha256="b"*64, gpu_name="cpu"),
        omega_eV=[.2, .4, .6, .8], sigma_re_S_m=[-.005, .1, .3, 1.],
        sigma_re_stderr_S_m=[.01, .012, .02, .013],
        alpha_cm1=np.array([-.005, .1, .3, 1.]) / (100 * c * epsilon_0 * 2.),
        vibrational_lines=[dict(name="ν CH", center_wavelength_um=1.72, delta_eps=.045, gamma_eV=.02)],
    )


def read_pair(doc, archive):
    body = json.loads(doc.read_bytes())
    expected = body.pop("payload_sha256")
    assert set(body) == {"schema_version", "meta", "optical_kubo", "vibrational", "transport_miniband", "provenance"}
    assert body["schema_version"] == "kane3d.atom_to_pixel.v1"
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert hashlib.sha256(canonical.encode()).hexdigest() == expected
    opt = body["optical_kubo"]
    assert archive.name == opt["arrays_npz_filename"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == opt["arrays_npz_sha256"]
    with np.load(archive, allow_pickle=False) as npz:
        assert set(npz.files) == {"omega_eV", "sigma_re_S_m", "sigma_re_stderr_S_m", "alpha_cm1"}
        arrays = dict(npz)
    assert all(v.shape == (opt["n_energy_points"],) and v.dtype == np.float64 for v in arrays.values())
    return body, arrays


def test_raw_round_trip_and_cli(inputs, tmp_path, capsys):
    doc, archive = export_atom_to_pixel_handoff(tmp_path, "sample", **inputs)
    body, arrays = read_pair(doc, archive)
    for key, a in arrays.items():
        np.testing.assert_array_equal(a, inputs[key])
    assert body["vibrational"][0]["center_energy_eV"] > 0
    with pytest.raises(FileExistsError):
        export_atom_to_pixel_handoff(tmp_path, "sample", **inputs)
    assert main(["export-handoff", "--input", str(doc), "--arrays", str(archive),
                 "--out", str(tmp_path), "--stem", "copy"]) == 0
    paths = json.loads(capsys.readouterr().out)
    assert paths == {key: str(tmp_path / f"copy.{key}") for key in ("json", "npz")}
    copy, copied = read_pair(tmp_path / "copy.json", tmp_path / "copy.npz")
    assert copy["meta"] == body["meta"]
    for key in arrays:
        np.testing.assert_array_equal(copied[key], arrays[key])
    body["arrays"] = {k: v.tolist() for k, v in arrays.items()}
    body["optical_kubo"]["positivity_gate_passed"] = False
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(body))
    assert main(["export-handoff", "--input", str(bad), "--out", str(tmp_path)]) == 2
    assert "G-PO1" in capsys.readouterr().err


@pytest.mark.parametrize("key,value", [
    ("positivity_gate_passed", False), ("positivity_gate_passed", 1), ("window_at_tmax", .00101),
    ("max_negative_ratio", .00501), ("max_negative_ratio", np.nan), ("window_at_tmax", np.inf),
    ("omega_eV", [1, 1, 3, 4]), ("omega_eV", [0, 1, 2, 3]), ("omega_eV", [1, 2, 3]),
    ("sigma_re_S_m", [-.006, .1, .3, 1]), ("sigma_re_S_m", [0]*4), ("sigma_re_S_m", [[1]*4]),
    ("sigma_re_stderr_S_m", [0, -.1, 0, .1]), ("sigma_re_stderr_S_m", None),
    ("sigma_re_stderr_S_m", [0, 0, np.nan, .1]), ("alpha_cm1", [0, 0, 0, np.inf]),
])
def test_bad_kubo_inputs_leave_no_files(inputs, tmp_path, key, value):
    section = inputs if key in inputs else inputs["optical_kubo_meta"]
    section[key] = value
    with pytest.raises(ValueError, match="G-PO1"):
        export_atom_to_pixel_handoff(tmp_path, **inputs)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("section", ["meta", "optical_kubo_meta", "provenance", "transport_miniband"])
def test_missing_required_key(inputs, tmp_path, section):
    inputs[section].popitem()
    with pytest.raises(ValueError, match="G-HO1"):
        export_atom_to_pixel_handoff(tmp_path, **inputs)


def test_solver_objects(inputs, tmp_path):
    k = exact_kubo_optical_conductivity_dense(np.diag([-.2, .2]), np.array([[0., 1.], [1., 0.]]),
                                             omega_eV=np.linspace(.3, .5, 11))
    r = solve_cqd_superlattice_transport(SuperlatticeQualitySpec(
        supercell_shape=(2, 2, 2), n_disorder_realizations=1, n_k_twist=1))
    options = dict(output_dir=tmp_path, target_wavelength_um=3.1, gap_match_mode="optical",
                   n_box_atoms=2, n_active_atoms=2, block_size_B=1, kpm_moments_M=0, provenance=inputs["provenance"])
    body, arrays = read_pair(*build_handoff_from_kubo_and_superlattice(k, r, **options))
    assert body["meta"]["material"] == r.spec.material
    assert body["meta"]["sigma_d_pct"] == 100*r.spec.size_polydispersity_frac
    assert body["meta"]["f_broken_pct"] == 100*r.spec.broken_neck_fraction
    assert body["transport_miniband"]["effective_gap_eV"] == r.effective_gap_eV
    assert body["optical_kubo"]["e_u_urbach_meV"] == r.urbach_energy_meV
    np.testing.assert_array_equal(arrays["sigma_re_S_m"], k.sigma_re_S_m)
    np.testing.assert_array_equal(arrays["sigma_re_stderr_S_m"], 0.)
    with pytest.raises(ValueError, match="G-PO1"):
        build_handoff_from_kubo_and_superlattice(replace(k, n_random=1, exact_full_trace=False), r, **options)
    with pytest.raises(ValueError, match="unconverged"):
        build_handoff_from_kubo_and_superlattice(k, replace(r, f_sum_converged=False), **options)
