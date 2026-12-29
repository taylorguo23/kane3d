"""Small synthetic tests of the atom-to-pixel v1 writer and its reader contract."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import c, epsilon_0

from kane3d.solvers.atom_to_pixel_handoff import (
    ARRAY_KEYS,
    build_handoff_from_kubo_and_superlattice,
    export_atom_to_pixel_handoff,
)


def _bundle():
    """Synthetic data. All hashes are placeholders for testing field validation."""
    sigma = np.array([0.003, 0.4, 1.0, 0.25])
    return dict(
        meta=dict(material="PbS", target_wavelength_um=1.7, dot_diameter_nm=7.801,
                  gap_match_mode="optical_300K", sigma_d_pct=5, f_broken_pct=15,
                  temperature_K=300, n_box_atoms=32768, n_active_atoms=12000,
                  block_size_B=2, disorder_seed=11),
        optical_kubo_meta=dict(kpm_moments_M=2048, n_random_vectors=6,
                               window_at_tmax=1e-5, max_negative_ratio=0.,
                               positivity_gate_passed=True, e_g_core_eV=0.76,
                               e_u_urbach_meV=12., e_exciton_binding_eV=0.03),
        transport_miniband=dict(eps_eff_optical=4., eps_eff_static=8.,
                                effective_gap_eV=0.71, m_e_eff=0.085, m_h_eff=0.085,
                                electron_mobility_cm2_Vs=1.0, hole_mobility_cm2_Vs=0.4),
        provenance=dict(kane3d_version="2.6.1", git_commit="a" * 40,
                        wheel_sha256="b" * 64, gpu_name="synthetic"),
        omega_eV=np.array([0.6, 0.7, 0.8, 0.9]), sigma_re_S_m=sigma,
        sigma_re_stderr_S_m=np.full(4, 0.002),
        alpha_cm1=sigma / (100 * c * epsilon_0 * 2.),
    )


def _negative_sample(bundle, sigma, stderr):
    bundle["sigma_re_S_m"][0] = sigma
    bundle["alpha_cm1"][0] = sigma / (100 * c * epsilon_0 * 2.)
    bundle["sigma_re_stderr_S_m"][0] = stderr
    bundle["optical_kubo_meta"]["max_negative_ratio"] = abs(sigma)


def test_sub_noise_negative_survives_both_hashes(tmp_path):
    data = _bundle()
    _negative_sample(data, -0.003, 0.002)
    manifest, archive = export_atom_to_pixel_handoff(tmp_path, **data)
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    digest = doc.pop("payload_sha256")
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(encoded.encode("utf-8")).hexdigest() == digest
    assert doc["optical_kubo"]["arrays_npz_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert doc["optical_kubo"]["n_energy_points"] == 4
    with np.load(archive, allow_pickle=False) as arrays:
        for name in ARRAY_KEYS:
            np.testing.assert_array_equal(arrays[name], data[name])


@pytest.mark.parametrize(("section", "key", "bad"), [
    ("meta", "temperature_K", -1.0),
    ("meta", "target_wavelength_um", 0.0),
    ("meta", "dot_diameter_nm", -3.0),
    ("meta", "f_broken_pct", 101),
    ("meta", "sigma_d_pct", -0.01),
    ("meta", "n_active_atoms", 1.5),
    ("meta", "block_size_B", True),
    ("optical_kubo_meta", "n_random_vectors", -2),
    ("optical_kubo_meta", "kpm_moments_M", 0),
    ("optical_kubo_meta", "e_u_urbach_meV", -3.0),
    ("optical_kubo_meta", "e_exciton_binding_eV", -0.01),
    ("transport_miniband", "eps_eff_optical", 0.0),
    ("transport_miniband", "effective_gap_eV", -0.1),
    ("transport_miniband", "m_e_eff", -0.1),
    ("transport_miniband", "hole_mobility_cm2_Vs", -0.2),
])
def test_invalid_physical_metadata_is_not_published(tmp_path, section, key, bad):
    data = _bundle()
    data[section][key] = bad
    with pytest.raises(ValueError):
        export_atom_to_pixel_handoff(tmp_path, **data)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("case", ["peak", "local", "zero_error", "sign", "nonfinite"])
def test_reader_incompatible_spectra_are_not_published(tmp_path, case):
    """Two-error and companion checks come from the downstream optical audit."""
    data = _bundle()
    if case == "peak":
        _negative_sample(data, -0.006, 0.01)
        data["optical_kubo_meta"]["max_negative_ratio"] = 0.0  # Stale telemetry.
    elif case == "local":
        _negative_sample(data, -0.004, 1e-4)
    elif case == "zero_error":
        _negative_sample(data, -1e-4, 0.)
    elif case == "sign":
        data["alpha_cm1"] *= -1
    else:
        data["sigma_re_stderr_S_m"][2] = np.nan
    with pytest.raises(ValueError):
        export_atom_to_pixel_handoff(tmp_path, **data)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("exact", [True, False])
def test_solver_bridge_distinguishes_exact_from_missing_sampling_error(tmp_path, exact):
    data = _bundle()
    # Isolate serialization, avoiding a transport solve in a writer test.
    transport = SimpleNamespace(
        spec=SimpleNamespace(material="PbS", temperature_K=300, core_diameter_nm=7.801,
                             size_polydispersity_frac=0.05, broken_neck_fraction=0.15, seed=11),
        to_photodiode_tcad_handoff=lambda: {},
        single_dot_quasiparticle_gap_eV=0.76, single_dot_exciton_binding_eV=0.03,
        urbach_energy_meV=12., **data["transport_miniband"],
    )
    kubo = SimpleNamespace(
        n_atoms=16384, n_random=0 if exact else 1, exact_full_trace=exact,
        temperature_K=300, window_at_tmax=1e-5, max_negative_ratio=0.,
        positivity_gate_passed=True, sigma_re_stderr_S_m=None,
        omega_eV=data["omega_eV"], sigma_re_S_m=data["sigma_re_S_m"], alpha_cm1=data["alpha_cm1"],
    )
    options = dict(output_dir=tmp_path, target_wavelength_um=1.7, gap_match_mode="optical_300K",
                   n_active_atoms=12000, n_box_atoms=32768, block_size_B=2, kpm_moments_M=2048,
                   provenance=data["provenance"])
    if not exact:
        with pytest.raises(ValueError):
            build_handoff_from_kubo_and_superlattice(kubo, transport, **options)
        assert not list(tmp_path.iterdir())
        return
    path, archive = build_handoff_from_kubo_and_superlattice(kubo, transport, **options)
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["meta"]["n_box_atoms"] == 32768
    assert body["meta"]["f_broken_pct"] == pytest.approx(15.)
    with np.load(archive, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["sigma_re_stderr_S_m"], np.zeros(4))


@pytest.mark.parametrize("existing", ["json", "npz"])
def test_no_overwrite_or_orphan(tmp_path, existing):
    path = tmp_path / ("atom_to_pixel." + existing)
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        export_atom_to_pixel_handoff(tmp_path, **_bundle())
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"existing"


@pytest.mark.parametrize("section,key,value", [
    ("provenance", "git_commit", ""),
    ("provenance", "wheel_sha256", "j"*64),
    ("meta", "n_box_atoms", 32768.5),
    ("meta", "temperature_K", float("inf")),
    ("optical_kubo_meta", "refractive_index", 3.0),
    ("optical_kubo_meta", "n_random_vectors", True),
])
def test_invalid_provenance_and_optical_scale(tmp_path, section, key, value):
    data = _bundle()
    data[section][key] = value
    with pytest.raises(ValueError):
        export_atom_to_pixel_handoff(tmp_path, **data)
    assert not list(tmp_path.iterdir())


def test_solver_requires_box_geometry_and_checks_sample_identity(tmp_path):
    spec = SimpleNamespace(material="PbSe", temperature_K=300, core_diameter_nm=6., seed=10)
    report = SimpleNamespace(spec=spec, to_photodiode_tcad_handoff=lambda: {})
    args = dict(output_dir=tmp_path, target_wavelength_um=1.7, gap_match_mode="optical_300K",
                n_active_atoms=100, block_size_B=2, kpm_moments_M=256, provenance={})
    kubo = SimpleNamespace(material="PbS", n_atoms=1000)
    with pytest.raises(ValueError, match="n_box_atoms"):
        build_handoff_from_kubo_and_superlattice(kubo, report, **args)
    with pytest.raises(ValueError, match="material"):
        build_handoff_from_kubo_and_superlattice(kubo, report, n_box_atoms=200, **args)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("conflict", ["stale_ratio", "exact_with_noise"])
def test_contradictory_error_metadata(tmp_path, conflict):
    bundle = _bundle()
    _negative_sample(bundle, -0.003, 0.002)
    if conflict == "stale_ratio":
        bundle["optical_kubo_meta"]["max_negative_ratio"] = 0.
    else:
        bundle["optical_kubo_meta"]["n_random_vectors"] = 0
    with pytest.raises(ValueError):
        export_atom_to_pixel_handoff(tmp_path, **bundle)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("external", [True, False])
def test_export_command_roundtrip_and_exclusive_publish(tmp_path, external):
    from kane3d.cli.main import main

    bundle = _bundle()
    arrays = {name: bundle.pop(name) for name in ARRAY_KEYS}
    bundle["optical_kubo"] = bundle.pop("optical_kubo_meta")
    request, out = tmp_path / "input.json", tmp_path / "result"
    args = ["export-handoff", "--input", str(request), "--out", str(out)]
    if external:
        path = tmp_path / "spectra.npz"
        np.savez(path, **arrays)
        args += ["--arrays", str(path)]
    else:
        bundle["arrays"] = {k: v.tolist() for k, v in arrays.items()}
    request.write_text(json.dumps(bundle), encoding="utf8")
    assert main(args) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert set(before) == {"atom_to_pixel.json", "atom_to_pixel.npz"}
    assert main(args) == 2
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
