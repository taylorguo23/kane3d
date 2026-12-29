"""V1 entry points must not mix solvers or silently ignore old options."""
import importlib
import sys

import pytest

import kane3d
from kane3d.cli.main import main, build_parser
from kane3d.system.hardware_governor import HostInfo, probe_compute_device, budget_for


@pytest.mark.parametrize("package, module, names", [
    ("schema", "crystal_contract", """CRYSTAL_CONTRACT_NECK_MODES VALID_CRYSTAL_LATTICES
     VALID_FACET_ORIENTATIONS VALID_OBSERVABLE_KINDS HoppingGraphCertificate ObservableTarget
     RealizedCrystalSpec certify_hopping_graph compute_mask_sha256 compute_material_card_sha256
     normalize_contract_neck_mode normalize_facet_orientation"""),
    ("solvers", "cqd_superlattice_transport", """CQDMaterialBaseline KirchhoffPercolationReport
     PeierlsFSumReport SUPPORTED_CQD_MATERIALS SUPPORTED_CQD_TOPOLOGIES SupercellBond
     SupercellTBInstance SuperlatticeQualitySpec SuperlatticeTransportReport TRANSPORT_REGIMES
     assemble_disordered_superlattice_tb canonicalize_cqd_material compute_cqd_scattering_time_fs
     compute_interdot_couplings compute_single_dot_band_edges compute_spherical_local_field_factor_sq
     get_cqd_material_baseline solve_bruggeman_dielectric solve_cqd_superlattice_transport
     solve_kirchhoff_miller_abrahams_network verify_peierls_optical_f_sum_rule"""),
])
def test_restored_imports_are_the_same_objects(package, module, names):
    parent = importlib.import_module("kane3d." + package)
    leaf = importlib.import_module(parent.__name__ + "." + module)
    for key in names.split():
        assert parent.__all__.count(key) == 1
        assert getattr(parent, key) is getattr(leaf, key)


def test_device_arguments_and_available_memory():
    profile = probe_compute_device(requested_device="cpu", override_host_params=(8, 32, 4), mock_gpus=[])
    assert profile.device_id == "cpu" and profile.host == HostInfo(8, 32, 4)
    assert budget_for(profile).max_kpm_active_atoms == budget_for(
        probe_compute_device("cpu", host=HostInfo(8, 4), mock_gpus=[])).max_kpm_active_atoms
    with pytest.raises(TypeError):
        probe_compute_device("cpu", requested_device="auto")
    with pytest.raises(TypeError):
        probe_compute_device(host=HostInfo(8, 4), override_host_params=(8, 32, 4))
    with pytest.raises(ValueError):
        probe_compute_device(override_host_params=(8, 32, float("nan")))


def test_studio_aliases(monkeypatch):
    import kane3d.web.studio_server as srv
    from types import SimpleNamespace
    monkeypatch.setattr(srv, "StudioHTTPServer", lambda *a: SimpleNamespace())
    monkeypatch.setattr(srv, "probe_compute_device", lambda d: probe_compute_device(d, mock_gpus=[]))
    assert srv.create_studio_server("127.0.0.1", 0, "cpu").compute_profile.device_id == "cpu"
    assert srv.create_studio_server(default_device="cpu").compute_profile.device_id == "cpu"
    with pytest.raises(TypeError):
        srv.create_studio_server(device="cpu", default_device="auto")


@pytest.mark.parametrize("port", [-1, 65536, 0, 65535])
def test_cli_studio_port(port):
    args = ["studio", "--port", str(port)]
    if 0 <= port <= 65535:
        assert build_parser().parse_args(args).port == port
    else:
        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(args)
        assert exc.value.code == 2


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    root = tmp_path / "legacy installation"
    mod = root / "kane3d"
    (mod / "cli").mkdir(parents=True)
    (mod / "__init__.py").write_text('__version__ = "1.0.0"', encoding="utf8")
    (mod / "cli/main.py").write_text("def main(args):\n    print(repr(args))\n    return 13\n", encoding="utf8")
    monkeypatch.setenv("KANE3D_V1_ROOT", str(root))
    return mod


@pytest.mark.parametrize("command", ["energy-diagram", "audit-literature", "predict-superlattice"])
def test_forward_legacy_cli(isolated, command, capfd):
    argv = [command, "--spec", "two words & literal.json", "--json"]
    assert main(argv) == 13
    assert capfd.readouterr().out.strip() == repr(argv)


def test_isolated_script_keeps_arguments_and_parent(isolated, tmp_path):
    script = tmp_path / "test file.py"
    script.write_text("import sys, kane3d\nassert kane3d.__version__ == '1.0.0'\n"
                      "assert sys.argv[1:] == ['one two']\n", encoding="utf8")
    before = list(sys.path)
    assert main(["v1", str(script), "one two"]) == 0
    assert sys.path == before and kane3d.__version__.startswith("2.")


def test_reject_misconfigured_runtime(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("KANE3D_V1_ROOT", str(tmp_path))
    assert main(["energy-diagram"]) == 2
    mod = tmp_path / "kane3d"
    mod.mkdir()
    (mod / "__init__.py").write_text('__version__ = "2.0.0"', encoding="utf8")
    assert main(["energy-diagram"]) != 0
    assert "Expected a separate Kane3D" in capfd.readouterr().err


def test_legacy_nulls_default_without_changing_false():
    from kane3d.schema.spec import SimulationSpec
    defaults = SimulationSpec.from_dict({})
    raw = dict.fromkeys(defaults.to_dict())
    assert SimulationSpec.from_dict(raw) == defaults
    assert not SimulationSpec.from_dict({"compute_optics": False}).compute_optics
    with pytest.raises(ValueError, match="two energies"):
        SimulationSpec.from_dict({"solver": {"e_window_eV": [0.1]}})


def test_legacy_geometry_needs_explicit_v1(isolated, tmp_path, capfd):
    path = tmp_path / "old spec.json"
    path.write_text('{"geometry":{"neck_mode":"epitaxial_contact"}}', encoding="utf8")
    assert main(["run", str(path)]) == 2
    err = capfd.readouterr().err
    assert "v1 --run" in err and "Traceback" not in err
    assert main(["v1", "--run", str(path), "--out", "old output"]) == 13
    assert capfd.readouterr().out.strip() == repr(["run", str(path), "--out", "old output"])


def test_spawned_v1_worker_has_memory_query(isolated, tmp_path):
    script = tmp_path / "workers.py"
    script.write_text(
        "import multiprocessing as mp\n"
        "def worker():\n"
        "    import kane3d, resource\n"
        "    assert kane3d.__version__ == '1.0.0'\n"
        "    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 0\n"
        "if __name__ == '__main__':\n"
        "    child = mp.get_context('spawn').Process(target=worker)\n"
        "    child.start()\n"
        "    child.join(30)\n"
        "    if child.is_alive():\n"
        "        child.terminate()\n"
        "        child.join()\n"
        "    assert child.exitcode == 0\n", encoding="utf8")
    assert main(["v1", str(script)]) == 0


@pytest.mark.parametrize("runtime_error", [False, True])
def test_gpu_inventory_does_not_override_runtime(monkeypatch, runtime_error):
    import kane3d.system.hardware_governor as gov

    def runtime():
        if runtime_error:
            raise RuntimeError("CUDA unavailable")
        return ()

    monkeypatch.setattr(gov, "_detect_gpus_cupy", runtime)
    monkeypatch.setattr(gov, "_detect_gpus_nvidia_smi", lambda: gov._parse_nvidia_smi_csv(
        "0, GPU, 10000, 9000, 8.0"))
    gov._detect_gpus.cache_clear()
    try:
        assert not probe_compute_device().is_gpu
        assert probe_compute_device("cuda:0").device_id == "cpu"
    finally:
        gov._detect_gpus.cache_clear()


def test_studio_separates_archive_from_current_performance():
    from kane3d.web.studio_server import build_studio_catalog
    data = build_studio_catalog()
    assert data["archived_benchmark_version"] == "2.1.0"
    assert data["version"] == kane3d.__version__
    assert "unverified" in data["peer_comparison"][0]["max_verified_scale"]


def test_nested_interpreter_keeps_legacy_imports(isolated, tmp_path, monkeypatch):
    import os

    other = tmp_path / "unrelated"
    other.mkdir()
    (other / "kane3d.py").write_text("raise AssertionError('unrelated import')", encoding="utf8")
    monkeypatch.setenv("PYTHONPATH", str(other))
    script = tmp_path / "launch.py"
    script.write_text(
        "import subprocess, sys\n"
        "subprocess.run([sys.executable, '-c', "
        "\"import kane3d, resource; assert kane3d.__version__ == '1.0.0'\"], check=True)\n",
        encoding="utf8")
    assert main(["v1", str(script)]) == 0
    assert os.environ["PYTHONPATH"] == str(other)
