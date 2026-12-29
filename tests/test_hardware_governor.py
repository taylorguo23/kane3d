"""Compute-device probe, budget, SolverSpec device field, Studio boundary, and CLI limits."""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Tuple

import pytest

from kane3d.schema.spec import SimulationSpec
from kane3d.system.hardware_governor import (
    TIER_TABLE,
    GPUDeviceInfo,
    HostInfo,
    _parse_nvidia_smi_csv,
    budget_for,
    probe_compute_device,
)
from kane3d.web.structure_scene import PRESET_SYSTEMS
from kane3d.web.studio_server import create_studio_server, sanitize_preset_params

SOLVER_BACKENDS = {"kane8_pw", "kane8_pw_mffft", "kane8_pw_feast", "atomistic_sk_vca"}
HOST = HostInfo(cpu_count=8, ram_gib=32.0)
L4 = GPUDeviceInfo(0, "NVIDIA L4", 23034, 22 * 1024, "8.9", "mock")
T4 = GPUDeviceInfo(1, "Tesla T4", 15360, 15 * 1024, "7.5", "mock")


def _gpu(free_mib: int, total_mib: int = 81920) -> GPUDeviceInfo:
    return GPUDeviceInfo(0, "Mock GPU", total_mib, free_mib, "8.0", "mock")


def test_nvidia_smi_parser_keeps_valid_rows_around_bad_ones() -> None:
    text = (
        "0, NVIDIA L4, 23034, 22528, 8.9\n"
        "1, Tesla T4, [N/A], [N/A], 7.5\n"
        "garbage line without commas\n"
        "2, NVIDIA A100-SXM4-40GB, 40960, 40000, [N/A]\n"
    )
    gpus = _parse_nvidia_smi_csv(text)
    assert [(g.index, g.name, g.total_mib, g.free_mib) for g in gpus] == [
        (0, "NVIDIA L4", 23034, 22528),
        (2, "NVIDIA A100-SXM4-40GB", 40960, 40000),
    ]
    assert gpus[0].compute_capability == "8.9"
    assert gpus[1].compute_capability is None
    assert all(g.source == "nvidia-smi" for g in gpus)


def test_device_requests_resolve_against_mock_gpus() -> None:
    gpus = [L4, T4]
    auto = probe_compute_device("auto", mock_gpus=gpus, host=HOST)
    assert (auto.device_id, auto.is_gpu, auto.gpu.name) == ("cuda:0", True, "NVIDIA L4")
    assert auto.tier == "gpu_16_to_40gib"

    t4 = probe_compute_device("cuda:1", mock_gpus=gpus, host=HOST)
    assert (t4.device_id, t4.gpu.name, t4.tier) == ("cuda:1", "Tesla T4", "gpu_lt_16gib")

    missing = probe_compute_device("cuda:5", mock_gpus=gpus, host=HOST)
    assert missing.device_id == "cpu" and not missing.is_gpu
    assert any("cuda:5" in w for w in missing.warnings)

    with pytest.raises(ValueError):
        probe_compute_device("gpu0", mock_gpus=gpus, host=HOST)


def test_auto_without_gpus_is_cpu() -> None:
    prof = probe_compute_device("auto", mock_gpus=[], host=HOST)
    assert prof.device_id == "cpu"
    assert prof.tier == "cpu_workstation"
    assert prof.warnings == ()


def test_host_ram_measured_in_gib() -> None:
    host = probe_compute_device("cpu", mock_gpus=[]).host
    assert host.ram_gib > 0
    if sys.platform == "win32":
        import psutil

        assert host.ram_gib == round(psutil.virtual_memory().total / 2**30, 2)


def test_concurrent_probes_are_isolated_and_leave_environ_untouched() -> None:
    env_before = dict(os.environ)
    requests = ["cpu" if i % 2 == 0 else "cuda:0" for i in range(32)]
    barrier = threading.Barrier(32)

    def probe(req: str) -> Tuple[str, str]:
        barrier.wait()
        return req, probe_compute_device(req, mock_gpus=[L4, T4], host=HOST).device_id

    with ThreadPoolExecutor(max_workers=32) as pool:
        results = list(pool.map(probe, requests))

    assert dict(os.environ) == env_before
    assert results == [(req, req) for req in requests]


def test_budget_monotonic_in_free_vram_and_backend_is_valid() -> None:
    atoms = [
        budget_for(probe_compute_device("cuda:0", mock_gpus=[_gpu(free)], host=HOST)).max_kpm_active_atoms
        for free in (1024, 8192, 20 * 1024, 40 * 1024, 79 * 1024)
    ]
    assert atoms == sorted(atoms)
    assert atoms[0] > 0

    # 0.80 * 20 GiB at 164.816 B/atom (n=256 fused KPM, 20.602 GiB / 134,217,728 atoms)
    assert atoms[2] == pytest.approx(0.80 * 20 * 1024**3 / 164.816, rel=1e-3)

    assert {spec.recommended_backend for spec in TIER_TABLE.values()} <= SOLVER_BACKENDS
    for prof in (
        probe_compute_device("cpu", mock_gpus=[], host=HostInfo(2, 4.0)),
        probe_compute_device("cpu", mock_gpus=[], host=HOST),
        probe_compute_device("auto", mock_gpus=[T4], host=HOST),
        probe_compute_device("auto", mock_gpus=[L4], host=HOST),
        probe_compute_device("auto", mock_gpus=[_gpu(70000)], host=HOST),
    ):
        assert budget_for(prof).recommended_backend in SOLVER_BACKENDS


def test_solver_spec_compute_device_round_trip_and_validation() -> None:
    spec = SimulationSpec.from_dict({"solver": {"compute_device": "cuda:0"}})
    assert spec.solver.compute_device == "cuda:0"
    assert SimulationSpec.from_dict(spec.to_dict()).solver.compute_device == "cuda:0"
    assert SimulationSpec.from_dict({"solver": {"backend": "kane8_pw"}}).solver.compute_device == "auto"
    with pytest.raises(ValueError):
        SimulationSpec.from_dict({"solver": {"compute_device": "gpu"}})


def test_sanitizer_clamps_rounds_and_falls_back() -> None:
    preset = next(p for p in PRESET_SYSTEMS if p["id"] == "qdsl_3d_necked")
    clean, warnings = sanitize_preset_params(
        preset,
        {
            "geometry": None,
            "core_diameter_nm": 99.0,
            "tile_copies": 2.6,
            "material": "Unobtainium",
            "vacuum_pores": "yes",
            "bogus": 1,
        },
    )
    assert clean == {"core_diameter_nm": 3.6, "tile_copies": 3}
    assert len(warnings) == 5


@pytest.fixture(scope="module")
def cpu_server():
    server = create_studio_server(host="127.0.0.1", port=0, device="cpu")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield ("127.0.0.1", int(server.server_address[1]))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _request(addr: Tuple[str, int], method: str, path: str, body: Any = None) -> Tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection(addr[0], addr[1], timeout=60.0)
    try:
        payload = None if body is None else json.dumps(body).encode("utf-8")
        headers = {} if body is None else {"Content-Type": "application/json"}
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def test_http_hardware_endpoint(cpu_server) -> None:
    status, data = _request(cpu_server, "GET", "/api/hardware")
    assert status == 200
    assert data["device_id"] == "cpu"
    assert data["budget"]["max_kpm_active_atoms"] > 0

    status, data = _request(cpu_server, "GET", "/api/hardware?device=cuda:7")
    assert status == 200 and data["device_id"] == "cpu" and data["warnings"]

    status, data = _request(cpu_server, "GET", "/api/hardware?device=bogus")
    assert status == 400
    assert "bogus" in data["error"]


def test_http_health_reports_compute_summary(cpu_server) -> None:
    status, data = _request(cpu_server, "GET", "/api/health")
    assert status == 200
    assert data["compute"]["device_id"] == "cpu"
    assert data["compute"]["tier"] in TIER_TABLE


def test_http_parametric_sanitizes_null_and_out_of_range(cpu_server) -> None:
    status, scene = _request(
        cpu_server,
        "POST",
        "/api/scene/parametric",
        {
            "preset_id": "qdsl_3d_necked",
            "params": {"geometry": None, "neck_diameter_nm": -5.0},
            "max_render_atoms": None,
        },
    )
    assert status == 200
    assert any("neck_diameter_nm" in w and "clamped" in w for w in scene["warnings"])


def test_cli_print_limits_only_cpu() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "kane3d.cli.main", "studio", "--print-limits-only", "--device", "cpu"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["device_id"] == "cpu"
    assert data["budget"]["recommended_backend"] in SOLVER_BACKENDS
