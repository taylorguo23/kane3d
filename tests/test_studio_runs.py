"""End-to-end local simulation, cancellation, validation and restart checks."""
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import threading
import time

import pytest

from kane3d import __version__
from kane3d.web.studio_server import create_studio_server, _run_params


@contextmanager
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("KANE3D_STUDIO_HOME", str(tmp_path))
    with create_studio_server(port=0, device="cpu") as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05})
        thread.start()

        def call(suffix="", data=None, code=200, **extra):
            headers = {"Content-Type": "application/json", "X-Kane3D-Studio": "1"}
            headers.update(extra)
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=15)
            try:
                conn.request("GET" if data is None else "POST", "/api/runs" + suffix,
                             None if data is None else json.dumps(data), headers)
                response = conn.getresponse()
                value = json.loads(response.read())
                assert response.status == code, value
                return value
            finally:
                conn.close()

        try:
            yield call
        finally:
            server.shutdown()
            thread.join()


def wait(call, job):
    deadline = time.monotonic() + 90
    previous = 0
    while time.monotonic() < deadline:
        run = call("/" + job["id"])
        assert previous <= run["progress"] <= 100
        previous = run["progress"]
        if run["status"] not in ("running", "cancelling"):
            return run
        time.sleep(.1)
    pytest.fail("Worker failed to finish")


def test_quantum_well_uses_1d_basis_in_scene():
    from kane3d.web.structure_scene import build_parametric_scene
    card = build_parametric_scene("continuum_kane8_cage", {"morphology": "1d_qw"})["physics_card"]
    assert card["hilbert_dim_active"] == 8 * 9
    assert card["stoichiometric_n_occ"] == 6 * 9


def test_real_run_cancel_and_restart(tmp_path, monkeypatch):
    with studio(tmp_path, monkeypatch) as call:
        assert call()["runs"] == []
        config = {"preset_id": "continuum_kane8_cage"}
        initial = call(data=config, code=202)
        assert initial["params"]["grid_n"] == 48
        assert call()["active"]["id"] == initial["id"]
        call(data=config, code=409)
        call("/" + initial["id"] + "/cancel", {})
        cancelled = wait(call, initial)
        assert cancelled["status"] == "cancelled" and "result" not in cancelled
        job = call(data={"preset_id": "qdsl_3d_necked"}, code=202)
        run = wait(call, job)
        assert run["status"] == "completed", run["message"]
        assert run["progress"] == 100 and run["version"] == __version__
        assert run["metrics"][0]["value"] == pytest.approx(0.62762038, abs=1e-6)
        assert run["result"]["diagnostics"]["max_residual_eV"] < 1e-6
        assert call()["active"] is None
    with studio(tmp_path, monkeypatch) as call:
        assert [x["id"] for x in call()["runs"]] == [job["id"], initial["id"]]
        assert call("/" + job["id"]) == run
        assert len(call("?offset=1")["runs"]) == 1
        call("?offset=-1", code=400)
        call("/missing", code=404)
        call("/" + initial["id"] + "/cancel", {}, code=409)


def test_reject_foreign_or_invalid_run(tmp_path, monkeypatch):
    with studio(tmp_path, monkeypatch) as call:
        call(code=403, Origin="https://example.invalid")
        call(code=403, Host="other.invalid")
        call(code=403, **{"X-Kane3D-Studio": ""})
        call(data={}, code=403, **{"Sec-Fetch-Site": "cross-site"})
        call(data={"preset_id": "uploaded_structure"}, code=400)
        call(data={"preset_id": "single_qd_hgte", "params": {"n": 100}}, code=400)
        call(data={"preset_id": "single_qd_hgte", "output_dir": "elsewhere"}, code=400)
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("params", [
    {"n": 1200}, {"tile_copies": 1.5}, {"material": "unknown"}, {"vacuum_pores": "true"},
    {"core_diameter_nm": float("nan")}, {"neck_diameter_nm": None}, {"__other__": 100},
])
def test_do_not_silently_substitute_inputs(params):
    with pytest.raises(ValueError):
        _run_params({"preset_id": "qdsl_3d_necked", "params": params})
