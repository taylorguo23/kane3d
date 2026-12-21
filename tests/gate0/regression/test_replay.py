"""Self-contained tests for the public directory/ZIP regression replay."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WORKSTATION = REPO / "historical" / "v2_3_outputs"
spec = importlib.util.spec_from_file_location("public_regression_replay", HERE / "replay.py")
replay_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay_module)


def _bundle(root, positive):
    root.mkdir(parents=True, exist_ok=True)
    case1 = {"sweep_series": {"fet_pristine": {"g_sheet_uS_per_sq": [1.0, 10212.227106998884]}}}
    regime = {"seed_peaks_K": [235.0] * 32} if positive else {"temperatures_K": [235.0]}
    case2 = {"sweep_series": {"regime_cryopeak_sc100": regime}}
    decay = 193.17296139911616
    y = [0.4, 1.0, 1.0 / __import__("math").e] if positive else [0.7263677257986566, 1.0, 1.0 / __import__("math").e]
    case3 = {
        "geometry_audit": {"pitch_nm": 20.0 if positive else 9.5, "cube_edge_nm": 8.21},
        "sweep_series": {
            "structure_quality_sweep": {"ordered_cryo_6K": {"t_ps": [-10.0, 0.0, decay], "i_rad_per_ps": y}},
            "superabsorption_scaling": [{"n_coh": 1.0, "mid_ladder_sa_enhancement_x": 1.0 if positive else 1.5}],
        },
    }
    names = ["case1_hgte_fet_coherence.json", "case2_pbs_thermal_superlattice.json",
             "case3_perovskite_collective_optics.json"]
    files = {}
    for name, data in zip(names, [case1, case2, case3]):
        raw = json.dumps(data).encode()
        (root / name).write_bytes(raw)
        files[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    (root / "v2_3_manifest_sha256.json").write_text(json.dumps({"files": files}))
    return root


def _replace_case(bundle, name, data):
    raw = json.dumps(data).encode()
    (bundle / name).write_bytes(raw)
    manifest_path = bundle / "v2_3_manifest_sha256.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    manifest_path.write_text(json.dumps(manifest))


def _run(path, cwd=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    return subprocess.run([sys.executable, str(HERE / "replay.py"), str(path)],
                          cwd=cwd, env=env, text=True, capture_output=True)


def _counts(proc):
    payload = json.loads(proc.stdout)
    states = [row["state"] for row in payload["results"]]
    return states.count("BLOCK"), states.count("PASS")


def test_synthetic_failing_directory(tmp_path):
    bundle = _bundle(tmp_path / "failing", positive=False)
    proc = _run(bundle, cwd=tmp_path)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert _counts(proc) == (4, 2)


def test_synthetic_positive_directory_and_zip(tmp_path):
    bundle = _bundle(tmp_path / "positive", positive=True)
    proc = _run(bundle, cwd=tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _counts(proc) == (0, 6)
    archive = tmp_path / "positive.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for path in bundle.iterdir():
            z.write(path, path.name)
    proc = _run(archive, cwd=tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _counts(proc) == (0, 6)


def test_missing_corrupt_and_non_bundle_are_unknown(tmp_path):
    bundle = _bundle(tmp_path / "broken", positive=False)
    invalid_zip = tmp_path / "broken.zip"
    invalid_zip.write_bytes(b"not a zip archive")
    for path in [tmp_path / "absent", HERE / "example.json", tmp_path, invalid_zip]:
        proc = _run(path)
        assert proc.returncode == 2, (path, proc.stdout, proc.stderr)
        assert json.loads(proc.stdout)["state"] == "UNKNOWN"
    (bundle / "case1_hgte_fet_coherence.json").unlink()
    proc = _run(bundle)
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["state"] == "UNKNOWN"


def test_hash_mismatch_is_unknown(tmp_path):
    bundle = _bundle(tmp_path / "tampered", positive=False)
    target = bundle / "case2_pbs_thermal_superlattice.json"
    target.write_bytes(target.read_bytes() + b" ")
    proc = _run(bundle)
    assert proc.returncode == 2
    assert "hash mismatch" in json.loads(proc.stdout)["reason"]


def test_string_boolean_geometry_flag_is_unknown(tmp_path):
    bundle = _bundle(tmp_path / "string_boolean", positive=True)
    name = "case3_perovskite_collective_optics.json"
    case = json.loads((bundle / name).read_text())
    case["geometry_audit"]["non_overlapping"] = "false"
    _replace_case(bundle, name, case)
    proc = _run(bundle)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["state"] == "UNKNOWN"
    assert "boolean" in payload["reason"]


def test_manifest_free_directory_does_not_trust_parent_receipt(tmp_path):
    bundle = _bundle(tmp_path / "manifest_free", positive=False)
    manifest_path = bundle / "v2_3_manifest_sha256.json"
    parent_receipt = tmp_path / "V23_MANUSCRIPT_LOCK_READY.json"
    parent_receipt.write_text(manifest_path.read_text())
    manifest_path.unlink()
    proc = _run(bundle)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["state"] == "UNKNOWN"
    assert "in-bundle manifest" in payload["reason"]


def test_non_monotonic_time_series_is_unknown(tmp_path):
    bundle = _bundle(tmp_path / "non_monotonic", positive=True)
    name = "case3_perovskite_collective_optics.json"
    case = json.loads((bundle / name).read_text())
    ordered = case["sweep_series"]["structure_quality_sweep"]["ordered_cryo_6K"]
    ordered["t_ps"] = [0.0, ordered["t_ps"][-1], ordered["t_ps"][-1] - 1.0]
    _replace_case(bundle, name, case)
    proc = _run(bundle)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["state"] == "UNKNOWN"
    assert "strictly increasing" in payload["reason"]


@pytest.mark.skipif(not WORKSTATION.is_dir(), reason="historical workstation bundle is not present")
def test_historical_workstation_replay():
    proc = _run(WORKSTATION)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert _counts(proc) == (4, 2)
