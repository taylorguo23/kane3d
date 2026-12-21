"""Exercise the immutable verification and gate bundles through their CLIs."""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

GATE0 = Path(__file__).resolve().parent
REPO = GATE0.parents[2]


def _run(script, cwd):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    return subprocess.run([sys.executable, str(script)], cwd=cwd, env=env,
                          text=True, capture_output=True)


def _check_sums(directory):
    proc = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=directory,
                          text=True, capture_output=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = proc.stdout.strip().splitlines()
    assert lines and all(line.endswith(": OK") for line in lines)
    return len(lines)


def test_verification_checksums_and_cli(tmp_path):
    directory = GATE0 / "verification"
    assert _check_sums(directory) == 17
    proc = _run(directory / "gate.py", directory)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout


def test_verification_negative_controls(tmp_path):
    source = GATE0 / "verification"
    missing = tmp_path / "missing"
    shutil.copytree(source, missing)
    (missing / "migration.json").unlink()
    proc = _run(missing / "gate.py", missing)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "UNKNOWN" in proc.stdout

    tampered = tmp_path / "tampered"
    shutil.copytree(source, tampered)
    migration = tampered / "migration.json"
    rows = json.loads(migration.read_text())
    rows.pop()
    migration.write_text(json.dumps(rows))
    proc = _run(tampered / "gate.py", tampered)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "BLOCK" in proc.stdout


def test_gate0_sys_path_does_not_leak_outside_bundle():
    directory = GATE0 / "gate0"
    verification = GATE0 / "verification"
    assert str(directory) not in sys.path
    assert str(verification) not in sys.path


def test_gate0_checksums_cli_and_loop():
    directory = GATE0 / "gate0"
    assert _check_sums(directory) == 46
    proc = _run(directory / "gate0.py", directory)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(proc.stdout)
    roots = sum(row["roots"] for width in ("0.5", "1.0")
                for row in report[width]["block"])
    roots += sum(row["roots"] for row in report["challenge"])
    assert roots == 78
    assert report["status"] == "SMALL_NUMERICAL_CONTROLS_ONLY"

    proc = _run(directory / "loop.py", directory)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(proc.stdout)
    assert report["attempts"][-1]["action"] == "HOLD_TEST_NEW_FAMILY"


def test_regression_example_is_unchanged_public_fixture():
    import hashlib
    example = GATE0 / "regression" / "example.json"
    digest = hashlib.sha256(example.read_bytes()).hexdigest()
    assert digest == "9d5ce66687bb36903a599bf5e65ba00980c3d7d483827f44cbafb8ad81c931c4"
    report = json.loads(example.read_text())
    assert [row["state"] for row in report["results"]].count("BLOCK") == 4
    assert [row["state"] for row in report["results"]].count("PASS") == 2
