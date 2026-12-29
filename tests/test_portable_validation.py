"""Verify restart, hardware contract and a local simulation of the meter."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from kane3d.discovery.runner.portable import run_screen


def test_resumed_screen_rejects_incompatible_or_corrupted_records(tmp_path):
    args = dict(tier="cpu-ci",wheel_info={"sha256":"1"*64},n=4,batch=2,lz=4)
    p = tmp_path/"resume"
    clean = tmp_path/"clean"
    short = run_screen(p,**args,stop_after=2)
    assert not short["complete"] and not (p/"complete.json").exists()
    with pytest.raises(ValueError,match="different execution contract"):
        run_screen(p,**{**args,"lz":5})
    second = run_screen(p,**args)
    assert second["complete"] and second["reused"] == 2 and second["written"] == 6
    first = run_screen(clean,**args)
    assert len(first["batches"]) == len(second["batches"]) == 8
    for meta in first["batches"]:
        file = meta["name"]
        a,b = [json.loads((sub/file).read_text(encoding="utf8")) for sub in [p,clean]]
        for row in (a,b):
            row["result"].pop("performance")
        assert a["result"] == b["result"] and a["id"] == b["id"]
    target = p/"A2_even_000000.json"
    rec = json.loads(target.read_text(encoding="utf8"))
    rec["result"]["G_Q_G0"][1] *= 1.5
    target.write_text(json.dumps(rec),encoding="utf8")
    with pytest.raises(ValueError,match="damaged"):
        run_screen(p,**args)


def test_accounting_parser_handles_zero_and_failures():
    file = Path(__file__).resolve().parents[1]/"scripts"/"colab_guard.py"
    spec = importlib.util.spec_from_file_location("guard_local",file)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    report = "Current balance: 73.24 compute units\nUsage rate: 4.82/hr\nActive assignments: 1\n"
    assert guard.parse_usage(report) == dict(balance=73.24,rate=4.82,active=1)
    with pytest.raises(ValueError):
        guard.parse_usage(report.replace("4.82","unavailable"))
    assert guard.assignments("[colab] No active sessions found on server.") == {}
    with pytest.raises(ValueError):
        guard.assignments("")
    live = "[k3d-run] instance-test | Hardware: A100 | Shape: Standard | Variant: GPU"
    observed = guard.assignments(live)
    assert observed["k3d-run"]["gpu"] == "A100"
    assert "instance-test" not in json.dumps(observed)
    with pytest.raises(ValueError,match="Ambiguous"):
        guard.assignments(live+"\n"+live)
