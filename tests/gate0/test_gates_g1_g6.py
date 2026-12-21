"""Unit coverage for deterministic Gate 0 and G1--G6 exit semantics."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import struct
import subprocess
import zipfile
import zlib
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).with_name("gates_g1_g6.py")
SPEC = importlib.util.spec_from_file_location("p13_gates_under_test", MODULE_PATH)
gates = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(gates)

# Build every test-only embargo value at runtime.  This test file must itself
# remain clean when the G1 scanner reads it.
PROJECT_TOKEN = "".join(("G", "21", "B"))
PROJECT_YEAR_TOKEN = "".join(("2026", "-P", "2"))
NSFC_TOKEN = "".join(("2027", "-", "NSFC"))
BATCH_TOKEN = "".join(("MF", "-", "00"))
PRIVATE_TOKEN = "".join(("Private", "Batch", "927"))


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def script(path: Path, body: str) -> Path:
    return write(path, body)


def valid_contract() -> dict:
    return {"observable": "gap", "system": "fixture", "n_occ": 1,
            "interval": [0.0, 1.0], "tolerances": {"energy": 1e-6},
            "reduced_object": "orbital", "remaining_full_space_work": "recorded",
            "small_parameter": 0.1, "matched_baseline": "cpu", "compute_budget": 1.0,
            "contract_sha256": "a" * 64, "cases": [{
        "physics_pass": True, "domain_pass": True, "count_match": True,
        "ordered_error_eV": 1e-6, "residual_eV": 1e-10, "orthogonality": 1e-10}]}


def valid_claim(cid: str = "claim-1") -> dict:
    return {"id": cid, "claim_type": "numerical", "observable": "gap",
            "units": "eV", "normalization": "absolute", "card_sha256": "a" * 64,
            "code_sha": "code-v1", "data_sha256": "b" * 64,
            "comparator": "10.1000/example", "producer": "alice", "reviewer": "bob",
            "arithmetic": {"status": "PASS"}, "convergence": {"status": "PASS"},
            "published_experiment": {"status": "PASS"},
            "external_simulator": {"status": "PASS"},
            "causal_interpretation": {"status": "PASS"}}


def valid_cert() -> dict:
    return {"executed_solver_path": "/opt/solver", "card_sha256": "a" * 64,
            "mask_sha256": "b" * 64, "unused_config_fields": 0,
            "HoppingGraphCertificate": {
                "periodic_winding_ranks": [0, 2, 2],
                "expected_periodic_winding_ranks": [0, 2, 2],
                "gauged_bloch_null_residual": 1e-14, "rank0_axis_residual": 1e-13,
                "nonzero_perturbation_response": 0.125}}


def valid_operation() -> dict:
    return {"name": "matvec", "gpu_kernel_ms": 1.2, "cpu_fallback": False,
            "host_device_transfer_ms": 0.1, "peak_ram_mb": 100.0,
            "peak_vram_mb": 20.0, "precision": "fp64",
            "active_physical_orbitals": 20, "repeats": 5, "interleaved": True,
            "median_ms": 1.1, "iqr_ms": 0.1}


def gate0_tree(root: Path, rc: int = 0, roots: int = 78) -> Path:
    base = root / "tests" / "gate0"
    output = json.dumps({"0.5": {"block": [{"roots": 40}]},
                         "1.0": {"block": [{"roots": 30}]},
                         "challenge": [{"roots": 8}]}) if roots == 78 else json.dumps({
                             "0.5": {"block": [{"roots": roots}]}, "1.0": {"block": []},
                             "challenge": []})
    script(base / "gate0" / "gate0.py",
           f"import json,sys\nprint({output!r})\nsys.exit({rc})\n")
    write(base / "gate0" / "competition.py",
          "def compare(runs, *, budget):\n    return {'action': 'INDEPENDENT_REVIEW_ONLY'}\n")
    return base


@pytest.mark.parametrize("rc,expected", [(0, 0), (1, 1), (2, 2)])
def test_gate0_process_exit_codes(tmp_path, rc, expected):
    gate0_tree(tmp_path, rc=rc)
    assert gates.run_gate0(tmp_path)["rc"] == expected


def test_gate0_missing_and_wrong_root_count(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "FALLBACK_GATE0", tmp_path / "missing-fallback")
    assert gates.run_gate0(tmp_path)["rc"] == 2
    gate0_tree(tmp_path, roots=77)
    assert gates.run_gate0(tmp_path)["rc"] == 1


def test_gate0_contract_pass_and_each_lexicographic_veto(tmp_path):
    gate0_tree(tmp_path)
    path = write(tmp_path / "contract.json", json.dumps(valid_contract()))
    assert gates.run_gate0(tmp_path, path)["rc"] == 0
    for field, value in (("physics_pass", False), ("domain_pass", False),
                         ("count_match", False), ("ordered_error_eV", 1e-3),
                         ("residual_eV", 1e-8), ("orthogonality", 1e-8)):
        contract = valid_contract()
        contract["cases"][0][field] = value
        write(path, json.dumps(contract))
        result = gates.run_gate0(tmp_path, path)
        assert result["rc"] == 1
        assert field in result["details"]["contract_validation"]


def test_gate0_contract_malformed_unknown(tmp_path):
    gate0_tree(tmp_path)
    path = write(tmp_path / "contract.json", "{")
    assert gates.run_gate0(tmp_path, path)["rc"] == 2
    write(path, json.dumps({"contract_sha256": "bad", "cases": [{}]}))
    assert gates.run_gate0(tmp_path, path)["rc"] == 1


def test_gate0_required_fields_and_canonical_digest(tmp_path):
    gate0_tree(tmp_path)
    contract = valid_contract()
    del contract["observable"]
    path = write(tmp_path / "contract.json", json.dumps(contract))
    assert "observable" in gates.run_gate0(tmp_path, path)["details"]["contract_validation"]
    contract = valid_contract()
    contract["contract_sha256"] = gates._canonical_sha256(contract)
    write(path, json.dumps(contract))
    assert gates.run_gate0(tmp_path, path, canonical_sha256_check=True)["rc"] == 0
    contract["compute_budget"] = 2.0
    write(path, json.dumps(contract))
    assert gates.run_gate0(tmp_path, path, canonical_sha256_check=True)["rc"] == 1
    contract["contract_sha256"] = gates._canonical_sha256(contract)
    write(path, json.dumps({"contract_payload": contract, "contract_sha256": contract["contract_sha256"]}))
    assert gates.run_gate0(tmp_path, path)["rc"] == 0


@pytest.fixture
def no_history(monkeypatch):
    monkeypatch.setattr(gates, "_git", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "no git"))


def test_g1_pass_and_dynamic_generic_blocks(tmp_path, monkeypatch, no_history):
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(tmp_path / "absent-default-is-ok"))
    # An explicitly configured missing denylist is UNKNOWN, so remove it for
    # these generic-pattern tests and point at an empty external file.
    denylist = write(tmp_path / "denylist.txt", "# empty\n")
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(denylist))
    path = write(tmp_path / "src" / "clean.py", "ordinary public code\n")
    assert gates.run_g1(tmp_path, tracked_paths=["src/clean.py"])["rc"] == 0
    for token in (PROJECT_TOKEN, PROJECT_YEAR_TOKEN, NSFC_TOKEN, BATCH_TOKEN):
        write(path, f"value = {token!r}\n")
        result = gates.run_g1(tmp_path, tracked_paths=["src/clean.py"])
        assert result["rc"] == 1
        assert result["details"]["hit_count"] == 1


def test_g1_private_denylist_case_insensitive(tmp_path, monkeypatch, no_history):
    denylist = write(tmp_path / "denylist.txt", f"# comment\n{PRIVATE_TOKEN}\n")
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(denylist))
    write(tmp_path / "docs" / "note.md", PRIVATE_TOKEN.swapcase())
    assert gates.run_g1(tmp_path, tracked_paths=["docs/note.md"])["rc"] == 1
    write(tmp_path / "docs" / "note.md", PRIVATE_TOKEN[::-1])
    assert gates.run_g1(tmp_path, tracked_paths=["docs/note.md"])["rc"] == 1


def test_g1_explicit_missing_denylist_unknown(tmp_path, monkeypatch, no_history):
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(tmp_path / "missing.txt"))
    assert gates.run_g1(tmp_path, tracked_paths=[])["rc"] == 2


@pytest.mark.parametrize("relative", [
    "raw/data.xlsx", "lab/wet_lab.csv", "decisions.tsv", "decisions_v2.tsv",
    "benchmarks/loop3_anchors.py", "benchmarks/loop3_outputs/result.json",
    "benchmarks/colab_gpu_campaign.py", "benchmarks/recompute_exp2_old.py",
    "scripts/step5_worker.py", "docs/P13-evidence-summary.md",
])
def test_g1_disallowed_tracked_classes(tmp_path, monkeypatch, no_history, relative):
    denylist = write(tmp_path / "denylist.txt", "")
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(denylist))
    write(tmp_path / relative, "clean\n")
    result = gates.run_g1(tmp_path, tracked_paths=[relative])
    assert result["rc"] == 1
    assert result["details"]["hits"][0]["reason"]


def test_g1_untracked_scan_roots_and_cache_exclusion(tmp_path, monkeypatch, no_history):
    denylist = write(tmp_path / "denylist.txt", "")
    monkeypatch.setenv("P13_EMBARGO_DENLIST", str(denylist))
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(denylist))
    write(tmp_path / "docs" / "new.md", "clean")
    write(tmp_path / "tests" / "__pycache__" / "ignored.pyc", PROJECT_TOKEN)
    monkeypatch.setattr(gates, "_scan_paths", lambda wt: ([], ["docs/new.md"]))
    assert gates.run_g1(tmp_path)["rc"] == 0


def test_g1_untracked_disallowed_and_unsafe_symlinks(tmp_path, monkeypatch):
    denylist = write(tmp_path / "denylist.txt", "")
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(denylist))
    monkeypatch.setattr(gates, "_git", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "no git"))
    outside = write(tmp_path.parent / f"{tmp_path.name}-outside.md", "clean")
    disallowed = write(tmp_path / "scripts" / "step5_probe.py", "clean")
    monkeypatch.setattr(gates, "_scan_paths", lambda wt: ([], [disallowed.relative_to(tmp_path).as_posix()]))
    assert gates.run_g1(tmp_path)["rc"] == 1
    escaped = tmp_path / "docs" / "escaped.md"
    escaped.parent.mkdir()
    escaped.symlink_to(outside)
    monkeypatch.setattr(gates, "_scan_paths", lambda wt: ([escaped.relative_to(tmp_path).as_posix()], []))
    assert gates.run_g1(tmp_path)["rc"] == 2
    escaped.unlink()
    escaped.symlink_to(tmp_path / "missing.md")
    assert gates.run_g1(tmp_path)["rc"] == 2


def test_g1_history_added_lines_and_commit_messages(tmp_path, monkeypatch):
    denylist = write(tmp_path / "denylist.txt", "")
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(denylist))

    def fake_git(wt, *args):
        if args[0] == "rev-parse":
            return subprocess.CompletedProcess(args, 0, "tag", "")
        assert args[:3] == ("log", "-p", "--format=%B%x1e")
        patch = (f"clean message\x1ediff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n"
                 f"-old\n+value = {PROJECT_TOKEN!r}\n")
        return subprocess.CompletedProcess(args, 0, patch, "")

    monkeypatch.setattr(gates, "_git", fake_git)
    result = gates.run_g1(tmp_path, tracked_paths=[])
    assert result["rc"] == 1
    assert any(hit["origin"] == "history patch" for hit in result["details"]["hits"])

    # Deleting an embargoed binary file in a purge commit must not false-positive,
    # whereas adding an embargoed binary file must still block.
    def fake_git_binary_delete(wt, *args):
        if args[0] == "rev-parse":
            return subprocess.CompletedProcess(args, 0, "tag", "")
        patch = (f"purge old binary\x1ediff --git a/old-{PROJECT_TOKEN}.png b/old-{PROJECT_TOKEN}.png\n"
                 f"deleted file mode 100644\nindex 1234..0000\n"
                 f"Binary files a/old-{PROJECT_TOKEN}.png and /dev/null differ\n")
        return subprocess.CompletedProcess(args, 0, patch, "")

    monkeypatch.setattr(gates, "_git", fake_git_binary_delete)
    assert gates.run_g1(tmp_path, tracked_paths=[])["rc"] == 0

    def fake_git_binary_add(wt, *args):
        if args[0] == "rev-parse":
            return subprocess.CompletedProcess(args, 0, "tag", "")
        patch = (f"add binary\x1ediff --git a/new-{PROJECT_TOKEN}.png b/new-{PROJECT_TOKEN}.png\n"
                 f"new file mode 100644\nindex 0000..1234\n"
                 f"Binary files /dev/null and b/new-{PROJECT_TOKEN}.png differ\n")
        return subprocess.CompletedProcess(args, 0, patch, "")

    monkeypatch.setattr(gates, "_git", fake_git_binary_add)
    assert gates.run_g1(tmp_path, tracked_paths=[])["rc"] == 1


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff)


def make_png(path: Path, chunks: list[bytes], pixel_token: bool = False) -> None:
    pixel = PROJECT_TOKEN.encode() if pixel_token else b"pixels"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"".join(chunks) +
                     png_chunk(b"IDAT", zlib.compress(pixel)) + png_chunk(b"IEND", b""))


def test_g1_png_metadata_not_idat(tmp_path, monkeypatch, no_history):
    denylist = write(tmp_path / "denylist.txt", "")
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(denylist))
    path = tmp_path / "image.png"
    make_png(path, [], pixel_token=True)
    assert gates.run_g1(tmp_path, tracked_paths=["image.png"])["rc"] == 0
    make_png(path, [png_chunk(b"tEXt", b"Comment\0" + PROJECT_TOKEN.encode())])
    assert gates.run_g1(tmp_path, tracked_paths=["image.png"])["rc"] == 1
    make_png(path, [png_chunk(b"zTXt", b"Comment\0\0" + zlib.compress(PROJECT_TOKEN.encode()))])
    assert gates.run_g1(tmp_path, tracked_paths=["image.png"])["rc"] == 1
    make_png(path, [png_chunk(b"iTXt", b"Comment\0\0\0\0\0" + PROJECT_TOKEN.encode())])
    assert gates.run_g1(tmp_path, tracked_paths=["image.png"])["rc"] == 1


def test_g1_notebook_selected_fields_and_no_base64_scan(tmp_path, monkeypatch, no_history):
    denylist = write(tmp_path / "denylist.txt", "")
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(denylist))
    path = tmp_path / "book.ipynb"
    doc = {"metadata": {}, "cells": [{"source": ["clean"], "metadata": {}, "outputs": [
        {"data": {"image/png": PROJECT_TOKEN}, "text": "ok"}]}]}
    path.write_text(json.dumps(doc))
    assert gates.run_g1(tmp_path, tracked_paths=["book.ipynb"])["rc"] == 0
    for location in ("metadata", "source", "cell_metadata", "traceback", "html_output"):
        doc = {"metadata": {}, "cells": [{"source": [], "metadata": {}, "outputs": []}]}
        if location == "metadata":
            doc["metadata"] = {"private": PROJECT_TOKEN}
        elif location == "source":
            doc["cells"][0]["source"] = [PROJECT_TOKEN]
        elif location == "cell_metadata":
            doc["cells"][0]["metadata"] = {"private": PROJECT_TOKEN}
        elif location == "html_output":
            doc["cells"][0]["outputs"] = [{"data": {"text/html": PROJECT_TOKEN}}]
        else:
            doc["cells"][0]["outputs"] = [{"traceback": [PROJECT_TOKEN]}]
        path.write_text(json.dumps(doc))
        assert gates.run_g1(tmp_path, tracked_paths=["book.ipynb"])["rc"] == 1


def test_g1_npz_member_names_but_not_compressed_values(tmp_path, monkeypatch, no_history):
    denylist = write(tmp_path / "denylist.txt", "")
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(denylist))
    path = tmp_path / "arrays.npz"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("values", PROJECT_TOKEN)
    assert gates.run_g1(tmp_path, tracked_paths=["arrays.npz"])["rc"] == 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(PROJECT_TOKEN, "1")
    assert gates.run_g1(tmp_path, tracked_paths=["arrays.npz"])["rc"] == 1
    npy = tmp_path / "array.npy"
    npy.write_bytes(PROJECT_TOKEN.encode())
    assert gates.run_g1(tmp_path, tracked_paths=["array.npy"])["rc"] == 0


def test_g1_pdf_metadata_and_parse_failure(tmp_path, monkeypatch, no_history):
    pypdf = pytest.importorskip("pypdf")
    denylist = write(tmp_path / "denylist.txt", "")
    monkeypatch.setenv("P13_EMBARGO_DENYLIST", str(denylist))
    path = tmp_path / "paper.pdf"
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.add_metadata({"/Title": PROJECT_TOKEN})
    with path.open("wb") as handle:
        writer.write(handle)
    assert gates.run_g1(tmp_path, tracked_paths=["paper.pdf"])["rc"] == 1
    path.write_bytes(b"not a pdf")
    assert gates.run_g1(tmp_path, tracked_paths=["paper.pdf"])["rc"] == 2


def verification_tree(root: Path, rc: int = 0) -> Path:
    path = root / "tests" / "gate0" / "verification" / "gate.py"
    script(path, f"print('verification')\nraise SystemExit({rc})\n")
    return path


@pytest.mark.parametrize("rc,expected", [(0, 0), (1, 1), (2, 2)])
def test_g2_verifier_exit_codes(tmp_path, rc, expected, monkeypatch):
    monkeypatch.delenv("P13_G2_CERT_JSON", raising=False)
    verification_tree(tmp_path, rc)
    assert gates.run_g2(tmp_path)["rc"] == expected


def test_g2_certificate_required_and_validation(tmp_path, monkeypatch):
    verification_tree(tmp_path)
    monkeypatch.delenv("P13_G2_CERT_JSON", raising=False)
    assert gates.run_g2(tmp_path, require_runtime_cert=True)["rc"] == 2
    path = write(tmp_path / "cert.json", json.dumps(valid_cert()))
    assert gates.run_g2(tmp_path, path)["rc"] == 0
    for field, value in (("gauged_bloch_null_residual", 1e-12),
                         ("rank0_axis_residual", 1e-11),
                         ("nonzero_perturbation_response", 0.0),
                         ("periodic_winding_ranks", [0, 1, 2])):
        cert = valid_cert()
        cert["HoppingGraphCertificate"][field] = value
        write(path, json.dumps(cert))
        assert gates.run_g2(tmp_path, path)["rc"] == 1
    write(path, "{")
    assert gates.run_g2(tmp_path, path)["rc"] == 2
    for value, expected in ((True, 2), ("0.125", 2), (float("nan"), 2),
                            (float("inf"), 2), (0.0, 1)):
        cert = valid_cert()
        cert["HoppingGraphCertificate"]["nonzero_perturbation_response"] = value
        write(path, json.dumps(cert))
        assert gates.run_g2(tmp_path, path)["rc"] == expected
    # Negative residuals and boolean/missing unused_config_fields fail closed as UNKNOWN.
    for mutate in ("neg_null", "neg_axis", "bool_unused", "missing_unused"):
        cert = valid_cert()
        if mutate == "neg_null":
            cert["HoppingGraphCertificate"]["gauged_bloch_null_residual"] = -1e-15
        elif mutate == "neg_axis":
            cert["HoppingGraphCertificate"]["rank0_axis_residual"] = -1e-15
        elif mutate == "bool_unused":
            cert["unused_config_fields"] = False
        else:
            del cert["unused_config_fields"]
        write(path, json.dumps(cert))
        assert gates.run_g2(tmp_path, path)["rc"] == 2


@pytest.mark.parametrize("rc,expected", [(0, 0), (1, 1), (2, 2)])
def test_g3_pass_block_unknown(tmp_path, monkeypatch, rc, expected):
    monkeypatch.delenv("P13_G3_TELEMETRY_JSON", raising=False)
    path = write(tmp_path / "telemetry.json", json.dumps({"operations": [valid_operation()]}))
    assert gates.run_g3(tmp_path, path)["rc"] == 0
    for field, value in (("cpu_fallback", True), ("repeats", 4), ("interleaved", False),
                         ("active_physical_orbitals", 0), ("median_ms", -1)):
        op = valid_operation()
        op[field] = value
        write(path, json.dumps({"operations": [op]}))
        assert gates.run_g3(tmp_path, path)["rc"] == 1
    write(path, "{")
    assert gates.run_g3(tmp_path, path)["rc"] == 2
    assert gates.run_g3(tmp_path)["rc"] == 2


def g4_tree(root: Path, verifier_rc: int = 0, gate0_rc: int = 0,
            negative_rc: int = 1, positive_rc: int = 0) -> Path:
    base = root / "tests" / "gate0"
    script(base / "verification" / "gate.py", f"raise SystemExit({verifier_rc})\n")
    script(base / "gate0" / "gate0.py", f"raise SystemExit({gate0_rc})\n")
    replay = base / "regression" / "replay.py"
    script(replay, """import json,sys
from pathlib import Path
name=Path(sys.argv[1]).name
if name=='broken':
 rows=[{'state':'BLOCK'}]*4+[{'state':'PASS'}]*2
 print(json.dumps({'results':rows}));raise SystemExit(1)
rows=[{'state':'PASS'}]*6
print(json.dumps({'results':rows}));raise SystemExit(0)
""")
    return replay


def test_g4_full_pass_and_prerequisite_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "HISTORICAL_V23", tmp_path / "no-historical-bundle")
    g4_tree(tmp_path)
    result = gates.run_g4(tmp_path)
    assert result["rc"] == 0
    assert result["details"]["negative_control_counts"] == {"BLOCK": 4, "PASS": 2}
    assert result["details"]["positive_control_counts"] == {"BLOCK": 0, "PASS": 6}
    g4_tree(tmp_path, verifier_rc=1)
    assert gates.run_g4(tmp_path)["rc"] == 1
    g4_tree(tmp_path, gate0_rc=2)
    assert gates.run_g4(tmp_path)["rc"] == 2


def test_g4_broken_verifier_and_bad_canary_counts(tmp_path):
    replay = g4_tree(tmp_path)
    script(replay, "import json,sys\nprint(json.dumps({'results':[{'state':'PASS'}]*6}))\nraise SystemExit(0)\n")
    assert gates.run_g4(tmp_path)["rc"] == 1
    g4_tree(tmp_path)
    script(replay, "import json\nprint(json.dumps({'results':[{'state':'BLOCK'}]*6}))\nraise SystemExit(1)\n")
    assert gates.run_g4(tmp_path)["rc"] == 1


def test_g4_missing_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "FALLBACK_GATE0", tmp_path / "missing-fallback")
    assert gates.run_g4(tmp_path)["rc"] == 2


def claims_tree(root: Path) -> tuple[Path, Path]:
    yaml_path = write(root / "claims.yaml", "claims:\n  - id: claim-1\n")
    # Replace with valid YAML generated from the complete record.
    import yaml
    write(yaml_path, yaml.safe_dump({"claims": [valid_claim()]}))
    tex = write(root / "paper" / "main.tex", "\\claimVal{claim-1}\n")
    return yaml_path, tex


def test_g5_pass_absent_malformed_and_blocks(tmp_path):
    assert gates.run_g5(tmp_path)["rc"] == 2
    yaml_path, tex = claims_tree(tmp_path)
    assert gates.run_g5(tmp_path)["rc"] == 0
    import yaml
    for mutate in ("missing", "verdict", "producer", "hash", "stale"):
        claim = valid_claim()
        if mutate == "missing":
            del claim["units"]
        elif mutate == "verdict":
            claim["causal_interpretation"] = {"status": "UNKNOWN"}
        elif mutate == "producer":
            claim["reviewer"] = claim["producer"]
        elif mutate == "stale":
            claim["status"] = "STALE"
        else:
            claim["card_sha256"] = "not-a-hash"
        write(yaml_path, yaml.safe_dump({"claims": [claim]}))
        assert gates.run_g5(tmp_path)["rc"] == 1
    write(yaml_path, yaml.safe_dump({"claims": [valid_claim()]}))
    write(tex, "\\claimVal{unregistered}\n")
    assert gates.run_g5(tmp_path)["rc"] == 1
    write(yaml_path, "[")
    assert gates.run_g5(tmp_path)["rc"] == 2


def manuscript_tree(root: Path) -> tuple[Path, Path, Path]:
    tex = write(root / "paper" / "main.tex", "\\includegraphics{figures/result.pdf}\n")
    figure = root / "paper" / "figures" / "result.pdf"
    figure.parent.mkdir(parents=True, exist_ok=True)
    figure.write_bytes(b"%PDF fixture")
    bib = write(root / "paper" / "refs.bib",
                "@article{public,\n title={Public Result},\n year={2026},\n doi={10.1000/example}\n}\n")
    generator = write(root / "scripts" / "make_figure.py", "output = 'result.pdf'\n")
    return tex, bib, generator


def test_g6_auto_scope_unknown_and_forced_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "_changed_manuscript", lambda wt: (False, None))
    result = gates.run_g6(tmp_path)
    assert result["rc"] == 2
    assert "not in slice scope" in result["summary"]
    manuscript_tree(tmp_path)
    assert gates.run_g6(tmp_path, manuscript_scope="force")["rc"] == 0


def test_g6_missing_figure_generator_doi_and_crossref(tmp_path):
    tex, bib, generator = manuscript_tree(tmp_path)
    (tmp_path / "paper" / "figures" / "result.pdf").unlink()
    assert gates.run_g6(tmp_path, manuscript_scope="force")["rc"] == 1
    manuscript_tree(tmp_path)
    generator.unlink()
    assert gates.run_g6(tmp_path, manuscript_scope="force")["rc"] == 1
    manuscript_tree(tmp_path)
    write(bib, "@article{x, doi={bad-doi}}\n")
    assert gates.run_g6(tmp_path, manuscript_scope="force")["rc"] == 1
    manuscript_tree(tmp_path)
    assert gates.run_g6(tmp_path, manuscript_scope="force", require_crossref_cache=True)["rc"] == 2
    cache = write(tmp_path / "crossref.json", json.dumps({"10.1000/example": {"title": "Public Result"}}))
    assert gates.run_g6(tmp_path, manuscript_scope="force", crossref_cache=cache)["rc"] == 0
    write(cache, json.dumps({"10.1000/other": {}}))
    assert gates.run_g6(tmp_path, manuscript_scope="force", crossref_cache=cache)["rc"] == 1
    for entry in ({"title": "Wrong Result", "year": 2026},
                  {"title": "Public Result", "year": 2025}):
        write(cache, json.dumps({"10.1000/example": entry}))
        assert gates.run_g6(tmp_path, manuscript_scope="force", crossref_cache=cache)["rc"] == 1
    # Single-line BibTeX entries with commas in title and CrossRef list-valued title.
    write(bib, "@article{single, title={Dots, necks, and bands}, year={2026}, DOI={10.1000/single}}\n")
    write(cache, json.dumps({"10.1000/single": {"title": ["Dots, necks, and bands"], "year": 2026}}))
    res = gates.run_g6(tmp_path, manuscript_scope="force", crossref_cache=cache)
    assert res["rc"] == 0 and res["details"]["dois"] == 1


def test_g6_figure_traversal_and_symlink_escape(tmp_path):
    tex, _, _ = manuscript_tree(tmp_path)
    outside = write(tmp_path.parent / f"{tmp_path.name}-outside.pdf", "%PDF")
    write(tex, "\\includegraphics{../../" + outside.name + "}\n")
    assert gates.run_g6(tmp_path, manuscript_scope="force")["rc"] == 1
    link = tmp_path / "paper" / "figures" / "link.pdf"
    link.symlink_to(outside)
    write(tex, "\\includegraphics{figures/link.pdf}\n")
    assert gates.run_g6(tmp_path, manuscript_scope="force")["rc"] == 1


def test_all_exit_aggregation_and_mandatory_unknown_blocks(tmp_path, monkeypatch):
    monkeypatch.delenv("P13_REQUIRE_ALL_GATES_ZERO", raising=False)
    monkeypatch.setattr(gates, "run_gate", lambda name, wt, **kw: gates._result(name, 0, "ok"))
    report, rc = gates.run_all(tmp_path)
    assert rc == 0
    monkeypatch.setattr(gates, "run_gate", lambda name, wt, **kw: gates._result(name, 2 if name in {"G3", "G5", "G6"} else 0, "scope"))
    assert gates.run_all(tmp_path)[1] == 0
    monkeypatch.setenv("P13_REQUIRE_ALL_GATES_ZERO", "1")
    assert gates.run_all(tmp_path)[1] == 2
    monkeypatch.delenv("P13_REQUIRE_ALL_GATES_ZERO")
    monkeypatch.setattr(gates, "run_gate", lambda name, wt, **kw: gates._result(name, 2 if name == "G2" else 0, "scope"))
    report, rc = gates.run_all(tmp_path)
    assert rc == 2
    assert report["status"] == "UNKNOWN"
    monkeypatch.setattr(gates, "run_gate", lambda name, wt, **kw: gates._result(name, 1 if name == "G6" else 0, "scope"))
    assert gates.run_all(tmp_path)[1] == 1


def test_synthetic_canaries_have_expected_verdict_counts():
    # Exercise the actual public replay contract, not just the G4 subprocess hook.
    replay_path = gates.FALLBACK_GATE0 / "regression" / "replay.py"
    if not replay_path.is_file():
        pytest.skip("public replay fixture not installed")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        broken = root / "broken"
        positive = root / "positive"
        gates._synthetic_broken_bundle(broken)
        gates._synthetic_positive_bundle(positive)
        for bundle, expected_rc, counts in ((broken, 1, (4, 2)), (positive, 0, (0, 6))):
            proc = gates._run_script([replay_path, bundle], replay_path.parent)
            assert proc.returncode == expected_rc
            data = json.loads(proc.stdout)
            assert sum(row["state"] == "BLOCK" for row in data["results"]) == counts[0]
            assert sum(row["state"] == "PASS" for row in data["results"]) == counts[1]
