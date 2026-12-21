"""Deterministic, zero-quota kane3d v1.0.0 release verification gates (Gate 0 and G1--G6).

Self-contained release verification CLI and importable gate runner (`scripts/verify_release_gates.py`).
Exit codes are 0=PASS, 1=BLOCK and 2=UNKNOWN. No private embargo literal is stored
here; G1 loads those at run time from an optional off-repository denylist.
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any, Iterable

FALLBACK_GATE0 = Path(__file__).resolve().parents[1] / "tests" / "gate0"
DEFAULT_DENYLIST = str(Path(__file__).resolve().parents[1] / ".internal" / "embargo_denylist.txt")
HISTORICAL_V23 = Path(__file__).resolve().parents[1] / "historical" / "v2_3_outputs"
STATUS = {0: "PASS", 1: "BLOCK", 2: "UNKNOWN"}
GATES = ("gate0", "G1", "G2", "G3", "G4", "G5", "G6")
MANDATORY = {"gate0", "G1", "G2", "G4"}
SCAN_DIRS = ("src", "tests", "scripts", "docs", "paper", "notebooks", "benchmarks")
TEXT_SUFFIXES = {
    ".py", ".sh", ".bash", ".c", ".h", ".cpp", ".hpp", ".rs", ".go", ".js",
    ".ts", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".tex", ".bib",
    ".md", ".rst", ".txt", ".html", ".htm", ".css", ".tsv", ".csv", ".xml",
    ".ipynb", ".jsonl", ".lock", ".gitignore", ".dockerfile",
}
EMBARGO_PATTERNS = tuple(re.compile(p, flags) for p, flags in (
    (r"\b#?G[1-9]\d?[A-D]\b", 0),
    (r"\b202[5-9]\s*[-–—]\s*P\s*\d+\b", re.I),
    (r"\b202[5-9]\s*[-–— ]+\s*NSFC\b", re.I),
    (r"\bMF[-_ ]?\d{2}\b", 0),
))


def _result(gate: str, rc: int, summary: str, **details: Any) -> dict[str, Any]:
    return {"gate": gate, "status": STATUS[rc], "rc": rc, "summary": summary,
            "details": details}


def _bad(gate: str, message: str, **details: Any) -> dict[str, Any]:
    return _result(gate, 2, message, reason=message, **details)


def _block(gate: str, message: str, **details: Any) -> dict[str, Any]:
    return _result(gate, 1, message, reason=message, **details)


def _run_script(args: list[str], cwd: Path, timeout: int = 300) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.run([sys.executable, *map(str, args)], cwd=str(cwd), env=env,
                          text=True, capture_output=True, timeout=timeout)


def _json_tail(text: str) -> Any:
    """Decode the final JSON value printed by a verifier."""
    try:
        return json.loads(text)
    except Exception:
        pass
    starts = [i for i, c in enumerate(text) if c in "[{"]
    for start in reversed(starts):
        try:
            return json.loads(text[start:])
        except Exception:
            continue
    raise ValueError("verifier did not emit parseable JSON")


def _gate0_dir(worktree: Path) -> Path:
    candidate = worktree / "tests" / "gate0"
    return candidate if candidate.is_dir() else FALLBACK_GATE0


REQUIRED_0A_FIELDS = (
    "observable", "system", "n_occ", "interval", "tolerances",
    "reduced_object", "remaining_full_space_work", "small_parameter",
    "matched_baseline", "compute_budget", "contract_sha256",
)


def _canonical_sha256(payload: Any) -> str:
    canonical = {k: v for k, v in payload.items() if k != "contract_sha256"}
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _valid_contract(data: Any, canonical_sha256_check: bool = False) -> tuple[bool, str]:
    if not isinstance(data, dict):
        return False, "contract must be a JSON object"
    required = data.get("contract_payload", data)
    if not isinstance(required, dict):
        return False, "contract_payload must be a JSON object"
    missing = [key for key in REQUIRED_0A_FIELDS if key not in required]
    if missing:
        return False, f"contract missing required 0A fields: {', '.join(missing)}"
    if canonical_sha256_check or "contract_payload" in data:
        if required.get("contract_sha256") != _canonical_sha256(required):
            return False, "contract_sha256 does not match canonical JSON"
        if data is not required and data.get("contract_sha256") != _canonical_sha256(required):
            return False, "contract_sha256 does not match contract_payload"
        data = required
    digest = data.get("contract_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        return False, "contract_sha256 must be a SHA-256 hex digest"
    raw_cases = data.get("cases", [])
    if isinstance(raw_cases, dict):
        cases = list(raw_cases.values())
    elif isinstance(raw_cases, list):
        cases = raw_cases
    else:
        return False, "cases must be an array or object"
    if not cases:
        return False, "contract has no cases"
    tol = data.get("ordered_error_tol_eV", data.get("tolerance_eV", data.get("tol", 1e-3)))
    if not _finite(tol) or tol <= 0:
        return False, "ordered error tolerance must be positive and finite"
    for case in cases:
        if not isinstance(case, dict):
            return False, "each case must be an object"
        # The order is the veto order: later failures cannot mask earlier ones.
        if case.get("physics_pass") is not True:
            return False, "physics_pass veto"
        if case.get("domain_pass") is not True:
            return False, "domain_pass veto"
        if case.get("count_match") is not True:
            return False, "count_match veto"
        error = case.get("ordered_error_eV")
        residual = case.get("residual_eV")
        orthogonality = case.get("orthogonality")
        if not all(_finite(x) and x >= 0 for x in (error, residual, orthogonality)):
            return False, "case metrics must be finite and nonnegative"
        if error >= tol:
            return False, "ordered_error_eV veto"
        if residual >= 1e-8:
            return False, "residual_eV veto"
        if orthogonality >= 1e-8:
            return False, "orthogonality veto"
    return True, "contract vetoes passed"


def _competition_sanity(path: Path) -> tuple[int, str]:
    if not path.is_file():
        return 2, "competition.py is missing"
    try:
        spec = importlib.util.spec_from_file_location("_p13_competition", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader
        spec.loader.exec_module(module)

        def run(name: str, seconds: float) -> dict[str, Any]:
            return {"id": name, "contract_sha256": "a" * 64, "evidence_sha256": "b" * 64,
                    "mechanism": "fixture", "falsifier": "fixture",
                    "cases": {"A": {"count_match": True, "domain_pass": True,
                    "physics_pass": True, "ordered_error_eV": 1e-6,
                    "residual_eV": 1e-10, "orthogonality": 1e-10,
                    "reference_s": 1.0, "verified_s": seconds,
                    "reference_memory": 1.0, "peak_memory": 1.0}}}
        ranking = module.compare([run("incumbent", 0.8), run("candidate", 0.5)], budget=3)
        if ranking.get("action") != "INDEPENDENT_REVIEW_ONLY":
            return 1, "Pareto ranking accepted a non-improving candidate"
        veto = module.compare([run("candidate", 0.5)], budget=3)
        if veto.get("action") != "INDEPENDENT_REVIEW_ONLY":
            return 1, "Pareto ranking sanity check failed"
        return 0, "competition Pareto ranking sanity PASS"
    except Exception as exc:
        return 2, f"competition sanity failed: {exc}"


def run_gate0(worktree: Path, contract_json: Path | None = None,
              canonical_sha256_check: bool = False) -> dict[str, Any]:
    worktree = Path(worktree).resolve()
    base = _gate0_dir(worktree)
    script = base / "gate0" / "gate0.py"
    if not script.is_file():
        return _bad("gate0", "gate0.py is missing", gate0_dir=str(base))
    try:
        proc = _run_script([script], script.parent)
    except Exception as exc:
        return _bad("gate0", f"gate0 execution failed: {exc}")
    details: dict[str, Any] = {"gate0_rc": proc.returncode, "gate0_dir": str(base)}
    if proc.returncode == 2:
        details["stderr"] = proc.stderr[-2000:]
        return _result("gate0", 2, "gate0 evidence incomplete", **details)
    if proc.returncode != 0:
        details["stderr"] = proc.stderr[-2000:]
        return _result("gate0", 1, "gate0 numerical controls failed", **details)
    try:
        evidence = _json_tail(proc.stdout)
        roots = sum(int(c["roots"]) for w in ("0.5", "1.0") for c in evidence[w]["block"])
        roots += sum(int(c["roots"]) for c in evidence.get("challenge", []))
        details["window_roots"] = roots
        if roots != 78:
            return _result("gate0", 1, f"expected 78 window roots, found {roots}", **details)
    except Exception as exc:
        return _bad("gate0", f"cannot validate gate0 root count: {exc}", **details)
    crc, csummary = _competition_sanity(base / "gate0" / "competition.py")
    details["competition_rc"] = crc
    if crc == 2:
        return _result("gate0", 2, csummary, **details)
    if crc:
        return _result("gate0", 1, csummary, **details)
    if contract_json is not None:
        try:
            contract = json.loads(Path(contract_json).read_text(encoding="utf-8"))
        except Exception as exc:
            return _bad("gate0", f"contract JSON unreadable: {exc}", **details)
        ok, why = _valid_contract(contract, canonical_sha256_check=canonical_sha256_check)
        details["contract_validation"] = why
        if not ok:
            return _result("gate0", 1, f"contract rejected: {why}", **details)
    return _result("gate0", 0, "Gate 0 PASS (78/78 window roots; Pareto sanity PASS)", **details)


def _disallowed_path(path: str) -> str | None:
    p = Path(path)
    low = p.as_posix().lower()
    name = p.name.lower()
    suffix = p.suffix.lower()
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        return "raw spreadsheet"
    if suffix == ".csv" and any(x in low for x in ("wetlab", "wet_lab", "wet-lab", "/raw/", "measurements")):
        return "wet-lab CSV"
    if p.parent == Path(".") and name.startswith("decisions") and suffix == ".tsv":
        return "internal decisions TSV"
    if low == "benchmarks/loop3_anchors.py" or low.startswith("benchmarks/loop3_outputs/"):
        return "internal benchmark artifact"
    if low.startswith("benchmarks/colab_gpu_") or low.startswith("benchmarks/recompute_exp2_"):
        return "internal benchmark artifact"
    if p.parent == Path("scripts") and name.startswith("step5_"):
        return "internal orchestration script"
    if "p13-evidence" in low:
        return "internal evidence artifact"
    return None


def _git(worktree: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(worktree), *args], text=True,
                          capture_output=True, timeout=120)


def _is_own_git_root(worktree: Path) -> bool:
    if (worktree / ".git").exists():
        return True
    top = _git(worktree, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        return False
    out = top.stdout.strip()
    if not out or out == "tag":
        return True
    try:
        return Path(out).resolve() == worktree.resolve()
    except OSError:
        return False


def _scan_paths(worktree: Path) -> tuple[list[str], list[str]]:
    if not _is_own_git_root(worktree):
        snapshot_files = sorted(
            path.relative_to(worktree).as_posix()
            for path in worktree.rglob("*")
            if path.is_file() and not any(x in path.parts for x in (".git", "__pycache__", ".pytest_cache"))
        )
        return snapshot_files, []
    proc = _git(worktree, "ls-files", "-z")
    if proc.returncode:
        if not (worktree / ".git").exists():
            # Exported / read-only quarantine snapshot without .git metadata: scan every regular file in tree.
            snapshot_files = sorted(
                path.relative_to(worktree).as_posix()
                for path in worktree.rglob("*")
                if path.is_file() and not any(x in path.parts for x in (".git", "__pycache__", ".pytest_cache"))
            )
            return snapshot_files, []
        raise RuntimeError(f"git ls-files failed: {proc.stderr.strip()}")
    tracked = [p for p in proc.stdout.split("\0") if p]
    if not tracked and _git(worktree, "rev-parse", "--verify", "HEAD").returncode != 0:
        snapshot_files = sorted(
            path.relative_to(worktree).as_posix()
            for path in worktree.rglob("*")
            if path.is_file() and not any(x in path.parts for x in (".git", "__pycache__", ".pytest_cache"))
        )
        return snapshot_files, []
    seen = set(tracked)
    untracked: list[str] = []
    for directory in SCAN_DIRS:
        root = worktree / directory
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or any(x in path.parts for x in ("__pycache__", ".pytest_cache")):
                continue
            rel = path.relative_to(worktree).as_posix()
            if rel not in seen:
                untracked.append(rel)
                seen.add(rel)
    return tracked, untracked


def _denylist_patterns() -> list[re.Pattern]:
    explicit = "P13_EMBARGO_DENYLIST" in os.environ
    path = Path(os.environ.get("P13_EMBARGO_DENYLIST", DEFAULT_DENYLIST))
    if not path.is_file() or not os.access(path, os.R_OK):
        if explicit:
            raise FileNotFoundError(f"explicit denylist is missing or unreadable: {path}")
        return []
    tokens = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.lstrip().startswith("#")]
    expanded = list(dict.fromkeys(tokens + [t[::-1] for t in tokens if len(t) >= 3]))
    return [re.compile(re.escape(token), re.I) for token in expanded]


def _png_chunks(path: Path) -> list[tuple[str, bytes]]:
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("invalid PNG signature")
    offset = 8
    chunks: list[tuple[str, bytes]] = []
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError("truncated PNG chunk")
        length = int.from_bytes(data[offset:offset + 4], "big")
        kind = data[offset + 4:offset + 8]
        end = offset + 12 + length
        if end > len(data):
            raise ValueError("truncated PNG payload")
        chunks.append((kind.decode("ascii"), data[offset + 8:offset + 8 + length]))
        offset = end
        if kind == b"IEND":
            break
    return chunks


def _png_text(chunks: Iterable[tuple[str, bytes]]) -> list[str]:
    fields: list[str] = []
    for kind, payload in chunks:
        try:
            if kind in {"tEXt", "zTXt", "iTXt"} and b"\0" not in payload:
                raise ValueError("metadata keyword terminator missing")
            if kind == "tEXt":
                _, text = payload.split(b"\0", 1)
                fields.append(text.decode("latin-1"))
            elif kind == "zTXt":
                _, rest = payload.split(b"\0", 1)
                if not rest or rest[0] != 0:
                    raise ValueError("unsupported zTXt compression")
                fields.append(zlib.decompress(rest[1:]).decode("latin-1"))
            elif kind == "iTXt":
                _, rest = payload.split(b"\0", 1)
                if len(rest) < 2:
                    raise ValueError("truncated iTXt header")
                compressed, method = rest[0], rest[1]
                parts = rest[2:].split(b"\0", 2)
                if len(parts) != 3:
                    raise ValueError("truncated iTXt fields")
                text = parts[2]
                if compressed:
                    if method != 0:
                        raise ValueError("unsupported iTXt compression")
                    text = zlib.decompress(text)
                fields.append(text.decode("utf-8"))
        except (ValueError, UnicodeError, zlib.error, binascii.Error) as exc:
            raise ValueError(f"invalid PNG {kind} metadata: {exc}") from exc
    return fields


def _notebook_text(path: Path) -> list[str]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    fields: list[str] = []

    def strings(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [s for item in value for s in strings(item)]
        if isinstance(value, dict):
            return [s for item in value.values() for s in strings(item)]
        return []

    fields.extend(strings(doc.get("metadata", {})))
    for cell in doc.get("cells", []):
        if not isinstance(cell, dict):
            raise ValueError("notebook cell is not an object")
        fields.extend(strings(cell.get("source", [])))
        fields.extend(strings(cell.get("metadata", {})))
        for output in cell.get("outputs", []):
            if not isinstance(output, dict):
                continue
            for key in ("text", "text/plain", "text/html", "ename", "evalue", "traceback"):
                fields.extend(strings(output.get(key, [])))
            data = output.get("data", {})
            if isinstance(data, dict):
                for key in ("text", "text/plain", "text/html"):
                    fields.extend(strings(data.get(key, [])))
    return fields


def _extract_text(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            fields = [page.extract_text() or "" for page in reader.pages]
            fields.extend(str(v) for v in (reader.metadata or {}).values())
            return fields
        except ImportError:
            txt_proc = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, check=False)
            info_proc = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True, check=False)
            if txt_proc.returncode != 0 or info_proc.returncode != 0:
                raise RuntimeError(
                    f"pypdf unavailable and poppler PDF extraction failed for {path}: "
                    f"{txt_proc.stderr.strip() or info_proc.stderr.strip()}"
                )
            return [txt_proc.stdout, info_proc.stdout]
    if suffix == ".ipynb":
        return _notebook_text(path)
    if suffix == ".png":
        return _png_text(_png_chunks(path))
    if suffix in {".npz", ".npy"}:
        # Array payloads are compressed numeric bytes, not searchable prose.
        return []
    if suffix in TEXT_SUFFIXES or path.name in {"Dockerfile", "Makefile"}:
        raw = path.read_bytes()
        if b"\0" in raw:
            return []
        return [raw.decode("utf-8")]
    # Unknown text formats are scanned when valid UTF-8; binary payloads are not.
    raw = path.read_bytes()
    if b"\0" in raw:
        return []
    try:
        return [raw.decode("utf-8")]
    except UnicodeDecodeError:
        return []


def run_g1(worktree: Path, scan_full_history: bool = False,
           tracked_paths: list[str] | None = None) -> dict[str, Any]:
    worktree = Path(worktree).resolve()
    hits: list[dict[str, Any]] = []
    errors: list[str] = []
    files_scanned = 0
    try:
        tracked, untracked = _scan_paths(worktree) if tracked_paths is None else (tracked_paths, [])
        patterns = _denylist_patterns()
    except Exception as exc:
        return _bad("G1", str(exc))
    disallowed = []
    for rel in tracked + untracked:
        why = _disallowed_path(rel)
        if why:
            disallowed.append({"path": rel, "reason": why})
    if disallowed:
        hits.extend(disallowed)

    def scan_text(rel: str, text: str, origin: str) -> None:
        for label, pattern in [("generic", p) for p in EMBARGO_PATTERNS] + [("private", p) for p in patterns]:
            match = pattern.search(text)
            if match:
                hits.append({"path": rel, "origin": origin, "class": label,
                             "pattern": pattern.pattern})

    for rel in tracked + untracked:
        path = worktree / rel
        # Validate lexical paths and symlink resolution before reading content.
        scan_text(rel, rel, "path")
        try:
            relative = Path(rel)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("path is absolute or traverses outside worktree")
            if path.is_symlink():
                if not path.exists():
                    raise ValueError("broken tracked symlink")
                if not path.resolve().is_relative_to(worktree):
                    raise ValueError("symlink escapes worktree")
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(f"{rel}: unsafe path: {exc}")
            continue
        if not path.is_file():
            continue
        try:
            if path.suffix.lower() == ".npz":
                import zipfile
                with zipfile.ZipFile(path) as archive:
                    for name in archive.namelist():
                        scan_text(rel, name, "npz member")
                files_scanned += 1
                continue
            fields = _extract_text(path)
            files_scanned += 1
            for field in fields:
                scan_text(rel, field, "content")
        except Exception as exc:
            errors.append(f"{rel}: {exc}")
    if _is_own_git_root(worktree) and _git(worktree, "rev-parse", "--verify", "HEAD").returncode == 0:
        try:
            tag = _git(worktree, "rev-parse", "--verify", "refs/tags/v1.0.0^{commit}")
            if tag.returncode == 0 and not scan_full_history:
                history = _git(worktree, "log", "-p", "--format=%B%x1e", "v1.0.0..HEAD")
            elif scan_full_history:
                history = _git(worktree, "log", "--all", "--format=%B%x1e")
            else:
                history = None
            if history is not None:
                if history.returncode:
                    raise RuntimeError(f"git log failed: {history.stderr.strip()}")
                diff_skip_prefixes = (
                    "diff ", "index ", "@@", "-", " ",
                    "deleted file mode ", "new file mode ", "old mode ", "new mode ",
                    "similarity index ", "dissimilarity index ",
                    "rename from ", "copy from ", "\\ No newline at end of file",
                )
                for message in history.stdout.split("\x1e"):
                    if not message.strip():
                        continue
                    lines = message.splitlines()
                    commit_message = []
                    added_lines = []
                    for line in lines:
                        if line.startswith("+++ "):
                            target = line[4:].strip()
                            if target != "/dev/null":
                                added_lines.append(target[2:] if target.startswith("b/") else target)
                        elif line.startswith("+"):
                            added_lines.append(line[1:])
                        elif line.startswith(("rename to ", "copy to ")):
                            added_lines.append(line.split(" to ", 1)[1].strip())
                        elif line.startswith("Binary files ") and line.endswith(" differ"):
                            body = line[len("Binary files "):-len(" differ")]
                            if " and " in body:
                                _, dst = body.rsplit(" and ", 1)
                                if dst.strip() != "/dev/null":
                                    added_lines.append(dst[2:] if dst.startswith("b/") else dst)
                        elif not line.startswith(diff_skip_prefixes):
                            commit_message.append(line)
                    if commit_message:
                        scan_text("<commit message>", "\n".join(commit_message), "history")
                    if added_lines:
                        scan_text("<commit added lines>", "\n".join(added_lines), "history patch")
        except Exception as exc:
            errors.append(f"history: {exc}")
    details = {"hits": hits, "hit_count": len(hits), "files_scanned": files_scanned,
               "tracked_files": len(tracked), "untracked_files": len(untracked),
               "errors": errors, "scan_full_history": scan_full_history}
    if errors:
        return _result("G1", 2, "G1 scan incomplete (parse/dependency/history failure)", **details)
    if hits:
        return _result("G1", 1, f"G1 BLOCK: {len(hits)} embargo hit(s)", **details)
    return _result("G1", 0, "G1 PASS: 0 embargo hits", **details)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sha(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", value))


def _validate_cert(cert: dict[str, Any]) -> tuple[int, str]:
    solver_path = cert.get("executed_solver_path")
    if not isinstance(solver_path, str) or not solver_path.strip():
        return 2, "certificate missing executed_solver_path"
    if solver_path.strip().lower() in {"not-executed", "not_executed", "unexecuted", "none", "unknown", "skipped", "mock", "stub"}:
        return 1, f"unsupported executed_solver_path: {solver_path!r}"
    card_sha = cert.get("card_sha256")
    mask_sha = cert.get("mask_sha256")
    if not _sha(card_sha) or not _sha(mask_sha):
        return 2, "certificate missing valid card_sha256/mask_sha256"
    if card_sha.lower() == "0" * 64 or mask_sha.lower() == "0" * 64:
        return 1, "unbound all-zero card_sha256/mask_sha256"
    graph = cert.get("HoppingGraphCertificate", cert)
    if not isinstance(graph, dict):
        return 2, "HoppingGraphCertificate must be an object"
    ranks = graph.get("periodic_winding_ranks")
    expected = graph.get("expected_periodic_winding_ranks",
                         graph.get("reference_periodic_winding_ranks"))
    if not isinstance(ranks, list) or not ranks:
        return 1, "certificate missing nonempty periodic_winding_ranks"
    if not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 3 for x in ranks):
        return 1, f"physically invalid periodic_winding_ranks (must be in 0..3): {ranks!r}"
    if expected is not None:
        if not isinstance(expected, list) or not expected or not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 3 for x in expected):
            return 1, f"physically invalid expected_periodic_winding_ranks: {expected!r}"
        if ranks != expected:
            return 1, "periodic winding rank mismatch"
    residual = graph.get("gauged_bloch_null_residual")
    if not _finite(residual) or residual < 0:
        return 2, "certificate missing valid nonnegative gauged_bloch_null_residual"
    if residual >= 1e-12:
        return 1, "gauged Bloch null residual exceeds tolerance"
    axis = graph.get("rank0_axis_residual", graph.get("rank_0_axis_residual",
                     graph.get("rank0_max_residual")))
    if not _finite(axis) or axis < 0:
        return 2, "certificate missing valid nonnegative rank-0 axis residual"
    if axis >= 1e-11:
        return 1, "rank-0 axis residual exceeds tolerance"
    response = graph.get("nonzero_perturbation_response", cert.get("nonzero_perturbation_response"))
    if response is None:
        return 2, "certificate missing perturbation response"
    if not _finite(response):
        return 2, "perturbation response must be a real finite number"
    if abs(response) <= 0:
        return 1, "zero perturbation response"
    unused = cert.get("unused_config_fields")
    if unused is None or isinstance(unused, bool) or not isinstance(unused, int) or unused < 0:
        return 2, "certificate missing valid integer unused_config_fields"
    if unused != 0:
        return 1, "unused configuration fields present"
    return 0, "runtime certificate PASS"


def run_g2(worktree: Path, cert_json: Path | None = None,
           require_runtime_cert: bool = False) -> dict[str, Any]:
    worktree = Path(worktree).resolve()
    script = _gate0_dir(worktree) / "verification" / "gate.py"
    if not script.is_file():
        return _bad("G2", "verification/gate.py is missing")
    try:
        proc = _run_script([script], script.parent)
    except Exception as exc:
        return _bad("G2", f"verification gate execution failed: {exc}")
    details: dict[str, Any] = {"verification_rc": proc.returncode}
    if proc.returncode not in {0, 1, 2}:
        return _bad("G2", "verification gate returned an invalid exit code", **details)
    cert_path = cert_json or os.environ.get("P13_G2_CERT_JSON")
    if cert_path:
        try:
            cert = json.loads(Path(cert_path).read_text(encoding="utf-8"))
        except Exception as exc:
            if proc.returncode == 1:
                details["runtime_certificate"] = f"runtime certificate unreadable: {exc}"
                return _result("G2", 1, "verification gate did not pass", **details)
            return _bad("G2", f"runtime certificate unreadable: {exc}", **details)
        crc, why = _validate_cert(cert)
        details.update(runtime_certificate=why, cert_path=str(cert_path))
        if proc.returncode == 1:
            return _result("G2", 1, "verification gate did not pass", **details)
        if crc:
            return _result("G2", crc, why, **details)
    elif require_runtime_cert:
        if proc.returncode == 1:
            details["runtime_certificate"] = "UNKNOWN (required runtime certificate was not provided)"
            return _result("G2", 1, "verification gate did not pass", **details)
        return _result("G2", 2, "required runtime certificate was not provided", **details)
    else:
        details["runtime_certificate"] = "UNKNOWN (not provided)"
    if proc.returncode:
        return _result("G2", proc.returncode, "verification gate did not pass", **details)
    return _result("G2", 0, "G2 PASS", **details)


_ALLOWED_G3_PRECISIONS = {"fp32", "fp64", "c64", "c128", "c64_filter_c128_rr", "bfp9", "bfp12"}
_ALLOWED_G3_STATUSES = {"PASS", "OK", "VERIFIED", "SKIPPED_MEM_GUARD"}


def _percentile_linear(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolation percentile matching numpy.percentile(..., method='linear')."""
    n = len(sorted_vals)
    if n == 0:
        return math.nan
    if n == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _operation_valid(op: dict[str, Any], env: dict[str, Any] | None = None) -> tuple[int, str]:
    name = op.get("name")
    if not isinstance(name, str) or not name.strip():
        return 1, "operation missing nonempty name/id"
    status = op.get("status")
    if status is not None and str(status).strip().upper() not in _ALLOWED_G3_STATUSES:
        return 1, f"invalid operation status: {status!r}"
    if "device_name" in op:
        op_dev = str(op.get("device_name") or "").strip()
        if not op_dev:
            return 1, "empty operation device_name"
        env_dev = str((env or {}).get("device_name") or "").strip()
        if env_dev and op_dev.lower() != env_dev.lower():
            return 1, f"operation device_name {op_dev!r} contradicts environment device_name {env_dev!r}"
        if op.get("execution_mode") in ("gpu", "gpu_mem_guard") and "cpu" in op_dev.lower():
            return 1, f"GPU operation contradicts device_name {op_dev!r}"

    kernel = op.get("gpu_kernel_ms")
    if kernel != "SKIPPED_MEM_GUARD" and (not _finite(kernel) or kernel < 0):
        return 1, "gpu_kernel_ms must be nonnegative or SKIPPED_MEM_GUARD"
    cpu_baseline = (op.get("cpu_baseline") is True or op.get("declared_cpu_baseline") is True
                    or op.get("baseline") == "cpu" or op.get("execution_mode") == "cpu")
    if op.get("cpu_fallback") is not False and not cpu_baseline:
        return 1, "undeclared CPU fallback"
    for key in ("host_device_transfer_ms", "peak_ram_mb", "peak_vram_mb"):
        if not _finite(op.get(key)) or op[key] < 0:
            return 1, f"{key} must be finite and nonnegative"
    prec = op.get("precision")
    if not isinstance(prec, str) or prec.strip() not in _ALLOWED_G3_PRECISIONS:
        return 1, f"unsupported precision {prec!r}"
    orbitals = op.get("active_physical_orbitals")
    if not isinstance(orbitals, int) or isinstance(orbitals, bool) or orbitals < 20:
        return 1, f"active_physical_orbitals must be an integer >= 20, got {orbitals!r}"
    if "_n4" in name and orbitals < 100:
        return 1, f"active_physical_orbitals={orbitals} implausible for n4 operation {name!r}"
    if "_n10" in name and orbitals < 10000:
        return 1, f"active_physical_orbitals={orbitals} implausible for n10 operation {name!r}"
    if "_n320" in name and orbitals < 1000000:
        return 1, f"active_physical_orbitals={orbitals} implausible for n320 operation {name!r}"

    repeats = op.get("repeats")
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 5:
        return 1, "at least five interleaved repeats are required"

    timings = op.get("paired_timings_ms", op.get("timings_ms"))
    if not isinstance(timings, list) or len(timings) < 2 * repeats:
        return 1, f"paired_timings_ms must contain at least {2 * repeats} raw trial entries"

    phases: list[str] = []
    walls: list[float] = []
    for idx_t, row in enumerate(timings):
        if not isinstance(row, dict):
            return 1, f"paired_timings_ms[{idx_t}] must be an object"
        ph = row.get("phase")
        if ph not in ("cold", "warm"):
            return 1, f"paired_timings_ms[{idx_t}] invalid phase {ph!r}"
        w_ms = row.get("wall_ms")
        if not _finite(w_ms) or float(w_ms) < 0.0:
            return 1, f"paired_timings_ms[{idx_t}] non-finite or negative wall_ms {w_ms!r}"
        phases.append(ph)
        walls.append(float(w_ms))

    if phases.count("cold") < repeats or phases.count("warm") < repeats:
        return 1, "paired_timings_ms must contain at least `repeats` cold and `repeats` warm trials"
    if not all(a != b for a, b in zip(phases, phases[1:])):
        return 1, "paired_timings_ms trials are not alternating cold/warm"

    interleaved = op.get("interleaved", op.get("warm_cold_interleaved", False)) is True
    if not interleaved:
        return 1, "warm/cold repeats are not declared interleaved"

    for key in ("median_ms", "iqr_ms"):
        if not _finite(op.get(key)) or op[key] < 0:
            return 1, f"{key} must be finite and nonnegative"

    s_walls = sorted(walls)
    calc_med = _percentile_linear(s_walls, 50.0)
    calc_iqr = _percentile_linear(s_walls, 75.0) - _percentile_linear(s_walls, 25.0)
    if abs(float(op["median_ms"]) - calc_med) > max(1e-3, 1e-5 * max(1.0, abs(calc_med))):
        return 1, f"median_ms={op['median_ms']} does not reconcile with raw trials median={calc_med:.6f}"
    if abs(float(op["iqr_ms"]) - calc_iqr) > max(1e-3, 1e-5 * max(1.0, abs(calc_iqr))):
        return 1, f"iqr_ms={op['iqr_ms']} does not reconcile with raw trials IQR={calc_iqr:.6f}"
    return 0, "operation PASS"


def run_g3(worktree: Path, telemetry_json: Path | None = None) -> dict[str, Any]:
    del worktree
    path = telemetry_json or os.environ.get("P13_G3_TELEMETRY_JSON")
    if not path:
        return _bad("G3", "hardware telemetry was not provided")
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        return _bad("G3", f"telemetry JSON unreadable: {exc}")
    if not isinstance(doc, dict):
        return _result("G3", 1, "G3 BLOCK: telemetry root must be a manifest object")

    manifest_errors: list[str] = []
    if not isinstance(doc.get("schema_version"), str) or not doc["schema_version"].strip():
        manifest_errors.append("missing schema_version")
    if not isinstance(doc.get("mode"), str) or not doc["mode"].strip():
        manifest_errors.append("missing mode")
    git_head = doc.get("git_head")
    if not isinstance(git_head, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", git_head.strip()):
        manifest_errors.append(f"invalid git_head manifest SHA: {git_head!r}")
    if not _sha(doc.get("preregistration_sha256")):
        manifest_errors.append("missing valid preregistration_sha256")
    env = doc.get("environment")
    if not isinstance(env, dict) or not isinstance(env.get("device_name"), str) or not env["device_name"].strip():
        manifest_errors.append("missing valid environment manifest")
    elif not isinstance(env.get("gpu_available"), bool):
        manifest_errors.append("environment missing boolean gpu_available")

    operations = doc.get("operations")
    if isinstance(operations, dict):
        operations = [dict(value, name=name) if isinstance(value, dict) else value
                      for name, value in operations.items()]
    if not isinstance(operations, list) or len(operations) < 2:
        manifest_errors.append("telemetry must contain at least two benchmark operations")
    if manifest_errors:
        return _result("G3", 1, "G3 BLOCK: telemetry manifest invalid", failures=manifest_errors)

    failures = []
    seen_names: set[str] = set()
    has_gpu_op = False
    for index, op in enumerate(operations):
        if not isinstance(op, dict):
            return _bad("G3", f"operation {index} is not an object")
        op_name = op.get("name")
        if isinstance(op_name, str) and op_name.strip():
            if op_name.strip() in seen_names:
                failures.append({"operation": op_name, "reason": f"duplicate operation name {op_name!r}"})
            seen_names.add(op_name.strip())
        if op.get("execution_mode") == "gpu":
            has_gpu_op = True
        rc, why = _operation_valid(op, env=env)
        if rc:
            failures.append({"operation": op.get("name", index), "reason": why})

    if has_gpu_op and (env.get("gpu_available") is not True or "cpu-only" in str(env.get("device_name", "")).lower()):
        failures.append({"operation": "<manifest>", "reason": "GPU operations contradict CPU-only environment"})

    if failures:
        return _result("G3", 1, "G3 BLOCK: telemetry validation failed", failures=failures)
    return _result("G3", 0, "G3 PASS", operations=len(operations))


def _synthetic_broken_bundle(path: Path) -> None:
    """A tiny v2.3-shaped bundle whose hashes pass but predicates fail."""
    path.mkdir(parents=True, exist_ok=True)
    cases = {
        1: {"sweep_series": {"fet_pristine": {"g_sheet_uS_per_sq": [1.0, 2.0]}}},
        2: {"sweep_series": {"regime_cryopeak_sc100": {"seed_peaks_K": [200.0] * 32}}},
        3: {"geometry_audit": {"non_overlapping": False}, "sweep_series": {
            "structure_quality_sweep": {"ordered_cryo_6K": {
                "i_rad_per_ps": [0.1, 0.2, 1.0, (1.0 / math.e - ((193.17 - 100.0) / 200.0) * 0.2) / (1.0 - (193.17 - 100.0) / 200.0), 0.2, 0.1],
                "t_ps": [0.0, 100.0, 200.0, 300.0, 500.0, 600.0]}},
            "superabsorption_scaling": [{"n_coh": 1, "mid_ladder_sa_enhancement_x": 1.5}]}},
    }
    hashes = {}
    for index, doc in cases.items():
        raw = json.dumps(doc).encode()
        name = f"case{index}_synthetic.json"
        (path / name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    (path / "synthetic_manifest_sha256.json").write_text(json.dumps({"files": {
        name: {"sha256": digest} for name, digest in hashes.items()}}), encoding="utf-8")


def _synthetic_positive_bundle(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    # The first sub-1/e sample is at t=600; linear interpolation from the
    # preceding sample gives the pinned 193.17 ps decay relative to the peak.
    falling = (1.0 / math.e - ((193.17 - 100.0) / 200.0) * 0.2) / (1.0 - (193.17 - 100.0) / 200.0)
    cases = {
        1: {"sweep_series": {"fet_pristine": {"g_sheet_uS_per_sq": [1.0, 10212.23]}}},
        2: {"sweep_series": {"regime_cryopeak_sc100": {"seed_peaks_K": [235.0] * 32}}},
        3: {"geometry_audit": {"non_overlapping": True}, "sweep_series": {
            "structure_quality_sweep": {"ordered_cryo_6K": {
                "i_rad_per_ps": [0.1, 0.3, 0.7, 1.0, falling, 0.2, 0.1],
                "t_ps": [0.0, 100.0, 200.0, 300.0, 400.0, 600.0, 700.0]}},
            "superabsorption_scaling": [{"n_coh": 1, "mid_ladder_sa_enhancement_x": 1.0}]}},
    }
    hashes = {}
    for index, doc in cases.items():
        raw = json.dumps(doc).encode()
        name = f"case{index}_synthetic.json"
        (path / name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    (path / "synthetic_manifest_sha256.json").write_text(json.dumps({"files": {
        name: {"sha256": digest} for name, digest in hashes.items()}}), encoding="utf-8")


def run_g4(worktree: Path) -> dict[str, Any]:
    worktree = Path(worktree).resolve()
    base = _gate0_dir(worktree)
    verifier = base / "verification" / "gate.py"
    gate0 = base / "gate0" / "gate0.py"
    replay = base / "regression" / "replay.py"
    missing = [str(p) for p in (verifier, gate0, replay) if not p.is_file()]
    if missing:
        return _bad("G4", "required G4 verifier missing: " + ", ".join(missing))
    details: dict[str, Any] = {}
    try:
        for name, script in (("verification", verifier), ("gate0", gate0)):
            proc = _run_script([script], script.parent)
            details[f"{name}_rc"] = proc.returncode
            if proc.returncode != 0:
                rc = 2 if proc.returncode == 2 else 1
                return _result("G4", rc, f"G4 {name} prerequisite failed", **details)

        # H01 strict typed numeric range checks on archived verification/gate0 JSON artifacts
        red_path = base / "verification" / "reduction.json"
        if red_path.is_file():
            for idx_r, row in enumerate(json.loads(red_path.read_text(encoding="utf-8"))):
                res_v = row.get("residual")
                if not _finite(res_v) or float(res_v) < 0.0 or float(res_v) >= 1e-10:
                    return _result("G4", 1, f"H01 BLOCK: invalid reduction.json[{idx_r}].residual={res_v!r}", **details)
                if "full_solve_relative_error" in row:
                    rel_v = row["full_solve_relative_error"]
                    if not _finite(rel_v) or float(rel_v) < 0.0 or float(rel_v) >= 1e-10:
                        return _result("G4", 1, f"H01 BLOCK: invalid reduction.json[{idx_r}].full_solve_relative_error={rel_v!r}", **details)
        for adap_name in ("adaptive0.5.json", "adaptive1.0.json", "challenge/adaptive1.0.json"):
            adap_path = base / "gate0" / adap_name
            if adap_path.is_file():
                for idx_a, row in enumerate(json.loads(adap_path.read_text(encoding="utf-8"))):
                    sd = row.get("solve_defect")
                    if not _finite(sd) or float(sd) < 0.0 or float(sd) >= 1e-9:
                        return _result("G4", 1, f"H01 BLOCK: invalid {adap_name}[{idx_a}].solve_defect={sd!r}", **details)
                    for rc_key in ("inner_rcond", "schur_rcond"):
                        rcv = row.get(rc_key)
                        if not _finite(rcv) or not (1e-12 < float(rcv) <= 1.0):
                            return _result("G4", 1, f"H01 BLOCK: invalid {adap_name}[{idx_a}].{rc_key}={rcv!r}", **details)
        for cnt_name in ("counts0.5.json", "counts1.0.json", "challenge/counts1.0.json"):
            cnt_path = base / "gate0" / cnt_name
            if cnt_path.is_file():
                for idx_c, row in enumerate(json.loads(cnt_path.read_text(encoding="utf-8"))):
                    for rc_key in ("inner_rcond", "schur_rcond"):
                        rcv = row.get(rc_key)
                        if not _finite(rcv) or not (1e-12 < float(rcv) <= 1.0):
                            return _result("G4", 1, f"H01 BLOCK: invalid {cnt_name}[{idx_c}].{rc_key}={rcv!r}", **details)
        historical = HISTORICAL_V23
        details["historical_bundle_present"] = bool(historical.is_dir())
        details["negative_control_source"] = "historical_v23" if historical.is_dir() else "synthetic_v23_shaped"
        with tempfile.TemporaryDirectory(prefix="p13-g4-") as tmp:
            temp = Path(tmp)
            negative = historical if historical.is_dir() else temp / "broken"
            if negative == temp / "broken":
                _synthetic_broken_bundle(negative)
            positive = temp / "positive"
            _synthetic_positive_bundle(positive)
            for name, bundle, expected in (("negative_control", negative, 1), ("positive_control", positive, 0)):
                proc = _run_script([replay, bundle], replay.parent)
                details[f"{name}_rc"] = proc.returncode
                if proc.returncode == 2:
                    return _result("G4", 2, f"G4 {name} replay incomplete", **details)
                if proc.returncode != expected:
                    return _result("G4", 1, f"G4 {name} verifier returned {proc.returncode}, expected {expected}", **details)
                try:
                    output = _json_tail(proc.stdout)
                    counts = {state: sum(row.get("state") == state for row in output["results"])
                              for state in ("BLOCK", "PASS")}
                except Exception as exc:
                    return _bad("G4", f"cannot parse {name} replay output: {exc}", **details)
                details[f"{name}_counts"] = counts
                if name == "negative_control" and counts != {"BLOCK": 4, "PASS": 2}:
                    return _result("G4", 1, "negative-control canary count is not 4 BLOCK / 2 PASS", **details)
                if name == "positive_control" and counts != {"BLOCK": 0, "PASS": 6}:
                    return _result("G4", 1, "positive-control canary did not pass all six predicates", **details)
    except Exception as exc:
        return _bad("G4", f"G4 execution failed: {exc}", **details)
    return _result("G4", 0, "G4 PASS: historical negative and positive canaries verified", **details)


def _claims_documents(worktree: Path, explicit: Path | None) -> list[Path]:
    if explicit:
        return [Path(explicit)] if Path(explicit).is_file() else []
    paths = [worktree / "claims.yaml", worktree / "paper" / "scipost_codebases" / "claims.yaml"]
    return [p for p in paths if p.is_file()]


def _claim_rows(doc: Any) -> list[dict[str, Any]]:
    if isinstance(doc, list):
        return [x for x in doc if isinstance(x, dict)]
    if isinstance(doc, dict):
        for key in ("claims", "records", "items"):
            if isinstance(doc.get(key), list):
                return [x for x in doc[key] if isinstance(x, dict)]
            if isinstance(doc.get(key), dict):
                return [dict(v, id=k) if isinstance(v, dict) else v for k, v in doc[key].items()]
        if any(k in doc for k in ("claim_type", "claim_id", "id")):
            return [doc]
    return []


def _strip_tex_comments(text: str) -> str:
    """Remove TeX comment bodies starting at unescaped `%` so commented macros never satisfy G5/G6."""
    cleaned = []
    for line in text.splitlines():
        cleaned.append(re.sub(r"(?<!\\)%.*$", "", line))
    return "\n".join(cleaned)


def run_g5(worktree: Path, claims_yaml: Path | None = None) -> dict[str, Any]:
    worktree = Path(worktree).resolve()
    paths = _claims_documents(worktree, claims_yaml)
    if not paths:
        return _bad("G5", "claims.yaml was not provided or found")
    try:
        import yaml
        rows: list[dict[str, Any]] = []
        for path in paths:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            current = _claim_rows(doc)
            if not current:
                return _bad("G5", f"no claim records found in {path}")
            rows.extend(current)
    except Exception as exc:
        return _bad("G5", f"claims YAML unreadable: {exc}")
    required = ("claim_type", "observable", "units", "normalization", "card_sha256",
                "code_sha", "data_sha256", "comparator")
    verdicts = ("arithmetic", "convergence", "published_experiment",
                "external_simulator", "causal_interpretation")
    errors = []
    registered = set()
    for row in rows:
        cid = row.get("id", row.get("claim_id", row.get("macro_id")))
        if not isinstance(cid, str) or not cid.strip():
            errors.append("claim missing id/claim_id")
        else:
            cid = cid.strip()
            if cid in registered:
                errors.append(f"duplicate claim id: {cid}")
            registered.add(cid)
        missing = [key for key in required if key not in row or row[key] in (None, "", [], {})]
        if missing:
            errors.append(f"{cid or '<unnamed>'}: missing {', '.join(missing)}")
        if not row.get("producer") or not row.get("reviewer") or row.get("producer") == row.get("reviewer"):
            errors.append(f"{cid or '<unnamed>'}: producer and reviewer must be distinct")
        top_state = row.get("status", row.get("state"))
        if top_state is not None and str(top_state).upper() != "PASS":
            errors.append(f"{cid or '<unnamed>'}: claim status {str(top_state).upper()}")
        for verdict in verdicts:
            value = row.get(verdict)
            if not isinstance(value, dict):
                value = {"status": value}
            state = str(value.get("status", value.get("verdict", ""))).upper()
            if state != "PASS":
                errors.append(f"{cid or '<unnamed>'}: {verdict} verdict {state or 'MISSING'}")
        if not _sha(row.get("card_sha256")) or not _sha(row.get("data_sha256")):
            errors.append(f"{cid or '<unnamed>'}: card/data hashes must be SHA-256 digests")

    # V06 strict typed schema, live SHA-256, JSON pointer, derived-ratio & displayed-value verification
    macro_script = worktree / "scripts" / "build_claims_macros.py"
    if macro_script.is_file():
        try:
            import importlib.util
            spec_m = importlib.util.spec_from_file_location("_p13_v06_macro_validator", macro_script)
            assert spec_m is not None and spec_m.loader is not None
            mod_m = importlib.util.module_from_spec(spec_m)
            spec_m.loader.exec_module(mod_m)
            if hasattr(mod_m, "validate_claim_rows"):
                # Only run disk-backed validation when rows carry data_path (real release claims.yaml)
                if any("data_path" in r or "raw_value" in r for r in rows):
                    mod_m.validate_claim_rows(worktree, rows)
        except Exception as exc:
            errors.append(f"V06 semantic/data validation failed: {exc}")

    tex_files = sorted(set(worktree.rglob("*.tex")))
    used: set[str] = set()
    pattern = re.compile(r"\\claimVal(?:\[[^\]]*\])?\{([^}]+)\}")
    for path in tex_files:
        text_no_comments = _strip_tex_comments(path.read_text(encoding="utf-8", errors="replace"))
        for macro in pattern.findall(text_no_comments):
            used.add(macro.strip())
            if macro.strip() not in registered:
                errors.append(f"{path.relative_to(worktree)}: unregistered macro {macro.strip()}")
    for cid in sorted(registered - used):
        errors.append(f"registered claim {cid} has no LaTeX macro invocation")
    if errors:
        return _result("G5", 1, "G5 BLOCK: claim ledger validation failed", errors=errors)
    return _result("G5", 0, "G5 PASS", claims=len(rows), macros=len(used), tex_files=len(tex_files))


def _changed_manuscript(worktree: Path) -> tuple[bool, str | None]:
    if not _is_own_git_root(worktree):
        return False, "worktree is an exported release snapshot without standalone git tags"
    tag = _git(worktree, "rev-parse", "--verify", "refs/tags/v1.0.0^{commit}")
    if tag.returncode:
        return False, "v1.0.0 tag unavailable; cannot establish manuscript scope"
    diff = _git(worktree, "diff", "--name-only", "v1.0.0..HEAD", "--", "paper")
    if diff.returncode:
        return False, f"cannot inspect manuscript diff: {diff.stderr.strip()}"
    changed = [p for p in diff.stdout.splitlines() if Path(p).suffix.lower() in {".tex", ".bib"}]
    return bool(changed), None


def _normalise_doi(value: str) -> str:
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip(),
                  flags=re.I).rstrip(".").lower()


def _bib_entries(text: str) -> list[tuple[str, dict[str, str]]]:
    entries = []
    for match in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        if match.group(1).lower() in {"comment", "preamble", "string"}:
            continue
        start = match.end()
        depth, end = 1, start
        while end < len(text) and depth:
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
            end += 1
        body = text[start:end - 1]
        fields: dict[str, str] = {}
        i, n = 0, len(body)
        while i < n:
            while i < n and body[i] in " \t\r\n,":
                i += 1
            if i >= n:
                break
            m = re.match(r"([\w-]+)\s*=\s*", body[i:])
            if not m:
                while i < n and body[i] != ",":
                    i += 1
                continue
            key = m.group(1).lower()
            i += m.end()
            if i >= n:
                break
            if body[i] == "{":
                d, vstart = 1, i + 1
                i += 1
                while i < n and d:
                    if body[i] == "{":
                        d += 1
                    elif body[i] == "}":
                        d -= 1
                    i += 1
                value = body[vstart:i - 1].strip()
            elif body[i] == '"':
                vstart = i + 1
                i += 1
                while i < n and not (body[i] == '"' and body[i - 1] != "\\"):
                    i += 1
                value = body[vstart:i].strip()
                if i < n:
                    i += 1
            else:
                vstart = i
                while i < n and body[i] not in ",\r\n}":
                    i += 1
                value = body[vstart:i].strip()
            fields[key] = value
        entries.append((match.group(2).strip(), fields))
    return entries


def _crossref_cache(path: Path | None, required: bool) -> tuple[dict[str, Any] | None, int | None, str | None]:
    if path is None:
        if required:
            return None, 2, "CrossRef verification cache required but absent"
        return None, None, None
    if not path.is_file():
        return None, 2, f"CrossRef cache missing: {path}"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, 2, f"CrossRef cache unreadable: {exc}"
    items = doc.get("items", doc) if isinstance(doc, dict) else doc
    if isinstance(items, list):
        mapping = {}
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("DOI"), str):
                mapping[_normalise_doi(item["DOI"])] = item
        return mapping, None, None
    if isinstance(items, dict):
        return {_normalise_doi(str(k)): v for k, v in items.items()}, None, None
    return None, 2, "CrossRef cache has an unsupported shape"


def run_g6(worktree: Path, manuscript_scope: str = "auto",
           require_manuscript: bool = False,
           crossref_cache: Path | None = None,
           require_crossref_cache: bool = False) -> dict[str, Any]:
    worktree = Path(worktree).resolve()
    has_claims = bool(_claims_documents(worktree, None))
    in_scope, scope_error = _changed_manuscript(worktree)
    if manuscript_scope == "auto" and not has_claims and not in_scope and not require_manuscript:
        return _bad("G6", "manuscript lock not in slice scope", scope_detail=scope_error)
    tex_files = sorted((worktree / "paper").rglob("*.tex"))
    bib_files = sorted((worktree / "paper").rglob("*.bib"))
    if not tex_files and not bib_files:
        return _bad("G6", "manuscript is active but no .tex/.bib files were found")
    cache, crc, why = _crossref_cache(crossref_cache, require_crossref_cache)
    if crc:
        return _result("G6", crc, why)
    errors = []
    dois = []
    doi_pattern = re.compile(r"^10\.\d{4,9}/\S+$", re.I)
    for path in bib_files:
        bib_raw = path.read_text(encoding="utf-8", errors="replace")
        # Track entry types to require DOIs on @article entries
        entry_types = {m.group(2).strip(): m.group(1).lower() for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", bib_raw)}
        for key, fields in _bib_entries(bib_raw):
            raw = fields.get("doi", "").strip()
            if not raw:
                if entry_types.get(key) == "article":
                    errors.append(f"{path.name}:{key}: @article citation missing required DOI")
                continue
            doi = _normalise_doi(raw)
            dois.append(doi)
            if not doi_pattern.fullmatch(doi):
                errors.append(f"{path.name}:{key}: malformed DOI {raw}")
            elif cache is not None and doi not in cache:
                errors.append(f"{path.name}:{key}: DOI absent from CrossRef cache")
            elif cache is not None and isinstance(cache[doi], dict):
                entry = cache[doi]
                raw_expected_title = entry.get("title", "")
                if isinstance(raw_expected_title, list):
                    raw_expected_title = raw_expected_title[0] if raw_expected_title else ""
                expected_title = str(raw_expected_title).strip()
                actual_title = fields.get("title", "").strip()
                if expected_title and actual_title and _normalise_doi(expected_title) != _normalise_doi(actual_title):
                    # CrossRef titles frequently carry TeX braces; compare conservatively.
                    clean = lambda s: re.sub(r"[{}\\]", "", s).strip().lower()
                    if clean(expected_title) != clean(actual_title):
                        errors.append(f"{path.name}:{key}: title differs from CrossRef cache")
                expected_year = entry.get("year", entry.get("published", {}).get("date-parts", [[None]])[0][0]
                                         if isinstance(entry.get("published"), dict) else None)
                actual_year = fields.get("year", "").strip()
                if expected_year not in (None, "") and actual_year:
                    expected_years = re.findall(r"\d{4}", str(expected_year))
                    actual_years = re.findall(r"\d{4}", actual_year)
                    if not expected_years or not actual_years or expected_years[0] != actual_years[0]:
                        errors.append(f"{path.name}:{key}: year differs from CrossRef cache")
    if cache is not None:
        bib_doi_set = set(dois)
        missing_cached_dois = sorted(set(cache.keys()) - bib_doi_set)
        if missing_cached_dois:
            errors.append(
                f"CrossRef cache DOIs missing from references.bib ({len(missing_cached_dois)}): {missing_cached_dois[:3]}"
            )

    figure_pattern = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
    figures = 0
    seen_figure_hashes: dict[str, str] = {}
    for tex in tex_files:
        text_lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.read_text(encoding="utf-8", errors="replace").splitlines()]
        text = "\n".join(text_lines)
        for target in figure_pattern.findall(text):
            target = target.strip()
            figures += 1
            candidate = (tex.parent / target).resolve()
            if not candidate.is_relative_to(worktree):
                errors.append(f"{tex.relative_to(worktree)}: figure escapes worktree: {target}")
                continue
            options = [candidate]
            if not candidate.suffix:
                options += [Path(str(candidate) + ext) for ext in (".pdf", ".png", ".jpg", ".jpeg", ".eps")]
            resolved_figs = [p for p in options if p.is_file()]
            if not resolved_figs:
                errors.append(f"{tex.relative_to(worktree)}: missing figure {target}")
                continue
            fig_path = resolved_figs[0]
            fig_bytes = fig_path.read_bytes()
            if len(fig_bytes) < 64:
                errors.append(f"{tex.relative_to(worktree)}: figure file too small / empty: {target}")
                continue
            if fig_path.suffix.lower() == ".pdf":
                if not fig_bytes.startswith(b"%PDF-"):
                    errors.append(f"{tex.relative_to(worktree)}: invalid PDF header in {target}")
                    continue
                try:
                    import pypdf
                    reader = pypdf.PdfReader(str(fig_path))
                    if len(reader.pages) < 1:
                        errors.append(f"{tex.relative_to(worktree)}: empty PDF pages in {target}")
                        continue
                except ImportError:
                    info_proc = subprocess.run(["pdfinfo", str(fig_path)], capture_output=True, text=True, check=False)
                    m_pages = re.search(r"^Pages:\s*(\d+)\s*$", info_proc.stdout, flags=re.MULTILINE)
                    if info_proc.returncode != 0 or m_pages is None or b"%%EOF" not in fig_bytes[-2048:]:
                        errors.append(
                            f"{tex.relative_to(worktree)}: corrupt PDF {target}: {info_proc.stderr.strip() or 'pdfinfo failed'}"
                        )
                        continue
                    if int(m_pages.group(1)) < 1:
                        errors.append(f"{tex.relative_to(worktree)}: empty PDF pages in {target}")
                        continue
                except Exception as exc:
                    errors.append(f"{tex.relative_to(worktree)}: corrupt PDF {target}: {exc}")
                    continue
            fig_sha = hashlib.sha256(fig_bytes).hexdigest()
            if fig_sha in seen_figure_hashes and seen_figure_hashes[fig_sha] != str(fig_path):
                errors.append(
                    f"{tex.relative_to(worktree)}: duplicate/swapped figure bytes for {target} (identical to {seen_figure_hashes[fig_sha]})"
                )
            seen_figure_hashes[fig_sha] = str(fig_path)

            stem = Path(target).stem
            m_fig = re.match(r"^(fig\d+)_", stem)
            expected_gen = (worktree / "scripts" / f"gen_{m_fig.group(1)}.py") if m_fig else None
            if expected_gen is not None and expected_gen.is_file():
                if stem not in expected_gen.read_text(encoding="utf-8", errors="replace"):
                    errors.append(f"{tex.relative_to(worktree)}: generator {expected_gen.name} does not emit {stem}")
            else:
                gen_paths = sorted(set((worktree / "scripts").rglob("*.py")) | set((worktree / "benchmarks").rglob("*.py")))
                if not any(stem in p.read_text(encoding="utf-8", errors="replace") for p in gen_paths):
                    errors.append(f"{tex.relative_to(worktree)}: no generator reference for {target}")
    if figures == 0:
        errors.append("manuscript contains zero \\includegraphics figure commands")
    if errors:
        return _result("G6", 1, "G6 BLOCK: manuscript parity validation failed", errors=errors)
    return _result("G6", 0, "G6 PASS", dois=len(dois), figures=figures,
                   bib_files=len(bib_files), crossref_checked=cache is not None)


def run_gate(name: str, worktree: Path, **kwargs: Any) -> dict[str, Any]:
    functions = {"gate0": run_gate0, "G1": run_g1, "G2": run_g2, "G3": run_g3,
                 "G4": run_g4, "G5": run_g5, "G6": run_g6}
    if name not in functions:
        raise ValueError(f"unknown gate {name}")
    return functions[name](Path(worktree).resolve(), **kwargs)


def run_all(worktree: Path, **kwargs: Any) -> tuple[dict[str, Any], int]:
    options: dict[str, list[str]] = {
        "gate0": ["contract_json", "canonical_sha256_check"], "G1": ["scan_full_history"], "G2": ["cert_json", "require_runtime_cert"],
        "G3": ["telemetry_json"], "G4": [], "G5": ["claims_yaml"],
        "G6": ["manuscript_scope", "require_manuscript", "crossref_cache", "require_crossref_cache"],
    }
    profile = str(kwargs.get("profile") or "auto").strip().lower()
    if profile not in {"auto", "developer", "manuscript", "release"}:
        raise ValueError(f"unsupported gate profile: {profile!r}")
    effective_profile = profile
    if effective_profile == "auto":
        if (
            kwargs.get("require_manuscript")
            or kwargs.get("require_crossref_cache")
            or kwargs.get("manuscript_scope") == "force"
            or kwargs.get("require_runtime_cert")
            or os.environ.get("P13_REQUIRE_ALL_GATES_ZERO") == "1"
        ):
            effective_profile = "release"
        else:
            effective_profile = "developer"

    wt_resolved = Path(worktree).resolve()
    resolved_kwargs = dict(kwargs)
    if resolved_kwargs.get("telemetry_json") is None:
        default_tele = wt_resolved / "benchmarks/results/core_solvers/g3_telemetry.json"
        if default_tele.is_file():
            resolved_kwargs["telemetry_json"] = default_tele
    if resolved_kwargs.get("crossref_cache") is None:
        default_xref = wt_resolved / "paper/scipost_codebases/crossref_cache.json"
        if default_xref.is_file():
            resolved_kwargs["crossref_cache"] = default_xref

    reports = {}
    for name in GATES:
        selected = {key: resolved_kwargs[key] for key in options[name] if resolved_kwargs.get(key) is not None}
        try:
            reports[name] = run_gate(name, wt_resolved, **selected)
        except Exception as exc:
            reports[name] = _bad(name, f"unexpected gate failure: {exc}")
    rc = 0
    if any(report["rc"] == 1 for report in reports.values()):
        rc = 1
    elif effective_profile in {"release", "manuscript"} and any(
            report["rc"] == 2 for report in reports.values()):
        rc = 2
    elif any(reports[name]["rc"] == 2 for name in MANDATORY):
        rc = 2
    elif os.environ.get("P13_REQUIRE_ALL_GATES_ZERO") == "1" and any(
            report["rc"] == 2 for report in reports.values()):
        rc = 2
    return {"status": STATUS[rc], "rc": rc, "profile": effective_profile,
            "worktree": str(Path(worktree).resolve()), "gates": reports}, rc


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent), text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", required=True, type=Path)
    parser.add_argument("--gate", required=True, choices=(*GATES, "all"))
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--contract-json", type=Path)
    parser.add_argument("--canonical-sha256-check", action="store_true")
    parser.add_argument("--cert-json", type=Path)
    parser.add_argument("--require-runtime-cert", action="store_true")
    parser.add_argument("--telemetry-json", type=Path)
    parser.add_argument("--claims-yaml", type=Path)
    parser.add_argument("--scan-full-history", action="store_true")
    parser.add_argument("--manuscript-scope", choices=("auto", "force"), default="auto")
    parser.add_argument("--require-manuscript", action="store_true")
    parser.add_argument("--crossref-cache-json", type=Path)
    parser.add_argument("--require-crossref-cache", action="store_true")
    parser.add_argument("--profile", choices=("auto", "developer", "manuscript", "release"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    common = {"contract_json": args.contract_json, "canonical_sha256_check": args.canonical_sha256_check,
              "scan_full_history": args.scan_full_history,
              "cert_json": args.cert_json, "require_runtime_cert": args.require_runtime_cert,
              "telemetry_json": args.telemetry_json, "claims_yaml": args.claims_yaml,
              "manuscript_scope": args.manuscript_scope,
              "require_manuscript": args.require_manuscript,
              "crossref_cache": args.crossref_cache_json,
              "require_crossref_cache": args.require_crossref_cache,
              "profile": args.profile}
    if args.gate == "all":
        payload, rc = run_all(args.worktree, **common)
    else:
        keys = {"gate0": ("contract_json", "canonical_sha256_check"), "G1": ("scan_full_history",),
                "G2": ("cert_json", "require_runtime_cert"), "G3": ("telemetry_json",),
                "G4": (), "G5": ("claims_yaml",),
                "G6": ("manuscript_scope", "require_manuscript", "crossref_cache", "require_crossref_cache")}[args.gate]
        payload = run_gate(args.gate, args.worktree, **{k: common[k] for k in keys if common[k] is not None})
        rc = payload["rc"]
    if args.json_out:
        _write_json_atomic(args.json_out, payload)
    print(json.dumps(payload, indent=2, allow_nan=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
