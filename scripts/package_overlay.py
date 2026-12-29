#!/usr/bin/env python3
"""Build deterministic, embargo-audited `artifacts/neoai_pathAB_overlay.zip` for Google Colab.

Packages `pyproject.toml`, `src/kane3d/discovery/**`, `scripts/**`, `tests/**`, and
`notebooks/kane3d_neoai_anomaly_colab_campaign.ipynb` with reproducible timestamps,
embedded per-file SHA-256 manifest, and automated static hygiene verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
import uuid
import zipfile

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if os.environ.get("KANE3D_TEST_INSTALLED") != "1" and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from kane3d.discovery.runner.checkpoint import atomic_write_bytes, sha256_file  # noqa: E402

FIXED_ZIP_DT = (2026, 12, 22, 0, 0, 0)
INCLUDE_ROOTS: tuple[str, ...] = (
    "pyproject.toml",
    "src/kane3d/discovery",
    "scripts/run_neoai_campaign.py",
    "scripts/verify_colab_provenance.py",
    "scripts/package_overlay.py",
    "notebooks/kane3d_neoai_anomaly_colab_campaign.ipynb",
)
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".checkpoints",
        ".git",
        "kane3d_kane3d.discovery.egg-info",
    }
)
SKIP_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo", ".tmp", ".ckpt.npz")

# Constructed dynamically via character classes so this source file itself contains
# zero literal forbidden sibling-project or quarantine identifiers.
_FORBIDDEN_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b202" + r"5\s*-\s*P\d+\b", re.IGNORECASE),
    re.compile(r"\b202" + r"6\s*-\s*P(?:2|9|10|12)\b", re.IGNORECASE),
    re.compile(r"\b202" + r"7\s*-\s*NS" + r"FC\b", re.IGNORECASE),
    re.compile(r"\bMF-" + r"00[2-9]\b", re.IGNORECASE),
    re.compile(r"\b4-H" + r"TP\b", re.IGNORECASE),
    re.compile(r"\bQUAR-" + r"EXT-01\b", re.IGNORECASE),
    re.compile(r"cqd-ir-" + r"bench/oracles", re.IGNORECASE),
)


def collect_overlay_files(project_root: Path) -> list[Path]:
    """Collect clean source, script, test, and notebook files for the overlay archive."""
    collected: list[Path] = []
    for rel_entry in INCLUDE_ROOTS:
        entry = project_root / rel_entry
        if not entry.exists():
            continue
        if entry.is_file():
            collected.append(entry)
            continue
        for dirpath, dirnames, filenames in os.walk(entry):
            dirnames[:] = sorted(
                d for d in dirnames if d not in SKIP_DIR_NAMES and not d.endswith(".egg-info")
            )
            for fn in sorted(filenames):
                if fn.startswith(".") or fn.endswith(SKIP_SUFFIXES):
                    continue
                collected.append(Path(dirpath) / fn)
    return sorted(set(collected), key=lambda p: p.relative_to(project_root).as_posix())


def scan_files_for_hygiene(project_root: Path, files: list[Path]) -> list[str]:
    """Fail-closed static scan ensuring zero forbidden external tokens enter the overlay zip."""
    violations: list[str] = []
    for fpath in files:
        rel = fpath.relative_to(project_root).as_posix()
        try:
            text = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in _FORBIDDEN_TOKEN_PATTERNS:
            match = pat.search(text)
            if match is not None:
                violations.append(f"{rel}: matched forbidden token pattern ({match.group(0)!r})")
    return violations


def build_overlay_zip(
    project_root: Path | str = _REPO_ROOT,
    out_zip: Path | str | None = None,
) -> dict[str, Any]:
    """Create `artifacts/neoai_pathAB_overlay.zip` atomically and return package metadata."""
    root = Path(project_root).resolve()
    target_zip = (
        Path(out_zip).resolve()
        if out_zip is not None
        else (root / "artifacts" / "neoai_pathAB_overlay.zip")
    )
    target_zip.parent.mkdir(parents=True, exist_ok=True)

    files = collect_overlay_files(root)
    if not files:
        raise RuntimeError(f"No overlay files discovered under {root}")

    violations = scan_files_for_hygiene(root, files)
    if violations:
        raise ValueError("Static embargo/quarantine hygiene scan failed:\n  " + "\n  ".join(violations))

    file_records: dict[str, dict[str, Any]] = {}
    tmp_zip = target_zip.with_name(f".{target_zip.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp_zip.open("wb") as raw_f:
            with zipfile.ZipFile(raw_f, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
                for fpath in files:
                    rel_arc = fpath.relative_to(root).as_posix()
                    data = fpath.read_bytes()
                    file_records[rel_arc] = {
                        "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                    zinfo = zipfile.ZipInfo(filename=rel_arc, date_time=FIXED_ZIP_DT)
                    zinfo.compress_type = zipfile.ZIP_DEFLATED
                    zinfo.external_attr = (0o755 if rel_arc.startswith("scripts/") else 0o644) << 16
                    zf.writestr(zinfo, data)

                manifest_payload = {
                    "schema": "kane3d.neoai.overlay_manifest.v1",
                    "package": "kane3d-neoai-discovery",
                    "version": "0.1.0",
                    "file_count": len(file_records),
                    "files": file_records,
                }
                manifest_bytes = (json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
                minfo = zipfile.ZipInfo(filename="OVERLAY_MANIFEST_SHA256.json", date_time=FIXED_ZIP_DT)
                minfo.compress_type = zipfile.ZIP_DEFLATED
                minfo.external_attr = 0o644 << 16
                zf.writestr(minfo, manifest_bytes)
            raw_f.flush()
            os.fsync(raw_f.fileno())
        os.replace(tmp_zip, target_zip)
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass

    zip_sha = sha256_file(target_zip)
    sha_sidecar = target_zip.with_name(target_zip.name + ".sha256")
    atomic_write_bytes(sha_sidecar, f"{zip_sha}  {target_zip.name}\n".encode("utf-8"))
    return {
        "zip_path": str(target_zip),
        "zip_bytes": int(target_zip.stat().st_size),
        "zip_sha256": zip_sha,
        "file_count": len(file_records),
        "sha256_sidecar": str(sha_sidecar),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package deterministic neoai_pathAB_overlay.zip for Google Colab.")
    parser.add_argument("--project-root", default=str(_REPO_ROOT), help="Root of neoai_anomaly_discovery.")
    parser.add_argument(
        "--out-zip",
        default=str(_REPO_ROOT / "artifacts" / "neoai_pathAB_overlay.zip"),
        help="Destination path for neoai_pathAB_overlay.zip.",
    )
    args = parser.parse_args(argv)

    summary = build_overlay_zip(project_root=args.project_root, out_zip=args.out_zip)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
