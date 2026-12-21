#!/usr/bin/env python3
r"""Verify claims.yaml against live SHA-256 artifacts, typed physics schemas,
derived ratios, canonical display values, and material cards on disk,
and generate paper/scipost_codebases/claims_macros.tex defining \claimVal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kane3d.hamiltonians.materials_library import ALL_MATERIAL_CARDS
from kane3d.schema.crystal_contract import compute_material_card_sha256

ALLOWED_UNITS_BY_TYPE: dict[str, set[str]] = {
    "benchmark_crossover": {"k-points"},
    "benchmark_ratio": {"x", "dimensionless"},
    "benchmark_timing": {"s", "ms"},
    "certification_count": {"roots", "dimensionless"},
    "cost_ledger": {"s", "ms"},
    "dimension": {"spin-orbitals", "orbitals", "atoms"},
    "experimental_holdout": {"eV", "meV"},
    "falsifiable_discrepancy": {"eV", "meV"},
    "geometry": {"nm", "A"},
    "graph_topology": {"atoms", "bonds", "rank", "dimensionless"},
    "memory_accounting": {"x", "MB", "MiB", "GB", "GiB"},
    "negative_control": {"meV", "eV", "roots"},
    "numerical": {"%", "eV", "meV", "dimensionless"},
    "operator_parity": {"dimensionless", "meV", "eV"},
    "safety_invariant": {"%", "dimensionless"},
    "symmetry_invariant": {"eV", "meV", "dimensionless"},
    "uncertainty": {"eV", "meV"},
}

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SYNTHETIC_ROLE_TOKENS = ("synthetic", "dummy", "mock", "placeholder", "fake", "test-only")


def _resolve_json_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            raise KeyError(f"Cannot traverse {part!r} on {type(cur).__name__}")
    return cur


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_displayed_value_matches_raw(cid: str, val_str: str, raw_val: float) -> None:
    """Verify displayed string `val_str` represents `raw_val` within displayed rounding precision."""
    s = str(val_str).strip()
    if not s:
        raise ValueError(f"{cid}: empty displayed value")
    # Handle ratio-style integer counts like "78/78"
    if "/" in s:
        parts = [p.strip().replace(",", "") for p in s.split("/")]
        if len(parts) != 2 or not all(re.fullmatch(r"[+-]?\d+", p) for p in parts):
            raise ValueError(f"{cid}: malformed ratio display value {s!r}")
        num, den = int(parts[0]), int(parts[1])
        if abs(float(num) - raw_val) > 1e-9 or num != den:
            raise ValueError(f"{cid}: displayed ratio {s!r} disagrees with raw_value={raw_val}")
        return

    s_clean = s.replace(",", "").replace(" ", "")
    try:
        parsed = float(s_clean)
    except ValueError as exc:
        raise ValueError(f"{cid}: displayed value {s!r} is not a canonical numeric literal") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{cid}: non-finite displayed value {s!r}")

    # Determine half-ULP tolerance from displayed significant/decimal digits
    m_sci = re.fullmatch(r"[+-]?(\d+)(?:\.(\d+))?[eE]([+-]?\d+)", s_clean)
    if m_sci:
        dec = len(m_sci.group(2) or "")
        exp = int(m_sci.group(3))
        tol = 0.500001 * (10.0 ** (exp - dec)) + 1e-15 * max(1.0, abs(raw_val))
    elif "." in s_clean:
        dec = len(s_clean.split(".", 1)[1])
        tol = 0.500001 * (10.0 ** (-dec)) + 1e-12 * max(1.0, abs(raw_val))
    else:
        # Integer display: must match integer raw_value closely (within rounding 0.5)
        tol = 0.500001 + 1e-12 * max(1.0, abs(raw_val))

    if abs(parsed - raw_val) > tol:
        raise ValueError(
            f"{cid}: displayed value {s!r} (parsed={parsed}) drifts from raw_value={raw_val} (tol={tol:.3e})"
        )


def _check_semantic_entity_and_provenance(cid: str, row: dict[str, Any]) -> None:
    """Enforce typed units, normalization, entity path consistency, and provenance fields."""
    ctype = str(row.get("claim_type") or "").strip()
    units = str(row.get("units") or "").strip()
    norm = str(row.get("normalization") or "").strip()
    if ctype not in ALLOWED_UNITS_BY_TYPE:
        raise ValueError(f"{cid}: unknown claim_type {ctype!r}")
    if units not in ALLOWED_UNITS_BY_TYPE[ctype]:
        raise ValueError(f"{cid}: invalid units {units!r} for claim_type {ctype!r}")
    if not norm or "kg" in norm.lower().split():
        raise ValueError(f"{cid}: invalid normalization {norm!r}")

    code_sha = str(row.get("code_sha") or "").strip()
    if not _GIT_SHA_RE.fullmatch(code_sha) or code_sha.lower() == "0" * 40:
        raise ValueError(f"{cid}: code_sha must be a bound 40-char hex commit SHA, got {code_sha!r}")

    producer = str(row.get("producer") or "").strip()
    reviewer = str(row.get("reviewer") or "").strip()
    if not producer or not reviewer or producer == reviewer:
        raise ValueError(f"{cid}: producer and reviewer must be nonempty and distinct")
    for role_name, role_val in (("producer", producer), ("reviewer", reviewer)):
        low = role_val.lower()
        if any(tok in low for tok in _SYNTHETIC_ROLE_TOKENS):
            raise ValueError(f"{cid}: unbound synthetic {role_name} {role_val!r}")

    # Entity consistency check (prevents e.g. redirecting isolated/neck-off claim to neck_on path)
    obs = str(row.get("observable") or "").lower()
    jpath = str(row.get("data_json_path") or "").lower()
    cid_low = cid.lower()
    if ("_off_" in cid_low or "neck-off" in obs or "isolated" in obs) and "neck_on" in jpath:
        raise ValueError(f"{cid}: entity mismatch (isolated/neck-off claim redirected to neck_on path {jpath!r})")
    if ("_on_" in cid_low or "neck-on" in obs or "bridged" in obs) and "neck_off" in jpath:
        raise ValueError(f"{cid}: entity mismatch (bridged/neck-on claim redirected to neck_off path {jpath!r})")


def validate_claim_rows(worktree: Path, rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Validate all claims in `rows` against live artifacts on disk; return list of (cid, val_str)."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("claims.yaml contains no claims")

    card_digest_cache = {
        cid: compute_material_card_sha256(card)
        for cid, card in ALL_MATERIAL_CARDS.items()
    }
    file_digest_cache: dict[str, str] = {}
    json_cache: dict[str, Any] = {}
    seen_ids: set[str] = set()
    verified_pairs: list[tuple[str, str]] = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each claim entry must be a mapping")
        cid = str(row.get("id") or "").strip()
        if not cid or cid in seen_ids:
            raise ValueError(f"Duplicate or empty claim id: {cid!r}")
        seen_ids.add(cid)

        _check_semantic_entity_and_provenance(cid, row)

        card_id = row.get("card_id")
        card_sha = row.get("card_sha256")
        if not isinstance(card_sha, str) or not _SHA256_RE.fullmatch(card_sha) or card_sha.lower() == "0" * 64:
            raise ValueError(f"{cid}: invalid card_sha256 {card_sha!r}")
        if card_id:
            if card_id not in card_digest_cache:
                raise KeyError(f"{cid}: unknown card_id {card_id!r}")
            actual_card_sha = card_digest_cache[card_id]
            if actual_card_sha != card_sha.lower():
                raise ValueError(
                    f"{cid}: card_sha256 mismatch for {card_id}: "
                    f"expected {actual_card_sha}, got {card_sha}"
                )

        data_rel = row.get("data_path")
        if not isinstance(data_rel, str) or not data_rel.strip():
            raise ValueError(f"{cid}: missing data_path")
        data_file = (worktree / data_rel).resolve()
        if not data_file.is_relative_to(worktree.resolve()):
            raise ValueError(f"{cid}: data_path escapes worktree: {data_rel!r}")
        if not data_file.is_file():
            raise FileNotFoundError(f"{cid}: missing artifact {data_rel}")
        if data_rel not in file_digest_cache:
            file_digest_cache[data_rel] = hashlib.sha256(data_file.read_bytes()).hexdigest()
        actual_data_sha = file_digest_cache[data_rel]
        data_sha = row.get("data_sha256")
        if not isinstance(data_sha, str) or actual_data_sha != data_sha.lower():
            raise ValueError(
                f"{cid}: data_sha256 mismatch for {data_rel}: "
                f"expected {actual_data_sha}, got {data_sha}"
            )

        raw_val = row.get("raw_value")
        if not _is_finite_number(raw_val):
            raise ValueError(f"{cid}: raw_value must be a finite numeric scalar, got {raw_val!r}")
        raw_val_f = float(raw_val)

        scale_raw = row.get("raw_json_scale", 1.0)
        if not _is_finite_number(scale_raw) or float(scale_raw) <= 0.0:
            raise ValueError(f"{cid}: raw_json_scale must be finite and positive, got {scale_raw!r}")
        scale = float(scale_raw)

        jpath = row.get("data_json_path")
        if data_file.suffix == ".json":
            if not isinstance(jpath, str) or not jpath.strip():
                raise ValueError(f"{cid}: missing required data_json_path for JSON artifact {data_rel}")
            if data_rel not in json_cache:
                json_cache[data_rel] = json.loads(data_file.read_text(encoding="utf-8"))
            doc_json = json_cache[data_rel]
            extracted = _resolve_json_path(doc_json, jpath)
            if not _is_finite_number(extracted):
                raise ValueError(f"{cid}: JSON path {jpath!r} resolved to non-numeric value {extracted!r}")
            if cid.endswith("_speedup_x"):
                # Recompute derived speedup ratio directly from checked operations in the same artifact
                ops = doc_json.get("operations", [])
                cpu_op = next((o for o in ops if o.get("name") == "matrix_free_chebfd_ofrr_cpu_n4"), None)
                gpu_op = next((o for o in ops if o.get("name") == "matrix_free_chebfd_ofrr_gpu_n4"), None)
                if cpu_op is None or gpu_op is None:
                    raise ValueError(f"{cid}: cannot locate paired CPU/GPU ChebFD operations to verify speedup")
                cpu_ms = float(cpu_op["median_ms"])
                gpu_ms = float(gpu_op["median_ms"])
                if not (math.isfinite(cpu_ms) and math.isfinite(gpu_ms) and gpu_ms > 0.0):
                    raise ValueError(f"{cid}: non-finite or zero denominator in speedup verification")
                derived_val = (cpu_ms / gpu_ms) * scale
                if abs(derived_val - raw_val_f) > 1e-6 * max(1.0, abs(derived_val)):
                    raise ValueError(
                        f"{cid}: derived speedup raw_value={raw_val_f} != cpu/gpu={derived_val}"
                    )
            else:
                scaled_val = float(extracted) * scale
                if abs(scaled_val - raw_val_f) > 1e-12 * max(1.0, abs(scaled_val)):
                    raise ValueError(
                        f"{cid}: raw_value {raw_val_f} != JSON {jpath}*{scale}={scaled_val}"
                    )

        val_str = str(row.get("value", ""))
        _check_displayed_value_matches_raw(cid, val_str, raw_val_f)
        verified_pairs.append((cid, val_str))

    return verified_pairs


def verify_and_build(worktree: Path = ROOT, out_tex: Path | None = None) -> dict[str, Any]:
    claims_path = worktree / "claims.yaml"
    doc = yaml.safe_load(claims_path.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and "schema_version" in doc:
        sv = str(doc.get("schema_version") or "").strip()
        mv = str(doc.get("manuscript_version") or "").strip()
        if sv != "claims.v1.0.0":
            raise ValueError(f"Unsupported claims.yaml schema_version {sv!r}; expected 'claims.v1.0.0'")
        if mv != "1.0.0":
            raise ValueError(f"Unsupported claims.yaml manuscript_version {mv!r}; expected '1.0.0'")
    rows = doc["claims"] if isinstance(doc, dict) and "claims" in doc else doc
    verified_pairs = validate_claim_rows(worktree, rows)

    lines = [
        "% Auto-generated by scripts/build_claims_macros.py from root claims.yaml.",
        "% Do not edit manually; re-run scripts/build_claims_macros.py.",
        r"\makeatletter",
        r"\newcommand{\claimVal}[2][]{%",
        r"  \@ifundefined{kaneClaim@#2}{\textbf{??#2??}}{\csname kaneClaim@#2\endcsname}%",
        r"}",
    ]
    for cid, val_str in verified_pairs:
        lines.append(rf"\expandafter\def\csname kaneClaim@{cid}\endcsname{{{val_str}}}")
    lines.append(r"\makeatother")
    lines.append("")
    target_tex = out_tex if out_tex is not None else (worktree / "paper" / "scipost_codebases" / "claims_macros.tex")
    target_tex.parent.mkdir(parents=True, exist_ok=True)
    target_tex.write_text("\n".join(lines), encoding="utf-8")
    return {"claims_verified": len(verified_pairs), "macros_tex": str(target_tex)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=None, help="Optional output .tex path (default: paper/scipost_codebases/claims_macros.tex).")
    args = parser.parse_args()
    report = verify_and_build(args.worktree.resolve(), out_tex=args.out.resolve() if args.out else None)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
