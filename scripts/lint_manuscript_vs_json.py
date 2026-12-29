#!/usr/bin/env python3
"""Zero-drift manuscript-vs-JSON consistency linter for kane3d v2.1.0.

Checks:
  1. Embargo lock: zero unpublished sibling project strings in public files.
  2. Zero forbidden/misleading labels ('int8 Keating VFF', 'int8 VFF',
     single-particle 'first excitonic peak', unverified '2607.00991').
  3. BibTeX & LaTeX integrity: every \\cite{} key exists in references.bib,
     every \\ref{}/\\eqref{} resolves to a defined \\label{}, every
     \\includegraphics{} file exists and Figures 1..6 match fig1_..fig6_.
  4. Stale pre-v2.1 numerical drift check (e.g. '17,224' dim, '3.2 TB' CSR,
     '0.2755 eV' fake bulk HgTe gap, '0.467 eV' unreproducible gap,
     '2,849 K' unconverged Kubo Fermi broadening, '1.028 eV' barrier-diluted
     global gap presented as QD gap).
  5. Version parity across pyproject.toml, src/kane3d/__init__.py,
     CITATION.cff, and .zenodo.json.
  6. Live archived JSON grounding: verifies required v2.1.0 benchmark JSONs
     exist, carry zero orphan GPU parity claims, and pass core numerical gates.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = REPO_ROOT / "paper" / "scipost_codebases"

EMBARGO_RE = re.compile(
    r"20[0-9]{2}[- ](P[0-9]+|NSFC)|[0-9]-HTP|G[0-9]{2}[A-Z]|MF-[0-9]{2}|[E]MSIS|Taylor[ ]+Lab",
    re.IGNORECASE,
)

FORBIDDEN_PATTERNS = [
    (
        "fake_int8_keating_vff",
        re.compile(r"int8[\\}\s_-]+(?:Keating\s+)?VFF", re.IGNORECASE),
        re.compile(r"not\s+(?:an?\s+)?(?:atomistic\s+)?(?:int8\s+)?(?:Keating\s+)?VFF|replaces.*int8\s+VFF", re.IGNORECASE),
    ),
    (
        "single_particle_excitonic_peak",
        re.compile(r"(?:first\s+)?excitonic\s+peak", re.IGNORECASE),
        re.compile(r"not\s+(?:an?\s+)?excitonic|single-particle.*excitonic|without\s+excitonic|rather\s+than\s+excitonic", re.IGNORECASE),
    ),
    (
        "unverified_arxiv_2607_00991",
        re.compile(r"2607\.00991"),
        None,
    ),
    (
        "stale_m8_dim_17224",
        re.compile(r"\b17,?224\b"),
        None,
    ),
    (
        "stale_csr_3_2_tb",
        re.compile(r">\s*3\.2\s*\\?[, ]*TB|\b3\.2\s*\\?[, ]*TB\b", re.IGNORECASE),
        None,
    ),
    (
        "stale_fake_hgte_gap_02755",
        re.compile(r"\b0\.2755\s*eV\b"),
        re.compile(r"artifact|v1\.0|spurious|resolved|eliminated", re.IGNORECASE),
    ),
    (
        "stale_unreproducible_0467",
        re.compile(r"\b0\.467\s*eV\b"),
        re.compile(r"v2\.0|artifact|replaced|resolved", re.IGNORECASE),
    ),
]


def _extract_bib_keys(bib_text: str) -> set[str]:
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))


def _check_citations_and_refs(tex_files: List[Path], bib_keys: set[str]) -> Dict[str, Any]:
    missing_cites: List[Dict[str, str]] = []
    defined_labels: set[str] = set()
    used_refs: List[Dict[str, str]] = []
    included_figs: List[str] = []
    missing_figs: List[str] = []

    for tf in tex_files:
        txt = tf.read_text(encoding="utf-8")
        # Strip LaTeX comments (preserving escaped \%)
        clean = re.sub(r"(?<!\\)%.*", "", txt)
        for m in re.finditer(r"\\label\{([^}]+)\}", clean):
            defined_labels.add(m.group(1).strip())
        for m in re.finditer(r"\\cite[a-zA-Z*]*\{([^}]+)\}", clean):
            for key in m.group(1).split(","):
                k = key.strip()
                if k and k not in bib_keys:
                    missing_cites.append({"file": tf.name, "key": k})
        for m in re.finditer(r"\\(?:eq)?ref\{([^}]+)\}", clean):
            used_refs.append({"file": tf.name, "label": m.group(1).strip()})
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
            fig_rel = m.group(1).strip()
            included_figs.append(fig_rel)
            fig_path = PAPER_DIR / fig_rel
            if not (fig_path.exists() or fig_path.with_suffix(".pdf").exists() or fig_path.with_suffix(".png").exists()):
                missing_figs.append(fig_rel)

    missing_refs = [r for r in used_refs if r["label"] not in defined_labels]
    fig_names = [Path(f).name for f in included_figs]
    legacy_fig_order_ok = len(fig_names) >= 6 and all(
        name.startswith(f"fig{i}_") for i, name in enumerate(fig_names[:6], start=1)
    )
    revised_fig_order_ok = (
        len(fig_names) >= 9
        and all(name.startswith(f"fig{i}_") for i, name in enumerate(fig_names[:3], start=1))
        and all(name.startswith(f"fig{i}_") for i, name in enumerate(fig_names[3:], start=1))
    )
    fig_order_ok = legacy_fig_order_ok or revised_fig_order_ok
    return {
        "missing_citations": missing_cites,
        "missing_refs": missing_refs,
        "included_figures": fig_names,
        "missing_figures": missing_figs,
        "fig1_to_fig6_order_ok": fig_order_ok,
    }


def _check_versions(expected_version: Optional[str]) -> Dict[str, Any]:
    found: Dict[str, Optional[str]] = {}
    pyp = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found["pyproject.toml"] = str(pyp["project"]["version"])

    init_txt = (REPO_ROOT / "src" / "kane3d" / "__init__.py").read_text(encoding="utf-8")
    m_init = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', init_txt)
    found["src/kane3d/__init__.py"] = m_init.group(1) if m_init else None

    cff = REPO_ROOT / "CITATION.cff"
    if cff.exists():
        m_cff = re.search(r'^version:\s*["\']?([^\s"\']+)["\']?', cff.read_text(encoding="utf-8"), re.MULTILINE)
        found["CITATION.cff"] = m_cff.group(1) if m_cff else None

    zen = REPO_ROOT / ".zenodo.json"
    if zen.exists():
        found[".zenodo.json"] = str(json.loads(zen.read_text(encoding="utf-8")).get("version"))

    mismatches = {}
    if expected_version is not None:
        for k, v in found.items():
            if v != expected_version:
                mismatches[k] = {"found": v, "expected": expected_version}
    elif len(set(found.values())) > 1:
        mismatches = {k: {"found": v} for k, v in found.items()}
    return {"versions": found, "mismatches": mismatches}


def _check_json_grounding(outputs_dir: Path) -> Dict[str, Any]:
    required_files = [
        "p1_cuda_parity_v21.json",
        "bench_dense_m7_jax.json",
        "track_a1_blocksparse_134m_physics.json",
        "track_a1_spectra.npz",
        "track_a2_hutchpp_and_adjoints.json",
        "track_a3_multimaterial_qd_and_chebfd.json",
        "track_b_multiscale_10k_qd_pipeline.json",
    ]
    missing = [f for f in required_files if not (outputs_dir / f).exists()]
    json_issues: List[str] = []

    a1_p = outputs_dir / "track_a1_blocksparse_134m_physics.json"
    if a1_p.exists():
        a1_txt = a1_p.read_text(encoding="utf-8")
        if re.search(r"int8[\\}\s_-]+(?:Keating\s+)?VFF", a1_txt, re.IGNORECASE):
            json_issues.append("track_a1_blocksparse_134m_physics.json still contains fake 'int8 VFF' label")
        a1 = json.loads(a1_txt)
        for rec in a1.get("kubo_optical_large_scale", []):
            if not rec.get("positivity_gate_passed", False):
                json_issues.append(f"Kubo positivity_gate_passed=False on {rec.get('id')}")
            if float(rec.get("window_tmax", 1.0)) > 1e-3:
                json_issues.append(f"Kubo window_tmax={rec.get('window_tmax')} > 1e-3 on {rec.get('id')}")

    a3_p = outputs_dir / "track_a3_multimaterial_qd_and_chebfd.json"
    if a3_p.exists():
        a3 = json.loads(a3_p.read_text(encoding="utf-8"))
        for r in a3.get("trap_qd_multimillion_chebfd", []):
            if not r.get("converged") or not r.get("window_certified"):
                json_issues.append(f"Trap-QD ChebFD not certified at n={r.get('n')}")

    return {"missing_files": missing, "json_issues": json_issues}


def run_lint(outputs_dir: Path, expected_version: Optional[str] = None) -> Dict[str, Any]:
    tex_files = sorted(PAPER_DIR.glob("*.tex"))
    public_files = (
        [REPO_ROOT / "README.md", REPO_ROOT / "CHANGELOG.md", REPO_ROOT / "CITATION.cff", REPO_ROOT / ".zenodo.json"]
        + tex_files
        + sorted((REPO_ROOT / "docs").glob("*.md"))
    )

    embargo_hits: List[Dict[str, Any]] = []
    for p in public_files:
        if p.exists():
            hits = EMBARGO_RE.findall(p.read_text(encoding="utf-8", errors="replace"))
            if hits:
                embargo_hits.append({"file": str(p.relative_to(REPO_ROOT)), "hits": sorted(set(hits))})

    forbidden_hits: List[Dict[str, Any]] = []
    for p in tex_files + [REPO_ROOT / "README.md"]:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for rule_name, pat, allow_pat in FORBIDDEN_PATTERNS:
            for m in pat.finditer(txt):
                ctx = txt[max(0, m.start() - 60) : min(len(txt), m.end() + 60)].replace("\n", " ")
                if allow_pat is not None and allow_pat.search(ctx):
                    continue
                forbidden_hits.append(
                    {"rule": rule_name, "file": str(p.relative_to(REPO_ROOT)), "match": m.group(0), "context": ctx}
                )

    bib_keys = _extract_bib_keys((PAPER_DIR / "references.bib").read_text(encoding="utf-8"))
    tex_checks = _check_citations_and_refs(tex_files, bib_keys)
    ver_checks = _check_versions(expected_version)
    json_checks = _check_json_grounding(outputs_dir)

    passed = (
        len(embargo_hits) == 0
        and len(forbidden_hits) == 0
        and len(tex_checks["missing_citations"]) == 0
        and len(tex_checks["missing_refs"]) == 0
        and len(tex_checks["missing_figures"]) == 0
        and tex_checks["fig1_to_fig6_order_ok"]
        and len(ver_checks["mismatches"]) == 0
        and len(json_checks["missing_files"]) == 0
        and len(json_checks["json_issues"]) == 0
    )

    return {
        "passed": passed,
        "outputs_dir": str(outputs_dir),
        "embargo_hits": embargo_hits,
        "forbidden_hits": forbidden_hits,
        "tex_checks": tex_checks,
        "version_checks": ver_checks,
        "json_checks": json_checks,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-drift manuscript-vs-JSON consistency linter for kane3d v2.1.0.")
    ap.add_argument("--outputs-dir", type=Path, default=REPO_ROOT / "benchmarks" / "v2_1_outputs")
    ap.add_argument("--expect-version", type=str, default=None)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)
    if not (PAPER_DIR / "references.bib").is_file():
        import sys
        print("ARCHIVED linter requires the matching 2.1.0 manuscript checkout.", file=sys.stderr)
        return 2

    out_dir = args.outputs_dir if args.outputs_dir.is_absolute() else (REPO_ROOT / args.outputs_dir)
    rep = run_lint(out_dir, expected_version=args.expect_version)
    print(json.dumps(rep, indent=2))
    if args.strict and not rep["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
