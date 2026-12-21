"""Manuscript v1.0.0 Claims Lock & Provenance Verification Suite."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "scipost_codebases"
FIG_DIR = PAPER / "figures"
CROSSREF_CACHE = PAPER / "crossref_cache.json"
MAIN_PDF = PAPER / "main.pdf"

# The public GitHub code repo ships the manuscript .tex sources but not the
# rendered build artifacts (figures/, crossref_cache.json, main.pdf).
requires_manuscript_figures = pytest.mark.skipif(
    not FIG_DIR.is_dir(),
    reason="Manuscript figures (paper/scipost_codebases/figures) are not bundled in the public code repo",
)
requires_crossref_cache = pytest.mark.skipif(
    not CROSSREF_CACHE.is_file(),
    reason="Manuscript crossref cache (paper/scipost_codebases/crossref_cache.json) is not bundled in the public code repo",
)
requires_main_pdf = pytest.mark.skipif(
    not MAIN_PDF.is_file(),
    reason="Compiled manuscript PDF (paper/scipost_codebases/main.pdf) is not bundled in the public code repo",
)

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_claims_macros
import lint_manuscript_vs_json
import verify_release_gates


EXPECTED_CORE_FIG_STEMS = [
    "fig1_neck_connectivity_and_gate0",
    "fig2_kalesaki_parity_and_honeycomb",
    "fig3_kavrik_holdout_ldos",
    "fig4_solver_pareto_and_multiscale_t0",
]

ALLOWED_EXTRA_FIG_STEMS = {
    "fig5_atomistic_quality_ablations",
    "fig6_mesoscopic_quality_phase_maps",
    "fig7_literature_envelope_audit",
}

LOCKED_HOLDOUT_SHA256 = "15c48d0644e52564d1fb0486b0595c3e83ff690e4edf9e1dadfed1fdd67a9737"
LOCKED_PREREG_SHA256 = "f70c785013b0d39ff2dd688a43ee81b08761c1403afc3a66e95ab95ecec5bd75"


def _discover_manuscript_tex_files() -> list[Path]:
    """Dynamically discover manuscript .tex files (main.tex + sec*.tex) in natural order."""
    return sorted(
        (
            p for p in PAPER.glob("*.tex")
            if p.name == "main.tex" or p.name.startswith("sec")
        ),
        key=lambda p: (0 if p.name == "main.tex" else 1, [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]),
    )


def test_immutable_preregistration_and_holdout_untouched() -> None:
    holdout = ROOT / "benchmarks" / "results" / "core_solvers" / "kavrik_2022_holdout.json"
    prereg = ROOT / "tests" / "fixtures" / "kavrik_2022_preregistration.yaml"
    assert hashlib.sha256(holdout.read_bytes()).hexdigest() == LOCKED_HOLDOUT_SHA256
    assert hashlib.sha256(prereg.read_bytes()).hexdigest() == LOCKED_PREREG_SHA256


def test_claims_yaml_sha256_parity_and_macro_bijection(tmp_path: Path) -> None:
    claims_doc = yaml.safe_load((ROOT / "claims.yaml").read_text(encoding="utf-8"))
    assert claims_doc.get("schema_version") == "claims.v1.0.0"
    assert str(claims_doc.get("manuscript_version")) == "1.0.0"

    macros_tex = PAPER / "claims_macros.tex"
    before = macros_tex.read_text(encoding="utf-8")
    temp_macros = tmp_path / "claims_macros.tex"
    report = build_claims_macros.verify_and_build(ROOT, out_tex=temp_macros)
    after = temp_macros.read_text(encoding="utf-8")
    assert before == after, "claims_macros.tex was out of sync with claims.yaml"
    assert report["claims_verified"] == 56

    g5 = verify_release_gates.run_g5(ROOT, ROOT / "claims.yaml")
    assert g5["rc"] == 0, f"G5 failed: {g5}"
    assert g5["status"] == "PASS"
    assert g5["details"]["claims"] == g5["details"].get("macros", g5["details"]["claims"])


@requires_manuscript_figures
def test_figure_generators_one_to_one_mapping_and_no_stale_figures() -> None:
    required_core_files = {
        f"{stem}.{ext}"
        for stem in EXPECTED_CORE_FIG_STEMS
        for ext in ("pdf", "png")
    }
    actual_files = {p.name for p in FIG_DIR.iterdir() if p.is_file()}
    assert required_core_files.issubset(actual_files)
    assert not (FIG_DIR / "fig6_loop3_anchors.pdf").exists()
    assert not (FIG_DIR / "fig6_loop3_anchors.png").exists()
    for fname in actual_files - required_core_files:
        p = Path(fname)
        assert p.suffix in {".pdf", ".png"} and p.stem in ALLOWED_EXTRA_FIG_STEMS, (
            f"Unexpected figure file in {FIG_DIR}: {fname}"
        )

    for idx, stem in enumerate(EXPECTED_CORE_FIG_STEMS, start=1):
        gen_script = ROOT / "scripts" / f"gen_fig{idx}.py"
        assert gen_script.is_file(), f"Missing {gen_script}"
        src = gen_script.read_text(encoding="utf-8")
        assert stem in src, f"{gen_script.name} must reference {stem}"


@requires_crossref_cache
def test_crossref_cache_completeness_and_g6_compliance() -> None:
    cache_path = PAPER / "crossref_cache.json"
    assert cache_path.is_file()
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(cache) >= 80
    for req_doi in (
        "10.1038/s41467-022-33955-w",
        "10.1103/physrevb.88.115431",
        "10.1103/physrevx.4.011010",
        "10.1088/2053-1583/2/3/034008",
        "10.1103/physrevb.71.245321",
        "10.1103/revmodphys.78.275",
        "10.1098/rsos.191809",
    ):
        assert req_doi in cache, f"Missing canonical DOI {req_doi} in crossref_cache.json"

    g6 = verify_release_gates.run_g6(
        ROOT,
        manuscript_scope="force",
        require_manuscript=True,
        crossref_cache=cache_path,
        require_crossref_cache=True,
    )
    assert g6["rc"] == 0, f"G6 failed: {g6}"
    assert g6["status"] == "PASS"


@requires_manuscript_figures
def test_zero_forbidden_strings_and_quarantine_note_present() -> None:
    rep = lint_manuscript_vs_json.run_lint(ROOT / "benchmarks" / "results" / "core_solvers")
    assert rep["passed"] is True, f"Manuscript linter failed: {rep}"
    assert rep["forbidden_hits"] == []
    assert rep["embargo_hits"] == []

    manuscript_tex = _discover_manuscript_tex_files()
    assert len(manuscript_tex) >= 2, f"Expected main.tex + sec*.tex, found {manuscript_tex}"
    combined_tex = "\n".join(p.read_text(encoding="utf-8") for p in manuscript_tex)
    assert "fake_int8_keating_vff" not in combined_tex
    assert not re.search(r"int8[\\}\s_-]+(?:Keating\s+)?VFF", combined_tex, re.I)
    assert ("read-only" in combined_tex.lower() or "quarantine" in combined_tex.lower())
    assert "PRUNED\\_FAILED\\_BREAKEVEN" in combined_tex
    assert "SKIPPED\\_MEM\\_GUARD" in combined_tex


@requires_main_pdf
def test_main_pdf_pypdf_readability_rendered_claims_and_zero_embargo() -> None:
    pypdf = pytest.importorskip("pypdf")
    pdf_path = MAIN_PDF
    assert pdf_path.is_file() and pdf_path.stat().st_size > 200_000
    reader = pypdf.PdfReader(str(pdf_path))
    assert len(reader.pages) >= 18

    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "??" not in full_text, "Unresolved macro, reference, or citation in main.pdf"
    assert "1.0.0" in full_text
    assert "106,660" in full_text
    assert "1.1096" in full_text
    assert "1.0977" in full_text
    assert "59.42" in full_text
    assert "140.94" in full_text
    assert "PRUNED_FAILED_BREAKEVEN" in full_text

    g1 = verify_release_gates.run_g1(ROOT, scan_full_history=True)
    assert g1["rc"] == 0, f"G1 embargo scan failed: {g1}"
    assert g1["status"] == "PASS"
