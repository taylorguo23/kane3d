#!/usr/bin/env python3
r"""Lint the kane3d v1.0.0 SciPost manuscript against verified JSON outputs,
claims.yaml <-> \claimVal{} bijection, figure inventory, and embargo hygiene.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper" / "scipost_codebases"

EMBARGO_PATTERNS = [
    re.compile(r"\b#?G[1-9]\d?[A-D]\b"),
    re.compile(r"\b202[5-9]\s*[-–—]\s*P\s*\d+\b", re.IGNORECASE),
    re.compile(r"\b202[5-9]\s*[-–— ]+\s*NSFC\b", re.IGNORECASE),
    re.compile(r"\bMF[-_ ]?\d{2}\b"),
]

FORBIDDEN_PATTERNS = [
    ("fake_int8_keating_vff", re.compile(r"int8[\\}\s_-]+(?:Keating\s+)?VFF", re.IGNORECASE)),
    ("false_universal_4pct_hgte", re.compile(r"AllanDelerue2012HgTe\}\s*\(\$\\le\s*4\\%\$\)")),
    ("stale_fig6_loop3", re.compile(r"fig6_loop3_anchors")),
]

EXPECTED_CORE_FIGURES = [
    "fig1_neck_connectivity_and_gate0",
    "fig2_kalesaki_parity_and_honeycomb",
    "fig3_kavrik_holdout_ldos",
    "fig4_solver_pareto_and_multiscale_t0",
]

REQUIRED_CORE_SOLVER_JSONS = [
    "connectivity_and_cbr_cpu_verified.json",
    "kavrik_2022_holdout.json",
    "bench_core_solvers_colab_l4.json",
    "g3_telemetry.json",
    "preregistration_lock.json",
    "preregistration_erratum.json",
    "multiscale_3d_defect_breakeven.json",
]


def _private_denylist() -> list[re.Pattern[str]]:
    raw = os.environ.get(
        "P13_EMBARGO_DENYLIST",
        str(Path(__file__).resolve().parents[1] / ".internal" / "embargo_denylist.txt"),
    )
    p = Path(raw)
    if not p.is_file():
        return []
    tokens: list[str] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            tokens.append(s)
            if len(s) >= 3:
                tokens.append(s[::-1])
    return [re.compile(re.escape(tok), re.IGNORECASE) for tok in dict.fromkeys(tokens)]


def _natural_tex_key(p: Path) -> list:
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]


def run_lint(out_dir: Path) -> dict:
    tex_files = sorted(PAPER_DIR.glob("*.tex"), key=_natural_tex_key)
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))

    denylist = EMBARGO_PATTERNS + _private_denylist()
    embargo_hits: list[str] = []
    forbidden_hits: list[str] = []
    cited_keys: set[str] = set()
    defined_labels: set[str] = set()
    used_refs: set[str] = set()
    included_figs: list[str] = []
    used_claims: set[str] = set()

    claim_re = re.compile(r"\\claimVal(?:\[[^\]]*\])?\{([^}]+)\}")

    for tf in tex_files:
        txt = tf.read_text(encoding="utf-8")
        for pat in denylist:
            if pat.search(txt):
                embargo_hits.append(f"{tf.name}:{pat.pattern}")
        if tf.name != "claims_macros.tex":
            for name, fpat in FORBIDDEN_PATTERNS:
                if fpat.search(txt):
                    forbidden_hits.append(f"{tf.name}:{name}")
        for m in re.findall(r"\\cite\{([^}]+)\}", txt):
            for k in m.split(","):
                if k.strip():
                    cited_keys.add(k.strip())
        defined_labels.update(m.strip() for m in re.findall(r"\\label\{([^}]+)\}", txt))
        used_refs.update(m.strip() for m in re.findall(r"\\(?:eq)?ref\{([^}]+)\}", txt))
        for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", txt):
            included_figs.append(Path(fig.strip()).stem)
        used_claims.update(m.strip() for m in claim_re.findall(txt))

    missing_citations = sorted(cited_keys - bib_keys)
    missing_refs = sorted(used_refs - defined_labels)
    missing_fig_files = [
        stem for stem in included_figs
        if not (
            (PAPER_DIR / "figures" / f"{stem}.pdf").is_file()
            or (PAPER_DIR / "figures" / f"{stem}.png").is_file()
        )
    ]
    fig1_to_fig4_order_ok = (included_figs[:4] == EXPECTED_CORE_FIGURES)

    claims_doc = yaml.safe_load((ROOT / "claims.yaml").read_text(encoding="utf-8"))
    reg_claims = {str(c["id"]).strip() for c in claims_doc.get("claims", [])}
    missing_claim_macros = sorted(reg_claims - used_claims)
    unregistered_claim_macros = sorted(used_claims - reg_claims)

    missing_jsons = [f for f in REQUIRED_CORE_SOLVER_JSONS if not (out_dir / f).is_file()]

    passed = (
        not embargo_hits
        and not forbidden_hits
        and not missing_citations
        and not missing_refs
        and not missing_fig_files
        and fig1_to_fig4_order_ok
        and not missing_claim_macros
        and not unregistered_claim_macros
        and not missing_jsons
    )
    return {
        "passed": passed,
        "embargo_hits": embargo_hits,
        "forbidden_hits": forbidden_hits,
        "missing_citations": missing_citations,
        "missing_refs": missing_refs,
        "included_figures": included_figs,
        "missing_fig_files": missing_fig_files,
        "fig1_to_fig4_order_ok": fig1_to_fig4_order_ok,
        "registered_claims_count": len(reg_claims),
        "used_claims_count": len(used_claims),
        "missing_claim_macros": missing_claim_macros,
        "unregistered_claim_macros": unregistered_claim_macros,
        "missing_core_solver_jsons": missing_jsons,
        "missing_v24_jsons": missing_jsons,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outputs-dir", type=Path, default=ROOT / "benchmarks" / "results" / "core_solvers")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    rep = run_lint(args.outputs_dir)
    print(json.dumps(rep, indent=2))
    if args.strict and not rep["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
