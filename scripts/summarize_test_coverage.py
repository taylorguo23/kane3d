"""Reconcile collected pytest IDs and skips across the release test reports."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def read(path):
    root = ET.parse(path).getroot()
    cases = {}
    for tc in root.iter("testcase"):
        name = tc.attrib["classname"] + "::" + tc.attrib["name"]
        if name in cases:
            raise ValueError("Repeated test ID " + name)
        code = next((tag for tag in ("error", "failure", "skipped") if tc.find(tag) is not None), "passed")
        item = {"outcome": code, "seconds": float(tc.attrib["time"])}
        if code != "passed":
            item["reason"] = tc.find(code).attrib.get("message", "")[:300]
        cases[name] = item
    if not cases:
        raise ValueError("Empty test report")
    suites = list(root.iter("testsuite"))
    keys = {"tests": None, "errors": "error", "failures": "failure", "skipped": "skipped"}
    totals = {k: sum(int(s.attrib[k]) for s in suites) for k in keys}
    for k, outcome in keys.items():
        if totals[k] != sum(outcome is None or item["outcome"] == outcome for item in cases.values()):
            raise ValueError("Inconsistent JUnit counts")
    totals.update(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  passed=sum(v["outcome"] == "passed" for v in cases.values()),
                  seconds=sum(float(s.attrib["time"]) for s in suites))
    return cases, totals


def coverage(files):
    all_cases, reports = {}, {}
    for path in files:
        if path.stem in reports:
            raise ValueError("Need unique report names")
        rows, reports[path.stem] = read(path)
        for name, item in rows.items():
            all_cases.setdefault(name, {})[path.stem] = item
    gaps = sorted(name for name, results in all_cases.items()
                  if "passed" not in {r["outcome"] for r in results.values()})
    bad = sorted(name for name, results in all_cases.items()
                 if {r["outcome"] for r in results.values()} & {"error", "failure"})
    primary = files[0].stem
    extra = sorted(name for name, results in all_cases.items() if primary not in results)
    return dict(passed=not (gaps or bad), distinct=len(all_cases), covered=len(all_cases)-len(gaps),
                reports=reports, uncovered=gaps, any_errors=bad, absent_from_first_report=extra,
                by_test={key:all_cases[key] for key in sorted(all_cases)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("reports", nargs="+", type=Path)
    args = p.parse_args()
    summary = coverage(args.reports)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print({k:v for k,v in summary.items() if k!="by_test"})
    if not summary["passed"]:
        raise SystemExit(2)
