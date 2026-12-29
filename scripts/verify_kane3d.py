"""Verify a release against a trusted wheel digest and test the installed modules."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def write_sha256sums(directory, names):
    """Write a sha256sum-compatible manifest over the local verification record."""
    rows = []
    for name in names:
        if not name or name in (".", "..") or any(ch in name for ch in "/\\\r\n"):
            raise ValueError("Expected local report filenames")
        with (directory / name).open("rb") as stream:
            rows.append(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {name}\n")
    temp = directory / "SHA256SUMS.tmp"
    temp.write_text("".join(rows), encoding="utf8", newline="\n")
    temp.replace(directory / "SHA256SUMS.txt")


def verify():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel",type=Path)
    p.add_argument("sha256")
    p.add_argument("--sdist",type=Path)
    p.add_argument("--sdist-sha256")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--invariants",action="store_true")
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    def digest(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()
    if digest(a.wheel) != a.sha256:
        raise SystemExit("Untrusted wheel digest")
    env = {k:v for k,v in os.environ.items() if k != "PYTHONPATH"}
    env.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",KANE3D_TEST_INSTALLED="1",
        PYTHONDONTWRITEBYTECODE="1",CUPY_ACCELERATORS="cub",MPLBACKEND="Agg")
    def run(*args):
        subprocess.run([sys.executable,"-B",*args],cwd=out,env=env,check=True)
    options = []
    if a.sdist:
        if not a.sdist_sha256:
            p.error("Supply --sdist-sha256 with --sdist")
        options = ["--sdist",a.sdist.resolve(),"--sdist-sha256",a.sdist_sha256]
    run(ROOT/"scripts/verify_candidate.py",a.wheel.resolve(),a.sha256,
        "--installed","--out",out/"members.json",*options)
    xml = out/"tests.xml"
    tests = [ROOT/"tests"]
    if a.invariants:
        tests = [ROOT/"tests"/("test_"+name+".py") for name in
                 ("formal_invariants","contact_bound","energy_response","eight_dot_bound","refined_transport","phonon")]
        missing = [t.name for t in tests if not t.is_file()]
        if missing:
            raise SystemExit(f"Missing invariant modules {missing}")
        tests.extend(t for t in (ROOT/"tests").glob("test_phonon*.py") if t not in tests)
    run("-m","pytest","-ra","-p","no:cacheprovider","--junitxml="+str(xml),*tests)
    entries = list(ET.parse(xml).iter("testcase"))
    skipped = [t.get("name") for t in entries if t.find("skipped") is not None]
    passed = len(entries)-len(skipped)
    if passed < (70 if a.invariants else 800):
        raise SystemExit("Incomplete collection")
    result = dict(wheel=a.sha256, members=digest(out/"members.json"), tests=digest(xml),
                  passed=passed,skipped=skipped, collected=len(entries),
                  evidence="partial" if skipped or a.invariants else "complete_on_host",
                  mode="invariants" if a.invariants else "full")
    tmp = out/"result.tmp"
    tmp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    tmp.replace(out/"result.json")
    write_sha256sums(out, ("members.json", "result.json", "tests.xml"))
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    verify()
