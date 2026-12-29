"""Check the current source tree, pinned archives and optional installation and test reports.

Run with an expected wheel digest obtained independently of this invocation.
The optional report reconciliation does not prove which wheel produced a
report. Retain the execution log with the reports for that chain of evidence.
"""
from __future__ import annotations

import argparse
import ast
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import tomllib
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = "notebooks/kane3d_neoai_anomaly_colab_campaign.ipynb"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def file_pin(path, value):
    require(re.fullmatch("[0-9a-f]{64}", value or "") and file_hash(path)==value,
            "File checksum mismatch for "+path.name)


def safe_name(name):
    posix = PurePosixPath(name)
    require(bool(posix.parts) and not posix.is_absolute() and str(posix)==name
            and not any(x in name for x in ("\\",":","\x00"))
            and not any(s in ("..","__pycache__",".git",".venv",".pytest_cache") for s in posix.parts)
            and posix.suffix.lower() not in (".pyc",".pyo"),"Invalid archive member "+name)
    return name


def module_version(source):
    scope = ast.parse(source)
    return next(ast.literal_eval(stmt.value) for stmt in scope.body
                if isinstance(stmt,ast.Assign) and
                any(isinstance(k,ast.Name) and k.id=="__version__" for k in stmt.targets))


def project(root):
    meta = tomllib.loads((root/"pyproject.toml").read_text(encoding="utf8"))
    version = meta["project"]["version"]
    citation = yaml.safe_load((root/"CITATION.cff").read_text(encoding="utf8"))
    zenodo = json.loads((root/".zenodo.json").read_text(encoding="utf8"))
    require(version==citation["version"]==zenodo["version"]==
            module_version((root/"src/kane3d/__init__.py").read_text(encoding="utf8")),
            "Version mismatch across project, library and citations")
    require(citation["title"]==zenodo["title"] and citation["license"]==zenodo["license"],
            "Citation mismatch")
    require((root/"README.md").read_text(encoding="utf8").splitlines()[0]=="# Kane3D "+version,
            "README version mismatch")
    require(meta["project"]["name"]=="kane3d" and
            meta["project"]["scripts"]["kane3d"]=="kane3d.cli.main:main","Incorrect entry point")
    return version,meta["tool"]["hatch"]["build"]["targets"]


def metadata(raw, version):
    data = BytesParser().parsebytes(raw)
    require(data["Name"].lower()=="kane3d" and data["Version"]==version,"Archive metadata mismatch")


def verify_wheel(wheel, expected, version, targets, root):
    file_pin(wheel,expected)
    require(wheel.name==f"kane3d-{version}-py3-none-any.whl","Wheel name mismatch")
    info = f"kane3d-{version}.dist-info/"
    rec = info+"RECORD"
    with ZipFile(wheel) as z:
        names = [safe_name(name) for name in z.namelist()]
        require(len({n.casefold() for n in names})==len(names),"Ambiguous wheel paths")
        entries = list(csv.reader(io.StringIO(z.read(rec).decode())))
        require({r[0] for r in entries}==set(names) and len(entries)==len(names),
                "Wheel file missing from RECORD")
        for name,hash_row,size in entries:
            if name==rec:
                require(not (hash_row or size),"Invalid RECORD self entry")
                continue
            raw = z.read(name)
            enc = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
            require(hash_row=="sha256="+enc and size==str(len(raw)),"RECORD mismatch for "+name)
        metadata(z.read(info+"METADATA"),version)
        require("kane3d=kane3d.cli.main:main" in z.read(info+"entry_points.txt").decode().replace(" ",""),
                "Console script missing")
        source = {p.relative_to(root/"src").as_posix():p for p in (root/"src/kane3d").rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc",".pyo")}
        source.update({dst:root/src for src,dst in targets["wheel"]["force-include"].items()})
        observed = {n for n in names if not n.startswith(info)}
        require(observed==set(source),"Wheel and source file lists differ "+str(sorted(observed^set(source))[:8]))
        for name,path in source.items():
            require(z.read(name)==path.read_bytes(),"Wheel member differs from "+str(path.relative_to(root)))
    return dict(name=wheel.name,sha256=expected,package_files=len(observed),record_entries=len(entries))


def verify_notebook(root,wheel,expected):
    notebook = json.loads((root/NOTEBOOK).read_text(encoding="utf8"))
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code")
    require(wheel.name in code and ("expected_sha256 = "+repr(expected)) in code and
            "installed_wheel(" in code,"Notebook is not pinned to the supplied wheel")
    require(all(not c.get("outputs") and c.get("execution_count") is None for c in notebook["cells"]),
            "Source notebook contains execution output")
    return dict(path=NOTEBOOK,sha256=file_hash(root/NOTEBOOK))


def verify_sdist(path,expected,version,targets,root):
    file_pin(path,expected)
    prefix = "kane3d-"+version
    require(path.name==prefix+".tar.gz","Source archive name mismatch")
    found = {}
    with tarfile.open(path,"r:gz") as tar:
        for entry in tar:
            require(entry.isfile() and safe_name(entry.name).startswith(prefix+"/"),
                    "Unexpected source archive entry "+entry.name)
            name = safe_name(entry.name[len(prefix)+1:])
            require(name.casefold() not in found,"Duplicate source member")
            found[name.casefold()] = name
            raw = tar.extractfile(entry).read()
            if name=="PKG-INFO":
                metadata(raw,version)
            else:
                src = (root/name).resolve()
                require(src.is_relative_to(root.resolve()) and src.is_file() and raw==src.read_bytes(),
                        "Source archive mismatch for "+name)
    listed = set(found.values())
    require("PKG-INFO" in listed,"No distribution metadata")
    expected_members = {"PKG-INFO"}
    for rule in targets["sdist"]["include"]:
        matches = list(root.glob(rule.lstrip("/")))
        require(matches,"Invalid source include "+rule)
        for p in matches:
            files = [p] if p.is_file() else p.rglob("*")
            for f in files:
                if (f.is_file() and not {".pytest_cache","__pycache__",".ipynb_checkpoints"}.intersection(f.parts)
                        and f.suffix not in (".pyc",".pyo")):
                    name = f.relative_to(root).as_posix()
                    expected_members.add(name)
                    require(name in listed,"Missing source file "+name)
    require(listed == expected_members, "Unexpected source files " + str(sorted(listed - expected_members)))
    return dict(name=path.name,sha256=expected,files=len(listed))


def check_reports(reports, required):
    from summarize_test_coverage import coverage
    require(required is not None and required>0,"Supply --test-count for complete reports")
    verdict = coverage(reports)
    require(verdict["passed"] and verdict["distinct"]==required and
            all(r["tests"]==required for r in verdict["reports"].values()),
            "Incomplete test collection, unresolved skips or test failures")
    return {k:v for k,v in verdict.items() if k!="by_test"}


def run(args):
    version,targets = project(ROOT)
    summary = dict(version=version,wheel=verify_wheel(args.wheel,args.sha256,version,targets,ROOT),
                   notebook=verify_notebook(ROOT,args.wheel,args.sha256),sdist=None,installed=None,coverage=None)
    require(bool(args.sdist)==bool(args.sdist_sha256),"Provide both source archive and SHA-256")
    if args.sdist:
        summary["sdist"] = verify_sdist(args.sdist,args.sdist_sha256,version,targets,ROOT)
    if args.installed:
        from kane3d.discovery.runner.portable import installed_wheel
        info = installed_wheel(args.wheel,args.sha256)
        info.pop("package_path")
        require(info["version"]==version and info["verified_files"]==summary["wheel"]["package_files"],
                "Mismatched installed package")
        summary["installed"] = info
    require(bool(args.reports)==bool(args.test_count),"Pair --reports with --test-count")
    if args.reports:
        summary["coverage"] = check_reports(args.reports,args.test_count)
    summary["verified_requested_checks"] = True
    text = json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)
    if args.out:
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            f.write(text+"\n")
    print(text)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel",type=Path)
    p.add_argument("sha256")
    p.add_argument("--installed",action="store_true")
    p.add_argument("--sdist",type=Path)
    p.add_argument("--sdist-sha256")
    p.add_argument("--reports",type=Path,nargs="+")
    p.add_argument("--test-count",type=int)
    p.add_argument("--out",type=Path)
    try:
        run(p.parse_args())
    except (OSError,ValueError,KeyError,RuntimeError,StopIteration) as ex:
        sys.exit("Candidate verification failed. "+str(ex))
