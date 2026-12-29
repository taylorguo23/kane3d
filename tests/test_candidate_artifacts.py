"""Cross-check source and release metadata, portable names and report integrity."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def verify(monkeypatch):
    scripts = ROOT/"scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("verify_candidate",scripts/"verify_candidate.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def test_candidate_source_matches_citation_and_module(verify):
    from kane3d import __version__
    version,targets = verify.project(ROOT)
    assert version==__version__
    rules = targets["sdist"]["include"]
    assert len(rules)==len(set(rules))
    assert all(any(ROOT.glob(k.lstrip("/"))) for k in rules)


def test_stale_citation_fails(verify,tmp_path):
    for name in ("CITATION.cff",".zenodo.json","README.md","pyproject.toml","src/kane3d/__init__.py"):
        (tmp_path/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ROOT/name,tmp_path/name)
    p = tmp_path/".zenodo.json"
    j = json.loads(p.read_text(encoding="utf8"))
    j["version"]="0.0.0"
    p.write_text(json.dumps(j),encoding="utf8")
    with pytest.raises(ValueError,match="Version mismatch"):
        verify.project(tmp_path)


@pytest.mark.parametrize("invalid",["../other","/abs","D:/lib","src\\x","env/.git/config","a//b",
                                    "a/./b","pkg/__pycache__/mod.pyc","a/../../out"])
def test_only_canonical_archive_names(verify,invalid):
    with pytest.raises(ValueError):
        verify.safe_name(invalid)
    assert verify.safe_name("src/kane3d/__init__.py")=="src/kane3d/__init__.py"


def test_reconcile_complete_reports(verify,tmp_path):
    def make(name,items):
        labels = "".join(f'<testcase classname="test_a" name="{k}" time="0.1">{v}</testcase>'
                         for k,v in items)
        p = tmp_path/(name+".xml")
        p.write_text(f'<testsuite tests="{len(items)}" time="1" errors="0" '
                     f'failures="{labels.count("<failure")}" skipped="{labels.count("<skipped")}">'
                     f'{labels}</testsuite>',encoding="utf8")
        return p
    a = make("one",[("a",""),("b","<skipped/>")])
    b = make("two",[("a","<skipped/>"),("b","")])
    fail = make("fail",[("a","<failure/>"),("b","")])
    short = make("short",[("b","")])
    assert verify.check_reports([a,b],2)["covered"]==2
    for files in ([a],[a,short],[a,b,fail]):
        with pytest.raises(ValueError):
            verify.check_reports(files,2)


def test_candidate_notebook_has_a_specific_archive(verify,tmp_path):
    nb = json.loads((ROOT/verify.NOTEBOOK).read_text(encoding="utf8"))
    p = tmp_path/verify.NOTEBOOK
    p.parent.mkdir()
    p.write_text(json.dumps(nb),encoding="utf8")
    with pytest.raises(ValueError):
        verify.verify_notebook(tmp_path, Path("kane3d-0.0.0.whl"),"0"*64)


@pytest.mark.parametrize("flags,code", [([], 2), (["--quiet"], 2), (["--allow-archived-v24"], 0)])
def test_withdrawn_claims_never_certified(flags, code, tmp_path):
    script = ROOT / "scripts/verify_neoai_discovery_predicates.py"
    run = subprocess.run([sys.executable, script, *flags], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == code and "VERIFIED" not in run.stdout
    for name in ("Q4", "Q5", "A2"):
        assert f"{name}: SUPERSEDED_RETRACTED_V26" in run.stdout


def test_archived_tools_exit_cleanly(tmp_path):
    for runner, name in ((sys.executable, "lint_manuscript_vs_json.py"), ("sh", "verify_release_v21.sh")):
        if not shutil.which(runner):
            continue
        run = subprocess.run([runner, (ROOT / "scripts" / name).as_posix()], cwd=tmp_path, capture_output=True, text=True)
        assert run.returncode == 2 and "ARCHIVED" in run.stderr and "Traceback" not in run.stderr


def test_strict_release_checksums(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from verify_kane3d import write_sha256sums
    names = ("members.json", "result.json", "tests.xml")
    for name in names:
        (tmp_path / name).write_text(name)
    write_sha256sums(tmp_path, names)
    manifest = tmp_path / "SHA256SUMS.txt"
    assert len(manifest.read_bytes().splitlines()) == len(names)
    if shutil.which("sha256sum") and sys.platform.startswith("linux"):
        run = subprocess.run(["sha256sum", "--check", "--strict", manifest.name], cwd=tmp_path,
                             text=True, capture_output=True)
        assert run.returncode == 0 and not run.stderr


def test_studio_version_and_assets_match_source():
    from kane3d import __version__
    from kane3d.web.studio_server import PEER_COMPARISON_TOOLS
    assert PEER_COMPARISON_TOOLS[0]["name"] == f"kane3d v{__version__}"
    dist = ROOT / "src/kane3d/web/studio_dist"
    scripts = list((dist / "assets").glob("index-*.js"))
    assert len(scripts) == 1 and scripts[0].name in (dist / "index.html").read_text(encoding="utf8")
    import re
    bundle = scripts[0].read_text(encoding="utf8")
    assert re.search(r'"version-badge",children:\["v",[\w$]+\.version\]', bundle)
    if (ROOT / "studio").is_dir():
        assert json.loads((ROOT / "studio/package.json").read_text(encoding="utf8"))["version"] == __version__.replace("rc", "-rc.")
        assert 'v{catalog.version}</span>' in (ROOT / "studio/src/App.jsx").read_text(encoding="utf8")
        for image in (ROOT / "studio/public/renders").glob("cqd_render_*.png"):
            assert image.read_bytes() == (dist / "renders" / image.name).read_bytes()


def test_source_archive_rejects_unlisted_files_matching_the_checkout(verify, tmp_path):
    import io
    import tarfile

    version = "2.6.1rc2"
    path = tmp_path / f"kane3d-{version}.tar.gz"
    (tmp_path / "extra.txt").write_bytes(b"unexpected")
    with tarfile.open(path, "w:gz") as z:
        for name, data in (("PKG-INFO", f"Name: kane3d\nVersion: {version}\n".encode()),
                           ("extra.txt", b"unexpected")):
            item = tarfile.TarInfo(f"kane3d-{version}/{name}")
            item.size = len(data)
            z.addfile(item, io.BytesIO(data))
    with pytest.raises(ValueError, match="Unexpected source files"):
        verify.verify_sdist(path, verify.file_hash(path), version, {"sdist": {"include": []}}, tmp_path)
