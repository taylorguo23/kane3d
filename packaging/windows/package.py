"""Build the per-user setup and exercise its actual payload without installing it."""
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import build

HERE = Path(__file__).resolve().parent
NAME = "Kane3D-Studio-2.6.1rc4-Setup.exe"


def notices(destination, modules):
    destination.mkdir(exist_ok=True)
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", destination / "Python.txt")
    for path in (Path(sys.base_prefix) / "tcl").glob("*/license.terms"):
        shutil.copyfile(path, destination / (path.parent.name + ".txt"))
    for path in (Path(sys.base_prefix) / "tcl").glob("libt*9*.zip"):
        with zipfile.ZipFile(path) as archive:
            for name in ("tcl", "tk"):
                member = name + "_library/license.terms"
                if member in archive.namelist():
                    (destination / (name + "9.txt")).write_bytes(archive.read(member))
    for pkg in ("numpy", "scipy", "psutil", "PyYAML", "kane3d", "threadpoolctl",
                "pyinstaller", "packaging", "setuptools"):
        dist = metadata.distribution(pkg)
        folder = destination / (pkg + "-" + dist.version)
        count = 0
        for item in dist.files or ():
            if (item.parts[0].endswith(".dist-info") and
                    any(part.lower().startswith(("license", "copying", "notice"))
                        for part in item.parts[1:])):
                folder.mkdir(exist_ok=True)
                count += 1
                shutil.copyfile(dist.locate_file(item), folder / f"{count:02}-{item.name}")
        if count == 0:
            raise RuntimeError(f"Missing notices for {pkg}")
    for name in ("react", "react-dom", "scheduler", "three"):
        info = json.loads((modules / name / "package.json").read_bytes())
        shutil.copyfile(modules / name / "LICENSE", destination / (name + "-" + info["version"] + ".txt"))


def verify_setup(setup):
    with tempfile.TemporaryDirectory(dir=setup.parent, prefix="verify-") as scratch:
        stage = Path(scratch) / "Studio test"
        subprocess.run([setup, "--test-extract", stage], check=True, timeout=180)
        app = stage / "Kane3D.exe"
        if not (stage / "Uninstall.exe").is_file():
            raise RuntimeError("Missing uninstaller")
        report = stage.parent / "checks.json"
        subprocess.run([app, "--self-test", report], cwd=stage, check=True, timeout=180)
        result = json.loads(report.read_bytes())
        result["files"] = sum(p.is_file() for p in stage.rglob("*"))
        result["installed_bytes"] = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
        return result


def package(work, modules, out):
    app = work / "dist/Kane3D"
    notices(app / "Licenses", modules)
    shutil.copyfile(HERE / "User guide.md", app / "User guide.md")
    out.mkdir(exist_ok=True, parents=True)
    setup = out / NAME
    if setup.exists():
        raise FileExistsError(setup)
    with tempfile.TemporaryDirectory(dir=work, prefix="package-") as scratch:
        payload = Path(scratch) / "portable.zip"
        with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(app.rglob("*")):
                if path.is_symlink():
                    raise ValueError(f"Unexpected symlink: {path}")
                if path.is_file():
                    if path.name in {"direct_url.json", "uv_cache.json"}:
                        raise ValueError("Unexpected machine-specific metadata")
                    archive.write(path, path.relative_to(app).as_posix())
        candidate = Path(scratch) / NAME
        build.build(payload, candidate, work / "icon.ico")
        results = verify_setup(candidate)
        # Materialize the setup only after read-only verification and extraction.
        with candidate.open("rb") as src, setup.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    with setup.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    results.update(setup=NAME, setup_sha256=digest, setup_bytes=setup.stat().st_size)
    (out / "verification.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    shutil.copyfile(HERE / "User guide.md", out / "User guide.md")
    (out / "SHA256SUMS.txt").write_text(f"{digest}  {NAME}\n", encoding="ascii", newline="\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    package(*(Path(arg).resolve() for arg in sys.argv[1:]))
