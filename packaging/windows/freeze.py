"""Freeze the installed, verified Kane3D release wheel for Windows x64."""
from pathlib import Path
import hashlib
import re
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
WHEEL_SHA256 = "bb7726361b907e1d54f177c30318bba6d42a841b42acd0010cb68eaba91caf96"


def freeze(wheel, out):
    import kane3d

    package = Path(kane3d.__file__).resolve().parent
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != WHEEL_SHA256:
        raise ValueError("Expected the pinned Kane3D 2.6.1rc4 wheel.")
    with zipfile.ZipFile(wheel) as z:
        for entry in z.namelist():
            if not entry.startswith("kane3d/"):
                continue
            if (package.parent / entry).read_bytes() != z.read(entry):
                raise ValueError("Install the exact supplied wheel before freezing.")
    if (out / "dist").exists():
        raise FileExistsError("Choose a fresh build directory.")
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-B", HERE / "make_icon.py"], cwd=out, check=True)
    args = [
        sys.executable, "-B", "-m", "PyInstaller", "--onedir", "--windowed", "--noupx",
        "--name", "Kane3D", "--icon", "icon.ico", "--hidden-import", "scipy.linalg",
        "--collect-data", "kane3d", "--version-file", HERE / "version.txt",
    ]
    for package_name in ("pydoc_data.topics", "pytest", "scipy.tests", "numpy.tests", "matplotlib",
                         "jax", "streamlit", "cupy", "plotly"):
        args.extend(["--exclude-module", package_name])
    subprocess.run([*args, HERE / "launcher.py"], cwd=out, check=True)
    app = out / "dist/Kane3D"
    index = app / "_internal/kane3d/web/studio_dist/index.html"
    # Preserve the exact installed solver. The offline web view uses the
    # system-font fallback already provided by the bundled stylesheet.
    text = re.sub(r'<link\s+[^>]*?href="https://fonts[.][^"]+"[^>]*>', "",
                  index.read_text("utf8"))
    index.write_text(text, encoding="utf8", newline="\n")
    if "https://" in text or "http://" in text:
        raise RuntimeError("Unexpected remote reference in Studio.")
    return app


if __name__ == "__main__":
    freeze(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve())
