"""Launch the separately installed public v1 package in a clean interpreter."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

COMMANDS = ("energy-diagram", "predict-superlattice", "audit-literature")

# Start before importing any v2 package. Isolated mode excludes PYTHONPATH,
# user site-packages and the working directory, including a source checkout.
_BOOT = """
import os, runpy, sys
from pathlib import Path
root = Path(sys.argv.pop(1))
shim = sys.argv.pop(1)
if sys.platform == "win32":
    # Spawned workers inherit sys.path but start with an empty module cache.
    sys.path.insert(0, shim)
sys.path.insert(0, str(root))
import kane3d
if (Path(kane3d.__file__).resolve() != root / 'kane3d' / '__init__.py'
        or getattr(kane3d, '__version__', None) != '1.0.0'):
    sys.exit('Expected a separate Kane3D 1.0.0 installation in ' + str(root))
# Only the isolated child's descendants see these paths. A fresh
# sys.executable -m ... otherwise imports the enclosing v2 installation.
paths = [str(root)]
if sys.platform == "win32":
    paths.append(shim)
os.environ["PYTHONPATH"] = os.pathsep.join(paths)
os.environ["PYTHONNOUSERSITE"] = "1"
os.environ["PYTHONSAFEPATH"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
if sys.argv[1] == 'v1':
    sys.argv = sys.argv[2:]
    sys.path.insert(1, str(Path(sys.argv[0]).resolve().parent))
    runpy.run_path(sys.argv[0], run_name='__main__')
else:
    from kane3d.cli.main import main
    sys.exit(main(sys.argv[1:]))
"""


def run(argv):
    """Forward raw arguments, output streams and return status to v1."""
    if argv[0] == "v1" and (len(argv) == 1 or argv[1] in ("-h", "--help")):
        print("usage: kane3d v1 SCRIPT.py [ARG ...]\n       kane3d v1 --run SPEC [--out DIR]\nRun a script or simulation with the separate Kane3D 1.0.0 package.")
        return 0 if len(argv) > 1 else 2
    root = Path(os.environ.get("KANE3D_V1_ROOT", Path(sys.prefix) / "kane3d-v1"))
    if not root.is_absolute() or not (root / "kane3d" / "__init__.py").is_file():
        print("Missing Kane3D 1.0.0. Install it separately under "
              f"{Path(sys.prefix) / 'kane3d-v1'} or set KANE3D_V1_ROOT to the absolute "
              "directory containing its kane3d package. See docs/migration.md.", file=sys.stderr)
        return 2
    if list(argv[:2]) == ["v1", "--run"]:
        argv = ["run", *argv[2:]]
    shim = Path(__file__).resolve().with_name("_v1_windows")
    return subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", _BOOT, str(root.resolve()), str(shim), *argv],
                          check=False).returncode
