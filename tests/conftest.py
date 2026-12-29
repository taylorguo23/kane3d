"""Run against one source tree, or the installed wheel when requested."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pytest

# Select the tested cuFFT route before CuPy can read its configuration.
# Windows CuPy 14.3 + nvmath 1.1 can terminate a long mixed FFT suite with
# a native invalid-handle error. Do not override an explicit test choice.
if sys.platform == "win32":
    os.environ.setdefault("CUPY_ACCELERATORS", "cub")

_SRC = Path(__file__).resolve().parents[1] / "src"
if os.environ.get("KANE3D_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(_SRC))
else:
    import kane3d

    if Path(kane3d.__file__).resolve().is_relative_to(_SRC.resolve()):
        raise pytest.UsageError("Installed-wheel tests resolved to the source tree")


@pytest.fixture
def legacy_tb_gui(monkeypatch):
    """Always check frozen outputs and optionally repeat the live comparison."""
    from legacy_reference import Reference

    requested = os.environ.get("KANE3D_TB_GUI_DIR")
    if requested is not None:
        path = Path(requested).expanduser()
        if not requested.strip() or not path.is_dir():
            pytest.fail("KANE3D_TB_GUI_DIR must point to the optional legacy reference")
        monkeypatch.syspath_prepend(str(path))
    reference = Reference(live=requested is not None)
    try:
        yield reference
    finally:
        reference.archive.close()
