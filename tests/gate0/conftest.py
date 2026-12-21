"""Isolate the embedded gate's flat imports and fixture-relative execution."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

GATE0_DIR = Path(__file__).resolve().parent / "gate0"
_GATE0_PATH_PRESENT_AT_IMPORT = str(GATE0_DIR) in sys.path


def _inside_gate0(path) -> bool:
    candidate = Path(str(path)).resolve()
    return candidate == GATE0_DIR or GATE0_DIR in candidate.parents


def _prepend_gate0_path() -> None:
    while str(GATE0_DIR) in sys.path:
        sys.path.remove(str(GATE0_DIR))
    sys.path.insert(0, str(GATE0_DIR))


def _restore_gate0_path() -> None:
    """Undo path changes made for gate0, including pytest's import insertion."""
    while str(GATE0_DIR) in sys.path:
        sys.path.remove(str(GATE0_DIR))
    if _GATE0_PATH_PRESENT_AT_IMPORT:
        sys.path.insert(0, str(GATE0_DIR))


# The pytest package and gate0.py share a name. Keep the package importable
# for test collection while exposing the flat CLI functions its tests import.
_spec = importlib.util.spec_from_file_location("_embedded_gate0_cli", GATE0_DIR / "gate0.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_package = sys.modules.get("gate0")
if _package is not None:
    for _name in ("run", "require", "check", "verdict"):
        setattr(_package, _name, getattr(_module, _name))


@pytest.hookimpl(hookwrapper=True)
def pytest_pycollect_makemodule(module_path, parent):
    """Expose flat gate0 imports only while gate0 test modules are collected."""
    if not _inside_gate0(module_path):
        yield
        return
    _prepend_gate0_path()
    try:
        yield
    finally:
        _restore_gate0_path()


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    _restore_gate0_path()


@pytest.fixture(autouse=True)
def embedded_gate_environment(request):
    """Scope gate0's import path and working directory to its own tests."""
    if not _inside_gate0(request.node.path):
        yield
        return
    original_cwd = Path.cwd()
    _prepend_gate0_path()
    os.chdir(GATE0_DIR)
    try:
        yield
    finally:
        _restore_gate0_path()
        os.chdir(original_cwd)
