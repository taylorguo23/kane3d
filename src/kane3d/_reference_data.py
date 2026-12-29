"""Locate the archived public references used by Studio and the memory model."""
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
REFERENCE_ROOT = _PACKAGE / "_references"
if not REFERENCE_ROOT.is_dir() and _PACKAGE.parent.name == "src":
    # Development checkout or editable install. Use the same public projection.
    REFERENCE_ROOT = _PACKAGE.parent.parent / "benchmarks"
