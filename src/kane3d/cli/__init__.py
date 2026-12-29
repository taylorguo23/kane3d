"""Command-line entrypoint package for kane3d."""
from __future__ import annotations

from importlib import import_module

__all__ = ["build_parser", "main"]


def __getattr__(name: str):
    """Avoid preloading the entry module when invoked with python -m."""
    if name not in __all__:
        raise AttributeError(name)
    module = import_module(".main", __name__)
    globals().update({attr: getattr(module, attr) for attr in __all__})
    return globals()[name]
