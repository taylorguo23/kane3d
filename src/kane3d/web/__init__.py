"""Interactive web workbench (``kane3d ui``) and Three.js Studio backend (``kane3d studio``)."""
from __future__ import annotations

from kane3d.web.app import DEFAULT_WORKBENCH_PARAMS, run_workbench_simulation
from kane3d.web.structure_scene import (
    DEFAULT_MAX_RENDER_ATOMS,
    MAX_RENDER_BONDS,
    PRESET_SYSTEMS,
    SCENE_SCHEMA_VERSION,
    build_parametric_scene,
    parse_uploaded_structure,
    run_fast_preview_simulation,
)
from kane3d.web.studio_server import (
    DEFAULT_STUDIO_DIST,
    MAX_UPLOAD_BYTES,
    PEER_COMPARISON_TOOLS,
    StudioHTTPServer,
    build_studio_catalog,
    create_studio_server,
    serve_studio,
)

__all__ = [
    "DEFAULT_WORKBENCH_PARAMS",
    "run_workbench_simulation",
    "SCENE_SCHEMA_VERSION",
    "DEFAULT_MAX_RENDER_ATOMS",
    "MAX_RENDER_BONDS",
    "PRESET_SYSTEMS",
    "build_parametric_scene",
    "parse_uploaded_structure",
    "run_fast_preview_simulation",
    "MAX_UPLOAD_BYTES",
    "DEFAULT_STUDIO_DIST",
    "PEER_COMPARISON_TOOLS",
    "StudioHTTPServer",
    "build_studio_catalog",
    "create_studio_server",
    "serve_studio",
]
