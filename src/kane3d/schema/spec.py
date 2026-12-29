"""Declarative configuration schema for kane3d simulations (YAML / JSON)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kane3d.system.hardware_governor import normalize_device_request


@dataclass
class GeometrySpec:
    """3D heterostructure morphology specification."""

    morphology: str = "200_cage"
    a_nm: float = 14.0
    xbar: float = 0.25
    w_inter_nm: float = 0.6
    lam: float = 1.0
    eta: float = 0.6
    grid_n: int = 48
    # Optional overrides for 1D QW or tetrahedral/spherical QD
    qw_well_nm: Optional[float] = None
    qd_radius_nm: Optional[float] = None
    shell_thickness_nm: Optional[float] = None


@dataclass
class SolverSpec:
    """Eigensolver and physics-coupling specification."""

    backend: str = "kane8_pw"               # "kane8_pw" | "kane8_pw_mffft" | "kane8_pw_feast" | "atomistic_sk_vca"
    ordering: str = "burt_foreman"          # "burt_foreman" | "symmetric"
    include_strain: bool = True
    strain_mode: str = "eshelby_3d"         # "eshelby_3d" | "epitaxial_001" | "none"
    include_bia: bool = False
    pw_cutoff_M: int = 4
    num_bands: int = 16
    sigma_eV: float = 0.02
    e_window_eV: Tuple[float, float] = (-0.25, 0.35)
    precision: str = "c64_ritz128"          # "c128" | "c64_ritz128"
    workers: int = 0                        # 0 => auto (min(n_k, physical_cores))
    tol: float = 1e-8
    feast_contour_points: int = 8
    feast_max_iters: int = 3
    max_spurious_weight_gate: float = 0.02  # Loop-2 hard gate (<2%)
    compute_device: str = "auto"            # "auto" | "cpu" | "cuda:N"; selects hardware, independent of `backend`


@dataclass
class SimulationSpec:
    """Top-level declarative specification for reproducible runs."""

    name: str = "hgte_cdte_14nm_cage"
    material_preset: str = "hgte_cdte_novik_2005"
    geometry: GeometrySpec = field(default_factory=GeometrySpec)
    solver: SolverSpec = field(default_factory=SolverSpec)
    k_path_labels: List[str] = field(default_factory=lambda: ["G", "X", "M"])
    k_path_points: List[List[float]] = field(
        default_factory=lambda: [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]]
    )
    points_per_segment: int = 3
    compute_optics: bool = True
    compute_topology: bool = False
    output_dir: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "SimulationSpec":
        if not isinstance(raw, Mapping):
            raise ValueError("SimulationSpec must be a mapping.")
        # Top-level nulls in v1 JSON/YAML select the documented defaults.
        raw = {k: v for k, v in raw.items() if v is not None}
        for section in ("geometry", "solver"):
            if not isinstance(raw.get(section, {}), Mapping):
                raise ValueError(f"SimulationSpec.{section} must be a mapping.")
        geom_raw = raw.get("geometry", {})
        if "neck_mode" in geom_raw:
            raise ValueError("geometry.neck_mode requires v1. Use kane3d v1 --run SPEC "
                             "with the separate v1 installation. See docs/migration.md.")
        solv_raw = dict(raw.get("solver", {}))
        if "e_window_eV" in solv_raw:
            window = solv_raw["e_window_eV"]
            if not isinstance(window, (list, tuple)) or len(window) != 2:
                raise ValueError("e_window_eV must contain two energies.")
            solv_raw["e_window_eV"] = tuple(float(v) for v in window)
        if "compute_device" in solv_raw:
            solv_raw["compute_device"] = normalize_device_request(solv_raw["compute_device"])
        return cls(
            name=str(raw.get("name", "kane3d_run")),
            material_preset=str(raw.get("material_preset", "hgte_cdte_novik_2005")),
            geometry=GeometrySpec(**geom_raw),
            solver=SolverSpec(**solv_raw),
            k_path_labels=list(raw.get("k_path_labels", ["G", "X", "M"])),
            k_path_points=list(
                raw.get("k_path_points", [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]])
            ),
            points_per_segment=int(raw.get("points_per_segment", 3)),
            compute_optics=bool(raw.get("compute_optics", True)),
            compute_topology=bool(raw.get("compute_topology", False)),
            output_dir=raw.get("output_dir"),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "SimulationSpec":
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        return cls.from_dict(data)
