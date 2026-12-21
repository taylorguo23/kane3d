"""Declarative configuration schema for kane3d simulations (YAML / JSON)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

VALID_NECK_MODES: Tuple[str, ...] = (
    "epitaxial_contact",
    "meniscus_threshold",
    "legacy_cylinder",
    "ligand_gap",
)

VALID_SOLVER_BACKENDS: Tuple[str, ...] = (
    "kane8_pw",
    "kane8_pw_mffft",
    "kane8_pw_feast",
    "atomistic_sk_vca",
)

_CUDA_DEVICE_RE = re.compile(r"^cuda:(?:0|[1-9][0-9]*)$")


def normalize_neck_mode(neck_mode: Any) -> str:
    """Validate and normalize a QDSL necking mode identifier."""
    if not isinstance(neck_mode, str):
        raise ValueError(
            f"neck_mode must be a string in {VALID_NECK_MODES}, got {neck_mode!r}."
        )
    mode = neck_mode.strip().lower()
    if mode not in VALID_NECK_MODES:
        raise ValueError(
            f"Unsupported neck_mode {neck_mode!r}. Expected one of {VALID_NECK_MODES}."
        )
    return mode


def normalize_compute_device(compute_device: Any) -> str:
    """Validate and normalize a compute device selector ('auto', 'cpu', or 'cuda:<index>')."""
    if not isinstance(compute_device, str):
        raise ValueError(
            f"compute_device must be 'auto', 'cpu', or 'cuda:<index>', got {compute_device!r}."
        )
    dev = compute_device.strip().lower()
    if dev in ("auto", "cpu") or _CUDA_DEVICE_RE.fullmatch(dev) is not None:
        return dev
    raise ValueError(
        f"Invalid compute_device {compute_device!r}; expected 'auto', 'cpu', or 'cuda:<index>'."
    )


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
    neck_mode: str = "epitaxial_contact"  # "epitaxial_contact" | "meniscus_threshold" | "legacy_cylinder"

    def __post_init__(self) -> None:
        self.neck_mode = normalize_neck_mode(self.neck_mode)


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
    compute_device: str = "auto"            # "auto" | "cpu" | "cuda:<index>"

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or self.backend.strip() not in VALID_SOLVER_BACKENDS:
            raise ValueError(
                f"Invalid SolverSpec.backend {self.backend!r}; expected one of {VALID_SOLVER_BACKENDS}."
            )
        self.backend = self.backend.strip()
        self.compute_device = normalize_compute_device(self.compute_device)
        if isinstance(self.e_window_eV, list):
            if len(self.e_window_eV) != 2:
                raise ValueError(
                    f"e_window_eV must have length 2, got {self.e_window_eV!r}."
                )
            self.e_window_eV = (float(self.e_window_eV[0]), float(self.e_window_eV[1]))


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
    def from_dict(cls, raw: Mapping[str, Any]) -> "SimulationSpec":
        """Reconstruct a SimulationSpec while ignoring unknown top-level metadata keys (e.g. studio_extension)."""
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"SimulationSpec.from_dict expected a mapping, got {type(raw).__name__}."
            )
        geom_in = raw.get("geometry")
        if geom_in is None:
            geom_raw: Dict[str, Any] = {}
        elif isinstance(geom_in, Mapping):
            geom_raw = dict(geom_in)
        else:
            raise ValueError(
                f"SimulationSpec.geometry must be a mapping, got {type(geom_in).__name__}."
            )

        solv_in = raw.get("solver")
        if solv_in is None:
            solv_raw: Dict[str, Any] = {}
        elif isinstance(solv_in, Mapping):
            solv_raw = dict(solv_in)
        else:
            raise ValueError(
                f"SimulationSpec.solver must be a mapping, got {type(solv_in).__name__}."
            )

        if "e_window_eV" in solv_raw and isinstance(solv_raw["e_window_eV"], (list, tuple)):
            if len(solv_raw["e_window_eV"]) != 2:
                raise ValueError(
                    f"e_window_eV must have length 2, got {solv_raw['e_window_eV']!r}."
                )
            solv_raw["e_window_eV"] = (
                float(solv_raw["e_window_eV"][0]),
                float(solv_raw["e_window_eV"][1]),
            )

        # Known top-level SimulationSpec keys only; unknown metadata blocks such as
        # ``studio_extension`` are intentionally ignored without error.
        name_val = raw.get("name", "kane3d_run")
        preset_val = raw.get("material_preset", "hgte_cdte_novik_2005")
        k_labels = raw.get("k_path_labels")
        k_points = raw.get("k_path_points")
        pts_per_seg = raw.get("points_per_segment", 3)
        comp_opt = raw.get("compute_optics", True)
        comp_topo = raw.get("compute_topology", False)
        return cls(
            name=str("kane3d_run" if name_val is None else name_val),
            material_preset=str("hgte_cdte_novik_2005" if preset_val is None else preset_val),
            geometry=GeometrySpec(**geom_raw),
            solver=SolverSpec(**solv_raw),
            k_path_labels=list(["G", "X", "M"] if k_labels is None else k_labels),
            k_path_points=list(
                [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]]
                if k_points is None
                else k_points
            ),
            points_per_segment=int(3 if pts_per_seg is None else pts_per_seg),
            compute_optics=bool(True if comp_opt is None else comp_opt),
            compute_topology=bool(False if comp_topo is None else comp_topo),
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
