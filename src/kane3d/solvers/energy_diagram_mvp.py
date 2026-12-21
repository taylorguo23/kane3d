"""Exact atomistic isolated-dot and periodic superlattice energy diagrams.

The workflow uses the sparse contact-block solver for both finite and periodic
systems.  All energies are in eV and all geometric lengths are in nm.  The
energy reference is deliberately internal: it does not establish vacuum
alignment, work functions, or contact band offsets.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy

import kane3d
from kane3d.gpu_tb.qd_geometries import (
    QDMaskResult,
    build_qdsl_mask,
    build_single_qd_mask,
)
from kane3d.hamiltonians.layer0_symmetry import (
    OverlapTrackedBands,
    build_canonical_hopping_table_from_mask,
    track_bands_by_overlap,
)
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.schema.crystal_contract import (
    HoppingGraphCertificate,
    RealizedCrystalSpec,
    certify_hopping_graph,
    compute_material_card_sha256,
)
from kane3d.solvers.contact_slicing import (
    ContactBlockSystem,
    ContactSlicingResult,
    ShiftRefusedError,
    WindowCountCertificate,
    solve_contact_slicing,
)


_SECTIONS = {
    "units": {"length", "energy"},
    "material": {"name", "include_nnn", "passivation_anion_shift_eV", "passivation_cation_shift_eV"},
    "geometry": {
        "kind", "core_diameter_nm", "shell_thickness_nm", "shell_material",
        "neck_diameter_nm", "neck_mode", "dot_shape", "truncation_q",
        "facet_orientation", "n", "n_dots_xy", "padding_nm", "vacuum_z_nm",
        "vacuum_pores", "buckling_nm", "honeycomb_cell", "max_meniscus_gap_uc",
        "a_ref_A", "lattice", "mark_surface_sites", "min_coordination",
        "interdiffusion_nm", "seed", "band_offset_eV", "barrier_eV",
    },
    "energy_reference": {"convention"},
    "solver": {
        "window_eV", "sigma_eV", "residual_tol_eV", "orthogonality_tol",
        "block_width", "max_blocks", "check_every", "seed", "leaf_max_dofs",
        "allow_shift_nudge",
    },
    "k_path": {"set"},
    "refinement_grid_xy": {"set"},
    "uncertainty": {"model_uncertainty_eV", "k_convergence_tol_eV"},
}


@dataclass
class EnergyDiagramMVPResult:
    periodic_spec: RealizedCrystalSpec
    isolated_spec: RealizedCrystalSpec
    periodic_certificate: HoppingGraphCertificate
    isolated_certificate: HoppingGraphCertificate
    window_certificates: Tuple[WindowCountCertificate, ...]
    isolated_window_certificate: WindowCountCertificate
    energy_zero_eV: float
    energy_zero_convention: str
    isolated_levels_eV: np.ndarray
    isolated_raw_levels_eV: np.ndarray
    k_labels: Tuple[str, ...]
    k_points_frac: np.ndarray
    periodic_bands_eV: List[np.ndarray]
    tracked_bands: Optional[OverlapTrackedBands]
    direct_gap_eV: Optional[float]
    indirect_gap_eV: Optional[float]
    vbm_eV: Optional[float]
    cbm_eV: Optional[float]
    vbm_k_frac: Optional[Tuple[float, float, float]]
    cbm_k_frac: Optional[Tuple[float, float, float]]
    valence_bandwidth_eV: Optional[float]
    conduction_bandwidth_eV: Optional[float]
    k_refined_extrema: Dict[str, Any]
    region_weights: Dict[str, Any]
    gap_uncertainty_eV: float
    gap_status: str
    suspect_state_flags: Tuple[str, ...]
    artifacts: Dict[str, str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def periodic_graph_certificate(self) -> Dict[str, Any]:
        """Dict view of periodic HoppingGraphCertificate (Section 6.1 public API alias)."""
        return self.periodic_certificate.to_dict()

    @property
    def periodic_window_certificates(self) -> List[Dict[str, Any]]:
        """List of dict views of periodic WindowCountCertificate records (Section 6.1 public API alias)."""
        return [c.to_dict() for c in self.window_certificates]

    def to_dict(self) -> Dict[str, Any]:
        def vec(x: Optional[Sequence[float]]) -> Optional[List[float]]:
            return None if x is None else [float(v) for v in x]

        tracked = None
        if self.tracked_bands is not None:
            tracked = {
                "eigenvalues_eV": self.tracked_bands.eigenvalues_eV.tolist(),
                "permutations": self.tracked_bands.permutations.tolist(),
                "step_fidelities": self.tracked_bands.step_fidelities.tolist(),
            }
        return {
            "periodic_spec": self.periodic_spec.to_dict(),
            "isolated_spec": self.isolated_spec.to_dict(),
            "periodic_certificate": self.periodic_certificate.to_dict(),
            "isolated_certificate": self.isolated_certificate.to_dict(),
            "window_certificates": [c.to_dict() for c in self.window_certificates],
            "isolated_window_certificate": self.isolated_window_certificate.to_dict(),
            "energy_zero_eV": float(self.energy_zero_eV),
            "energy_zero_convention": self.energy_zero_convention,
            "isolated_levels_eV": self.isolated_levels_eV.tolist(),
            "isolated_raw_levels_eV": self.isolated_raw_levels_eV.tolist(),
            "k_labels": list(self.k_labels),
            "k_points_frac": self.k_points_frac.tolist(),
            "periodic_bands_eV": [b.tolist() for b in self.periodic_bands_eV],
            "tracked_bands": tracked,
            "direct_gap_eV": self.direct_gap_eV,
            "indirect_gap_eV": self.indirect_gap_eV,
            "vbm_eV": self.vbm_eV,
            "cbm_eV": self.cbm_eV,
            "vbm_k_frac": vec(self.vbm_k_frac),
            "cbm_k_frac": vec(self.cbm_k_frac),
            "valence_bandwidth_eV": self.valence_bandwidth_eV,
            "conduction_bandwidth_eV": self.conduction_bandwidth_eV,
            "k_refined_extrema": self.k_refined_extrema,
            "region_weights": self.region_weights,
            "gap_uncertainty_eV": float(self.gap_uncertainty_eV),
            "gap_status": self.gap_status,
            "suspect_state_flags": list(self.suspect_state_flags),
            "artifacts": dict(self.artifacts),
            "metadata": self.metadata,
        }


def _finite(value: Any, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be an explicit finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if positive and out <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and out < 0:
        raise ValueError(f"{name} must be nonnegative")
    return out


_FLAT_V24_ALLOWED_KEYS = {
    "material", "lattice", "superlattice_geometry", "n",
    "core_diameter_nm", "shell_thickness_nm", "shell_material",
    "neck_diameter_nm", "dot_shape", "truncation_q", "facet_orientation",
    "neck_mode", "vacuum_z_nm", "padding_nm", "vacuum_pores",
    "buckling_nm", "honeycomb_cell", "max_meniscus_gap_uc",
    "a_ref_A", "mark_surface_sites", "min_coordination", "interdiffusion_nm",
    "band_offset_eV", "barrier_eV", "n_dots_xy", "include_nnn",
    "passivation_anion_shift_eV", "passivation_cation_shift_eV",
    "window_eV", "shift_sigma_eV", "sigma_eV", "residual_tol_eV",
    "orthogonality_tol", "block_width", "max_blocks", "check_every",
    "leaf_max_dofs", "allow_shift_nudge", "seed",
    "model_uncertainty_eV", "k_convergence_tol_eV",
    "energy_zero_convention", "k_path", "refinement_grid_xy",
}


def _normalize_flat_section61_config(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Translate the flat Section 6.1 public API dict into the canonical nested schema."""
    extra = set(raw) - _FLAT_V24_ALLOWED_KEYS
    if extra:
        raise ValueError(f"unknown top-level configuration keys: {sorted(extra)}")
    mat_name = raw.get("material")
    if not isinstance(mat_name, str) or not mat_name.strip():
        raise ValueError("material must be a non-empty string in flat energy-diagram config")
    kind = str(raw.get("superlattice_geometry", "square_2d"))
    geom_keys = {
        "core_diameter_nm", "shell_thickness_nm", "shell_material",
        "neck_diameter_nm", "neck_mode", "dot_shape", "truncation_q",
        "facet_orientation", "n", "n_dots_xy", "padding_nm", "vacuum_z_nm",
        "vacuum_pores", "buckling_nm", "honeycomb_cell", "max_meniscus_gap_uc",
        "a_ref_A", "lattice", "mark_surface_sites", "min_coordination",
        "interdiffusion_nm", "seed", "band_offset_eV", "barrier_eV",
    }
    geom: Dict[str, Any] = {"kind": kind}
    for k in geom_keys:
        if k in raw:
            geom[k] = raw[k]
    if "facet_orientation" not in geom:
        geom["facet_orientation"] = "[001]" if kind != "honeycomb_2d" else "<111>"
    if "padding_nm" not in geom:
        geom["padding_nm"] = 0.0

    mat_sec: Dict[str, Any] = {"name": mat_name}
    for k in ("include_nnn", "passivation_anion_shift_eV", "passivation_cation_shift_eV"):
        if k in raw:
            mat_sec[k] = raw[k]

    sol_sec: Dict[str, Any] = {}
    if "window_eV" in raw:
        sol_sec["window_eV"] = raw["window_eV"]
    if "shift_sigma_eV" in raw:
        sol_sec["sigma_eV"] = raw["shift_sigma_eV"]
    elif "sigma_eV" in raw:
        sol_sec["sigma_eV"] = raw["sigma_eV"]
    for k in ("residual_tol_eV", "orthogonality_tol", "block_width", "max_blocks", "check_every", "leaf_max_dofs", "allow_shift_nudge", "seed"):
        if k in raw:
            sol_sec[k] = raw[k]

    if "k_path" in raw and isinstance(raw["k_path"], Mapping):
        k_path_sec = dict(raw["k_path"])
    elif kind == "honeycomb_2d":
        k_path_sec = {
            "set": [
                {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
                {"label": "M", "k_frac": [0.5, 0.0, 0.0]},
                {"label": "K", "k_frac": [1.0 / 3.0, 1.0 / 3.0, 0.0]},
                {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
            ]
        }
    else:
        k_path_sec = {
            "set": [
                {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
                {"label": "X", "k_frac": [0.5, 0.0, 0.0]},
                {"label": "M", "k_frac": [0.5, 0.5, 0.0]},
                {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
            ]
        }

    unc_sec: Dict[str, Any] = {}
    for k in ("model_uncertainty_eV", "k_convergence_tol_eV"):
        if k in raw:
            unc_sec[k] = raw[k]

    nested: Dict[str, Any] = {
        "units": {"length": "nm", "energy": "eV"},
        "material": mat_sec,
        "geometry": geom,
        "energy_reference": {"convention": str(raw.get("energy_zero_convention", "isolated_dot_midgap"))},
        "solver": sol_sec,
        "k_path": k_path_sec,
    }
    if unc_sec:
        nested["uncertainty"] = unc_sec
    if "refinement_grid_xy" in raw and isinstance(raw["refinement_grid_xy"], Mapping):
        nested["refinement_grid_xy"] = dict(raw["refinement_grid_xy"])
    return nested


def _load_config(config_or_path: Union[str, Path, Mapping[str, Any]]) -> Dict[str, Any]:
    if isinstance(config_or_path, (str, Path)):
        import yaml
        raw = yaml.safe_load(Path(config_or_path).read_text(encoding="utf-8"))
    else:
        raw = config_or_path
    if not isinstance(raw, Mapping):
        raise ValueError("configuration must be a mapping or a YAML mapping")
    # Accept flat Section 6.1 public API schema when material is a string (not a nested section dict)
    if isinstance(raw.get("material"), str):
        raw = _normalize_flat_section61_config(raw)
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"unknown top-level configuration keys: {sorted(unknown)}")
    for section, allowed in _SECTIONS.items():
        if section not in raw:
            if section in {"units", "geometry", "energy_reference", "material", "solver", "k_path"}:
                raise ValueError(f"missing required section: {section}")
            continue
        value = raw[section]
        if not isinstance(value, Mapping):
            raise ValueError(f"{section} must be a mapping")
        extra = set(value) - allowed
        if extra:
            raise ValueError(f"unknown {section} keys: {sorted(extra)}")
    units = raw["units"]
    if units.get("length") != "nm" or units.get("energy") != "eV":
        raise ValueError("units.length must be 'nm' and units.energy must be 'eV'")
    geometry = raw["geometry"]
    if not geometry.get("neck_mode"):
        raise ValueError("geometry.neck_mode is required explicitly")
    convention = raw["energy_reference"].get("convention")
    if convention not in ("isolated_dot_midgap", "card_onsite_eV"):
        raise ValueError("energy_reference.convention must be explicit and supported")
    shell = _finite(geometry.get("shell_thickness_nm", 0.0), "geometry.shell_thickness_nm", nonnegative=True)
    shell_mat_name = geometry.get("shell_material")
    if shell_mat_name is not None:
        if shell <= 0.0:
            raise ValueError("geometry.shell_material requires geometry.shell_thickness_nm > 0")
        core_card_chk = get_material_card(str(raw["material"]["name"]))
        shell_card_chk = get_material_card(str(shell_mat_name))
        if getattr(shell_card_chk, "lattice_type", None) != getattr(core_card_chk, "lattice_type", None):
            raise ValueError(
                f"geometry.shell_material={shell_mat_name!r} lattice_type={getattr(shell_card_chk, 'lattice_type', None)!r} "
                f"disagrees with core material lattice_type={getattr(core_card_chk, 'lattice_type', None)!r}"
            )
        if len(getattr(shell_card_chk, "orbitals", ())) != len(getattr(core_card_chk, "orbitals", ())):
            raise ValueError(
                f"geometry.shell_material={shell_mat_name!r} orbital count disagrees with core material"
            )
    if shell > 0 or shell_mat_name is not None:
        for key in ("band_offset_eV", "barrier_eV"):
            if key not in geometry:
                raise ValueError(f"{key} is required explicitly when a shell is specified")
            _finite(geometry[key], f"geometry.{key}")
    return {k: dict(v) if isinstance(v, Mapping) else v for k, v in raw.items()}


def _k_set(raw: Any, name: str, *, xy: bool) -> List[Tuple[str, np.ndarray]]:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("set"), Sequence) or isinstance(raw.get("set"), str):
        raise ValueError(f"{name}.set must be a non-empty list")
    out: List[Tuple[str, np.ndarray]] = []
    for i, item in enumerate(raw["set"]):
        if not isinstance(item, Mapping) or set(item) - {"label", "k_frac"}:
            raise ValueError(f"{name}.set[{i}] accepts only label and k_frac")
        p = item.get("k_frac")
        if not isinstance(p, Sequence) or isinstance(p, (str, bytes)) or len(p) != (2 if xy else 3):
            raise ValueError(f"{name}.set[{i}].k_frac has wrong dimension")
        vals = [_finite(v, f"{name}.set[{i}].k_frac") for v in p]
        if xy:
            vals.append(0.0)
        out.append((str(item.get("label", f"{name}[{i}]")), np.asarray(vals, dtype=np.float64)))
    if not out:
        raise ValueError(f"{name}.set must not be empty")
    return out


def _unique_k_multi(
    *sets: Sequence[Tuple[str, np.ndarray]],
) -> Tuple[np.ndarray, Tuple[List[int], ...]]:
    points: List[np.ndarray] = []
    out_indices: List[List[int]] = []
    lookup: Dict[Tuple[float, float, float], int] = {}
    for sequence in sets:
        indices: List[int] = []
        for _, kp in sequence:
            wrapped = (np.asarray(kp, dtype=np.float64) + 0.5) % 1.0 - 0.5
            wrapped[np.isclose(wrapped, 0.5, atol=1e-12)] = -0.5
            wrapped = np.round(wrapped, 12)
            key = (float(wrapped[0]), float(wrapped[1]), float(wrapped[2]))
            if key not in lookup:
                lookup[key] = len(points)
                points.append(np.asarray(key, dtype=np.float64))
            indices.append(lookup[key])
        out_indices.append(indices)
    return np.asarray(points, dtype=np.float64), tuple(out_indices)


def _provenance_record(config: Mapping[str, Any]) -> Dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[3]
    git_commit = "unknown"
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_commit = proc.stdout.strip()
    except Exception:
        git_commit = "unknown"
    canonical_cfg = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return {
        "git_commit": git_commit,
        "kane3d_version": getattr(kane3d, "__version__", "unknown"),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
        "config_sha256": hashlib.sha256(canonical_cfg).hexdigest(),
    }


def _extract_active_site_roles(
    mask: QDMaskResult,
    raw_material_mask: QDMaskResult,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(active_ids, is_shell_material, is_vacuum_surface)`` on active sites independently of ``mark_surface_sites``.

    - ``is_shell_material`` comes strictly from ``raw_material_mask`` constructed with ``mark_surface_sites=False``
      (``code == 2``), so core surface sites are NEVER misclassified as shell material when ``shell_thickness_nm == 0``
      or when a sub-lattice-spacing shell encloses zero shell lattice sites.
    - ``is_vacuum_surface`` comes strictly from ``_finalize_2bit_masks(..., min_coordination=0, mark_surface_sites=True)``
      on the already-pruned ``raw_material_mask``, so outer surface ``barrier_eV`` shifts apply identically whether the
      caller set ``mark_surface_sites=True`` or ``mark_surface_sites=False``.
    """
    from kane3d.gpu_tb.qd_geometries import _finalize_2bit_masks
    from kane3d.gpu_tb.stencil_cuda import unpack_2bit

    codes = np.stack([unpack_2bit(mask.anion_codes, mask.n_prim), unpack_2bit(mask.cation_codes, mask.n_prim)], axis=-1).reshape(-1)
    active_ids = np.flatnonzero(codes > 0)

    mat_codes = np.stack(
        [
            unpack_2bit(raw_material_mask.anion_codes, raw_material_mask.n_prim),
            unpack_2bit(raw_material_mask.cation_codes, raw_material_mask.n_prim),
        ],
        axis=-1,
    ).reshape(-1)
    raw_active_ids = np.flatnonzero(mat_codes > 0)
    if not np.array_equal(active_ids, raw_active_ids):
        raise RuntimeError("Active site mismatch between surface-marked mask and raw material mask.")
    is_shell_material = mat_codes[active_ids] == 2

    surf_an, surf_cat = _finalize_2bit_masks(
        raw_material_mask.anion_codes.copy(),
        raw_material_mask.cation_codes.copy(),
        raw_material_mask.grid_shape,
        raw_material_mask.lattice,
        min_coordination=0,
        mark_surface_sites=True,
    )
    surf_codes = np.stack(
        [unpack_2bit(surf_an, raw_material_mask.n_prim), unpack_2bit(surf_cat, raw_material_mask.n_prim)],
        axis=-1,
    ).reshape(-1)
    is_vacuum_surface = surf_codes[active_ids] == 3
    return active_ids, is_shell_material, is_vacuum_surface


def _build(
    mask: QDMaskResult,
    raw_material_mask: QDMaskResult,
    card: Any,
    config: Mapping[str, Any],
    *,
    isolated: bool,
) -> Tuple[RealizedCrystalSpec, HoppingGraphCertificate, Any, ContactBlockSystem]:
    geom = config["geometry"]
    mat = config["material"]
    mode = "ligand_gap" if isolated else geom["neck_mode"]
    filling = None
    spec = RealizedCrystalSpec.from_mask_and_card(
        mask, card, material_card_id=str(mat["name"]), neck_mode=mode,
        facet_orientation=geom["facet_orientation"],
        passivation_rule="unpassivated", strain_model="unstrained",
        filling_rule=filling, energy_zero_convention=config["energy_reference"]["convention"],
    )
    # Enforce explicit periodic/isolated connectivity rank intent from neck_mode & geometry.kind.
    is_2d_kind = geom.get("kind", "square_2d") != "sc_necked"
    if isolated:
        expected_rank: Optional[int] = 0
        expected_winding: Optional[Tuple[int, ...]] = (0,)
    elif spec.neck_mode == "ligand_gap":
        expected_rank = 0
        expected_winding = None
    else:
        expected_rank = 2 if is_2d_kind else 3
        expected_winding = (2,) if is_2d_kind else (3,)
    cert = certify_hopping_graph(
        mask, card, spec=spec,
        expected_rank=expected_rank,
        expected_periodic_winding_ranks=expected_winding,
        require_single_component=isolated or None,
        require_vacuum_isolation=(not isolated) and is_2d_kind,
        include_nnn=bool(mat.get("include_nnn", False)),
        passivation_anion_shift_eV=mat.get("passivation_anion_shift_eV"),
        passivation_cation_shift_eV=mat.get("passivation_cation_shift_eV"),
        seed=int(geom.get("seed", 0)),
    )
    if isolated and (cert.n_components != 1 or cert.crossing_bond_count != 0 or len(cert.contact_orbital_indices_B) != 0):
        raise ValueError("isolated mask must have rank 0, one component, and an empty contact set")
    table, _, active = build_canonical_hopping_table_from_mask(
        raw_material_mask, card, include_nnn=bool(mat.get("include_nnn", False)),
        passivation_anion_shift_eV=float(mat.get("passivation_anion_shift_eV", 0.0)),
        passivation_cation_shift_eV=float(mat.get("passivation_cation_shift_eV", 0.0)),
    )
    # Apply explicit shell material heterojunction parameters strictly on true shell-material sites
    # (never core surface sites), and apply barrier_eV on true vacuum-adjacent surface sites
    # independently of mark_surface_sites.
    _, is_shell_mat, is_surface_site = _extract_active_site_roles(mask, raw_material_mask)
    if geom.get("shell_material") is not None and np.any(is_shell_mat):
        shell_card = get_material_card(str(geom["shell_material"]))
        shell_table, _, _ = build_canonical_hopping_table_from_mask(
            raw_material_mask, shell_card, include_nnn=bool(mat.get("include_nnn", False)),
            passivation_anion_shift_eV=float(mat.get("passivation_anion_shift_eV", 0.0)),
            passivation_cation_shift_eV=float(mat.get("passivation_cation_shift_eV", 0.0)),
        )
        new_onsite = table.onsite_blocks.copy()
        new_onsite[is_shell_mat] = shell_table.onsite_blocks[is_shell_mat]
        new_hops = table.hopping_blocks.copy()
        if table.hopping_blocks.shape == shell_table.hopping_blocks.shape and table.hopping_blocks.shape[0] > 0:
            both_shell = is_shell_mat[table.src_atoms] & is_shell_mat[table.dst_atoms]
            one_shell = is_shell_mat[table.src_atoms] ^ is_shell_mat[table.dst_atoms]
            new_hops[both_shell] = shell_table.hopping_blocks[both_shell]
            new_hops[one_shell] = 0.5 * (table.hopping_blocks[one_shell] + shell_table.hopping_blocks[one_shell])
        table = type(table)(**{**table.__dict__, "onsite_blocks": new_onsite, "hopping_blocks": new_hops})
    if "band_offset_eV" in geom:
        shift = float(geom["band_offset_eV"])
        if np.any(is_shell_mat):
            table = type(table)(
                **{
                    **table.__dict__,
                    "onsite_blocks": table.onsite_blocks
                    + shift * is_shell_mat[:, None, None] * np.eye(table.local_dim, dtype=np.complex128)[None, :, :],
                }
            )
    if "barrier_eV" in geom:
        shift = float(geom["barrier_eV"])
        if np.any(is_surface_site):
            table = type(table)(
                **{
                    **table.__dict__,
                    "onsite_blocks": table.onsite_blocks
                    + shift * is_surface_site[:, None, None] * np.eye(table.local_dim, dtype=np.complex128)[None, :, :],
                }
            )
    system = ContactBlockSystem.from_table_and_certificate(
        table, cert, mask=mask, n_occ=spec.n_occ,
        leaf_max_dofs=int(config["solver"].get("leaf_max_dofs", 960)),
    )
    return spec, cert, (mask, table, active, is_shell_mat, is_surface_site), system


def _solve(system: ContactBlockSystem, points: np.ndarray, config: Mapping[str, Any]) -> ContactSlicingResult:
    sol = config["solver"]
    window = sol.get("window_eV")
    if not isinstance(window, Sequence) or len(window) != 2:
        raise ValueError("solver.window_eV must be an explicit [a, b] pair")
    a, b = (_finite(v, "solver.window_eV") for v in window)
    if not a < b:
        raise ValueError("solver.window_eV must satisfy a < b")
    sigma = _finite(sol.get("sigma_eV", 0.5 * (a + b)), "solver.sigma_eV")
    try:
        return solve_contact_slicing(
            system, points, (a, b), sigma_eV=sigma,
            residual_tol_eV=_finite(sol.get("residual_tol_eV", 1e-8), "solver.residual_tol_eV", positive=True),
            orthogonality_tol=_finite(sol.get("orthogonality_tol", 1e-8), "solver.orthogonality_tol", positive=True),
            block_width=None if sol.get("block_width") is None else int(sol["block_width"]),
            max_blocks=int(sol.get("max_blocks", 56)), check_every=int(sol.get("check_every", 4)),
            allow_shift_nudge=bool(sol.get("allow_shift_nudge", True)), seed=int(sol.get("seed", 1789)),
        )
    except ShiftRefusedError as exc:
        # One deterministic midpoint retry only; never hide a failed solve.
        prior_ldl = int(getattr(exc, "ldl_factorizations", 0))
        retried = solve_contact_slicing(
            system, points, (a, b), sigma_eV=sigma,
            residual_tol_eV=_finite(sol.get("residual_tol_eV", 1e-8), "solver.residual_tol_eV", positive=True),
            orthogonality_tol=_finite(sol.get("orthogonality_tol", 1e-8), "solver.orthogonality_tol", positive=True),
            block_width=None if sol.get("block_width") is None else int(sol["block_width"]),
            max_blocks=int(sol.get("max_blocks", 56)), check_every=int(sol.get("check_every", 4)),
            allow_shift_nudge=True, nudge_step_eV=0.137, seed=int(sol.get("seed", 1789)),
        )
        retried.interior_ldl_factorizations = int(retried.interior_ldl_factorizations) + prior_ldl
        return retried


def _edges(kr: Any, n_occ: Optional[int]) -> Optional[Tuple[float, float, np.ndarray]]:
    """Extract Sylvester-certified occupation edges ``(E_{n_occ}, E_{n_occ+1})`` or return ``None``.

    Never splits two occupied or two unoccupied levels around ``sigma``: requires either
    ``n_below_a < n_occ < n_below_b`` (both occupation edges strictly inside the certified
    window) or ``n_below_sigma == n_occ`` (Sylvester inertia at ``sigma`` equals ``n_occ``
    with converged polished edge eigenvectors).
    """
    if n_occ is None:
        return None
    cert = kr.certificate
    if not bool(cert.count_match):
        return None
    n_occ_i = int(n_occ)
    na = int(cert.n_below_a)
    nb = int(cert.n_below_b)
    nsig = cert.n_below_sigma
    ev = kr.eigenvalues_eV
    U = kr.eigenvectors
    if na >= 0 and na < n_occ_i < nb:
        idx_v = n_occ_i - na - 1
        idx_c = idx_v + 1
        if 0 <= idx_v < idx_c < int(ev.size) and U.shape[1] == int(ev.size):
            e_v = float(ev[idx_v])
            e_c = float(ev[idx_c])
            if math.isfinite(e_v) and math.isfinite(e_c) and e_v <= e_c:
                return e_v, e_c, U[:, [idx_v, idx_c]]
        return None
    if (
        nsig is not None
        and int(nsig) == n_occ_i
        and kr.edge_eigenvalues_eV is not None
        and kr.edge_eigenvectors is not None
        and len(kr.edge_eigenvalues_eV) == 2
        and kr.edge_eigenvectors.ndim == 2
        and kr.edge_eigenvectors.shape[1] == 2
    ):
        e_v = float(kr.edge_eigenvalues_eV[0])
        e_c = float(kr.edge_eigenvalues_eV[1])
        if math.isfinite(e_v) and math.isfinite(e_c) and e_v <= e_c:
            return e_v, e_c, kr.edge_eigenvectors
    return None


def _weights(mask: QDMaskResult, is_shell_mat: np.ndarray, table: Any, U: np.ndarray) -> Dict[str, np.ndarray]:
    from kane3d.gpu_tb.stencil_cuda import unpack_2bit
    codes = np.stack([unpack_2bit(mask.anion_codes, mask.n_prim), unpack_2bit(mask.cation_codes, mask.n_prim)], axis=-1).reshape(-1)
    ids = np.flatnonzero(codes > 0)
    active_atom = mask.region_mask("active").reshape(-1)[ids]
    neck_atom = mask.region_mask("bridged_neck").reshape(-1)[ids] & active_atom
    shell_atom = np.asarray(is_shell_mat, dtype=bool) & active_atom & (~neck_atom)
    core_atom = active_atom & (~neck_atom) & (~shell_atom)
    active_flat = np.repeat(active_atom, table.local_dim)
    core = np.repeat(core_atom, table.local_dim)
    shell = np.repeat(shell_atom, table.local_dim)
    neck = np.repeat(neck_atom, table.local_dim)
    prob = np.abs(U) ** 2
    return {"core": core.astype(float) @ prob, "shell": shell.astype(float) @ prob, "neck": neck.astype(float) @ prob, "active": active_flat.astype(float) @ prob}


def _write_plot(path_base: Path, result: EnergyDiagramMVPResult, isolated_weights: Dict[str, np.ndarray], periodic_weights: Dict[str, np.ndarray]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    ax = axes[0]
    y = result.isolated_levels_eV
    iso_region = np.vstack([isolated_weights[k] for k in ("core", "shell", "neck")])
    colors = ["#2166ac" if w[0] >= w[1] and w[0] >= w[2] else "#b2182b" if w[1] >= w[2] else "#4daf4a" for w in iso_region.T]
    ax.scatter(np.zeros(y.size), y, c=colors, s=28, zorder=3)
    ax.set_title("Isolated dot: discrete levels")
    ax.set_xlabel("region weights: core / shell / neck")
    ax.set_ylabel("E relative to internal zero (eV)")
    ax.grid(axis="y", alpha=0.25)
    for label, color in (("core", "#2166ac"), ("shell", "#b2182b"), ("neck", "#4daf4a")):
        ax.scatter([], [], color=color, label=label)
    ax.legend(frameon=False, loc="best")
    ax = axes[1]
    x = np.arange(len(result.periodic_bands_eV))
    for b in np.asarray(result.periodic_bands_eV).T:
        ax.plot(x, b, color="#2166ac", lw=1.2)
    if result.vbm_eV is not None and result.cbm_eV is not None:
        ax.axhline(result.vbm_eV, color="#b2182b", ls="--", lw=1, label="VBM")
        ax.axhline(result.cbm_eV, color="#4daf4a", ls="--", lw=1, label="CBM")
        ax.legend(frameon=False)
    ax.set_xticks(x)
    ax.set_xticklabels(result.k_labels, rotation=35, ha="right")
    ax.set_title("Periodic superlattice: minibands")
    ax.set_ylabel("E relative to internal zero (eV)")
    ax.grid(axis="y", alpha=0.25)
    if result.gap_status == "gap unresolved":
        ax.text(0.5, 0.97, "gap unresolved", transform=ax.transAxes, ha="center", va="top", color="white", bbox={"facecolor": "#b2182b", "alpha": 0.9, "pad": 5})
    fig.suptitle(f"Energy zero: {result.energy_zero_convention}; eigenvalue gap is not an optical or transport gap", fontsize=10)
    fig.savefig(path_base.with_suffix(".svg"))
    fig.savefig(path_base.with_suffix(".pdf"))
    plt.close(fig)


def run_energy_diagram_mvp(
    config_or_path: Union[str, Path, Mapping[str, Any]],
    *,
    out_dir: Optional[Union[str, Path]] = None,
) -> EnergyDiagramMVPResult:
    """Run the finite-dot and periodic band-edge workflow with certified solves."""
    config = _load_config(config_or_path)
    geom, mat, sol = config["geometry"], config["material"], config["solver"]
    card = get_material_card(str(mat["name"]))
    kind = geom.get("kind", "square_2d")
    if kind not in ("square_2d", "honeycomb_2d", "sc_necked"):
        raise ValueError("geometry.kind must be square_2d, honeycomb_2d, or sc_necked")
    common = {
        "core_diameter_nm": _finite(geom["core_diameter_nm"], "geometry.core_diameter_nm", positive=True),
        "shell_thickness_nm": _finite(geom.get("shell_thickness_nm", 0.0), "geometry.shell_thickness_nm", nonnegative=True),
        "neck_diameter_nm": _finite(geom.get("neck_diameter_nm", 0.0), "geometry.neck_diameter_nm", nonnegative=True),
        "dot_shape": geom["dot_shape"], "truncation_q": _finite(geom.get("truncation_q", 0.45), "geometry.truncation_q"),
        "facet_orientation": geom["facet_orientation"], "a_ref_A": _finite(geom.get("a_ref_A", 6.0), "geometry.a_ref_A", positive=True),
        "lattice": geom.get("lattice", "rocksalt" if card.__class__.__name__ == "RocksaltSKParams" else "zincblende"),
        "mark_surface_sites": bool(geom.get("mark_surface_sites", True)),
        "min_coordination": int(geom.get("min_coordination", 1)),
        "interdiffusion_nm": _finite(geom.get("interdiffusion_nm", 0.0), "geometry.interdiffusion_nm", nonnegative=True),
        "seed": int(geom.get("seed", 0)),
    }
    if not 0 <= common["truncation_q"] <= 1:
        raise ValueError("geometry.truncation_q must lie in [0, 1]")
    padding_val = _finite(geom.get("padding_nm", 1.0), "geometry.padding_nm", nonnegative=True)
    max_meniscus_val = _finite(geom.get("max_meniscus_gap_uc", 1.0), "geometry.max_meniscus_gap_uc", positive=True)
    buckling_val = _finite(geom.get("buckling_nm", 0.0), "geometry.buckling_nm", nonnegative=True)
    vacuum_z_val = _finite(geom.get("vacuum_z_nm", 1.0), "geometry.vacuum_z_nm", nonnegative=True)

    isolated_mask = build_single_qd_mask(
        shape=common["dot_shape"], core_diameter_nm=common["core_diameter_nm"],
        shell_thickness_nm=common["shell_thickness_nm"], padding_nm=padding_val,
        n=geom.get("n"), a_ref_A=common["a_ref_A"], lattice=common["lattice"],
        mark_surface_sites=common["mark_surface_sites"], min_coordination=common["min_coordination"],
        interdiffusion_nm=common["interdiffusion_nm"], seed=common["seed"],
        truncation_q=common["truncation_q"], facet_orientation=common["facet_orientation"],
    )
    # Force the finite realization to use the contract's explicit isolated mode.
    isolated_mask.metadata["neck_mode"] = "ligand_gap"
    if common["mark_surface_sites"]:
        isolated_raw_mask = build_single_qd_mask(
            shape=common["dot_shape"], core_diameter_nm=common["core_diameter_nm"],
            shell_thickness_nm=common["shell_thickness_nm"], padding_nm=padding_val,
            n=geom.get("n"), a_ref_A=common["a_ref_A"], lattice=common["lattice"],
            mark_surface_sites=False, min_coordination=common["min_coordination"],
            interdiffusion_nm=common["interdiffusion_nm"], seed=common["seed"],
            truncation_q=common["truncation_q"], facet_orientation=common["facet_orientation"],
        )
        isolated_raw_mask.metadata["neck_mode"] = "ligand_gap"
    else:
        isolated_raw_mask = isolated_mask

    periodic_mask = build_qdsl_mask(
        geometry=kind, n=geom.get("n"), core_diameter_nm=common["core_diameter_nm"],
        shell_thickness_nm=common["shell_thickness_nm"], neck_diameter_nm=common["neck_diameter_nm"],
        neck_mode=geom["neck_mode"], max_meniscus_gap_uc=max_meniscus_val,
        vacuum_pores=bool(geom.get("vacuum_pores", True)), a_ref_A=common["a_ref_A"], lattice=common["lattice"],
        mark_surface_sites=common["mark_surface_sites"], min_coordination=common["min_coordination"],
        interdiffusion_nm=common["interdiffusion_nm"], seed=common["seed"], dot_shape=common["dot_shape"],
        truncation_q=common["truncation_q"], buckling_nm=buckling_val,
        honeycomb_cell=geom.get("honeycomb_cell", "orthorhombic_4dot"), n_dots_xy=geom.get("n_dots_xy"),
        vacuum_z_nm=vacuum_z_val, facet_orientation=common["facet_orientation"],
    )
    if common["mark_surface_sites"]:
        periodic_raw_mask = build_qdsl_mask(
            geometry=kind, n=geom.get("n"), core_diameter_nm=common["core_diameter_nm"],
            shell_thickness_nm=common["shell_thickness_nm"], neck_diameter_nm=common["neck_diameter_nm"],
            neck_mode=geom["neck_mode"], max_meniscus_gap_uc=max_meniscus_val,
            vacuum_pores=bool(geom.get("vacuum_pores", True)), a_ref_A=common["a_ref_A"], lattice=common["lattice"],
            mark_surface_sites=False, min_coordination=common["min_coordination"],
            interdiffusion_nm=common["interdiffusion_nm"], seed=common["seed"], dot_shape=common["dot_shape"],
            truncation_q=common["truncation_q"], buckling_nm=buckling_val,
            honeycomb_cell=geom.get("honeycomb_cell", "orthorhombic_4dot"), n_dots_xy=geom.get("n_dots_xy"),
            vacuum_z_nm=vacuum_z_val, facet_orientation=common["facet_orientation"],
        )
    else:
        periodic_raw_mask = periodic_mask

    iso_spec, iso_cert, iso_parts, iso_system = _build(isolated_mask, isolated_raw_mask, card, config, isolated=True)
    per_spec, per_cert, per_parts, per_system = _build(periodic_mask, periodic_raw_mask, card, config, isolated=False)
    path = _k_set(config["k_path"], "k_path", xy=False)
    is_3d_per = kind == "sc_necked"
    if "refinement_grid_xy" in config:
        coarse_grid = _k_set(config["refinement_grid_xy"], "refinement_grid_xy", xy=True)
    elif is_3d_per:
        coarse_grid = [
            (f"c3_{ix}_{iy}_{iz}", np.asarray([kx, ky, kz], dtype=np.float64))
            for ix, kx in enumerate((0.0, 0.5))
            for iy, ky in enumerate((0.0, 0.5))
            for iz, kz in enumerate((0.0, 0.5))
            if ix >= iy >= iz
        ]
    else:
        coarse_grid = [
            (f"c2_{ix}_{iy}", np.asarray([kx, ky, 0.0], dtype=np.float64))
            for ix, kx in enumerate((0.0, 0.25, 0.5))
            for iy, ky in enumerate((0.0, 0.25, 0.5))
            if ix >= iy
        ]

    # Build a strictly finer full-zone IBZ refinement mesh to verify k-discretization convergence.
    if is_3d_per:
        fine_extra = [
            (f"f3_{ix}_{iy}_{iz}", np.asarray([kx, ky, kz], dtype=np.float64))
            for ix, kx in enumerate((0.0, 0.25, 0.5))
            for iy, ky in enumerate((0.0, 0.25, 0.5))
            for iz, kz in enumerate((0.0, 0.25, 0.5))
            if ix >= iy >= iz
        ]
    else:
        fine_extra = [
            (f"f2_{ix}_{iy}", np.asarray([kx, ky, 0.0], dtype=np.float64))
            for ix, kx in enumerate((0.0, 0.25, 0.5))
            for iy, ky in enumerate((0.0, 0.25, 0.5))
            if ix >= iy
        ] + [
            ("f2_e10", np.asarray([0.125, 0.0, 0.0], dtype=np.float64)),
            ("f2_e11", np.asarray([0.125, 0.125, 0.0], dtype=np.float64)),
            ("f2_e31", np.asarray([0.375, 0.125, 0.0], dtype=np.float64)),
            ("f2_e33", np.asarray([0.375, 0.375, 0.0], dtype=np.float64)),
        ]
    # Midpoint subdivision of user coarse points guarantees fine mesh is strictly richer than coarse mesh
    for idx_m in range(len(coarse_grid)):
        kp_a = coarse_grid[idx_m][1]
        kp_b = coarse_grid[(idx_m + 1) % len(coarse_grid)][1]
        fine_extra.append((f"f_mid_{idx_m}", 0.5 * (kp_a + kp_b)))
    fine_grid = list(coarse_grid) + fine_extra

    all_k, (path_idx, coarse_idx, fine_idx) = _unique_k_multi(path, coarse_grid, fine_grid)
    iso_result = _solve(iso_system, np.zeros((1, 3)), config)
    per_result = _solve(per_system, all_k, config)
    ik = iso_result.k_results[0]
    if ik.eigenvalues_eV.size == 0:
        raise ValueError("isolated solve window returned 0 levels; enlarge solver.window_eV")
    iso_edge = _edges(ik, iso_spec.n_occ)
    if iso_edge is None:
        raise ValueError(
            f"isolated solve window/pivot does not bracket occupation edge (n_occ={iso_spec.n_occ}); "
            f"got n_below_a={ik.certificate.n_below_a}, n_below_sigma={ik.certificate.n_below_sigma}, "
            f"n_below_b={ik.certificate.n_below_b}"
        )
    iso_vbm, iso_cbm = iso_edge[:2]
    convention = config["energy_reference"]["convention"]
    zero = 0.5 * (iso_vbm + iso_cbm) if convention == "isolated_dot_midgap" else 0.0
    krs = [per_result.k_results[i] for i in path_idx]
    edge_list = [_edges(kr, per_spec.n_occ) for kr in krs]
    tracked: Optional[OverlapTrackedBands] = None
    if not all(e is not None for e in edge_list):
        raise ValueError(
            f"periodic path window/pivot does not expose occupation-certified VBM/CBM (n_occ={per_spec.n_occ}) at every k-point"
        )
    counts = {kr.certificate.found_count for kr in krs}
    if len(counts) == 1 and next(iter(counts)) > 0:
        tracked = track_bands_by_overlap([kr.eigenvalues_eV for kr in krs], [kr.eigenvectors for kr in krs])
        bands = [tracked.eigenvalues_eV[i].copy() - zero for i in range(len(krs))]
        path_weights = {"core": [], "shell": [], "neck": []}
        for i, kr in enumerate(krs):
            w = _weights(periodic_mask, per_parts[3], per_parts[1], tracked.eigenvectors[i])
            for key in path_weights:
                path_weights[key].append(w[key])
    else:
        # A common two-state occupation-edge subspace remains trackable when window counts vary.
        energies = [np.asarray([e[0], e[1]]) for e in edge_list if e is not None]
        vec = [e[2] for e in edge_list if e is not None]
        tracked = track_bands_by_overlap(energies, vec)
        bands = [tracked.eigenvalues_eV[i] - zero for i in range(len(krs))]
        path_weights = {"core": [], "shell": [], "neck": []}
        for i in range(len(krs)):
            w = _weights(periodic_mask, per_parts[3], per_parts[1], tracked.eigenvectors[i])
            for key in path_weights:
                path_weights[key].append(w[key])
    # Coarse and fine full-zone grids reuse the identical interior LDL^H factorizations.
    coarse_krs = [per_result.k_results[i] for i in coarse_idx]
    coarse_edges_raw = [_edges(kr, per_spec.n_occ) for kr in coarse_krs]
    fine_krs = [per_result.k_results[i] for i in fine_idx]
    fine_edges_raw = [_edges(kr, per_spec.n_occ) for kr in fine_krs]
    if not all(e is not None for e in coarse_edges_raw) or not all(e is not None for e in fine_edges_raw):
        raise ValueError(
            f"periodic refinement grid window/pivot does not expose occupation-certified VBM/CBM (n_occ={per_spec.n_occ}) at every k-point"
        )
    path_edges = [(float(e[0] - zero), float(e[1] - zero), kp, e[2]) for e, kp in zip(edge_list, all_k[path_idx]) if e is not None]
    coarse_ref_edges = [(float(e[0] - zero), float(e[1] - zero), kp, e[2]) for e, kp in zip(coarse_edges_raw, all_k[coarse_idx]) if e is not None]
    fine_ref_edges = [(float(e[0] - zero), float(e[1] - zero), kp, e[2]) for e, kp in zip(fine_edges_raw, all_k[fine_idx]) if e is not None]

    coarse_union = path_edges + coarse_ref_edges
    combined = path_edges + fine_ref_edges
    vbm_row = max(combined, key=lambda r: r[0])
    cbm_row = min(combined, key=lambda r: r[1])
    coarse_vbm_val = max(r[0] for r in coarse_union)
    coarse_cbm_val = min(r[1] for r in coarse_union)
    direct = min(c - v for v, c, _, _ in combined)
    indirect = cbm_row[1] - vbm_row[0]
    path_v = np.asarray([r[0] for r in path_edges]); path_c = np.asarray([r[1] for r in path_edges])
    coarse_v = np.asarray([r[0] for r in coarse_ref_edges]); coarse_c = np.asarray([r[1] for r in coarse_ref_edges])
    fine_v = np.asarray([r[0] for r in fine_ref_edges]); fine_c = np.asarray([r[1] for r in fine_ref_edges])
    vbw = float(np.max(path_v) - np.min(path_v)); cbw = float(np.max(path_c) - np.min(path_c))
    path_grid_delta = max(
        abs(float(np.max(path_v) - np.max(fine_v))),
        abs(float(np.min(path_c) - np.min(fine_c))),
    )
    coarse_to_fine_delta = max(
        abs(float(vbm_row[0] - coarse_vbm_val)),
        abs(float(cbm_row[1] - coarse_cbm_val)),
    )
    k_conv_tol = _finite(
        config.get("uncertainty", {}).get("k_convergence_tol_eV", 5e-3),
        "uncertainty.k_convergence_tol_eV",
        nonnegative=True,
    )
    k_grid_converged = bool(coarse_to_fine_delta <= k_conv_tol)
    model_u = _finite(config.get("uncertainty", {}).get("model_uncertainty_eV", 0.0), "uncertainty.model_uncertainty_eV", nonnegative=True)
    uncertainty = (
        model_u
        + per_result.max_residual_eV
        + iso_result.max_residual_eV
        + per_result.max_orthogonality_defect
        + iso_result.max_orthogonality_defect
        + coarse_to_fine_delta
    )
    unresolved = (
        (not k_grid_converged)
        or indirect is None
        or indirect <= uncertainty
        or (indirect <= 0.020 and uncertainty > 0.10 * max(indirect, 0.0))
    )
    flags = sorted({f for kr in per_result.k_results for f in kr.certificate.suspect_state_flags} | {f for kr in iso_result.k_results for f in kr.certificate.suspect_state_flags})
    if not k_grid_converged and "k_refinement_unconverged" not in flags:
        flags.append("k_refinement_unconverged")
    if unresolved and "gap_unresolved" not in flags:
        flags.append("gap_unresolved")
    if tracked is not None and tracked.step_fidelities.size and float(np.min(tracked.step_fidelities)) < 0.5:
        flags.append("low_overlap_tracking_fidelity")
    vbm_w = _weights(periodic_mask, per_parts[3], per_parts[1], vbm_row[3][:, :1])
    cbm_w = _weights(periodic_mask, per_parts[3], per_parts[1], cbm_row[3][:, 1:2])
    iso_w = _weights(isolated_mask, iso_parts[3], iso_parts[1], ik.eigenvectors)
    region_weights = {
        "vbm": {k: float(v[0]) for k, v in vbm_w.items()},
        "cbm": {k: float(v[0]) for k, v in cbm_w.items()},
        "path": {k: np.asarray(v).tolist() for k, v in path_weights.items()},
        "isolated": {k: v.tolist() for k, v in iso_w.items()},
    }
    artifacts: Dict[str, str] = {}
    out = Path(out_dir) if out_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        import yaml
        config_text = yaml.safe_dump(config, sort_keys=False)
        (out / "energy_diagram_config.yaml").write_text(config_text, encoding="utf-8")
        artifacts = {
            "energy_diagram.svg": str(out / "energy_diagram.svg"),
            "energy_diagram.pdf": str(out / "energy_diagram.pdf"),
            "energy_diagram_bands.csv": str(out / "energy_diagram_bands.csv"),
            "energy_diagram_result.json": str(out / "energy_diagram_result.json"),
            "energy_diagram_config.yaml": str(out / "energy_diagram_config.yaml"),
        }
    per_ldl_count = int(per_result.interior_ldl_factorizations)
    hetero_meta: Dict[str, Any] = {
        "shell_thickness_nm": float(common["shell_thickness_nm"]),
        "periodic_shell_site_count": int(np.sum(per_parts[3])),
        "isolated_shell_site_count": int(np.sum(iso_parts[3])),
        "periodic_surface_site_count": int(np.sum(per_parts[4])),
        "isolated_surface_site_count": int(np.sum(iso_parts[4])),
    }
    if geom.get("shell_material") is not None:
        sh_card = get_material_card(str(geom["shell_material"]))
        hetero_meta["shell_material"] = str(geom["shell_material"])
        hetero_meta["shell_card_sha256"] = compute_material_card_sha256(sh_card)
    if "band_offset_eV" in geom:
        hetero_meta["band_offset_eV"] = float(geom["band_offset_eV"])
    if "barrier_eV" in geom:
        hetero_meta["barrier_eV"] = float(geom["barrier_eV"])

    result = EnergyDiagramMVPResult(
        periodic_spec=per_spec, isolated_spec=iso_spec, periodic_certificate=per_cert, isolated_certificate=iso_cert,
        window_certificates=tuple(per_result.certificates), isolated_window_certificate=ik.certificate,
        energy_zero_eV=float(zero), energy_zero_convention=convention,
        isolated_levels_eV=ik.eigenvalues_eV - zero, isolated_raw_levels_eV=ik.eigenvalues_eV.copy(),
        k_labels=tuple(label for label, _ in path), k_points_frac=all_k[path_idx], periodic_bands_eV=bands, tracked_bands=tracked,
        direct_gap_eV=float(direct), indirect_gap_eV=float(indirect), vbm_eV=vbm_row[0], cbm_eV=cbm_row[1],
        vbm_k_frac=tuple(float(v) for v in vbm_row[2]), cbm_k_frac=tuple(float(v) for v in cbm_row[2]),
        valence_bandwidth_eV=vbw, conduction_bandwidth_eV=cbw,
        k_refined_extrema={
            "path_vbm_eV": float(np.max(path_v)),
            "path_cbm_eV": float(np.min(path_c)),
            "coarse_grid_vbm_eV": float(np.max(coarse_v)),
            "coarse_grid_cbm_eV": float(np.min(coarse_c)),
            "grid_vbm_eV": float(np.max(fine_v)),
            "grid_cbm_eV": float(np.min(fine_c)),
            "path_grid_delta_eV": path_grid_delta,
            "coarse_to_fine_delta_eV": coarse_to_fine_delta,
            "k_convergence_tol_eV": k_conv_tol,
            "k_grid_converged": k_grid_converged,
            "coarse_grid_point_count": len(set(coarse_idx)),
            "grid_point_count": len(set(fine_idx)),
            "unique_solved_k_count": int(len(all_k)),
        },
        region_weights=region_weights, gap_uncertainty_eV=float(uncertainty), gap_status="gap unresolved" if unresolved else "resolved",
        suspect_state_flags=tuple(flags), artifacts=artifacts,
        metadata={
            "provenance": _provenance_record(config),
            "heterostructure": hetero_meta,
            "active_degrees_of_freedom": {
                "periodic": per_system.dimension,
                "isolated": iso_system.dimension,
                "periodic_interior": per_system.interior_dim,
                "periodic_contact": per_system.contact_dim,
            },
            "solver": {
                "periodic_path": per_result.solver_path,
                "isolated_path": iso_result.solver_path,
                "periodic_max_residual_eV": per_result.max_residual_eV,
                "isolated_max_residual_eV": iso_result.max_residual_eV,
                "periodic_max_orthogonality_defect": per_result.max_orthogonality_defect,
                "isolated_max_orthogonality_defect": iso_result.max_orthogonality_defect,
                "periodic_interior_ldl_factorizations": int(per_ldl_count),
                "unique_solved_k_count": int(len(all_k)),
            },
            "energy_reference_disclaimer": "Internal energy zero does not imply vacuum alignment, work functions, or equilibrium contact barriers.",
            "gap_disclaimer": "The eigenvalue/quasiparticle model gap is distinct from optical onset and mobility/transport gap; excitons, selection rules, disorder, and localization are not included.",
            "assumptions": [
                "Unpassivated explicit card unless passivation shifts are set",
                "Unstrained clean crystal",
                "Shell material SK blocks shifted by explicit band_offset_eV and surface barrier_eV",
                "No excitonic, electrostatic, disorder, or transport corrections",
            ],
            "raw_isolated_vbm_eV": float(iso_vbm),
            "raw_isolated_cbm_eV": float(iso_cbm),
        },
    )
    if out is not None:
        rows: List[Tuple[Any, ...]] = []
        for i, kp in enumerate(all_k[path_idx]):
            kr = krs[i]
            if tracked is not None and len(counts) == 1 and next(iter(counts)) > 0:
                energies = tracked.eigenvalues_eV[i]
                vectors = tracked.eigenvectors[i]
                residuals = kr.residuals_eV[tracked.permutations[i]]
            else:
                assert tracked is not None
                energies = tracked.eigenvalues_eV[i]
                vectors = tracked.eigenvectors[i]
                residuals = np.asarray([np.linalg.norm(per_system.apply_H_contact(kp, vectors[:, j]) - energies[j] * vectors[:, j]) for j in range(energies.size)])
            w = _weights(periodic_mask, per_parts[3], per_parts[1], vectors)
            label = result.k_labels[i]
            for j, e in enumerate(energies):
                rows.append(("periodic", i, label, *kp, j, float(e - zero), float(e), float(residuals[j]), float(w["core"][j]), float(w["shell"][j]), float(w["neck"][j])))
        for j, e in enumerate(ik.eigenvalues_eV):
            rows.append(("isolated", 0, "isolated", 0.0, 0.0, 0.0, j, float(e - zero), float(e), float(ik.residuals_eV[j]), float(iso_w["core"][j]), float(iso_w["shell"][j]), float(iso_w["neck"][j])))
        with (out / "energy_diagram_bands.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["kind", "k_index", "k_label", "kx_frac", "ky_frac", "kz_frac", "band_index", "energy_eV", "raw_energy_eV", "residual_eV", "core_weight", "shell_weight", "neck_weight"])
            writer.writerows(rows)
        (out / "energy_diagram_result.json").write_text(json.dumps(result.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        _write_plot(out / "energy_diagram", result, iso_w, {"core": np.asarray(path_weights["core"]), "shell": np.asarray(path_weights["shell"]), "neck": np.asarray(path_weights["neck"])})
    return result


__all__ = ["EnergyDiagramMVPResult", "run_energy_diagram_mvp"]
