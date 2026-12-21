"""Immutable boundary domain schemas and hopping-graph certification contracts.

Encodes physical invariants in immutable, JSON-serializable boundary types prior
to solver execution:
- ``RealizedCrystalSpec``: material card hash, spin-orbital dimension (10 vs 20),
  lattice type, pitch, repeat cells, core shape & truncation, crystallographic
  facet orientation (``"[001]"`` vs ``"<111>"``), explicit ``neck_mode``
  (``"epitaxial_contact"`` | ``"legacy_cylinder"`` | ``"ligand_gap"``),
  passivation rule, strain model, filling rule (``n_occ``), and energy zero.
- ``HoppingGraphCertificate`` & ``certify_hopping_graph``: realized nonzero
  tight-binding hopping graph connectivity, periodic cycle winding ranks
  ``d = rank{p_i + t_ij - p_j} in {0, 1, 2, 3}``, 2D vacuum isolation,
  periodic boundary/interior spin-orbital partition ``(B, I)`` for contact-block
  Schur reduction, neck throat atom cross-section, and winding-tree Bloch gauge
  null residual ``< 1e-12`` along every rank-0 axis.
- ``ObservableTarget``: target observable window, shift-invert pivots, k-path
  refinement grid, and ordered eigenvalue / residual / orthogonality tolerances.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse as sp
from scipy.spatial import cKDTree

CRYSTAL_CONTRACT_NECK_MODES: Tuple[str, ...] = (
    "epitaxial_contact",
    "legacy_cylinder",
    "ligand_gap",
)

VALID_CRYSTAL_LATTICES: Tuple[str, ...] = (
    "zincblende",
    "rocksalt",
    "perovskite",
)

VALID_FACET_ORIENTATIONS: Tuple[str, ...] = (
    "[001]",
    "<111>",
)

VALID_OBSERVABLE_KINDS: Tuple[str, ...] = (
    "window_spectrum_Ek",
    "band_edges",
    "global_or_local_LDOS",
    "optical_response",
    "reduced_network_export",
)

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return value.strip()


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value.strip()) is None:
        raise ValueError(f"{name} must be a 64-character hex SHA-256 digest, got {value!r}.")
    return value.strip().lower()


def _require_int(value: Any, name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    ival = int(value)
    if minimum is not None and ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}.")
    return ival


def _require_finite_float(
    value: Any,
    name: str,
    *,
    minimum: Optional[float] = None,
    strict_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if strict_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fval}.")
    if minimum is not None and fval < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {fval}.")
    return fval


def _freeze_json_value(value: Any) -> Any:
    """Recursively validate JSON-compatibility and freeze mutable containers."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float {value!r} is not allowed in canonical JSON schemas.")
        return fval
    if isinstance(value, np.ndarray):
        return _freeze_json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(v) for v in value)
    if isinstance(value, Mapping):
        frozen_dict = {str(k): _freeze_json_value(value[k]) for k in sorted(value.keys(), key=str)}
        return MappingProxyType(frozen_dict)
    raise TypeError(f"Unsupported value type {type(value)!r} in canonical JSON schema.")


def _thaw_json_value(value: Any) -> Any:
    """Convert frozen MappingProxyType / tuples into standard JSON dicts and lists."""
    if isinstance(value, Mapping):
        return {str(k): _thaw_json_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json_value(v) for v in value]
    return value


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(_thaw_json_value(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_facet_orientation(facet_orientation: Any) -> str:
    """Validate and normalize crystallographic facet orientation (``'[001]'`` or ``'<111>'``)."""
    raw = _require_nonempty_str(facet_orientation, "facet_orientation")
    compact = raw.replace(" ", "")
    aliases = {
        "[001]": "[001]",
        "001": "[001]",
        "<001>": "[001]",
        "(001)": "[001]",
        "<111>": "<111>",
        "[111]": "<111>",
        "111": "<111>",
        "(111)": "<111>",
    }
    if compact not in aliases:
        raise ValueError(
            f"Unsupported facet_orientation {facet_orientation!r}; expected one of {VALID_FACET_ORIENTATIONS}."
        )
    return aliases[compact]


def normalize_contract_neck_mode(neck_mode: Any) -> str:
    """Strictly validate explicit ``RealizedCrystalSpec`` ``neck_mode``."""
    if not isinstance(neck_mode, str):
        raise ValueError(
            f"neck_mode must be an explicit string in {CRYSTAL_CONTRACT_NECK_MODES}, got {neck_mode!r}."
        )
    mode = neck_mode.strip().lower()
    if mode not in CRYSTAL_CONTRACT_NECK_MODES:
        raise ValueError(
            f"Unsupported contract neck_mode {neck_mode!r}; expected one of {CRYSTAL_CONTRACT_NECK_MODES}."
        )
    return mode


def compute_material_card_sha256(material_card: Any) -> str:
    """Compute canonical SHA-256 digest of a material parameter card or preset name."""
    from dataclasses import asdict as _dc_asdict, is_dataclass as _is_dc

    card = material_card
    if isinstance(card, str):
        from kane3d.hamiltonians.materials_library import get_material_card

        card = get_material_card(card)
    if hasattr(card, "to_dict") and callable(card.to_dict):
        raw = card.to_dict()
    elif _is_dc(card) and not isinstance(card, type):
        raw = _dc_asdict(card)
    elif isinstance(card, Mapping):
        raw = dict(card)
    else:
        raise TypeError(f"Cannot serialize material_card of type {type(material_card)!r} for SHA-256.")

    def _json_safe(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, str)):
            return obj
        if isinstance(obj, (float, np.floating)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (list, tuple)):
            return [_json_safe(x) for x in obj]
        if isinstance(obj, Mapping):
            return {str(k): _json_safe(obj[k]) for k in sorted(obj.keys(), key=str)}
        return str(obj)

    safe_map = _json_safe(raw)
    canonical = json.dumps(safe_map, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_mask_sha256(mask: Any) -> str:
    """Compute canonical SHA-256 digest of a packed 2-bit ``QDMaskResult`` or 1-bit perovskite mask."""
    if hasattr(mask, "anion_codes") and hasattr(mask, "cation_codes"):
        payload = np.asarray(mask.anion_codes, dtype=np.uint8).tobytes() + np.asarray(
            mask.cation_codes, dtype=np.uint8
        ).tobytes()
        return hashlib.sha256(payload).hexdigest()
    if hasattr(mask, "site_bits"):
        return hashlib.sha256(np.asarray(mask.site_bits, dtype=np.uint8).tobytes()).hexdigest()
    if isinstance(mask, (bytes, bytearray)):
        return hashlib.sha256(bytes(mask)).hexdigest()
    raise TypeError(f"Unsupported mask object {type(mask)!r} for compute_mask_sha256.")


# ---------------------------------------------------------------------------
# 1. RealizedCrystalSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealizedCrystalSpec:
    """Immutable boundary specification of a realized atomistic crystal / QDSL supercell."""

    material_card_id: str
    card_sha256: str
    basis_orbitals_per_atom: int
    lattice_type: str
    target_pitch_nm: Tuple[float, float, float]
    realized_repeat_cells: Tuple[int, int, int]
    core_shape_and_truncation_q: Tuple[str, float]
    facet_orientation: str
    neck_mode: str
    passivation_rule: str
    strain_model: str
    filling_rule: Union[int, str]
    energy_zero_convention: str
    n_occ: Optional[int] = None
    spec_version: str = "crystal_contract.v1"
    neck_mode_version: str = "neck_mode.v2"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "material_card_id", _require_nonempty_str(self.material_card_id, "material_card_id")
        )
        object.__setattr__(self, "card_sha256", _require_sha256(self.card_sha256, "card_sha256"))

        b_orb = _require_int(self.basis_orbitals_per_atom, "basis_orbitals_per_atom")
        if b_orb not in (10, 20):
            raise ValueError(
                f"basis_orbitals_per_atom must be 10 (sp3s*+SOC) or 20 (sp3d5s*+SOC), got {b_orb}."
            )
        object.__setattr__(self, "basis_orbitals_per_atom", b_orb)

        lat = _require_nonempty_str(self.lattice_type, "lattice_type").lower()
        if lat not in VALID_CRYSTAL_LATTICES:
            raise ValueError(
                f"lattice_type must be one of {VALID_CRYSTAL_LATTICES}, got {self.lattice_type!r}."
            )
        object.__setattr__(self, "lattice_type", lat)

        raw_pitch: Any = self.target_pitch_nm
        if isinstance(raw_pitch, (int, float, np.number)) and not isinstance(raw_pitch, bool):
            p_val = _require_finite_float(raw_pitch, "target_pitch_nm", strict_positive=True)
            pitch_tup = (p_val, p_val, p_val)
        elif isinstance(raw_pitch, (list, tuple, np.ndarray)) and len(raw_pitch) == 3:
            pitch_tup = (
                _require_finite_float(raw_pitch[0], "target_pitch_nm[0]", strict_positive=True),
                _require_finite_float(raw_pitch[1], "target_pitch_nm[1]", strict_positive=True),
                _require_finite_float(raw_pitch[2], "target_pitch_nm[2]", strict_positive=True),
            )
        else:
            raise ValueError(
                f"target_pitch_nm must be a positive float or 3-tuple of positive floats, got {raw_pitch!r}."
            )
        object.__setattr__(self, "target_pitch_nm", pitch_tup)

        raw_rep: Any = self.realized_repeat_cells
        if isinstance(raw_rep, (int, np.integer)) and not isinstance(raw_rep, bool):
            r_val = _require_int(raw_rep, "realized_repeat_cells", minimum=1)
            rep_tup = (r_val, r_val, r_val)
        elif isinstance(raw_rep, (list, tuple, np.ndarray)) and len(raw_rep) == 3:
            rep_tup = (
                _require_int(raw_rep[0], "realized_repeat_cells[0]", minimum=1),
                _require_int(raw_rep[1], "realized_repeat_cells[1]", minimum=1),
                _require_int(raw_rep[2], "realized_repeat_cells[2]", minimum=1),
            )
        else:
            raise ValueError(
                f"realized_repeat_cells must be a positive integer or 3-tuple of positive integers, got {raw_rep!r}."
            )
        object.__setattr__(self, "realized_repeat_cells", rep_tup)

        raw_sq: Any = self.core_shape_and_truncation_q
        if isinstance(raw_sq, Mapping):
            shp_str = _require_nonempty_str(raw_sq.get("shape"), "core_shape_and_truncation_q.shape").lower()
            q_val = _require_finite_float(
                raw_sq.get("truncation_q", 0.0), "core_shape_and_truncation_q.truncation_q"
            )
        elif isinstance(raw_sq, (list, tuple)) and len(raw_sq) == 2:
            shp_str = _require_nonempty_str(raw_sq[0], "core_shape_and_truncation_q[0]").lower()
            q_val = _require_finite_float(raw_sq[1], "core_shape_and_truncation_q[1]")
        else:
            raise ValueError(
                "core_shape_and_truncation_q must be (shape_str, truncation_q_float) or "
                f"{{'shape': ..., 'truncation_q': ...}}, got {raw_sq!r}."
            )
        if not (0.0 <= q_val <= 1.0):
            raise ValueError(f"truncation_q must lie in [0, 1], got {q_val}.")
        object.__setattr__(self, "core_shape_and_truncation_q", (shp_str, q_val))

        object.__setattr__(self, "facet_orientation", normalize_facet_orientation(self.facet_orientation))
        object.__setattr__(self, "neck_mode", normalize_contract_neck_mode(self.neck_mode))
        object.__setattr__(self, "passivation_rule", _require_nonempty_str(self.passivation_rule, "passivation_rule"))
        object.__setattr__(self, "strain_model", _require_nonempty_str(self.strain_model, "strain_model"))

        fr = self.filling_rule
        n_occ_val = self.n_occ
        if isinstance(fr, (int, np.integer)) and not isinstance(fr, bool):
            fr_norm: Union[int, str] = _require_int(fr, "filling_rule", minimum=0)
            if n_occ_val is None:
                n_occ_val = int(fr_norm)
            else:
                n_occ_val = _require_int(n_occ_val, "n_occ", minimum=0)
                if n_occ_val != int(fr_norm):
                    raise ValueError(
                        f"Inconsistent integer filling_rule={fr_norm} and n_occ={n_occ_val}."
                    )
        elif isinstance(fr, str):
            fr_norm = _require_nonempty_str(fr, "filling_rule")
            if n_occ_val is not None:
                n_occ_val = _require_int(n_occ_val, "n_occ", minimum=0)
        else:
            raise ValueError(
                f"filling_rule must be a nonnegative integer (n_occ) or rule string, got {fr!r}."
            )
        object.__setattr__(self, "filling_rule", fr_norm)
        object.__setattr__(self, "n_occ", n_occ_val)

        object.__setattr__(
            self,
            "energy_zero_convention",
            _require_nonempty_str(self.energy_zero_convention, "energy_zero_convention"),
        )
        object.__setattr__(self, "spec_version", _require_nonempty_str(self.spec_version, "spec_version"))
        object.__setattr__(
            self, "neck_mode_version", _require_nonempty_str(self.neck_mode_version, "neck_mode_version")
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spec_version": self.spec_version,
            "neck_mode_version": self.neck_mode_version,
            "material_card_id": self.material_card_id,
            "card_sha256": self.card_sha256,
            "basis_orbitals_per_atom": self.basis_orbitals_per_atom,
            "lattice_type": self.lattice_type,
            "target_pitch_nm": list(self.target_pitch_nm),
            "realized_repeat_cells": list(self.realized_repeat_cells),
            "core_shape_and_truncation_q": [
                self.core_shape_and_truncation_q[0],
                self.core_shape_and_truncation_q[1],
            ],
            "facet_orientation": self.facet_orientation,
            "neck_mode": self.neck_mode,
            "passivation_rule": self.passivation_rule,
            "strain_model": self.strain_model,
            "filling_rule": self.filling_rule,
            "n_occ": self.n_occ,
            "energy_zero_convention": self.energy_zero_convention,
        }

    def spec_sha256(self) -> str:
        """Canonical SHA-256 digest over all normalized boundary fields."""
        return _canonical_json_sha256(self.to_dict())

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        payload = self.to_dict()
        payload["spec_sha256"] = self.spec_sha256()
        return json.dumps(payload, indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RealizedCrystalSpec":
        if not isinstance(raw, Mapping):
            raise ValueError(f"RealizedCrystalSpec.from_dict expected a mapping, got {type(raw).__name__}.")
        if "neck_mode" not in raw or raw["neck_mode"] is None:
            raise ValueError("RealizedCrystalSpec requires an explicit 'neck_mode' field.")
        spec = cls(
            material_card_id=raw["material_card_id"],
            card_sha256=raw["card_sha256"],
            basis_orbitals_per_atom=raw["basis_orbitals_per_atom"],
            lattice_type=raw["lattice_type"],
            target_pitch_nm=raw["target_pitch_nm"],  # type: ignore[arg-type]
            realized_repeat_cells=raw["realized_repeat_cells"],  # type: ignore[arg-type]
            core_shape_and_truncation_q=raw["core_shape_and_truncation_q"],  # type: ignore[arg-type]
            facet_orientation=raw["facet_orientation"],
            neck_mode=raw["neck_mode"],
            passivation_rule=raw["passivation_rule"],
            strain_model=raw["strain_model"],
            filling_rule=raw["filling_rule"],
            n_occ=raw.get("n_occ"),
            energy_zero_convention=raw["energy_zero_convention"],
            spec_version=raw.get("spec_version", "crystal_contract.v1"),
            neck_mode_version=raw.get("neck_mode_version", "neck_mode.v2"),
        )
        expected_sha = raw.get("spec_sha256")
        if expected_sha is not None and spec.spec_sha256() != str(expected_sha).strip().lower():
            raise ValueError(
                f"RealizedCrystalSpec spec_sha256 mismatch: expected {expected_sha!r}, "
                f"computed {spec.spec_sha256()!r}."
            )
        return spec

    @classmethod
    def from_json(cls, text: str) -> "RealizedCrystalSpec":
        data = json.loads(text)
        if not isinstance(data, Mapping):
            raise ValueError("RealizedCrystalSpec JSON must decode to a JSON object.")
        return cls.from_dict(data)

    @classmethod
    def from_mask_and_card(
        cls,
        mask: Any,
        material_card: Any,
        *,
        material_card_id: Optional[str] = None,
        neck_mode: Optional[str] = None,
        facet_orientation: Optional[str] = None,
        passivation_rule: str = "unpassivated",
        strain_model: str = "unstrained",
        filling_rule: Optional[Union[int, str]] = None,
        energy_zero_convention: str = "card_onsite_eV",
    ) -> "RealizedCrystalSpec":
        """Construct a validated ``RealizedCrystalSpec`` from a realized ``QDMaskResult`` and card."""
        from kane3d.hamiltonians.materials_library import get_material_card

        if isinstance(material_card, str):
            card_id = material_card if material_card_id is None else material_card_id
            card_obj = get_material_card(material_card)
        else:
            card_obj = material_card
            card_id = (
                material_card_id
                if material_card_id is not None
                else str(getattr(card_obj, "name", getattr(card_obj, "material", "custom_card")))
            )

        card_hash = compute_material_card_sha256(card_obj)
        n_spin_orb = 2 * len(getattr(card_obj, "orbitals"))
        meta = getattr(mask, "metadata", {}) or {}

        resolved_neck = neck_mode if neck_mode is not None else meta.get("neck_mode")
        if resolved_neck is None:
            raise ValueError(
                "Explicit neck_mode is required to construct RealizedCrystalSpec (mask metadata has no neck_mode)."
            )

        resolved_orient = (
            facet_orientation
            if facet_orientation is not None
            else meta.get("facet_orientation", "[001]")
        )
        shape_name = str(meta.get("dot_shape", meta.get("shape", "sphere")))
        trunc_q = float(meta.get("truncation_q", 0.0 if shape_name == "sphere" else 0.45))

        box_A = meta.get("box_A")
        if box_A is not None and len(box_A) == 3:
            pitch_nm = (0.1 * float(box_A[0]), 0.1 * float(box_A[1]), 0.1 * float(box_A[2]))
        else:
            rep = tuple(int(v) for v in mask.repeat)
            a_nm = 0.1 * float(mask.a_ref_A)
            pitch_nm = (rep[0] * a_nm, rep[1] * a_nm, rep[2] * a_nm)

        if filling_rule is None:
            counts = getattr(mask, "counts", {}) or {}
            n_an = int(counts.get("active_anions", counts.get("anion_active", 0)))
            n_cat = int(counts.get("active_cations", counts.get("cation_active", 0)))
            # Stoichiometric sp3s* / sp3d5s* valence filling (8 per anion + 2 per cation for rocksalt IV-VI,
            # or 4*active_atoms for tetrahedral II-VI/III-V; use exact electron rule by lattice)
            if str(mask.lattice).lower() == "rocksalt":
                n_occ_calc = 8 * n_an + 2 * n_cat
            else:
                n_occ_calc = 6 * n_an + 2 * n_cat
            resolved_filling: Union[int, str] = n_occ_calc
        else:
            resolved_filling = filling_rule

        rep_3 = (int(mask.repeat[0]), int(mask.repeat[1]), int(mask.repeat[2]))
        return cls(
            material_card_id=card_id,
            card_sha256=card_hash,
            basis_orbitals_per_atom=n_spin_orb,
            lattice_type=str(mask.lattice),
            target_pitch_nm=pitch_nm,
            realized_repeat_cells=rep_3,
            core_shape_and_truncation_q=(shape_name, trunc_q),
            facet_orientation=resolved_orient,
            neck_mode=str(resolved_neck),
            passivation_rule=passivation_rule,
            strain_model=strain_model,
            filling_rule=resolved_filling,
            energy_zero_convention=energy_zero_convention,
        )


# ---------------------------------------------------------------------------
# 2. HoppingGraphCertificate & certify_hopping_graph
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HoppingGraphCertificate:
    """Immutable certificate of periodic hopping connectivity, partition, and Bloch gauge."""

    mask_sha256: str
    active_atoms: int
    active_spin_orbitals: int
    total_box_sites: int
    n_components: int
    periodic_winding_ranks: Tuple[int, ...]
    vacuum_axis_rank: int
    crossing_bond_count: int
    contact_orbital_indices_B: Tuple[int, ...]
    interior_orbital_indices_I: Tuple[int, ...]
    min_neck_cross_section_atoms: int
    gauged_bloch_null_residual: float
    crossing_bonds_per_axis: Tuple[int, int, int] = (0, 0, 0)
    axis_winding_ranks_xyz: Tuple[int, int, int] = (0, 0, 0)
    axis_gauged_residuals_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis_raw_residuals_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rank0_axis_residual: float = 0.0
    neck_mode: Optional[str] = None
    certificate_version: str = "hopping_graph_cert.v1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "mask_sha256", _require_sha256(self.mask_sha256, "mask_sha256"))
        act_atoms = _require_int(self.active_atoms, "active_atoms", minimum=0)
        act_orbs = _require_int(self.active_spin_orbitals, "active_spin_orbitals", minimum=0)
        tot_sites = _require_int(self.total_box_sites, "total_box_sites", minimum=act_atoms)
        n_comp = _require_int(self.n_components, "n_components", minimum=0)
        object.__setattr__(self, "active_atoms", act_atoms)
        object.__setattr__(self, "active_spin_orbitals", act_orbs)
        object.__setattr__(self, "total_box_sites", tot_sites)
        object.__setattr__(self, "n_components", n_comp)

        ranks_tup = tuple(_require_int(r, "periodic_winding_rank", minimum=0) for r in self.periodic_winding_ranks)
        if len(ranks_tup) != n_comp:
            raise ValueError(
                f"len(periodic_winding_ranks)={len(ranks_tup)} must equal n_components={n_comp}."
            )
        if any(r > 3 for r in ranks_tup):
            raise ValueError(f"periodic_winding_ranks entries must lie in {{0, 1, 2, 3}}, got {ranks_tup}.")
        object.__setattr__(self, "periodic_winding_ranks", ranks_tup)

        vac_r = _require_int(self.vacuum_axis_rank, "vacuum_axis_rank", minimum=0)
        if vac_r not in (0, 1):
            raise ValueError(f"vacuum_axis_rank must lie in {{0, 1}}, got {vac_r}.")
        object.__setattr__(self, "vacuum_axis_rank", vac_r)

        object.__setattr__(
            self, "crossing_bond_count", _require_int(self.crossing_bond_count, "crossing_bond_count", minimum=0)
        )

        B_tup = tuple(_require_int(idx, "contact_orbital_indices_B", minimum=0) for idx in self.contact_orbital_indices_B)
        I_tup = tuple(_require_int(idx, "interior_orbital_indices_I", minimum=0) for idx in self.interior_orbital_indices_I)
        if len(B_tup) + len(I_tup) != act_orbs:
            raise ValueError(
                f"|B| ({len(B_tup)}) + |I| ({len(I_tup)}) must equal active_spin_orbitals ({act_orbs})."
            )
        # Fast O(N) partition completeness and strict ascending-order check (fail closed)
        seen = np.zeros(act_orbs, dtype=np.uint8)
        if B_tup:
            b_arr = np.asarray(B_tup, dtype=np.int64)
            if np.any(b_arr >= act_orbs):
                raise ValueError("contact_orbital_indices_B contains out-of-range indices.")
            if b_arr.size > 1 and np.any(np.diff(b_arr) <= 0):
                raise ValueError("contact_orbital_indices_B must be strictly sorted without duplicates.")
            seen[b_arr] += 1
        if I_tup:
            i_arr = np.asarray(I_tup, dtype=np.int64)
            if np.any(i_arr >= act_orbs):
                raise ValueError("interior_orbital_indices_I contains out-of-range indices.")
            if i_arr.size > 1 and np.any(np.diff(i_arr) <= 0):
                raise ValueError("interior_orbital_indices_I must be strictly sorted without duplicates.")
            seen[i_arr] += 1
        if not np.all(seen == 1):
            raise ValueError("(contact_orbital_indices_B, interior_orbital_indices_I) is not a disjoint partition.")
        object.__setattr__(self, "contact_orbital_indices_B", B_tup)
        object.__setattr__(self, "interior_orbital_indices_I", I_tup)

        object.__setattr__(
            self,
            "min_neck_cross_section_atoms",
            _require_int(self.min_neck_cross_section_atoms, "min_neck_cross_section_atoms", minimum=0),
        )
        g_res = _require_finite_float(
            self.gauged_bloch_null_residual, "gauged_bloch_null_residual", minimum=0.0
        )
        object.__setattr__(self, "gauged_bloch_null_residual", g_res)

        if len(self.crossing_bonds_per_axis) != 3:
            raise ValueError("crossing_bonds_per_axis must have length 3.")
        object.__setattr__(
            self,
            "crossing_bonds_per_axis",
            tuple(_require_int(v, "crossing_bonds_per_axis", minimum=0) for v in self.crossing_bonds_per_axis),
        )
        if len(self.axis_winding_ranks_xyz) != 3:
            raise ValueError("axis_winding_ranks_xyz must have length 3.")
        object.__setattr__(
            self,
            "axis_winding_ranks_xyz",
            tuple(_require_int(v, "axis_winding_ranks_xyz", minimum=0) for v in self.axis_winding_ranks_xyz),
        )
        if len(self.axis_gauged_residuals_xyz) != 3 or len(self.axis_raw_residuals_xyz) != 3:
            raise ValueError("axis_gauged_residuals_xyz and axis_raw_residuals_xyz must have length 3.")
        object.__setattr__(
            self,
            "axis_gauged_residuals_xyz",
            tuple(
                _require_finite_float(v, "axis_gauged_residuals_xyz", minimum=0.0)
                for v in self.axis_gauged_residuals_xyz
            ),
        )
        object.__setattr__(
            self,
            "axis_raw_residuals_xyz",
            tuple(
                _require_finite_float(v, "axis_raw_residuals_xyz", minimum=0.0)
                for v in self.axis_raw_residuals_xyz
            ),
        )
        r0_res = _require_finite_float(self.rank0_axis_residual, "rank0_axis_residual", minimum=0.0)
        object.__setattr__(self, "rank0_axis_residual", r0_res)

        if self.neck_mode is not None:
            from kane3d.schema.spec import normalize_neck_mode

            object.__setattr__(self, "neck_mode", normalize_neck_mode(self.neck_mode))
        object.__setattr__(
            self,
            "certificate_version",
            _require_nonempty_str(self.certificate_version, "certificate_version"),
        )

    @property
    def max_periodic_winding_rank(self) -> int:
        return max(self.periodic_winding_ranks, default=0)

    def assert_connectivity(
        self,
        *,
        expected_rank: Optional[int] = None,
        expected_periodic_winding_ranks: Optional[Sequence[int]] = None,
        require_single_component: Optional[bool] = None,
        require_vacuum_isolation: bool = False,
        vacuum_axis: int = 2,
        gauge_tol: float = 1e-12,
    ) -> "HoppingGraphCertificate":
        """Fail closed with ``ValueError`` if realized periodic connectivity or gauge invariants fail."""
        gtol = _require_finite_float(gauge_tol, "gauge_tol", strict_positive=True)
        if self.gauged_bloch_null_residual >= gtol:
            raise ValueError(
                f"Winding-tree Bloch gauge null check failed: gauged_bloch_null_residual="
                f"{self.gauged_bloch_null_residual:.3e} >= {gtol:.3e}."
            )
        if expected_periodic_winding_ranks is not None:
            exp_tup = tuple(int(r) for r in expected_periodic_winding_ranks)
            if self.periodic_winding_ranks != exp_tup:
                raise ValueError(
                    f"Periodic winding ranks mismatch: realized {self.periodic_winding_ranks} != expected {exp_tup}."
                )
        if expected_rank is not None:
            exp_r = _require_int(expected_rank, "expected_rank", minimum=0)
            if exp_r > 0:
                want_single = True if require_single_component is None else bool(require_single_component)
                if want_single and self.n_components != 1:
                    raise ValueError(
                        f"Intended connected d={exp_r} network split into {self.n_components} components "
                        f"with ranks {self.periodic_winding_ranks}."
                    )
                if self.max_periodic_winding_rank != exp_r:
                    raise ValueError(
                        f"Intended periodic dimension d={exp_r} failed closed: realized max winding rank is "
                        f"{self.max_periodic_winding_rank} (component ranks={self.periodic_winding_ranks})."
                    )
            else:
                if require_single_component and self.n_components != 1:
                    raise ValueError(
                        f"Expected 1 isolated component of rank 0, got {self.n_components} components."
                    )
                if any(r != 0 for r in self.periodic_winding_ranks):
                    raise ValueError(
                        f"Expected isolated rank-0 graph, but realized winding ranks {self.periodic_winding_ranks}."
                    )
        elif require_single_component and self.n_components != 1:
            raise ValueError(f"Expected single connected component, got {self.n_components}.")

        if require_vacuum_isolation:
            ax = _require_int(vacuum_axis, "vacuum_axis", minimum=0)
            if ax > 2:
                raise ValueError(f"vacuum_axis must be 0, 1, or 2, got {ax}.")
            if self.vacuum_axis_rank != 0 or self.axis_winding_ranks_xyz[ax] != 0:
                raise ValueError(
                    f"2D slab vacuum isolation violated along axis {ax}: vacuum_axis_rank={self.vacuum_axis_rank}, "
                    f"axis_winding_ranks_xyz={self.axis_winding_ranks_xyz}."
                )
            if self.crossing_bonds_per_axis[ax] != 0:
                raise ValueError(
                    f"2D slab vacuum isolation violated: {self.crossing_bonds_per_axis[ax]} bonds cross "
                    f"vacuum boundary along axis {ax}."
                )
            if self.axis_gauged_residuals_xyz[ax] >= gtol:
                raise ValueError(
                    f"Vacuum axis {ax} Bloch gauge null residual {self.axis_gauged_residuals_xyz[ax]:.3e} "
                    f">= {gtol:.3e}."
                )
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "certificate_version": self.certificate_version,
            "mask_sha256": self.mask_sha256,
            "neck_mode": self.neck_mode,
            "active_atoms": self.active_atoms,
            "active_spin_orbitals": self.active_spin_orbitals,
            "total_box_sites": self.total_box_sites,
            "n_components": self.n_components,
            "periodic_winding_ranks": list(self.periodic_winding_ranks),
            "vacuum_axis_rank": self.vacuum_axis_rank,
            "crossing_bond_count": self.crossing_bond_count,
            "crossing_bonds_per_axis": list(self.crossing_bonds_per_axis),
            "contact_orbital_indices_B": list(self.contact_orbital_indices_B),
            "interior_orbital_indices_I": list(self.interior_orbital_indices_I),
            "min_neck_cross_section_atoms": self.min_neck_cross_section_atoms,
            "gauged_bloch_null_residual": self.gauged_bloch_null_residual,
            "rank0_axis_residual": self.rank0_axis_residual,
            "axis_winding_ranks_xyz": list(self.axis_winding_ranks_xyz),
            "axis_gauged_residuals_xyz": list(self.axis_gauged_residuals_xyz),
            "axis_raw_residuals_xyz": list(self.axis_raw_residuals_xyz),
        }

    def certificate_sha256(self) -> str:
        return _canonical_json_sha256(self.to_dict())

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        payload = self.to_dict()
        payload["certificate_sha256"] = self.certificate_sha256()
        return json.dumps(payload, indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "HoppingGraphCertificate":
        if not isinstance(raw, Mapping):
            raise ValueError(f"HoppingGraphCertificate.from_dict expected mapping, got {type(raw).__name__}.")
        cert = cls(
            mask_sha256=raw["mask_sha256"],
            active_atoms=raw["active_atoms"],
            active_spin_orbitals=raw["active_spin_orbitals"],
            total_box_sites=raw["total_box_sites"],
            n_components=raw["n_components"],
            periodic_winding_ranks=tuple(raw["periodic_winding_ranks"]),
            vacuum_axis_rank=raw["vacuum_axis_rank"],
            crossing_bond_count=raw["crossing_bond_count"],
            contact_orbital_indices_B=tuple(raw["contact_orbital_indices_B"]),
            interior_orbital_indices_I=tuple(raw["interior_orbital_indices_I"]),
            min_neck_cross_section_atoms=raw["min_neck_cross_section_atoms"],
            gauged_bloch_null_residual=raw["gauged_bloch_null_residual"],
            crossing_bonds_per_axis=tuple(raw.get("crossing_bonds_per_axis", (0, 0, 0))),  # type: ignore[arg-type]
            axis_winding_ranks_xyz=tuple(raw.get("axis_winding_ranks_xyz", (0, 0, 0))),  # type: ignore[arg-type]
            axis_gauged_residuals_xyz=tuple(raw.get("axis_gauged_residuals_xyz", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
            axis_raw_residuals_xyz=tuple(raw.get("axis_raw_residuals_xyz", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
            rank0_axis_residual=raw.get("rank0_axis_residual", raw["gauged_bloch_null_residual"]),
            neck_mode=raw.get("neck_mode"),
            certificate_version=raw.get("certificate_version", "hopping_graph_cert.v1"),
        )
        expected_sha = raw.get("certificate_sha256")
        if expected_sha is not None and cert.certificate_sha256() != str(expected_sha).strip().lower():
            raise ValueError(
                f"HoppingGraphCertificate certificate_sha256 mismatch: expected {expected_sha!r}, "
                f"computed {cert.certificate_sha256()!r}."
            )
        return cert

    @classmethod
    def from_json(cls, text: str) -> "HoppingGraphCertificate":
        data = json.loads(text)
        if not isinstance(data, Mapping):
            raise ValueError("HoppingGraphCertificate JSON must decode to a JSON object.")
        return cls.from_dict(data)

    def to_runtime_certificate(
        self,
        *,
        card_sha256: str,
        executed_solver_path: str,
        nonzero_perturbation_response: float,
        expected_periodic_winding_ranks: Optional[Sequence[int]] = None,
        unused_config_fields: int = 0,
    ) -> Dict[str, Any]:
        """Export a runtime connectivity certificate compatible with ``scripts/verify_release_gates.py``."""
        graph_dict = self.to_dict()
        if expected_periodic_winding_ranks is not None:
            graph_dict["expected_periodic_winding_ranks"] = [int(r) for r in expected_periodic_winding_ranks]
        graph_dict["nonzero_perturbation_response"] = float(nonzero_perturbation_response)
        return {
            "executed_solver_path": _require_nonempty_str(executed_solver_path, "executed_solver_path"),
            "card_sha256": _require_sha256(card_sha256, "card_sha256"),
            "mask_sha256": self.mask_sha256,
            "unused_config_fields": _require_int(unused_config_fields, "unused_config_fields", minimum=0),
            "nonzero_perturbation_response": float(nonzero_perturbation_response),
            "HoppingGraphCertificate": graph_dict,
        }


def _compute_winding_components_and_cross_section(
    n_atoms: int,
    pairs: np.ndarray,
    shifts: np.ndarray,
) -> Tuple[
    np.ndarray,
    Tuple[int, ...],
    Tuple[int, int, int],
    int,
    Tuple[int, int, int],
    np.ndarray,
    int,
]:
    """Compute winding-tree integer coordinates ``p``, component ranks, crossing bonds, and neck throat."""
    p = np.zeros((n_atoms, 3), dtype=np.int64)
    if n_atoms == 0:
        return p, (), (0, 0, 0), 0, (0, 0, 0), np.empty(0, dtype=np.int64), 0

    graph: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(n_atoms)]
    for (ia, ja), s_vec in zip(pairs, shifts):
        i_int, j_int = int(ia), int(ja)
        s_arr = np.asarray(s_vec, dtype=np.int64)
        graph[i_int].append((j_int, s_arr))
        graph[j_int].append((i_int, -s_arr))

    visited = np.zeros(n_atoms, dtype=bool)
    comp_id = np.full(n_atoms, -1, dtype=np.int32)
    comp_ranks: List[int] = []
    all_cycles: List[Tuple[int, int, int]] = []

    c_idx = 0
    for root in range(n_atoms):
        if visited[root]:
            continue
        visited[root] = True
        comp_id[root] = c_idx
        stack = [root]
        cycles_set = set()
        while stack:
            u = stack.pop()
            for v, s_uv in graph[u]:
                if not visited[v]:
                    p[v] = p[u] + s_uv
                    visited[v] = True
                    comp_id[v] = c_idx
                    stack.append(v)
                else:
                    cyc = (
                        int(p[u, 0] + s_uv[0] - p[v, 0]),
                        int(p[u, 1] + s_uv[1] - p[v, 1]),
                        int(p[u, 2] + s_uv[2] - p[v, 2]),
                    )
                    if cyc != (0, 0, 0):
                        cycles_set.add(cyc)
        if cycles_set:
            cyc_mat = np.array(sorted(cycles_set), dtype=np.float64)
            rank_c = int(np.linalg.matrix_rank(cyc_mat))
            all_cycles.extend(cycles_set)
        else:
            rank_c = 0
        comp_ranks.append(rank_c)
        c_idx += 1

    if all_cycles:
        all_cyc_mat = np.array(all_cycles, dtype=np.int64)
        axis_ranks = (
            int(np.any(all_cyc_mat[:, 0] != 0)),
            int(np.any(all_cyc_mat[:, 1] != 0)),
            int(np.any(all_cyc_mat[:, 2] != 0)),
        )
    else:
        axis_ranks = (0, 0, 0)

    if pairs.size > 0:
        cross_mask = np.any(shifts != 0, axis=1)
        crossing_bond_count = int(np.sum(cross_mask))
        crossing_per_axis = (
            int(np.sum(shifts[:, 0] != 0)),
            int(np.sum(shifts[:, 1] != 0)),
            int(np.sum(shifts[:, 2] != 0)),
        )
        contact_atoms = np.unique(pairs[cross_mask]).astype(np.int64) if crossing_bond_count > 0 else np.empty(0, dtype=np.int64)
    else:
        crossing_bond_count = 0
        crossing_per_axis = (0, 0, 0)
        contact_atoms = np.empty(0, dtype=np.int64)

    # Minimum single-neck cross-section in atoms across periodic cell-boundary throat clusters
    # on periodically winding components (rank > 0).
    max_rank = max(comp_ranks, default=0)
    if max_rank == 0 or pairs.size == 0:
        min_cross_atoms = 0
    else:
        throat_counts: List[int] = []
        comp_ranks_arr = np.asarray(comp_ranks, dtype=np.int32)
        for ax in range(3):
            if axis_ranks[ax] == 0:
                continue
            # Collect directed boundary-crossing edges (u_neg -> v_pos) with positive shift along ax
            # belonging to components with periodic winding rank > 0
            ax_edges: List[Tuple[int, int]] = []
            for (ia, ja), s_vec in zip(pairs, shifts):
                i_int, j_int = int(ia), int(ja)
                if comp_ranks_arr[comp_id[i_int]] <= 0:
                    continue
                sa = int(s_vec[ax])
                if sa > 0:
                    ax_edges.append((i_int, j_int))
                elif sa < 0:
                    ax_edges.append((j_int, i_int))
            if not ax_edges:
                continue
            # Partition boundary-crossing edges into individual neck throats via bipartite
            # (left-endpoint, right-endpoint) components where same-side endpoints link ONLY
            # through non-ax-crossing bonds (s_vec[ax] == 0), preventing self-winding 1-cell
            # loops from merging independent throats across the cut plane.
            left_ep_set = {u_e for u_e, _ in ax_edges}
            right_ep_set = {v_e for _, v_e in ax_edges}
            bip_nodes = [(u_e, 0) for u_e in sorted(left_ep_set)] + [
                (v_e, 1) for v_e in sorted(right_ep_set)
            ]
            throat_adj_bip: Dict[Tuple[int, int], List[Tuple[int, int]]] = {nd: [] for nd in bip_nodes}
            for u_e, v_e in ax_edges:
                throat_adj_bip[(u_e, 0)].append((v_e, 1))
                throat_adj_bip[(v_e, 1)].append((u_e, 0))
            for (ia, ja), s_vec in zip(pairs, shifts):
                if int(s_vec[ax]) != 0:
                    continue
                i_int, j_int = int(ia), int(ja)
                if i_int in left_ep_set and j_int in left_ep_set:
                    throat_adj_bip[(i_int, 0)].append((j_int, 0))
                    throat_adj_bip[(j_int, 0)].append((i_int, 0))
                if i_int in right_ep_set and j_int in right_ep_set:
                    throat_adj_bip[(i_int, 1)].append((j_int, 1))
                    throat_adj_bip[(j_int, 1)].append((i_int, 1))
            seen_bip: set[Tuple[int, int]] = set()
            for start_nd in bip_nodes:
                if start_nd in seen_bip:
                    continue
                seen_bip.add(start_nd)
                l_cl: set[int] = set()
                r_cl: set[int] = set()
                q_bip = deque([start_nd])
                while q_bip:
                    a_cur, side_cur = q_bip.popleft()
                    if side_cur == 0:
                        l_cl.add(a_cur)
                    else:
                        r_cl.add(a_cur)
                    for nb_nd in throat_adj_bip[(a_cur, side_cur)]:
                        if nb_nd not in seen_bip:
                            seen_bip.add(nb_nd)
                            q_bip.append(nb_nd)
                if l_cl and r_cl:
                    throat_counts.append(min(len(l_cl), len(r_cl)))
        min_cross_atoms = min(throat_counts) if throat_counts else 0

    return (
        p,
        tuple(comp_ranks),
        axis_ranks,
        crossing_bond_count,
        crossing_per_axis,
        contact_atoms,
        int(min_cross_atoms),
    )


def certify_hopping_graph(
    mask_or_blocks: Any,
    material_card: Any = None,
    *,
    spec: Optional[RealizedCrystalSpec] = None,
    basis_orbitals_per_atom: Optional[int] = None,
    expected_rank: Optional[int] = None,
    expected_periodic_winding_ranks: Optional[Sequence[int]] = None,
    require_single_component: Optional[bool] = None,
    require_vacuum_isolation: Optional[bool] = None,
    vacuum_axis: int = 2,
    hop_tol: float = 1e-12,
    gauge_tol: float = 1e-12,
    k_probes: Sequence[Tuple[float, float, float]] = (
        (0.173, 0.0, 0.0),
        (0.0, 0.293, 0.0),
        (0.0, 0.0, 0.413),
    ),
    passivation_anion_shift_eV: Optional[float] = None,
    passivation_cation_shift_eV: Optional[float] = None,
    include_nnn: bool = False,
    seed: int = 311,
) -> HoppingGraphCertificate:
    """Build realized nonzero hopping graph, compute winding ranks & ``(B, I)``, and test Bloch gauge.

    Supports either:
    1. A ``QDMaskResult`` ``mask`` (with optional ``material_card`` or ``spec``) — inspects all
       realized nonzero tight-binding hopping blocks ``||T_ij||_max > hop_tol`` and runs the
       winding-tree Bloch gauge null test ``U_ii = exp(2*pi*i k . q_i)`` against the matrix-free
       CPU stencil along every coordinate axis.
    2. A real-space translation CSR dictionary ``{R_ijk: H_R_csr}`` (e.g. ``model.real_space_blocks()``)
       with ``basis_orbitals_per_atom`` — extracts all nonzero atom-to-atom blocks across ``R in Z^3``
       and certifies periodic winding ranks and winding-tree Bloch gauge residuals directly on CSR.

    Fails closed (``ValueError``) if ``expected_rank`` / ``expected_periodic_winding_ranks``,
    2D vacuum isolation, or ``gauged_bloch_null_residual < gauge_tol`` along any rank-0 axis
    is violated.
    """
    htol = _require_finite_float(hop_tol, "hop_tol", minimum=0.0)
    gtol = _require_finite_float(gauge_tol, "gauge_tol", strict_positive=True)
    if len(k_probes) != 3:
        raise ValueError(f"k_probes must contain 3 probe wavevectors along x, y, z; got {len(k_probes)}.")
    validated_k_probes: List[Tuple[float, float, float]] = []
    for ax_k, raw_kp in enumerate(k_probes):
        if len(raw_kp) != 3:
            raise ValueError(f"k_probes[{ax_k}] must be a 3-vector, got {raw_kp!r}.")
        kp = (
            _require_finite_float(raw_kp[0], f"k_probes[{ax_k}][0]"),
            _require_finite_float(raw_kp[1], f"k_probes[{ax_k}][1]"),
            _require_finite_float(raw_kp[2], f"k_probes[{ax_k}][2]"),
        )
        for other_ax in range(3):
            if other_ax != ax_k and abs(kp[other_ax]) > 1e-15:
                raise ValueError(
                    f"k_probes[{ax_k}]={kp} must point strictly along axis {ax_k} (off-axis component nonzero)."
                )
        frac_mod = abs(kp[ax_k] - round(kp[ax_k]))
        if frac_mod <= 1e-6:
            raise ValueError(
                f"k_probes[{ax_k}]={kp} has trivial integer/zero wavevector component along axis {ax_k}."
            )
        validated_k_probes.append(kp)
    k_probes = tuple(validated_k_probes)

    card_arg = material_card
    resolved_spec_card: Any = None
    if spec is not None:
        from kane3d.hamiltonians.materials_library import ALL_MATERIAL_CARDS, get_material_card

        if not isinstance(spec, RealizedCrystalSpec):
            raise TypeError(f"spec must be a RealizedCrystalSpec instance, got {type(spec).__name__}.")
        try:
            resolved_spec_card = get_material_card(spec.material_card_id)
        except Exception:
            by_name = [
                c_val
                for c_val in ALL_MATERIAL_CARDS.values()
                if str(getattr(c_val, "name", "")).strip().lower() == str(spec.material_card_id).strip().lower()
            ]
            if len(by_name) == 1:
                resolved_spec_card = by_name[0]
            elif (
                card_arg is not None
                and not isinstance(card_arg, str)
                and str(getattr(card_arg, "name", "")).strip() == str(spec.material_card_id).strip()
            ):
                resolved_spec_card = card_arg
            else:
                raise ValueError(
                    f"Unresolved spec.material_card_id={spec.material_card_id!r}; refusing silent fallback "
                    "to scalar lattice mode."
                )

        assert resolved_spec_card is not None
        spec_card_sha = compute_material_card_sha256(resolved_spec_card)
        if spec_card_sha != spec.card_sha256:
            raise ValueError(
                f"spec.card_sha256 mismatch for material_card_id={spec.material_card_id!r}: "
                f"spec has {spec.card_sha256!r}, resolved card has {spec_card_sha!r}."
            )
        spec_card_ldim = 2 * len(getattr(resolved_spec_card, "orbitals"))
        if spec_card_ldim != int(spec.basis_orbitals_per_atom):
            raise ValueError(
                f"spec.basis_orbitals_per_atom={spec.basis_orbitals_per_atom} mismatches "
                f"resolved card spin-orbitals={spec_card_ldim}."
            )

        if card_arg is not None:
            try:
                explicit_card_obj = get_material_card(card_arg) if isinstance(card_arg, str) else card_arg
            except Exception as exc:
                raise ValueError(f"Unresolved material_card={card_arg!r}.") from exc
            explicit_sha = compute_material_card_sha256(explicit_card_obj)
            if explicit_sha != spec.card_sha256 or explicit_sha != spec_card_sha:
                raise ValueError(
                    f"spec.card_sha256 / material_card_id mismatch against material_card: spec has {spec.card_sha256!r} "
                    f"(resolved {spec.material_card_id!r} -> {spec_card_sha!r}), material_card has {explicit_sha!r}."
                )
            explicit_ldim = 2 * len(getattr(explicit_card_obj, "orbitals"))
            if explicit_ldim != int(spec.basis_orbitals_per_atom):
                raise ValueError(
                    f"spec.basis_orbitals_per_atom={spec.basis_orbitals_per_atom} mismatches "
                    f"material_card spin-orbitals={explicit_ldim}."
                )
            card_arg = explicit_card_obj
        else:
            card_arg = resolved_spec_card

        if basis_orbitals_per_atom is not None and int(basis_orbitals_per_atom) != int(spec.basis_orbitals_per_atom):
            raise ValueError(
                f"Explicit basis_orbitals_per_atom={basis_orbitals_per_atom} mismatches "
                f"spec.basis_orbitals_per_atom={spec.basis_orbitals_per_atom}."
            )

    # Branch A: Real-space CSR translation blocks {R: H_R}
    if isinstance(mask_or_blocks, Mapping):
        blocks_map: Mapping[Tuple[int, int, int], sp.spmatrix] = mask_or_blocks
        if not blocks_map:
            raise ValueError("real_space_blocks mapping must be non-empty.")
        sample_mat = next(iter(blocks_map.values()))
        total_dim = int(sample_mat.shape[0])
        ldim = (
            int(basis_orbitals_per_atom)
            if basis_orbitals_per_atom is not None
            else (int(spec.basis_orbitals_per_atom) if spec is not None else 10)
        )
        if total_dim % ldim != 0:
            raise ValueError(f"CSR dimension {total_dim} is not divisible by basis_orbitals_per_atom={ldim}.")
        n_act = total_dim // ldim

        # Canonicalize every CSR translation block (sum_duplicates + eliminate_zeros + sort_indices)
        # BEFORE extracting nonzero graph edges so duplicate cancelling entries never create phantom bonds.
        canonical_blocks: Dict[Tuple[int, int, int], sp.csr_matrix] = {}
        for R_key, H_R_raw in blocks_map.items():
            rk = (int(R_key[0]), int(R_key[1]), int(R_key[2]))
            if H_R_raw.shape != (total_dim, total_dim):
                raise ValueError(
                    f"CSR block R={rk} has shape {H_R_raw.shape}, expected {(total_dim, total_dim)}."
                )
            csr_mat = H_R_raw.tocsr().copy()
            csr_mat.sum_duplicates()
            csr_mat.eliminate_zeros()
            csr_mat.sort_indices()
            if rk in canonical_blocks:
                merged = (canonical_blocks[rk] + csr_mat).tocsr()
                merged.sum_duplicates()
                merged.eliminate_zeros()
                merged.sort_indices()
                canonical_blocks[rk] = merged
            else:
                canonical_blocks[rk] = csr_mat

        # V03 Operator Hermiticity Certificate: verify finite entries and H(R) == H(-R)^dagger
        for rk, csr_R in canonical_blocks.items():
            if csr_R.nnz > 0 and not np.all(np.isfinite(csr_R.data)):
                raise ValueError(f"Non-finite entries in real-space Hamiltonian block R={rk}.")
            neg_rk = (-rk[0], -rk[1], -rk[2])
            csr_neg = canonical_blocks.get(neg_rk)
            scale_r = max(1.0, float(np.max(np.abs(csr_R.data)))) if csr_R.nnz > 0 else 1.0
            if csr_neg is None:
                if csr_R.nnz > 0 and float(np.max(np.abs(csr_R.data))) > max(1e-12 * scale_r, float(hop_tol)):
                    raise ValueError(
                        f"Non-Hermitian real-space operator: block R={rk} is nonzero but conjugate partner R={neg_rk} is missing."
                    )
            else:
                diff_r = (csr_R - csr_neg.conj().T).tocsr()
                diff_r.eliminate_zeros()
                err_r = float(np.max(np.abs(diff_r.data))) if diff_r.nnz > 0 else 0.0
                if err_r > 1e-12 * scale_r:
                    raise ValueError(
                        f"Non-Hermitian real-space operator at R={rk}: ||H(R) - H(-R)^dagger||_max = {err_r:.3e} eV."
                    )

        edge_dict: Dict[Tuple[int, int, int, int, int], bool] = {}
        for (rx, ry, rz), csr_R in canonical_blocks.items():
            coo = csr_R.tocoo()
            if coo.nnz == 0:
                continue
            keep = np.abs(coo.data) > float(hop_tol)
            ra = (coo.row[keep] // ldim).astype(np.int64)
            ca = (coo.col[keep] // ldim).astype(np.int64)
            for ia_i, ja_i in zip(ra.tolist(), ca.tolist()):
                if ia_i == ja_i and (rx, ry, rz) == (0, 0, 0):
                    continue
                # Canonical undirected key (min -> max) with shift t_{u->v} = R if H_R[u, v] = <u,0|H|v,R>
                if ia_i < ja_i or (ia_i == ja_i and (rx, ry, rz) > (0, 0, 0)):
                    edge_dict[(ia_i, ja_i, rx, ry, rz)] = True
                elif ia_i > ja_i or (ia_i == ja_i and (rx, ry, rz) < (0, 0, 0)):
                    edge_dict[(ja_i, ia_i, -rx, -ry, -rz)] = True

        if edge_dict:
            keys_sorted = sorted(edge_dict.keys())
            pairs = np.array([[k[0], k[1]] for k in keys_sorted], dtype=np.int64)
            shifts = np.array([[k[2], k[3], k[4]] for k in keys_sorted], dtype=np.int64)
        else:
            pairs = np.empty((0, 2), dtype=np.int64)
            shifts = np.empty((0, 3), dtype=np.int64)

        (
            p_tree,
            comp_ranks,
            axis_ranks,
            crossing_cnt,
            crossing_axes,
            contact_atoms,
            min_cross,
        ) = _compute_winding_components_and_cross_section(n_act, pairs, shifts)

        def _H_apply_csr(x_vec: np.ndarray, k_vec: Sequence[float]) -> np.ndarray:
            kf = np.asarray(k_vec, dtype=np.float64)
            acc = np.zeros_like(x_vec, dtype=np.complex128)
            for R_key, H_R in canonical_blocks.items():
                r_arr = np.array([R_key[0], R_key[1], R_key[2]], dtype=np.float64)
                acc += np.exp(2j * np.pi * float(np.dot(kf, r_arr))) * (H_R @ x_vec)
            return acc

        q_coords = p_tree.astype(np.float64)
        csr_hasher = hashlib.sha256()
        csr_hasher.update(f"dim={total_dim};ldim={ldim};n_act={n_act};".encode("utf-8"))
        for R_key in sorted(canonical_blocks.keys()):
            rx, ry, rz = R_key
            csr_mat = canonical_blocks[R_key]
            csr_hasher.update(f"R=({rx},{ry},{rz});".encode("utf-8"))
            csr_hasher.update(np.asarray(csr_mat.indptr, dtype=np.int64).tobytes())
            csr_hasher.update(np.asarray(csr_mat.indices, dtype=np.int64).tobytes())
            csr_hasher.update(np.asarray(csr_mat.data, dtype=np.complex128).tobytes())
        mask_hash = csr_hasher.hexdigest()
        total_box_sites = n_act
        neck_mode_meta: Optional[str] = spec.neck_mode if spec is not None else None
        is_2d_meta = False

    # Branch B: Packed 2-bit QDMaskResult
    else:
        from kane3d.gpu_tb.qd_geometries import _normalize_shape, atom_positions_A
        from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil, unpack_2bit
        from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil
        from kane3d.hamiltonians.layer0_symmetry import build_canonical_hopping_table_from_mask
        from kane3d.hamiltonians.materials_library import get_material_card

        mask = mask_or_blocks
        mask_hash = compute_mask_sha256(mask)
        meta = getattr(mask, "metadata", {}) or {}
        if spec is not None:
            mask_lat = str(mask.lattice).strip().lower()
            spec_lat = str(spec.lattice_type).strip().lower()
            if mask_lat != spec_lat:
                raise ValueError(
                    f"spec.lattice_type={spec.lattice_type!r} mismatches mask.lattice={mask.lattice!r}."
                )
            mask_rep = tuple(int(v) for v in mask.repeat)
            if mask_rep != tuple(int(v) for v in spec.realized_repeat_cells):
                raise ValueError(
                    f"spec.realized_repeat_cells={spec.realized_repeat_cells} mismatches mask.repeat={mask_rep}."
                )
            if meta.get("neck_mode") is not None:
                mask_neck = normalize_contract_neck_mode(str(meta["neck_mode"]))
                if mask_neck != spec.neck_mode:
                    raise ValueError(
                        f"spec.neck_mode={spec.neck_mode!r} mismatches mask metadata neck_mode={mask_neck!r}."
                    )
            raw_mask_shape = meta.get("dot_shape", meta.get("shape"))
            if raw_mask_shape is not None:
                norm_m_shp = _normalize_shape(str(raw_mask_shape))
                norm_s_shp = _normalize_shape(str(spec.core_shape_and_truncation_q[0]))
                if norm_m_shp != norm_s_shp:
                    raise ValueError(
                        f"spec core shape {spec.core_shape_and_truncation_q[0]!r} mismatches "
                        f"mask shape {raw_mask_shape!r}."
                    )
            if "truncation_q" in meta and meta["truncation_q"] is not None:
                mq = float(meta["truncation_q"])
                sq = float(spec.core_shape_and_truncation_q[1])
                if abs(mq - sq) > 1e-9:
                    raise ValueError(
                        f"spec truncation_q={sq} mismatches mask metadata truncation_q={mq}."
                    )

        neck_mode_meta = spec.neck_mode if spec is not None else meta.get("neck_mode")
        is_2d_meta = bool(meta.get("is_2d_slab", False))

        codes = np.stack(
            [unpack_2bit(mask.anion_codes, mask.n_prim), unpack_2bit(mask.cation_codes, mask.n_prim)],
            axis=-1,
        ).reshape(-1)
        active_ids = np.flatnonzero(codes > 0)
        n_act = int(active_ids.size)
        total_box_sites = int(mask.n_atoms)
        repeat = tuple(int(v) for v in mask.repeat)
        a_ref = float(mask.a_ref_A)
        box = np.asarray(repeat, dtype=np.float64) * a_ref
        lat = str(mask.lattice).strip().lower()

        xyz = atom_positions_A(repeat, a_ref, lat).reshape(-1, 3)[active_ids] % box
        xyz[np.isclose(xyz, box, atol=1e-9, rtol=0.0)] = 0.0

        if card_arg is not None:
            card_obj: Any = get_material_card(card_arg) if isinstance(card_arg, str) else card_arg
            if basis_orbitals_per_atom is not None:
                card_ldim = 2 * len(getattr(card_obj, "orbitals"))
                if int(basis_orbitals_per_atom) != card_ldim:
                    raise ValueError(
                        f"basis_orbitals_per_atom={basis_orbitals_per_atom} mismatches "
                        f"material_card spin-orbitals={card_ldim}."
                    )
            if lat == "rocksalt":
                p_an = 0.0 if passivation_anion_shift_eV is None else float(passivation_anion_shift_eV)
                p_cat = 0.0 if passivation_cation_shift_eV is None else float(passivation_cation_shift_eV)
            else:
                p_an = -15.0 if passivation_anion_shift_eV is None else float(passivation_anion_shift_eV)
                p_cat = 15.0 if passivation_cation_shift_eV is None else float(passivation_cation_shift_eV)

            table, stencil, active_dofs = build_canonical_hopping_table_from_mask(
                mask,
                card_obj,
                include_nnn=bool(include_nnn),
                passivation_anion_shift_eV=p_an,
                passivation_cation_shift_eV=p_cat,
            )
            ldim = int(table.local_dim)
            if table.hopping_blocks.shape[0] > 0:
                nz_mask = np.max(np.abs(table.hopping_blocks), axis=(1, 2)) > float(hop_tol)
                pairs = np.column_stack(
                    [table.src_atoms[nz_mask], table.dst_atoms[nz_mask]]
                ).astype(np.int64)
                shifts = table.cell_shifts[nz_mask].astype(np.int64)
            else:
                pairs = np.empty((0, 2), dtype=np.int64)
                shifts = np.empty((0, 3), dtype=np.int64)

            def _H_apply_mask(x_vec: np.ndarray, k_vec: Sequence[float]) -> np.ndarray:
                stencil.set_k_frac(tuple(float(v) for v in k_vec))
                full = np.zeros(stencil.dimension, dtype=np.complex128)
                full[active_dofs] = x_vec
                return stencil.matvec_cpu(full)[active_dofs]

            H_apply: Callable[[np.ndarray, Sequence[float]], np.ndarray] = _H_apply_mask
        else:
            # Pure lattice hopping certification when no material card is supplied
            ldim = (
                int(basis_orbitals_per_atom)
                if basis_orbitals_per_atom is not None
                else (int(spec.basis_orbitals_per_atom) if spec is not None else 20)
            )
            spacing = a_ref * (0.5 if lat == "rocksalt" else (math.sqrt(3.0) / 4.0))
            if n_act > 0:
                raw_pairs = cKDTree(xyz, boxsize=box).query_pairs(spacing * 1.000001, output_type="ndarray")
            else:
                raw_pairs = np.empty((0, 2), dtype=np.int64)
            if raw_pairs.size > 0:
                pairs = raw_pairs.astype(np.int64)
                u_idx, v_idx = pairs[:, 0], pairs[:, 1]
                shifts = -np.rint((xyz[v_idx] - xyz[u_idx]) / box).astype(np.int64)
                if not np.allclose(np.linalg.norm(xyz[v_idx] - xyz[u_idx] + shifts * box, axis=1), spacing):
                    raise ValueError("Active site coordinates lie off expected FCC sublattice spacing.")
            else:
                pairs = np.empty((0, 2), dtype=np.int64)
                shifts = np.empty((0, 3), dtype=np.int64)

            # Build primitive-gauge scalar Bloch operator matching stencil primitive gauge
            offset_prim = np.zeros_like(xyz)
            if lat == "rocksalt":
                offset_prim[active_ids % 2 == 0, 0] = 0.5 * a_ref
            else:
                offset_prim[active_ids % 2 == 1, :] = 0.25 * a_ref
            u_prim = (xyz - offset_prim) / box  # primitive cell fractional coordinates

            def _H_apply_scalar(x_vec: np.ndarray, k_vec: Sequence[float]) -> np.ndarray:
                kf = np.asarray(k_vec, dtype=np.float64)
                x_mat = x_vec.reshape(n_act, ldim)
                y_mat = 2.0 * x_mat.copy()
                if pairs.size > 0:
                    du_frac = (u_prim[pairs[:, 1]] + shifts - u_prim[pairs[:, 0]])
                    ph = np.exp(2j * np.pi * (du_frac @ kf))[:, None]
                    np.add.at(y_mat, pairs[:, 0], ph * x_mat[pairs[:, 1]])
                    np.add.at(y_mat, pairs[:, 1], np.conj(ph) * x_mat[pairs[:, 0]])
                return y_mat.reshape(n_act * ldim)

            H_apply = _H_apply_scalar

        (
            p_tree,
            comp_ranks,
            axis_ranks,
            crossing_cnt,
            crossing_axes,
            contact_atoms,
            min_cross,
        ) = _compute_winding_components_and_cross_section(n_act, pairs, shifts)

        offset = np.zeros_like(xyz)
        if lat == "rocksalt":
            offset[active_ids % 2 == 0, 0] = 0.5 * a_ref
        else:
            offset[active_ids % 2 == 1, :] = 0.25 * a_ref
        q_coords = (xyz - offset) / box + p_tree

    # Partition active spin-orbitals into boundary/contact (B) and interior (I)
    n_spin_orb = n_act * ldim
    if n_act > 0 and contact_atoms.size > 0:
        is_contact_atom = np.zeros(n_act, dtype=bool)
        is_contact_atom[contact_atoms] = True
        is_contact_orb = np.repeat(is_contact_atom, ldim)
        B_idx = tuple(int(i) for i in np.flatnonzero(is_contact_orb))
        I_idx = tuple(int(i) for i in np.flatnonzero(~is_contact_orb))
    else:
        B_idx = ()
        I_idx = tuple(range(n_spin_orb))

    # Winding-tree Bloch gauge probe along each coordinate axis
    if n_spin_orb == 0:
        raw_xyz = (0.0, 0.0, 0.0)
        gauged_xyz = (0.0, 0.0, 0.0)
    else:
        apply_fn = _H_apply_csr if isinstance(mask_or_blocks, Mapping) else H_apply
        rng = np.random.default_rng(int(seed))
        x_probe = rng.normal(size=n_spin_orb) + 1j * rng.normal(size=n_spin_orb)
        v0 = apply_fn(x_probe, (0.0, 0.0, 0.0))
        norm_v0 = float(np.linalg.norm(v0))
        raw_list: List[float] = []
        gauged_list: List[float] = []
        for k_vec in k_probes:
            kv = np.asarray(k_vec, dtype=np.float64)
            A_diag = np.repeat(np.exp(2j * np.pi * (q_coords @ kv)), ldim)
            yk = apply_fn(x_probe, k_vec)
            yk_gauged = np.conj(A_diag) * apply_fn(A_diag * x_probe, (0.0, 0.0, 0.0))
            denom = float(np.linalg.norm(yk))
            norm_yg = float(np.linalg.norm(yk_gauged))
            raw_denom = max(denom, norm_v0)
            if raw_denom <= 1e-30:
                raw_list.append(0.0)
            else:
                raw_list.append(float(np.linalg.norm(yk - v0) / raw_denom))
            gauged_denom = max(denom, norm_yg)
            if gauged_denom <= 1e-30:
                # Only treat zero H(k)x as zero gauge residual when H(0)x is also identically zero
                gauged_list.append(0.0 if norm_v0 <= 1e-30 else 1.0)
            else:
                gauged_list.append(float(np.linalg.norm(yk - yk_gauged) / gauged_denom))
        raw_xyz = (raw_list[0], raw_list[1], raw_list[2])
        gauged_xyz = (gauged_list[0], gauged_list[1], gauged_list[2])

    rank0_residuals = [gauged_xyz[ax] for ax in range(3) if axis_ranks[ax] == 0]
    null_residual = float(max(rank0_residuals)) if rank0_residuals else 0.0

    vac_ax = _require_int(vacuum_axis, "vacuum_axis", minimum=0)
    if vac_ax > 2:
        raise ValueError(f"vacuum_axis must be 0, 1, or 2, got {vac_ax}.")
    vac_rank = int(axis_ranks[vac_ax])

    cert = HoppingGraphCertificate(
        mask_sha256=mask_hash,
        active_atoms=n_act,
        active_spin_orbitals=n_spin_orb,
        total_box_sites=total_box_sites,
        n_components=len(comp_ranks),
        periodic_winding_ranks=comp_ranks,
        vacuum_axis_rank=vac_rank,
        crossing_bond_count=crossing_cnt,
        contact_orbital_indices_B=B_idx,
        interior_orbital_indices_I=I_idx,
        min_neck_cross_section_atoms=min_cross,
        gauged_bloch_null_residual=null_residual,
        crossing_bonds_per_axis=crossing_axes,
        axis_winding_ranks_xyz=axis_ranks,
        axis_gauged_residuals_xyz=gauged_xyz,
        axis_raw_residuals_xyz=raw_xyz,
        rank0_axis_residual=null_residual,
        neck_mode=neck_mode_meta,
    )

    check_vac = is_2d_meta if require_vacuum_isolation is None else bool(require_vacuum_isolation)
    cert.assert_connectivity(
        expected_rank=expected_rank,
        expected_periodic_winding_ranks=expected_periodic_winding_ranks,
        require_single_component=require_single_component,
        require_vacuum_isolation=check_vac,
        vacuum_axis=vac_ax,
        gauge_tol=gauge_tol,
    )
    return cert


# ---------------------------------------------------------------------------
# 3. ObservableTarget
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservableTarget:
    """Immutable boundary contract for target spectral/optical/reduced-network observables."""

    observable_kind: str
    energy_window_eV: Tuple[float, float]
    shift_pivots_eV: Tuple[float, ...]
    k_path_and_refinement_grid: Any
    max_ordered_error_eV: float = 1e-3
    max_residual_eV: float = 1e-8
    max_orthogonality_defect: float = 1e-8
    target_version: str = "observable_target.v1"

    def __post_init__(self) -> None:
        kind = _require_nonempty_str(self.observable_kind, "observable_kind")
        if kind not in VALID_OBSERVABLE_KINDS:
            raise ValueError(
                f"observable_kind must be one of {VALID_OBSERVABLE_KINDS}, got {self.observable_kind!r}."
            )
        object.__setattr__(self, "observable_kind", kind)

        win: Any = self.energy_window_eV
        if not isinstance(win, (list, tuple)) or len(win) != 2:
            raise ValueError(
                f"energy_window_eV must be a 2-tuple (e_min, e_max), got {self.energy_window_eV!r}."
            )
        e_lo = _require_finite_float(win[0], "energy_window_eV[0]")
        e_hi = _require_finite_float(win[1], "energy_window_eV[1]")
        if not (e_lo < e_hi):
            raise ValueError(
                f"energy_window_eV must satisfy e_min < e_max, got ({e_lo}, {e_hi})."
            )
        object.__setattr__(self, "energy_window_eV", (e_lo, e_hi))

        if not isinstance(self.shift_pivots_eV, (list, tuple, np.ndarray)):
            raise ValueError("shift_pivots_eV must be a sequence of finite floats.")
        pivots = tuple(_require_finite_float(p, "shift_pivots_eV") for p in self.shift_pivots_eV)
        object.__setattr__(self, "shift_pivots_eV", pivots)

        frozen_k = _freeze_json_value(self.k_path_and_refinement_grid)
        if frozen_k is None or (isinstance(frozen_k, (tuple, Mapping)) and len(frozen_k) == 0):
            raise ValueError("k_path_and_refinement_grid must be non-empty.")
        object.__setattr__(self, "k_path_and_refinement_grid", frozen_k)

        object.__setattr__(
            self,
            "max_ordered_error_eV",
            _require_finite_float(self.max_ordered_error_eV, "max_ordered_error_eV", strict_positive=True),
        )
        object.__setattr__(
            self,
            "max_residual_eV",
            _require_finite_float(self.max_residual_eV, "max_residual_eV", strict_positive=True),
        )
        object.__setattr__(
            self,
            "max_orthogonality_defect",
            _require_finite_float(
                self.max_orthogonality_defect, "max_orthogonality_defect", strict_positive=True
            ),
        )
        object.__setattr__(
            self, "target_version", _require_nonempty_str(self.target_version, "target_version")
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_version": self.target_version,
            "observable_kind": self.observable_kind,
            "energy_window_eV": [self.energy_window_eV[0], self.energy_window_eV[1]],
            "shift_pivots_eV": list(self.shift_pivots_eV),
            "k_path_and_refinement_grid": _thaw_json_value(self.k_path_and_refinement_grid),
            "max_ordered_error_eV": self.max_ordered_error_eV,
            "max_residual_eV": self.max_residual_eV,
            "max_orthogonality_defect": self.max_orthogonality_defect,
        }

    def target_sha256(self) -> str:
        return _canonical_json_sha256(self.to_dict())

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        payload = self.to_dict()
        payload["target_sha256"] = self.target_sha256()
        return json.dumps(payload, indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ObservableTarget":
        if not isinstance(raw, Mapping):
            raise ValueError(f"ObservableTarget.from_dict expected mapping, got {type(raw).__name__}.")
        target = cls(
            observable_kind=raw["observable_kind"],
            energy_window_eV=tuple(raw["energy_window_eV"]),  # type: ignore[arg-type]
            shift_pivots_eV=tuple(raw.get("shift_pivots_eV", ())),
            k_path_and_refinement_grid=raw["k_path_and_refinement_grid"],
            max_ordered_error_eV=raw.get("max_ordered_error_eV", 1e-3),
            max_residual_eV=raw.get("max_residual_eV", 1e-8),
            max_orthogonality_defect=raw.get("max_orthogonality_defect", 1e-8),
            target_version=raw.get("target_version", "observable_target.v1"),
        )
        expected_sha = raw.get("target_sha256")
        if expected_sha is not None and target.target_sha256() != str(expected_sha).strip().lower():
            raise ValueError(
                f"ObservableTarget target_sha256 mismatch: expected {expected_sha!r}, "
                f"computed {target.target_sha256()!r}."
            )
        return target

    @classmethod
    def from_json(cls, text: str) -> "ObservableTarget":
        data = json.loads(text)
        if not isinstance(data, Mapping):
            raise ValueError("ObservableTarget JSON must decode to a JSON object.")
        return cls.from_dict(data)


__all__ = [
    "CRYSTAL_CONTRACT_NECK_MODES",
    "VALID_CRYSTAL_LATTICES",
    "VALID_FACET_ORIENTATIONS",
    "VALID_OBSERVABLE_KINDS",
    "normalize_facet_orientation",
    "normalize_contract_neck_mode",
    "compute_material_card_sha256",
    "compute_mask_sha256",
    "RealizedCrystalSpec",
    "HoppingGraphCertificate",
    "ObservableTarget",
    "certify_hopping_graph",
]
