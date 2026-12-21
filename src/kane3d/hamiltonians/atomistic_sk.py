"""Vectorized zincblende atomistic Slater-Koster + atomic SOC Hamiltonian engine.

Standalone, Tk-free, English-first atomistic tight-binding builder supporting:
- ``sp3s*`` + atomic p-shell SOC (10 spin-orbitals/atom), with exact regression
  parity (<1e-14 eV) against TB_GUI v8.3 ``CompactAtomicModel`` using the
  Halász-Balents (2012) HgTe/CdTe parameter card.
- ``sp3d5s*`` + atomic p-shell and d-shell SOC (20 spin-orbitals/atom), using
  exact real cubic-harmonic tensor Slater-Koster angular tables (s, p, d, s*),
  exact atomic ``lambda_p L_p·S + lambda_d L_d·S``, and optional Harrison
  bond-length scaling ``(d0 / d)^eta``.
- All 5 canonical 3D periodic morphologies (``200_cage``, ``triple_neck``,
  ``110_edge``, ``111_corner``, ``cdte_antidot``) plus ``bulk``,
  ``spherical_qd``, and ``tetrahedral_qd``.
- Pre-separated real-space CSR translation blocks ``H_R`` assembled ONCE so
  evaluating ``hamiltonian(k_frac)`` at arbitrary Bloch momenta never rebuilds
  geometry or re-sorts COO indices.
- Analytical VCA bulk block Hamiltonian builders in both ``primitive_fcc``
  (2-atom, 20x20 / 40x40) and ``conventional`` (8-atom, 80x80 / 160x160)
  layouts for O(N log N) FFT-VCA preconditioning.

Units:
- Lengths in Angstrom (Å)
- Energies in electron-volt (eV)
- Lattice vectors stored as rows: ``r_cart = r_frac @ vectors_A``
- Bloch convention (cell gauge): ``H(k_frac) = sum_R H_R exp(+2 pi i k_frac · R)``
- Provenance rule: ``None != 0``; missing parameters raise ``ValueError`` and
  are never silently defaulted to zero.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from itertools import product
import json
import math
import numbers
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse as sp
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator

# ---------------------------------------------------------------------------
# Physical & geometric constants
# ---------------------------------------------------------------------------

REFERENCE_A_ANGSTROM: float = 6.4615
CDTE_NATURAL_A_ANGSTROM: float = 6.4810
GEOMETRY_TOL_A: float = 1e-7
ANGULAR_ZERO_TOL: float = 1e-12

SP3_ORBITALS: Tuple[str, ...] = ("s", "px", "py", "pz")
SP3S_STAR_ORBITALS: Tuple[str, ...] = ("s", "s*", "px", "py", "pz")
SP3D5_ORBITALS: Tuple[str, ...] = (
    "s", "px", "py", "pz",
    "dxy", "dyz", "dxz", "dx2-y2", "dz2",
)
SP3D5S_STAR_ORBITALS: Tuple[str, ...] = (
    "s", "s*", "px", "py", "pz",
    "dxy", "dyz", "dxz", "dx2-y2", "dz2",
)
ALL_ORBITALS: Tuple[str, ...] = SP3D5S_STAR_ORBITALS
P_SHELL: Tuple[str, ...] = ("px", "py", "pz")
D_SHELL: Tuple[str, ...] = ("dxy", "dyz", "dxz", "dx2-y2", "dz2")

CANONICAL_MORPHOLOGIES: Tuple[str, ...] = (
    "200_cage",
    "triple_neck",
    "110_edge",
    "111_corner",
    "cdte_antidot",
    "bulk",
    "spherical_qd",
    "tetrahedral_qd",
)

MORPHOLOGY_ALIASES: Dict[str, str] = {
    "200_cage": "200_cage",
    "100_cage": "200_cage",
    "cage": "200_cage",
    "triple_neck": "triple_neck",
    "waveguide": "triple_neck",
    "110_edge": "110_edge",
    "110_cage": "110_edge",
    "111_corner": "111_corner",
    "111_cage": "111_corner",
    "cdte_antidot": "cdte_antidot",
    "antidot": "cdte_antidot",
    "bulk": "bulk",
    "spherical_qd": "spherical_qd",
    "tetrahedral_qd": "tetrahedral_qd",
}

# Conventional zincblende FCC sublattice fractional shifts (row vectors)
FCC_SUBLATTICE_FRAC: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ],
    dtype=np.float64,
)
FCC_SUBLATTICE_HALF_INT: np.ndarray = np.array(
    [
        [0, 0, 0],
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
    ],
    dtype=np.int64,
)

# Pauli matrices (sigma_x, sigma_y, sigma_z)
PAULI_MATRICES: Tuple[np.ndarray, np.ndarray, np.ndarray] = (
    np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
    np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
)

_SQRT2: float = math.sqrt(2.0)
_SQRT6: float = math.sqrt(6.0)

# Real unit vectors for p orbitals
_P_TENSORS: Dict[str, np.ndarray] = {
    "px": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "py": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "pz": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}

# Frobenius-orthonormal symmetric traceless cubic-harmonic tensors for d orbitals
_D_TENSORS: Dict[str, np.ndarray] = {
    "dxy": np.array([[0.0, 1.0 / _SQRT2, 0.0], [1.0 / _SQRT2, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
    "dyz": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0 / _SQRT2], [0.0, 1.0 / _SQRT2, 0.0]], dtype=np.float64),
    "dxz": np.array([[0.0, 0.0, 1.0 / _SQRT2], [0.0, 0.0, 0.0], [1.0 / _SQRT2, 0.0, 0.0]], dtype=np.float64),
    "dx2-y2": np.diag([1.0, -1.0, 0.0]) / _SQRT2,
    "dz2": np.diag([-1.0, -1.0, 2.0]) / _SQRT6,
}

# SO(3) real antisymmetric generators (J_x, J_y, J_z)
_SO3_GENERATORS: Tuple[np.ndarray, np.ndarray, np.ndarray] = (
    np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
    np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
    np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
)

_ORBITAL_ALIASES: Dict[str, str] = {
    "sstar": "s*",
    "s_star": "s*",
    "s*": "s*",
    "dzx": "dxz",
    "dx2": "dx2-y2",
    "dx2y2": "dx2-y2",
    "dx^2-y^2": "dx2-y2",
    "d(x2-y2)": "dx2-y2",
    "d(x^2-y^2)": "dx2-y2",
    "d3z2-r2": "dz2",
    "d3z^2-r^2": "dz2",
    "d(3z2-r2)": "dz2",
    "d(3z^2-r^2)": "dz2",
    "dz^2": "dz2",
    "d_z2": "dz2",
    "d_xy": "dxy",
    "d_yz": "dyz",
    "d_xz": "dxz",
    "p_x": "px",
    "p_y": "py",
    "p_z": "pz",
}


# ---------------------------------------------------------------------------
# Strict validation helpers (None != 0)
# ---------------------------------------------------------------------------

def _require_finite(value: Any, label: str, *, positive: bool = False, non_negative: bool = False) -> float:
    if value is None:
        raise ValueError(f"Parameter '{label}' is None (missing). None is never silently coerced to 0.")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"Parameter '{label}' must be a finite real number, got {type(value).__name__}.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"Parameter '{label}' must be finite, got {value!r}.")
    if positive and out <= 0.0:
        raise ValueError(f"Parameter '{label}' must be strictly positive, got {out}.")
    if non_negative and out < 0.0:
        raise ValueError(f"Parameter '{label}' must be non-negative, got {out}.")
    return out


def normalize_orbital(name: str) -> str:
    """Normalize an orbital label to canonical ``s/s*/p/d`` spelling."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Orbital name must be a non-empty string, got {name!r}.")
    cleaned = name.strip().lower().replace(" ", "").replace("²", "2").replace("−", "-")
    cleaned = _ORBITAL_ALIASES.get(cleaned, cleaned)
    if cleaned not in ALL_ORBITALS:
        raise ValueError(f"Unsupported orbital {name!r}. Valid orbitals: {', '.join(ALL_ORBITALS)}.")
    return cleaned


def orbital_family(orb: str) -> str:
    """Return SK radial family label ('s', 's*', 'p', or 'd')."""
    o = normalize_orbital(orb)
    return "s*" if o == "s*" else o[0]


def normalize_morphology(morphology: str) -> str:
    """Resolve canonical morphology name or legacy TB_GUI alias."""
    if not isinstance(morphology, str):
        raise ValueError(f"Morphology must be a string, got {type(morphology).__name__}.")
    key = morphology.strip().lower()
    if key not in MORPHOLOGY_ALIASES:
        raise ValueError(
            f"Unknown morphology '{morphology}'. Supported: {', '.join(CANONICAL_MORPHOLOGIES)}."
        )
    return MORPHOLOGY_ALIASES[key]


# ---------------------------------------------------------------------------
# Exact Slater-Koster angular factors (s, s*, p, d) and atomic L·S
# ---------------------------------------------------------------------------

def sk_angular_coefficients(orb_a: str, orb_b: str, direction: Sequence[float]) -> Dict[str, float]:
    """Exact two-center Slater-Koster angular factors for real s/s*/p/d orbitals.

    Uses Frobenius-orthonormal real cubic-harmonic tensors (matching Slater &
    Koster 1954 Table I and TB_GUI ``tb_core.sk_coefficients`` to machine
    precision). ``direction`` must be a unit vector pointing from site ``a``
    (row) to site ``b`` (column).

    Parity conventions:
    - ``s -> p``: ``+u_p``; ``p -> s``: ``-u_p``
    - ``s -> d`` and ``d -> s``: even (same sign)
    - ``p -> d``: ``+1``; ``d -> p``: ``-1``
    - ``s*`` has identical spherical symmetry to ``s``.
    """
    a = normalize_orbital(orb_a)
    b = normalize_orbital(orb_b)
    a_ang = "s" if a == "s*" else a
    b_ang = "s" if b == "s*" else b

    u = np.asarray(direction, dtype=np.float64)
    if u.shape != (3,) or not np.isfinite(u).all():
        raise ValueError("SK direction must be a finite 3-vector.")
    norm = float(np.linalg.norm(u))
    if not math.isclose(norm, 1.0, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"SK direction must be a unit vector, got norm={norm:.12g}.")

    sa, sb = a_ang[0], b_ang[0]
    sigma = 0.0
    pi = 0.0
    delta = 0.0

    if sa == "s" and sb == "s":
        sigma = 1.0
    elif sa == "s" and sb == "p":
        sigma = float(_P_TENSORS[b_ang] @ u)
    elif sa == "p" and sb == "s":
        sigma = -float(_P_TENSORS[a_ang] @ u)
    elif sa == "s" and sb == "d":
        sig_t = (3.0 * np.outer(u, u) - np.eye(3)) / _SQRT6
        sigma = float(np.sum(_D_TENSORS[b_ang] * sig_t))
    elif sa == "d" and sb == "s":
        sig_t = (3.0 * np.outer(u, u) - np.eye(3)) / _SQRT6
        sigma = float(np.sum(_D_TENSORS[a_ang] * sig_t))
    elif sa == "p" and sb == "p":
        sigma = float((_P_TENSORS[a_ang] @ u) * (_P_TENSORS[b_ang] @ u))
        pi = float(_P_TENSORS[a_ang] @ _P_TENSORS[b_ang]) - sigma
    elif {sa, sb} == {"p", "d"}:
        po, do = (a_ang, b_ang) if sa == "p" else (b_ang, a_ang)
        sig_t = (3.0 * np.outer(u, u) - np.eye(3)) / _SQRT6
        ds = float(np.sum(_D_TENSORS[do] * sig_t))
        Du = _D_TENSORS[do] @ u
        projected = Du - u * float(u @ Du)
        sign = 1.0 if sa == "p" else -1.0
        sigma = sign * float(_P_TENSORS[po] @ u) * ds
        pi = sign * _SQRT2 * float(_P_TENSORS[po] @ projected)
    elif sa == "d" and sb == "d":
        sig_t = (3.0 * np.outer(u, u) - np.eye(3)) / _SQRT6
        sigma = float(np.sum(_D_TENSORS[a_ang] * sig_t) * np.sum(_D_TENSORS[b_ang] * sig_t))
        Da_u = _D_TENSORS[a_ang] @ u
        Db_u = _D_TENSORS[b_ang] @ u
        va = Da_u - u * float(u @ Da_u)
        vb = Db_u - u * float(u @ Db_u)
        pi = 2.0 * float(va @ vb)
        delta = float(np.sum(_D_TENSORS[a_ang] * _D_TENSORS[b_ang])) - sigma - pi

    return {
        key: (0.0 if abs(val) <= ANGULAR_ZERO_TOL else float(val))
        for key, val in (("sigma", sigma), ("pi", pi), ("delta", delta))
    }


def orbital_angular_momentum(orbitals: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return dimensionless ``(Lx, Ly, Lz)`` (hbar=1) in the supplied real s/s*/p/d basis.

    Satisfies ``[Lx, Ly] = i Lz``, ``L_k = L_k^H``, ``L_p^2 = 2 I_3`` on the p-shell,
    and ``L_d^2 = 6 I_5`` on the d-shell. s and s* rows/columns are identically zero.
    """
    selected = [normalize_orbital(o) for o in orbitals]
    if len(set(selected)) != len(selected):
        raise ValueError("Orbital basis cannot contain duplicates.")

    n = len(selected)
    idx_map = {o: i for i, o in enumerate(selected)}
    p_present = [o for o in P_SHELL if o in idx_map]
    d_present = [o for o in D_SHELL if o in idx_map]
    p_full_pos = {o: i for i, o in enumerate(P_SHELL)}

    matrices: List[np.ndarray] = []
    for J in _SO3_GENERATORS:
        L = np.zeros((n, n), dtype=np.complex128)
        for oa in p_present:
            ia = idx_map[oa]
            pa = p_full_pos[oa]
            for ob in p_present:
                ib = idx_map[ob]
                pb = p_full_pos[ob]
                L[ia, ib] = 1j * J[pa, pb]
        for oa in d_present:
            ia = idx_map[oa]
            Da = _D_TENSORS[oa]
            for ob in d_present:
                ib = idx_map[ob]
                Db = _D_TENSORS[ob]
                L[ia, ib] = 1j * np.sum(Da * (J @ Db - Db @ J))
        L[np.abs(L) < 1e-14] = 0.0
        matrices.append(L)
    return matrices[0], matrices[1], matrices[2]


def atomic_onsite_soc_block(
    onsite_map: Mapping[str, float],
    soc_map: Mapping[str, float],
    orbitals: Sequence[str],
    *,
    spin: bool = True,
    atomic_soc: bool = True,
    element_label: str = "",
) -> np.ndarray:
    """Build local onsite + atomic ``lambda_p L_p·S + lambda_d L_d·S`` block.

    Spin ordering is adjacent ``(up, down)`` per orbital:
    ``np.kron(H_orb, I_2) + sum_{shell in (p,d)} (lambda_shell / 2) sum_k (L_{shell,k} kron sigma_k)``.
    """
    orbs = tuple(normalize_orbital(o) for o in orbitals)
    n_spin = 2 if spin else 1
    if atomic_soc and not spin:
        raise ValueError("Atomic SOC requires spin=True.")

    prefix = f"{element_label}." if element_label else ""
    diag = np.array(
        [_require_finite(onsite_map.get(o), f"{prefix}onsite[{o}]") for o in orbs],
        dtype=np.float64,
    )
    block = np.kron(np.diag(diag), np.eye(n_spin, dtype=np.complex128)).astype(np.complex128)

    if atomic_soc:
        L_mats = orbital_angular_momentum(orbs)
        for family, shell in (("p", P_SHELL), ("d", D_SHELL)):
            selected = [i for i, o in enumerate(orbs) if o in shell]
            if not selected:
                continue
            lam = _require_finite(soc_map.get(family), f"{prefix}soc[{family}]")
            if lam != 0.0 and len(selected) != len(shell):
                raise ValueError(
                    f"Non-zero atomic SOC lambda_{family}={lam} requires the complete "
                    f"{family}-shell ({', '.join(shell)})."
                )
            if lam == 0.0:
                continue
            mask = np.zeros(len(orbs), dtype=np.float64)
            mask[selected] = 1.0
            shell_proj = mask[:, None] * mask[None, :]
            for Lk, sig_k in zip(L_mats, PAULI_MATRICES):
                block += 0.5 * lam * np.kron(Lk * shell_proj, sig_k)
    return block


# ---------------------------------------------------------------------------
# Provenance-tracked Zincblende SK Parameter Dataclass & Literature Presets
# ---------------------------------------------------------------------------

def _required_sk_channels_for_orbitals(orbitals: Sequence[str]) -> Tuple[str, ...]:
    """Return every ordered family-pair SK channel active for the given orbital set."""
    families = []
    for o in orbitals:
        f = orbital_family(o)
        if f not in families:
            families.append(f)
    ang_rank = {"s": 0, "s*": 0, "p": 1, "d": 2}
    ang_names = ("sigma", "pi", "delta")
    out: List[str] = []
    for fa in families:
        for fb in families:
            max_m = min(ang_rank[fa], ang_rank[fb])
            for m in range(max_m + 1):
                out.append(f"{fa}_{fb}_{ang_names[m]}")
    return tuple(out)


def _encode_pair_map(mapping: Optional[Mapping[Tuple[str, str], Any]]) -> Optional[Dict[str, Any]]:
    if mapping is None:
        return None
    return {f"{k[0]}|{k[1]}": deepcopy(v) for k, v in mapping.items()}


def _decode_pair_map(raw: Optional[Mapping[Any, Any]]) -> Optional[Dict[Tuple[str, str], Any]]:
    if raw is None:
        return None
    out: Dict[Tuple[str, str], Any] = {}
    for k, v in raw.items():
        if isinstance(k, (tuple, list)) and len(k) == 2:
            key = (str(k[0]), str(k[1]))
        elif isinstance(k, str) and "|" in k:
            parts = k.split("|", 1)
            key = (parts[0].strip(), parts[1].strip())
        else:
            raise ValueError(f"Invalid element-pair key {k!r}; expected (el_a, el_b) or 'el_a|el_b'.")
        out[key] = deepcopy(v)
    return out


@dataclass(frozen=True)
class ZincblendeSKParams:
    """Strict provenance-tracked Slater-Koster parameter card for zincblende alloys.

    Conventions:
    - ``onsite[element][orbital]`` in eV (every active orbital must be explicit;
      ``None`` raises ``ValueError``).
    - ``soc[element][shell]`` in eV for ``H_SOC = lambda_p L_p·S + lambda_d L_d·S``
      (``hbar = 1``, i.e. ``lambda_p = 2 * lambda_table`` in Halász-Balents).
    - ``sk[cation][channel]`` in eV in ordered direction ``anion -> cation``
      (e.g., ``Te -> Hg``), matching ``TB_GUI`` ``tb_v8_materials.ORDERED_SK``.
      Because ``sk_angular_coefficients`` supplies the odd-parity ``-u`` sign
      for ``p -> s`` and ``d -> p``, ``p_s_sigma`` is positive for zincblende.
    - Optional ``harrison_eta[cation][channel]`` and ``d0_A[cation]`` enable
      Harrison bond-length scaling ``V(d) = V(d0) * (d0 / d)^eta``.
    - Optional ``anions`` / ``pair_sk`` enable no-common-atom heterostructures
      (e.g. ``CdSe/ZnS``), and optional ``anion_onsite_by_cation`` /
      ``anion_soc_by_cation`` enable common-anion heterostructures with
      constituent-specific anion onsite energies (neighbor-averaged at interfaces).
    """

    name: str
    basis: str
    orbitals: Tuple[str, ...]
    anion: str
    cations: Tuple[str, ...]
    a0_A: Dict[str, float]
    onsite: Dict[str, Dict[str, float]]
    soc: Dict[str, Dict[str, float]]
    sk: Dict[str, Dict[str, float]]
    cutoff_A: float = 3.1
    harrison_eta: Optional[Dict[str, Dict[str, float]]] = None
    d0_A: Optional[Dict[str, float]] = None
    source: str = ""
    doi: str = ""
    provenance_status: str = ""
    notes: Tuple[str, ...] = field(default_factory=tuple)
    lattice_type: str = "zincblende"
    anions: Optional[Tuple[str, ...]] = None
    pair_sk: Optional[Dict[Tuple[str, str], Dict[str, float]]] = None
    pair_a0_A: Optional[Dict[Tuple[str, str], float]] = None
    pair_d0_A: Optional[Dict[Tuple[str, str], float]] = None
    pair_harrison_eta: Optional[Dict[Tuple[str, str], Dict[str, float]]] = None
    anion_onsite_by_cation: Optional[Dict[str, Dict[str, float]]] = None
    anion_soc_by_cation: Optional[Dict[str, Dict[str, float]]] = None
    reference_eg_eV: Optional[float] = None
    reference_delta_so_eV: Optional[float] = None

    def __post_init__(self) -> None:
        if self.basis not in ("sp3", "sp3s*", "sp3d5", "sp3d5s*", "custom"):
            raise ValueError(
                f"Unsupported basis '{self.basis}'. "
                "Use 'sp3', 'sp3s*', 'sp3d5', 'sp3d5s*', or 'custom'."
            )
        if self.lattice_type != "zincblende":
            raise ValueError(f"ZincblendeSKParams requires lattice_type='zincblende', got {self.lattice_type!r}.")
        orbs = tuple(normalize_orbital(o) for o in self.orbitals)
        if not orbs or len(set(orbs)) != len(orbs):
            raise ValueError("orbitals must be a non-empty tuple of distinct canonical orbitals.")
        object.__setattr__(self, "orbitals", orbs)
        _require_finite(self.cutoff_A, "cutoff_A", positive=True)

        all_anions = tuple(self.anions) if self.anions is not None else (self.anion,)
        if self.anion not in all_anions:
            all_anions = (self.anion, *all_anions)
        if self.anions is not None:
            object.__setattr__(self, "anions", all_anions)

        all_elements = tuple(dict.fromkeys((*all_anions, *self.cations)))
        has_p = any(o in P_SHELL for o in orbs)
        has_d = any(o in D_SHELL for o in orbs)

        for el in all_elements:
            if el not in self.onsite:
                raise ValueError(f"Missing onsite parameter table for element '{el}'.")
            for o in orbs:
                _require_finite(self.onsite[el].get(o), f"onsite[{el}][{o}]")
            if el not in self.soc:
                raise ValueError(f"Missing SOC parameter table for element '{el}'.")
            if has_p:
                _require_finite(self.soc[el].get("p"), f"soc[{el}]['p']")
            if has_d:
                _require_finite(self.soc[el].get("d"), f"soc[{el}]['d']")

        req_channels = _required_sk_channels_for_orbitals(orbs)
        for cat in self.cations:
            _require_finite(self.a0_A.get(cat), f"a0_A[{cat}]", positive=True)
            if cat not in self.sk:
                raise ValueError(f"Missing SK hopping table for cation '{cat}'.")
            for ch in req_channels:
                _require_finite(self.sk[cat].get(ch), f"sk[{cat}][{ch}]")
            if self.d0_A is not None:
                _require_finite(self.d0_A.get(cat), f"d0_A[{cat}]", positive=True)
            if self.harrison_eta is not None:
                if cat not in self.harrison_eta:
                    raise ValueError(f"Missing harrison_eta table for cation '{cat}'.")
                for ch in req_channels:
                    _require_finite(self.harrison_eta[cat].get(ch), f"harrison_eta[{cat}][{ch}]")

        if self.pair_sk is not None:
            for pair, tbl in self.pair_sk.items():
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise ValueError(f"pair_sk key must be (anion, cation) tuple, got {pair!r}.")
                for ch in req_channels:
                    _require_finite(tbl.get(ch), f"pair_sk[{pair}][{ch}]")
        if self.pair_a0_A is not None:
            for pair, val in self.pair_a0_A.items():
                _require_finite(val, f"pair_a0_A[{pair}]", positive=True)
        if self.pair_d0_A is not None:
            for pair, val in self.pair_d0_A.items():
                _require_finite(val, f"pair_d0_A[{pair}]", positive=True)
        if self.pair_harrison_eta is not None:
            for pair, tbl in self.pair_harrison_eta.items():
                for ch in req_channels:
                    _require_finite(tbl.get(ch), f"pair_harrison_eta[{pair}][{ch}]")
        if self.anion_onsite_by_cation is not None:
            for cat in self.cations:
                if cat not in self.anion_onsite_by_cation:
                    raise ValueError(f"Missing anion_onsite_by_cation[{cat}].")
                for o in orbs:
                    _require_finite(self.anion_onsite_by_cation[cat].get(o), f"anion_onsite_by_cation[{cat}][{o}]")
        if self.anion_soc_by_cation is not None:
            for cat in self.cations:
                if cat not in self.anion_soc_by_cation:
                    raise ValueError(f"Missing anion_soc_by_cation[{cat}].")
                if has_p:
                    _require_finite(self.anion_soc_by_cation[cat].get("p"), f"anion_soc_by_cation[{cat}]['p']")
                if has_d:
                    _require_finite(self.anion_soc_by_cation[cat].get("d"), f"anion_soc_by_cation[{cat}]['d']")
        if self.reference_eg_eV is not None:
            _require_finite(self.reference_eg_eV, "reference_eg_eV")
        if self.reference_delta_so_eV is not None:
            _require_finite(self.reference_delta_so_eV, "reference_delta_so_eV", non_negative=True)

    @property
    def provenance_doi(self) -> str:
        """Alias for ``doi`` for uniform metadata access with ``RocksaltSKParams``."""
        return self.doi

    def reference_bond_length_A(self, cation: str) -> float:
        """Equilibrium nearest-neighbor bond length d0 in Angstrom."""
        if self.d0_A is not None and cation in self.d0_A:
            return float(self.d0_A[cation])
        return math.sqrt(3.0) * 0.25 * float(self.a0_A[cation])

    def reference_bond_length_pair_A(self, el_i: str, el_j: str) -> float:
        """Equilibrium nearest-neighbor bond length d0 for an element pair (el_i, el_j)."""
        if self.pair_d0_A is not None:
            if (el_i, el_j) in self.pair_d0_A:
                return float(self.pair_d0_A[(el_i, el_j)])
            if (el_j, el_i) in self.pair_d0_A:
                return float(self.pair_d0_A[(el_j, el_i)])
        if self.pair_a0_A is not None:
            if (el_i, el_j) in self.pair_a0_A:
                return math.sqrt(3.0) * 0.25 * float(self.pair_a0_A[(el_i, el_j)])
            if (el_j, el_i) in self.pair_a0_A:
                return math.sqrt(3.0) * 0.25 * float(self.pair_a0_A[(el_j, el_i)])
        if el_j in self.a0_A:
            return self.reference_bond_length_A(el_j)
        if el_i in self.a0_A:
            return self.reference_bond_length_A(el_i)
        raise ValueError(f"Cannot determine equilibrium bond length for pair ({el_i!r}, {el_j!r}).")

    def _resolve_pair_channel(
        self, el_i: str, el_j: str, channel: str
    ) -> Tuple[Optional[Tuple[str, str]], Optional[str], str]:
        """Return ``(pair_key_or_None, cation_or_None, lookup_channel)``."""
        fa, fb, kind = channel.split("_")
        if self.pair_sk is not None:
            if (el_i, el_j) in self.pair_sk:
                return (el_i, el_j), None, channel
            if (el_j, el_i) in self.pair_sk:
                return (el_j, el_i), None, f"{fb}_{fa}_{kind}"
        if el_i == self.anion and el_j in self.sk:
            return None, el_j, channel
        if el_j == self.anion and el_i in self.sk:
            return None, el_i, f"{fb}_{fa}_{kind}"
        raise ValueError(
            f"No SK interaction defined for element pair ({el_i!r}, {el_j!r}). "
            f"Expected anion '{self.anion}' paired with one of {self.cations}."
        )

    def evaluate_radial_sk(
        self,
        el_i: str,
        el_j: str,
        channel: str,
        distance_A: float,
        *,
        use_harrison_scaling: bool = False,
        eta_override: Optional[float] = None,
    ) -> float:
        """Evaluate directed radial SK integral V(el_i -> el_j, channel, d) in eV."""
        pair_key, cation, lookup_ch = self._resolve_pair_channel(el_i, el_j, channel)
        if pair_key is not None and self.pair_sk is not None:
            val = float(self.pair_sk[pair_key][lookup_ch])
        else:
            assert cation is not None
            val = float(self.sk[cation][lookup_ch])

        if use_harrison_scaling:
            eta: Optional[float] = None
            if eta_override is not None:
                eta = _require_finite(eta_override, "eta_override")
            elif pair_key is not None and self.pair_harrison_eta is not None and pair_key in self.pair_harrison_eta:
                eta = float(self.pair_harrison_eta[pair_key][lookup_ch])
            elif cation is not None and self.harrison_eta is not None:
                eta = float(self.harrison_eta[cation][lookup_ch])
            elif pair_key is not None and self.harrison_eta is not None and pair_key[1] in self.harrison_eta:
                eta = float(self.harrison_eta[pair_key[1]][lookup_ch])
            if eta is None:
                raise ValueError(
                    f"use_harrison_scaling=True requested on '{self.name}', "
                    "but harrison_eta is None (None != 0)."
                )
            d0 = self.reference_bond_length_pair_A(el_i, el_j)
            val *= (d0 / float(distance_A)) ** eta
        return val

    def make_vca(self, cation_weights: Mapping[str, float]) -> "ZincblendeSKParams":
        """Construct the exact linear Virtual Crystal Approximation (VCA) parameter card.

        Averages cation onsite energies, cation SOC constants, and anion-cation SK
        hoppings linearly using the exact discrete cation weights ``{cat: w_cat}``
        summing to 1.
        """
        total = sum(float(v) for v in cation_weights.values())
        if total <= 0.0:
            raise ValueError("cation_weights must have positive sum.")
        weights = {cat: float(cation_weights.get(cat, 0.0)) / total for cat in self.cations}

        avg_onsite_cat = {
            o: sum(weights[c] * self.onsite[c][o] for c in self.cations)
            for o in self.orbitals
        }
        avg_soc_cat = {
            sh: sum(weights[c] * self.soc[c][sh] for c in self.cations)
            for sh in self.soc[self.cations[0]]
        }
        req_channels = _required_sk_channels_for_orbitals(self.orbitals)
        avg_sk = {
            ch: sum(weights[c] * self.sk[c][ch] for c in self.cations)
            for ch in req_channels
        }
        avg_a0 = sum(weights[c] * self.a0_A[c] for c in self.cations)

        if self.anion_onsite_by_cation is not None:
            avg_onsite_an = {
                o: sum(weights[c] * self.anion_onsite_by_cation[c][o] for c in self.cations)
                for o in self.orbitals
            }
        else:
            avg_onsite_an = deepcopy(self.onsite[self.anion])

        if self.anion_soc_by_cation is not None:
            avg_soc_an = {
                sh: sum(weights[c] * self.anion_soc_by_cation[c][sh] for c in self.cations)
                for sh in self.soc[self.anion]
            }
        else:
            avg_soc_an = deepcopy(self.soc[self.anion])

        onsite_vca: Dict[str, Dict[str, float]] = {self.anion: avg_onsite_an}
        soc_vca: Dict[str, Dict[str, float]] = {self.anion: avg_soc_an}
        sk_vca: Dict[str, Dict[str, float]] = {}
        a0_vca: Dict[str, float] = {}
        eta_vca: Optional[Dict[str, Dict[str, float]]] = {} if self.harrison_eta is not None else None
        d0_vca: Optional[Dict[str, float]] = {} if self.d0_A is not None else None

        avg_eta = None
        if self.harrison_eta is not None:
            avg_eta = {
                ch: sum(weights[c] * self.harrison_eta[c][ch] for c in self.cations)
                for ch in req_channels
            }
        avg_d0 = None
        if self.d0_A is not None:
            avg_d0 = sum(weights[c] * self.d0_A[c] for c in self.cations)

        for c in self.cations:
            onsite_vca[c] = dict(avg_onsite_cat)
            soc_vca[c] = dict(avg_soc_cat)
            sk_vca[c] = dict(avg_sk)
            a0_vca[c] = float(avg_a0)
            if eta_vca is not None and avg_eta is not None:
                eta_vca[c] = dict(avg_eta)
            if d0_vca is not None and avg_d0 is not None:
                d0_vca[c] = float(avg_d0)

        return ZincblendeSKParams(
            name=f"{self.name}_vca",
            basis=self.basis,
            orbitals=self.orbitals,
            anion=self.anion,
            cations=self.cations,
            a0_A=a0_vca,
            onsite=onsite_vca,
            soc=soc_vca,
            sk=sk_vca,
            cutoff_A=self.cutoff_A,
            harrison_eta=eta_vca,
            d0_A=d0_vca,
            source=f"VCA average of {self.name} with weights {weights}",
            doi=self.doi,
            provenance_status="vca_average",
            notes=self.notes,
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "lattice_type": self.lattice_type,
            "basis": self.basis,
            "orbitals": list(self.orbitals),
            "anion": self.anion,
            "cations": list(self.cations),
            "a0_A": dict(self.a0_A),
            "onsite": deepcopy(self.onsite),
            "soc": deepcopy(self.soc),
            "sk": deepcopy(self.sk),
            "cutoff_A": float(self.cutoff_A),
            "harrison_eta": deepcopy(self.harrison_eta),
            "d0_A": dict(self.d0_A) if self.d0_A is not None else None,
            "source": self.source,
            "doi": self.doi,
            "provenance_status": self.provenance_status,
            "notes": list(self.notes),
        }
        if self.anions is not None:
            out["anions"] = list(self.anions)
        if self.pair_sk is not None:
            out["pair_sk"] = _encode_pair_map(self.pair_sk)
        if self.pair_a0_A is not None:
            out["pair_a0_A"] = _encode_pair_map(self.pair_a0_A)
        if self.pair_d0_A is not None:
            out["pair_d0_A"] = _encode_pair_map(self.pair_d0_A)
        if self.pair_harrison_eta is not None:
            out["pair_harrison_eta"] = _encode_pair_map(self.pair_harrison_eta)
        if self.anion_onsite_by_cation is not None:
            out["anion_onsite_by_cation"] = deepcopy(self.anion_onsite_by_cation)
        if self.anion_soc_by_cation is not None:
            out["anion_soc_by_cation"] = deepcopy(self.anion_soc_by_cation)
        if self.reference_eg_eV is not None:
            out["reference_eg_eV"] = float(self.reference_eg_eV)
        if self.reference_delta_so_eV is not None:
            out["reference_delta_so_eV"] = float(self.reference_delta_so_eV)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ZincblendeSKParams":
        return cls(
            name=str(raw["name"]),
            basis=str(raw["basis"]),
            orbitals=tuple(raw["orbitals"]),
            anion=str(raw["anion"]),
            cations=tuple(raw["cations"]),
            a0_A=dict(raw["a0_A"]),
            onsite=deepcopy(dict(raw["onsite"])),
            soc=deepcopy(dict(raw["soc"])),
            sk=deepcopy(dict(raw["sk"])),
            cutoff_A=float(raw.get("cutoff_A", 3.1)),
            harrison_eta=deepcopy(dict(raw["harrison_eta"])) if raw.get("harrison_eta") is not None else None,
            d0_A=dict(raw["d0_A"]) if raw.get("d0_A") is not None else None,
            source=str(raw.get("source", "")),
            doi=str(raw.get("doi", raw.get("provenance_doi", ""))),
            provenance_status=str(raw.get("provenance_status", "")),
            notes=tuple(raw.get("notes", ())),
            lattice_type=str(raw.get("lattice_type", "zincblende")),
            anions=tuple(raw["anions"]) if raw.get("anions") is not None else None,
            pair_sk=_decode_pair_map(raw.get("pair_sk")),
            pair_a0_A=_decode_pair_map(raw.get("pair_a0_A")),
            pair_d0_A=_decode_pair_map(raw.get("pair_d0_A")),
            pair_harrison_eta=_decode_pair_map(raw.get("pair_harrison_eta")),
            anion_onsite_by_cation=(
                deepcopy(dict(raw["anion_onsite_by_cation"]))
                if raw.get("anion_onsite_by_cation") is not None
                else None
            ),
            anion_soc_by_cation=(
                deepcopy(dict(raw["anion_soc_by_cation"]))
                if raw.get("anion_soc_by_cation") is not None
                else None
            ),
            reference_eg_eV=(
                float(raw["reference_eg_eV"]) if raw.get("reference_eg_eV") is not None else None
            ),
            reference_delta_so_eV=(
                float(raw["reference_delta_so_eV"]) if raw.get("reference_delta_so_eV") is not None else None
            ),
        )

    def to_json(self, path: Optional[Union[str, Path]] = None, *, indent: int = 2) -> str:
        """Serialize parameter card to a JSON string (and optionally write to ``path``)."""
        payload = json.dumps(self.to_dict(), indent=indent, sort_keys=False)
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload

    @classmethod
    def from_json(cls, source: Union[str, Path]) -> "ZincblendeSKParams":
        """Load a ``ZincblendeSKParams`` card from a JSON file path or raw JSON string."""
        if isinstance(source, Path):
            raw = json.loads(source.read_text(encoding="utf-8"))
        elif isinstance(source, str):
            stripped = source.lstrip()
            if stripped.startswith("{"):
                raw = json.loads(source)
            else:
                raw = json.loads(Path(source).read_text(encoding="utf-8"))
        else:
            raise TypeError(f"from_json expects str or Path, got {type(source).__name__}.")
        if not isinstance(raw, Mapping):
            raise ValueError("JSON payload must decode to a JSON object mapping.")
        return cls.from_dict(raw)


# ---------------------------------------------------------------------------
# Built-in Literature Parameter Cards
# ---------------------------------------------------------------------------

_HALASZ_ONSITE: Dict[str, Dict[str, float]] = {
    "Te": {"s": -9.75, "s*": 6.08, "px": 0.12, "py": 0.12, "pz": 0.12},
    "Hg": {"s": -1.40, "s*": 6.50, "px": 4.30, "py": 4.30, "pz": 4.30},
    "Cd": {"s": -1.42, "s*": 6.67, "px": 3.48, "py": 3.48, "pz": 3.48},
}

_HALASZ_SK: Dict[str, Dict[str, float]] = {
    "Hg": {
        "s_s_sigma": -0.817,
        "s_s*_sigma": 0.0,
        "s*_s_sigma": 0.0,
        "s*_s*_sigma": 0.0,
        "s_p_sigma": 1.044,
        "p_s_sigma": 1.404,
        "s*_p_sigma": 1.524,
        "p_s*_sigma": 0.140,
        "p_p_sigma": 2.180,
        "p_p_pi": -0.549,
    },
    "Cd": {
        "s_s_sigma": -1.195,
        "s_s*_sigma": 0.0,
        "s*_s_sigma": 0.0,
        "s*_s*_sigma": 0.0,
        "s_p_sigma": 0.753,
        "p_s_sigma": 2.064,
        "s*_p_sigma": 0.844,
        "p_s*_sigma": 1.147,
        "p_p_sigma": 2.651,
        "p_p_pi": -0.442,
    },
}

_HALASZ_HARRISON_ETA: Dict[str, Dict[str, float]] = {
    cat: {
        "s_s_sigma": 2.0,
        "s_s*_sigma": 2.0,
        "s*_s_sigma": 2.0,
        "s*_s*_sigma": 2.0,
        "s_p_sigma": 2.0,
        "p_s_sigma": 2.0,
        "s*_p_sigma": 2.0,
        "p_s*_sigma": 2.0,
        "p_p_sigma": 2.0,
        "p_p_pi": 2.0,
    }
    for cat in ("Hg", "Cd")
}

HALASZ_BALENTS_2012_SP3S_STAR = ZincblendeSKParams(
    name="halasz2012_sp3s_star",
    basis="sp3s*",
    orbitals=SP3S_STAR_ORBITALS,
    anion="Te",
    cations=("Hg", "Cd"),
    a0_A={"Hg": 6.4615, "Cd": 6.4810},
    onsite=deepcopy(_HALASZ_ONSITE),
    soc={
        "Te": {"p": 2.0 * 0.333},
        "Hg": {"p": 2.0 * 0.286},
        "Cd": {"p": 2.0 * 0.013},
    },
    sk=deepcopy(_HALASZ_SK),
    cutoff_A=3.1,
    harrison_eta=deepcopy(_HALASZ_HARRISON_ETA),
    source="Halász & Balents, Phys. Rev. B 85, 035103 (2012), Table I/II (standard SOC lambda_p = 2*lambda_table; matches TB_GUI v8.3)",
    doi="10.1103/PhysRevB.85.035103",
    provenance_status="exact_literature_port",
    notes=(
        "Nearest-neighbor sp3s* + atomic p-shell SOC (10 spin-orbitals/atom).",
        "Standard SOC convention H_SOC = lambda_p L·S with lambda_p = 2 * lambda_table.",
        "Bulk Gamma diagnostics: HgTe Eg = -0.2723 eV (inverted), Delta_SO = 0.9866 eV; "
        "CdTe Eg = +1.5858 eV, Delta_SO = 0.8057 eV, VBO = -0.8300 eV.",
        "Matches TB_GUI v8.3 CompactAtomicModel to <1e-14 eV.",
    ),
)

HALASZ_BALENTS_2012_LITERAL_SOC = ZincblendeSKParams(
    name="halasz2012_literal_soc",
    basis="sp3s*",
    orbitals=SP3S_STAR_ORBITALS,
    anion="Te",
    cations=("Hg", "Cd"),
    a0_A={"Hg": 6.4615, "Cd": 6.4810},
    onsite=deepcopy(_HALASZ_ONSITE),
    soc={
        "Te": {"p": 4.0 * 0.333},
        "Hg": {"p": 4.0 * 0.286},
        "Cd": {"p": 4.0 * 0.013},
    },
    sk=deepcopy(_HALASZ_SK),
    cutoff_A=3.1,
    harrison_eta=deepcopy(_HALASZ_HARRISON_ETA),
    source="Halász & Balents, Phys. Rev. B 85, 035103 (2012), literal Eq. (10) SOC normalization sensitivity check (lambda_p = 4*lambda_table)",
    doi="10.1103/PhysRevB.85.035103",
    provenance_status="sensitivity_control_card",
    notes=(
        "Sensitivity control card using lambda_p = 4 * lambda_table; ~2x SOC splitting vs standard convention.",
    ),
)

# Jancu (PRB 57, 6493, 1998) / Allan-Delerue (PRB 86, 165437, 2012) framework
# sp3d5s* + p/d-shell SOC HgTe/CdTe parameter set, calibrated to Novik et al.
# (PRB 72, 035321, 2005) bulk Gamma band edges:
#   HgTe: E(Gamma_8) = 0.000 eV, E_g = -0.303 eV, Delta_SO = 1.080 eV
#   CdTe: E(Gamma_8) = -0.570 eV, E_g = +1.606 eV, Delta_SO = 0.910 eV
# with realistic X/L valleys and explicit non-zero p- and d-shell SOC + Harrison exponents.
_SP3D5S_HARRISON_ETA: Dict[str, Dict[str, float]] = {
    cat: {
        "s_s_sigma": 2.0, "s_s*_sigma": 2.0, "s*_s_sigma": 2.0, "s*_s*_sigma": 2.0,
        "s_p_sigma": 2.0, "p_s_sigma": 2.0,
        "s*_p_sigma": 2.0, "p_s*_sigma": 2.0,
        "p_p_sigma": 2.5, "p_p_pi": 2.5,
        "s_d_sigma": 3.0, "d_s_sigma": 3.0,
        "s*_d_sigma": 3.0, "d_s*_sigma": 3.0,
        "p_d_sigma": 3.0, "p_d_pi": 3.0,
        "d_p_sigma": 3.0, "d_p_pi": 3.0,
        "d_d_sigma": 4.0, "d_d_pi": 4.0, "d_d_delta": 4.0,
    }
    for cat in ("Hg", "Cd")
}

HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE = ZincblendeSKParams(
    name="jancu_style_sp3d5s_star",
    basis="sp3d5s*",
    orbitals=SP3D5S_STAR_ORBITALS,
    anion="Te",
    cations=("Hg", "Cd"),
    a0_A={"Hg": 6.4615, "Cd": 6.4810},
    onsite={
        "Te": {
            "s": -9.7500, "s*": 12.5000,
            "px": 1.1694, "py": 1.1694, "pz": 1.1694,
            "dxy": 11.2000, "dyz": 11.2000, "dxz": 11.2000,
            "dx2-y2": 11.2000, "dz2": 11.2000,
        },
        "Hg": {
            "s": -1.4698, "s*": 13.0000,
            "px": 5.1353, "py": 5.1353, "pz": 5.1353,
            "dxy": 12.0000, "dyz": 12.0000, "dxz": 12.0000,
            "dx2-y2": 12.0000, "dz2": 12.0000,
        },
        "Cd": {
            "s": -0.9258, "s*": 13.2000,
            "px": 4.0810, "py": 4.0810, "pz": 4.0810,
            "dxy": 12.6000, "dyz": 12.6000, "dxz": 12.6000,
            "dx2-y2": 12.6000, "dz2": 12.6000,
        },
    },
    soc={
        "Te": {"p": 0.8154, "d": 0.0400},
        "Hg": {"p": 0.5700, "d": 0.0800},
        "Cd": {"p": 0.0500, "d": 0.0300},
    },
    sk={
        "Hg": {
            "s_s_sigma": -0.8300, "s_s*_sigma": 0.0, "s*_s_sigma": 0.0, "s*_s*_sigma": -1.2000,
            "s_p_sigma": 1.0500, "p_s_sigma": 1.4200,
            "s*_p_sigma": 1.4500, "p_s*_sigma": 0.3500,
            "p_p_sigma": 2.2500, "p_p_pi": -0.5600,
            "s_d_sigma": -1.4000, "d_s_sigma": -1.3000,
            "s*_d_sigma": -0.4000, "d_s*_sigma": -0.3500,
            "p_d_sigma": -1.2500, "p_d_pi": 1.1500,
            "d_p_sigma": -1.1500, "d_p_pi": 1.0500,
            "d_d_sigma": -0.9500, "d_d_pi": 0.8500, "d_d_delta": -0.4500,
        },
        "Cd": {
            "s_s_sigma": -1.1500, "s_s*_sigma": 0.0, "s*_s_sigma": 0.0, "s*_s*_sigma": -1.1000,
            "s_p_sigma": 0.8500, "p_s_sigma": 2.0200,
            "s*_p_sigma": 1.1000, "p_s*_sigma": 1.1500,
            "p_p_sigma": 2.6000, "p_p_pi": -0.4800,
            "s_d_sigma": -1.3500, "d_s_sigma": -1.2500,
            "s*_d_sigma": -0.3500, "d_s*_sigma": -0.3000,
            "p_d_sigma": -1.2000, "p_d_pi": 1.1000,
            "d_p_sigma": -1.1000, "d_p_pi": 1.0000,
            "d_d_sigma": -0.9000, "d_d_pi": 0.8000, "d_d_delta": -0.4000,
        },
    },
    cutoff_A=3.1,
    harrison_eta=deepcopy(_SP3D5S_HARRISON_ETA),
    source=(
        "Jancu et al. (PRB 57, 6493, 1998) / Allan & Delerue (PRB 86, 165437, 2012) "
        "sp3d5s*+SOC framework calibrated to Novik et al. (PRB 72, 035321, 2005) "
        "HgTe/CdTe Gamma band edges and VBO"
    ),
    doi="10.1103/PhysRevB.86.165437",
    provenance_status="calibrated_jancu_style_sp3d5s_star",
    notes=(
        "Full 20 spin-orbital/atom sp3d5s* basis with explicit non-zero p- and d-shell SOC.",
        "Not a verbatim reprint of Allan-Delerue Table I; transparently calibrated to match "
        "Novik (2005) bulk Gamma band edges with realistic X/L valleys and Harrison scaling.",
        "Bulk Gamma diagnostics: HgTe E(G8)=0.0000 eV, Eg=-0.3030 eV, Delta_SO=1.0800 eV; "
        "CdTe E(G8)=-0.5700 eV, Eg=+1.6060 eV, Delta_SO=0.9100 eV (VBO=-0.5700 eV).",
    ),
)

_SK_PRESETS: Dict[str, ZincblendeSKParams] = {
    "halasz2012_sp3s_star": HALASZ_BALENTS_2012_SP3S_STAR,
    "halasz2012_standard_soc": HALASZ_BALENTS_2012_SP3S_STAR,
    "halasz2012_literal_soc": HALASZ_BALENTS_2012_LITERAL_SOC,
    "jancu_style_sp3d5s_star": HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE,
    "sp3d5s_star": HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE,
}


def list_sk_presets() -> Tuple[str, ...]:
    """Return available built-in atomistic SK parameter preset names."""
    return tuple(sorted(_SK_PRESETS.keys()))


def get_sk_preset(name: str = "halasz2012_sp3s_star") -> ZincblendeSKParams:
    """Return a built-in ``ZincblendeSKParams`` preset by name."""
    if name not in _SK_PRESETS:
        raise KeyError(f"Unknown SK preset '{name}'. Available: {', '.join(list_sk_presets())}.")
    return _SK_PRESETS[name]


# ---------------------------------------------------------------------------
# Bulk 2-atom primitive zincblende diagnostics
# ---------------------------------------------------------------------------

# The 4 nearest-neighbor tetrahedral bonds from anion (0,0,0) to cation (1/4,1/4,1/4)+dr_fcc
_PRIMITIVE_NN_BONDS: Tuple[Tuple[Tuple[int, int, int], np.ndarray], ...] = (
    ((0, 0, 0), np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)),
    ((0, -1, -1), np.array([1.0, -1.0, -1.0], dtype=np.float64) / math.sqrt(3.0)),
    ((-1, 0, -1), np.array([-1.0, 1.0, -1.0], dtype=np.float64) / math.sqrt(3.0)),
    ((-1, -1, 0), np.array([-1.0, -1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)),
)


def bulk_primitive_hamiltonian(
    params: ZincblendeSKParams,
    cation: str,
    q_conv: Sequence[float] = (0.0, 0.0, 0.0),
    *,
    anion: Optional[str] = None,
    a_A: Optional[float] = None,
    spin: bool = True,
    atomic_soc: bool = True,
    use_harrison_scaling: bool = False,
) -> np.ndarray:
    """Build exact 2-atom primitive zincblende bulk H(q_conv) in eV.

    ``q_conv`` is the wavevector in conventional-cubic reciprocal units
    (``k_cart = (2*pi/a) * q_conv``), so ``X = (1, 0, 0)``, ``L = (0.5, 0.5, 0.5)``.
    """
    if cation not in params.cations:
        raise ValueError(f"Unknown cation '{cation}' for preset '{params.name}'.")
    an = params.anion if anion is None else str(anion)
    q = np.asarray(q_conv, dtype=np.float64)
    if q.shape != (3,) or not np.isfinite(q).all():
        raise ValueError("q_conv must be a finite 3-vector.")

    if a_A is not None:
        a_eff = _require_finite(a_A, "a_A", positive=True)
    elif params.pair_a0_A is not None and (an, cation) in params.pair_a0_A:
        a_eff = float(params.pair_a0_A[(an, cation)])
    else:
        a_eff = float(params.a0_A[cation])
    dist = math.sqrt(3.0) * 0.25 * a_eff
    orbs = params.orbitals
    n_orb = len(orbs)
    n_spin = 2 if spin else 1
    d_atom = n_orb * n_spin

    if params.anion_onsite_by_cation is not None and an == params.anion and cation in params.anion_onsite_by_cation:
        an_onsite = params.anion_onsite_by_cation[cation]
    else:
        an_onsite = params.onsite[an]
    if params.anion_soc_by_cation is not None and an == params.anion and cation in params.anion_soc_by_cation:
        an_soc = params.anion_soc_by_cation[cation]
    else:
        an_soc = params.soc[an]

    H = np.zeros((2 * d_atom, 2 * d_atom), dtype=np.complex128)
    H[:d_atom, :d_atom] = atomic_onsite_soc_block(
        an_onsite, an_soc, orbs,
        spin=spin, atomic_soc=atomic_soc, element_label=an,
    )
    H[d_atom:, d_atom:] = atomic_onsite_soc_block(
        params.onsite[cation], params.soc[cation], orbs,
        spin=spin, atomic_soc=atomic_soc, element_label=cation,
    )

    T = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for du, u in _PRIMITIVE_NN_BONDS:
        dr_fcc = 0.5 * np.asarray(du, dtype=np.float64)
        phase = complex(np.exp(2j * np.pi * float(np.dot(q, dr_fcc))))
        if abs(phase.imag) < 1e-15:
            phase = complex(round(phase.real) if abs(abs(phase.real) - 1.0) < 1e-15 else phase.real, 0.0)
        Tb = np.zeros((n_orb, n_orb), dtype=np.float64)
        for ia, oa in enumerate(orbs):
            fa = orbital_family(oa)
            for ib, ob in enumerate(orbs):
                fb = orbital_family(ob)
                for kind, coeff in sk_angular_coefficients(oa, ob, u).items():
                    if coeff != 0.0:
                        ch = f"{fa}_{fb}_{kind}"
                        Tb[ia, ib] += coeff * params.evaluate_radial_sk(
                            an, cation, ch, dist,
                            use_harrison_scaling=use_harrison_scaling,
                        )
        T += phase * Tb

    T_spin = np.kron(T, np.eye(n_spin, dtype=np.complex128))
    H[:d_atom, d_atom:] = T_spin
    H[d_atom:, :d_atom] = T_spin.conj().T
    return H


def bulk_gamma_diagnostics(
    params: ZincblendeSKParams,
    cation: str,
    *,
    anion: Optional[str] = None,
    a_A: Optional[float] = None,
    use_harrison_scaling: bool = False,
) -> Dict[str, Any]:
    """Compute exact bulk Gamma-point band edges ``E(G6), E(G8), E(G7), Eg, Delta_SO``.

    Also verifies Hermiticity and Kramers degeneracy at Gamma.
    """
    an = params.anion if anion is None else str(anion)
    H = bulk_primitive_hamiltonian(
        params, cation, (0.0, 0.0, 0.0), anion=an, a_A=a_A,
        spin=True, atomic_soc=True, use_harrison_scaling=use_harrison_scaling,
    )
    herm_err = float(np.max(np.abs(H - H.conj().T)))
    # Exact time-reversal operator Theta = (I_orb kron (-i sigma_y)) K at Gamma
    n_orbs_total = H.shape[0] // 2
    U_tr = np.kron(np.eye(n_orbs_total, dtype=np.complex128), -1j * PAULI_MATRICES[1])
    trs_err = float(np.max(np.abs(U_tr @ H.conj() @ U_tr.conj().T - H)))
    evals, evecs = np.linalg.eigh(H)
    doublet_diffs = np.abs(evals[1::2] - evals[0::2])
    kramers_err = float(np.max(doublet_diffs))
    kramers_rel_err = float(np.max(doublet_diffs / np.maximum(1.0, np.abs(evals[0::2]))))

    orbs = params.orbitals
    d_atom = 2 * len(orbs)
    s_pos = orbs.index("s")
    s_dofs = [2 * s_pos, 2 * s_pos + 1, d_atom + 2 * s_pos, d_atom + 2 * s_pos + 1]
    p_dofs = [
        base + 2 * orbs.index(o) + s
        for base in (0, d_atom)
        for o in P_SHELL if o in orbs
        for s in (0, 1)
    ]

    groups: List[Tuple[float, int, float, float]] = []
    i = 0
    while i < len(evals):
        j = i + 1
        while j < len(evals) and abs(evals[j] - evals[i]) < 1e-5:
            j += 1
        V = evecs[:, i:j]
        deg = j - i
        w_s = float(np.sum(np.abs(V[s_dofs, :]) ** 2)) / deg
        w_p = float(np.sum(np.abs(V[p_dofs, :]) ** 2)) / deg
        groups.append((float(np.mean(evals[i:j])), deg, w_s, w_p))
        i = j

    # Identify valence p-derived Gamma_8 (4-fold) + Gamma_7 (2-fold), or 6-fold Gamma_15 when SOC = 0.
    # For d-band models (e.g. Sapra sp3d5), cation d-states sit deep below the valence band (~-6 to -8 eV).
    g8_cands = [g[0] for g in groups if g[1] == 4 and g[3] > 0.5 and g[0] < 2.5]
    if g8_cands:
        e_g8 = max(g8_cands)
        g7_cands = [g[0] for g in groups if g[1] == 2 and g[3] > 0.5 and g[0] < e_g8 - 1e-3]
        e_g7 = max(g7_cands) if g7_cands else float("nan")
    else:
        g15_cands = [g[0] for g in groups if g[1] == 6 and g[3] > 0.5 and g[0] < 2.5]
        if not g15_cands:
            raise RuntimeError(f"Could not identify 4-fold Gamma_8 (or 6-fold Gamma_15) valence band for {cation}{an}.")
        e_g8 = max(g15_cands)
        e_g7 = e_g8

    g6_cands = [g[0] for g in groups if g[1] == 2 and g[2] > 0.5 and (e_g8 - 4.0) < g[0] < (e_g8 + 6.0)]
    if not g6_cands:
        g6_cands = [g[0] for g in groups if g[1] == 2 and g[2] > 0.5 and g[0] > e_g8 - 4.5]
    if not g6_cands:
        raise RuntimeError(f"Could not identify 2-fold Gamma_6 s-band for {cation}{an}.")
    e_g6 = min(g6_cands)

    return {
        "compound": f"{cation}{an}",
        "preset": params.name,
        "basis": params.basis,
        "provenance_status": params.provenance_status,
        "e_gamma6_eV": e_g6,
        "e_gamma8_eV": e_g8,
        "e_gamma7_eV": e_g7,
        "eg_eV": e_g6 - e_g8,
        "delta_so_eV": e_g8 - e_g7,
        "inverted": bool(e_g6 < e_g8),
        "hermitian_err_eV": herm_err,
        "trs_operator_err_eV": trs_err,
        "kramers_err_eV": kramers_err,
        "kramers_rel_err": kramers_rel_err,
        "all_levels": groups,
    }


# ---------------------------------------------------------------------------
# Zincblende Supercell Geometry Builder (all 8 morphologies)
# ---------------------------------------------------------------------------

def _nominal_dimensions_A(
    morphology: str,
    period_A: float,
    xbar: float,
    eta: float,
    qd_diameter_A: Optional[float] = None,
) -> Dict[str, float]:
    """Compute exact nominal region dimensions in Angstrom matching TB_GUI."""
    d = float(period_A)
    xb = float(xbar)
    out: Dict[str, float] = {"period_A": d, "xbar_nominal": xb}

    if morphology == "bulk":
        return out

    if morphology == "200_cage":
        if not 0.0 < xb < 1.0:
            raise ValueError(f"xbar must lie in (0, 1) for 200_cage, got {xb}.")
        out["L_cav_A"] = d * (1.0 - xb) ** (1.0 / 3.0)
        out["b_wall_A"] = d - out["L_cav_A"]
        return out

    if morphology == "triple_neck":
        if not 0.0 < eta <= 1.0:
            raise ValueError(f"eta must lie in (0, 1] for triple_neck, got {eta}.")
        max_xb = 3.0 * eta * eta - 2.0 * eta ** 3
        if xb <= 0.0 or xb > max_xb + 1e-14:
            raise ValueError(f"triple_neck requires 0 < xbar <= 3*eta^2 - 2*eta^3 ({max_xb:.6f}), got {xb}.")
        if eta < 1.0:
            delta = float(brentq(lambda q: 8.0 * q**3 - 12.0 * q**2 + 6.0 * eta * (2.0 - eta) * q - xb, 0.0, eta / 2.0, xtol=1e-15))
            out["L_cav_A"] = d * (1.0 - 2.0 * delta)
            out["b_wall_A"] = 2.0 * d * delta
            out["d_neck_A"] = (1.0 - eta) * d
        else:
            out["L_cav_A"] = d * (1.0 - xb) ** (1.0 / 3.0)
            out["b_wall_A"] = d - out["L_cav_A"]
            out["d_neck_A"] = 0.0
        return out

    if morphology == "110_edge":
        if not 0.0 < xb < 1.0:
            raise ValueError(f"xbar must lie in (0, 1) for 110_edge, got {xb}.")
        if xb <= 0.75:
            s = float(brentq(lambda q: 6.0 * q * q * (1.0 - q) - xb, 0.0, 0.5, xtol=1e-15))
            d_rel = 1.0 - s
        else:
            d_rel = ((1.0 - xb) / 2.0) ** (1.0 / 3.0)
        out["D_110_A"] = d_rel * d
        out["plane_dist_110_A"] = out["D_110_A"] / _SQRT2
        return out

    if morphology == "111_corner":
        if not 0.0 < xb < 1.0:
            raise ValueError(f"xbar must lie in (0, 1) for 111_corner, got {xb}.")

        def vol_111(q: float) -> float:
            return (4.0 / 3.0) * (
                max(0.0, 1.5 - q) ** 3 - 3.0 * max(0.0, 1.0 - q) ** 3 + 3.0 * max(0.0, 0.5 - q) ** 3
            )

        q_sol = float(brentq(lambda q: vol_111(q) - xb, 0.0, 1.5, xtol=1e-15))
        out["D_111_A"] = q_sol * d
        out["plane_dist_111_A"] = out["D_111_A"] / math.sqrt(3.0)
        return out

    if morphology == "cdte_antidot":
        if xb <= 0.0 or xb > math.pi / 6.0 + 1e-14:
            raise ValueError(f"cdte_antidot requires 0 < xbar <= pi/6 ({math.pi / 6.0:.6f}), got {xb}.")
        radius = d * (3.0 * xb / (4.0 * math.pi)) ** (1.0 / 3.0)
        out["radius_A"] = radius
        out["diameter_A"] = 2.0 * radius
        return out

    if morphology == "spherical_qd":
        if qd_diameter_A is not None:
            diam = _require_finite(qd_diameter_A, "qd_diameter_A", positive=True)
        else:
            f_core = 1.0 - xb
            if 0.0 < f_core <= math.pi / 6.0:
                diam = 2.0 * d * (3.0 * f_core / (4.0 * math.pi)) ** (1.0 / 3.0)
            else:
                diam = 0.75 * d
        out["diameter_A"] = diam
        out["radius_A"] = 0.5 * diam
        return out

    if morphology == "tetrahedral_qd":
        if qd_diameter_A is not None:
            diam = _require_finite(qd_diameter_A, "qd_diameter_A", positive=True)
        else:
            f_core = 1.0 - xb
            if 0.0 < f_core <= 1.0 / 3.0:
                diam = d * (3.0 * f_core) ** (1.0 / 3.0)
            else:
                diam = 0.85 * d
        out["diameter_A"] = diam
        return out

    raise ValueError(f"Unsupported morphology '{morphology}'.")


def _core_mask_for_morphology(
    local_A: np.ndarray,
    morphology: str,
    dims: Mapping[str, float],
) -> np.ndarray:
    """Return boolean mask selecting ``core_cation`` sites (True = core, False = barrier)."""
    tol = GEOMETRY_TOL_A
    p = local_A
    if morphology == "bulk":
        return np.ones(len(p), dtype=bool)
    if morphology == "200_cage":
        half = 0.5 * dims["L_cav_A"]
        return np.max(np.abs(p), axis=1) <= half + tol
    if morphology == "triple_neck":
        v = np.abs(p)
        L = 0.5 * dims["L_cav_A"]
        w = 0.5 * dims["d_neck_A"]
        return (
            (np.max(v, axis=1) <= L + tol)
            | ((v[:, 0] <= w + tol) & (v[:, 1] <= w + tol))
            | ((v[:, 1] <= w + tol) & (v[:, 2] <= w + tol))
            | ((v[:, 2] <= w + tol) & (v[:, 0] <= w + tol))
        )
    if morphology == "110_edge":
        ax = np.abs(p[:, 0])
        ay = np.abs(p[:, 1])
        az = np.abs(p[:, 2])
        proj = np.maximum.reduce([ax + ay, ay + az, az + ax]) / _SQRT2
        return proj <= dims["plane_dist_110_A"] + tol
    if morphology == "111_corner":
        proj = np.sum(np.abs(p), axis=1) / math.sqrt(3.0)
        return proj <= dims["plane_dist_111_A"] + tol
    if morphology == "cdte_antidot":
        # Central sphere is barrier (CdTe); connected exterior is core (HgTe).
        r = dims["radius_A"]
        inside_sphere = np.sum(p * p, axis=1) <= (r + tol) ** 2
        return ~inside_sphere
    if morphology == "spherical_qd":
        r = dims["radius_A"]
        return np.sum(p * p, axis=1) <= (r + tol) ** 2
    if morphology == "tetrahedral_qd":
        half = 0.5 * dims["diameter_A"]
        normals = np.array(
            [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
            dtype=np.float64,
        )
        return np.min(p @ normals.T, axis=1) >= -half - tol
    raise ValueError(f"Unsupported morphology '{morphology}'.")


@dataclass
class AtomisticSupercell:
    """Coherent zincblende periodic supercell geometry (exact TB_GUI atom ordering)."""

    morphology: str
    repeat: np.ndarray                 # (3,) int64 conventional repeats (nx, ny, nz)
    vectors_A: np.ndarray              # (3, 3) float64 supercell lattice vectors (rows, Å)
    reference_vectors_A: np.ndarray    # (3, 3) float64 conventional cell C (rows, Å)
    reference_basis_frac: np.ndarray   # (8, 3) float64 zincblende basis frac coords
    frac: np.ndarray                   # (n_atoms, 3) float64 supercell fractional coords
    cell_index: np.ndarray             # (n_atoms, 3) int32 reference conventional cell index
    basis_index: np.ndarray            # (n_atoms,) int16 basis index 0..7 (0..3 anion, 4..7 cation)
    core_mask: np.ndarray              # (n_atoms,) bool (True = core material)
    species: Tuple[str, ...]           # Sorted unique element names
    species_codes: np.ndarray          # (n_atoms,) uint8 index into species
    lookup: np.ndarray                 # (nx*ny*nz*8,) int32 inverse map (cell%repeat, ib) -> atom
    anion: str
    core_cation: str
    barrier_cation: str
    report: Dict[str, Any]
    spec_args: Dict[str, Any]

    @property
    def n_atoms(self) -> int:
        return int(len(self.frac))

    def cation_fractions(self) -> Dict[str, float]:
        """Exact discrete cation site fractions (sum to 1.0)."""
        cat_mask = self.basis_index >= 4
        n_cat = int(np.count_nonzero(cat_mask))
        out: Dict[str, float] = {}
        for code, el in enumerate(self.species):
            if el == self.anion:
                continue
            count = int(np.count_nonzero(cat_mask & (self.species_codes == code)))
            if count == 0 and el not in (self.core_cation, self.barrier_cation):
                continue
            out[el] = count / n_cat
        return out


def _normalize_repeat(n: int | Sequence[int]) -> np.ndarray:
    if isinstance(n, (bool, np.bool_)):
        raise ValueError("repeat n must be a positive integer or 3-tuple of positive integers.")
    if isinstance(n, numbers.Integral):
        val = int(n)
        if val < 1:
            raise ValueError(f"repeat n must be >= 1, got {val}.")
        return np.array([val, val, val], dtype=np.int64)
    arr = np.asarray(n)
    if arr.shape != (3,) or arr.dtype.kind not in "iu":
        raise ValueError("repeat must be an integer or a 3-element integer sequence.")
    rep = arr.astype(np.int64)
    if np.any(rep < 1):
        raise ValueError(f"All repeat entries must be >= 1, got {rep.tolist()}.")
    return rep


def build_zincblende_supercell(
    morphology: str = "200_cage",
    n: int | Sequence[int] = 5,
    *,
    a_ref_A: float = REFERENCE_A_ANGSTROM,
    xbar: float = 0.25,
    eta: Optional[float] = None,
    cut_center_frac: Sequence[float] = (0.25, 0.25, 0.25),
    bulk_cation: str = "Hg",
    qd_diameter_A: Optional[float] = None,
    anion: str = "Te",
    barrier_anion: Optional[str] = None,
    core_cation: str = "Hg",
    barrier_cation: str = "Cd",
    require_two_phase: bool = False,
) -> AtomisticSupercell:
    """Generate a coherent zincblende supercell with exact TB_GUI atom enumeration.

    Parameters
    ----------
    morphology:
        One of ``200_cage``, ``triple_neck`` (alias ``waveguide``), ``110_edge``
        (alias ``110_cage``), ``111_corner`` (alias ``111_cage``),
        ``cdte_antidot`` (alias ``antidot``), ``bulk``, ``spherical_qd``,
        ``tetrahedral_qd``.
    n:
        Conventional 8-atom cubic cell repeat count along each axis (int or 3-tuple).
    a_ref_A:
        Coherent reference conventional lattice constant in Angstrom (default 6.4615 Å).
    xbar:
        Nominal barrier volume fraction (default 0.25).
    eta:
        Neck coverage parameter for ``triple_neck`` (default 0.6 for ``triple_neck``,
        1.0 otherwise).
    cut_center_frac:
        Reference cell registration origin (default ``(0.25, 0.25, 0.25)`` cation-centered,
        matching TB_GUI v8.3 ``atomic_recipe``).
    bulk_cation:
        Cation element when ``morphology == 'bulk'`` (default ``'Hg'``).
    qd_diameter_A:
        Optional explicit diameter / bounding cube edge (Å) for ``spherical_qd`` or
        ``tetrahedral_qd``.
    """
    morph = normalize_morphology(morphology)
    repeat = _normalize_repeat(n)
    a_ref = _require_finite(a_ref_A, "a_ref_A", positive=True)
    origin = np.asarray(cut_center_frac, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("cut_center_frac must be a finite 3-vector.")
    eta_eff = (0.6 if morph == "triple_neck" else 1.0) if eta is None else _require_finite(eta, "eta", positive=True)

    # Reference conventional cell C and 8-atom zincblende basis (0..3 anion, 4..7 cation)
    C = np.eye(3, dtype=np.float64) * a_ref
    basis_frac = np.vstack([FCC_SUBLATTICE_FRAC, FCC_SUBLATTICE_FRAC + 0.25])  # (8, 3)
    A = np.diag(repeat.astype(np.float64)) * a_ref
    expected = int(8 * int(repeat[0]) * int(repeat[1]) * int(repeat[2]))

    # Exact cell enumeration matching tb_atomic_regions._enumerate_cell
    C_inv = np.linalg.inv(C)
    A_inv = np.linalg.inv(A)
    S = A @ C_inv
    center = 0.5 * np.sum(A, axis=0)
    shift = center @ C_inv - origin
    b_shifted = basis_frac + shift[None, :]
    corners = np.asarray(list(product((0.0, 1.0), repeat=3)), dtype=np.float64) @ S
    low = np.floor(corners.min(axis=0) - b_shifted.max(axis=0)).astype(np.int64) - 1
    high = np.ceil(corners.max(axis=0) - b_shifted.min(axis=0)).astype(np.int64) + 1

    grid = np.stack(
        np.meshgrid(*(np.arange(low[i], high[i] + 1, dtype=np.int64) for i in range(3)), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    n_grid = len(grid)
    cells_all = np.repeat(grid, 8, axis=0)
    ib_all = np.tile(np.arange(8, dtype=np.int16), n_grid)
    cart_all = (cells_all + b_shifted[ib_all]) @ C
    f_all = cart_all @ A_inv
    f_all[np.abs(f_all) < 1e-9] = 0.0
    f_all[np.abs(f_all - 1.0) < 1e-9] = 1.0
    keep = np.all((f_all >= 0.0) & (f_all < 1.0), axis=1)

    f = f_all[keep]
    cells = cells_all[keep]
    ib = ib_all[keep]
    if len(f) != expected:
        raise RuntimeError(f"Enumerated {len(f)} atoms, expected {expected} for repeat={repeat.tolist()}.")

    order = np.lexsort((f[:, 2], f[:, 1], f[:, 0]))
    f = np.ascontiguousarray(f[order], dtype=np.float64)
    cells = np.ascontiguousarray(cells[order], dtype=np.int32)
    ib = np.ascontiguousarray(ib[order], dtype=np.int16)

    # Nearest-center periodic Cartesian coordinates in Angstrom
    d_axes = np.diag(A)
    local = (f - 0.5) @ A
    local -= np.floor(local / d_axes[None, :] + 0.5) * d_axes[None, :]

    period_nom = float(np.min(d_axes))
    dims = _nominal_dimensions_A(morph, period_nom, xbar, eta_eff, qd_diameter_A=qd_diameter_A)
    core_mask = _core_mask_for_morphology(local, morph, dims)

    if require_two_phase and morph != "bulk":
        if core_mask.all() or not core_mask.any():
            raise ValueError(
                f"Morphology '{morph}' with repeat={repeat.tolist()} produced a single-phase "
                "cell (all core or all barrier). Increase n or adjust xbar/diameter."
            )

    # Assign atomic elements
    is_anion = ib < 4
    if morph == "bulk":
        eff_core_cat = bulk_cation
        elements = np.where(is_anion, anion, bulk_cation)
    else:
        eff_core_cat = core_cation
        cation_el = np.where(core_mask, core_cation, barrier_cation)
        if barrier_anion is not None and barrier_anion != anion:
            anion_el = np.where(core_mask, anion, barrier_anion)
            elements = np.where(is_anion, anion_el, cation_el)
        else:
            elements = np.where(is_anion, anion, cation_el)

    species = tuple(sorted(set(elements.tolist())))
    codes = np.searchsorted(species, elements).astype(np.uint8)

    # Exact inverse lookup: (cell_index % repeat, basis_index) -> atom_index
    mod_cells = np.mod(cells.astype(np.int64), repeat[None, :])
    key = np.ravel_multi_index(tuple(mod_cells.T), tuple(int(r) for r in repeat)) * 8 + ib.astype(np.int64)
    lookup = np.empty(expected, dtype=np.int32)
    lookup[key] = np.arange(expected, dtype=np.int32)

    counts = {el: int(np.count_nonzero(codes == j)) for j, el in enumerate(species)}
    n_cat_total = expected // 2
    n_barrier_cat = counts.get(barrier_cation, 0) if morph != "bulk" else (n_cat_total if bulk_cation == barrier_cation else 0)
    f_barrier_actual = float(n_barrier_cat) / float(n_cat_total)

    report: Dict[str, Any] = {
        "morphology": morph,
        "atom_count": expected,
        "repeat": repeat.tolist(),
        "period_A": d_axes.tolist(),
        "period_nm": (d_axes / 10.0).tolist(),
        "reference_a_A": a_ref,
        "species_counts": counts,
        "core_atoms": int(np.count_nonzero(core_mask)),
        "barrier_atoms": int(np.count_nonzero(~core_mask)),
        "actual_barrier_cation_fraction": f_barrier_actual,
        "nominal_dimensions_A": dims,
        "cut_center_frac": origin.tolist(),
    }

    spec_args: Dict[str, Any] = {
        "morphology": morph,
        "n": repeat.tolist(),
        "a_ref_A": a_ref,
        "xbar": float(xbar),
        "eta": eta_eff,
        "cut_center_frac": origin.tolist(),
        "bulk_cation": bulk_cation,
        "qd_diameter_A": qd_diameter_A,
        "anion": anion,
        "core_cation": eff_core_cat,
        "barrier_cation": barrier_cation,
        "require_two_phase": bool(require_two_phase),
    }
    if barrier_anion is not None:
        spec_args["barrier_anion"] = barrier_anion

    return AtomisticSupercell(
        morphology=morph,
        repeat=repeat,
        vectors_A=A,
        reference_vectors_A=C,
        reference_basis_frac=basis_frac,
        frac=f,
        cell_index=cells,
        basis_index=ib,
        core_mask=core_mask,
        species=species,
        species_codes=codes,
        lookup=lookup,
        anion=anion,
        core_cation=eff_core_cat,
        barrier_cation=barrier_cation,
        report=report,
        spec_args=spec_args,
    )


# ---------------------------------------------------------------------------
# Reference-cell bond stencil & AtomisticSKModel
# ---------------------------------------------------------------------------

def _reference_bond_stencil(
    C: np.ndarray,
    basis_frac: np.ndarray,
    cutoff_A: float,
) -> List[Tuple[int, int, np.ndarray, np.ndarray, float]]:
    """Unique half-bond stencil on the 8-atom conventional reference cell."""
    reach = np.ceil(cutoff_A * np.linalg.norm(np.linalg.inv(C), axis=0) + 1.0).astype(int)
    n_basis = len(basis_frac)
    out: List[Tuple[int, int, np.ndarray, np.ndarray, float]] = []
    for ib in range(n_basis):
        for jb in range(ib, n_basis):
            for R in product(*(range(-int(r), int(r) + 1) for r in reach)):
                if ib == jb and R <= (0, 0, 0):
                    continue
                R_arr = np.asarray(R, dtype=np.int64)
                dv = (basis_frac[jb] + R_arr - basis_frac[ib]) @ C
                dist = float(np.linalg.norm(dv))
                if 1e-9 < dist <= cutoff_A + 1e-6:
                    out.append((ib, jb, R_arr, dv, dist))
    return out


def _hopping_orbital_block(
    params: ZincblendeSKParams,
    el_i: str,
    el_j: str,
    dv_A: np.ndarray,
    dist_A: float,
    *,
    use_harrison_scaling: bool = False,
    eta_override: Optional[float] = None,
) -> np.ndarray:
    """Compute orbital-space (n_orb x n_orb) hopping matrix for a directed bond."""
    orbs = params.orbitals
    n_orb = len(orbs)
    u = dv_A / dist_A
    B = np.zeros((n_orb, n_orb), dtype=np.float64)
    for a, oa in enumerate(orbs):
        fa = orbital_family(oa)
        for b, ob in enumerate(orbs):
            fb = orbital_family(ob)
            for kind, coeff in sk_angular_coefficients(oa, ob, u).items():
                if coeff != 0.0:
                    ch = f"{fa}_{fb}_{kind}"
                    B[a, b] += coeff * params.evaluate_radial_sk(
                        el_i,
                        el_j,
                        ch,
                        dist_A,
                        use_harrison_scaling=use_harrison_scaling,
                        eta_override=eta_override,
                    )
    return B


def _vectorized_hopping_orbital_blocks(
    params: ZincblendeSKParams,
    el_i: str,
    el_j: str,
    dv_A: np.ndarray,
    dist_A: np.ndarray,
    *,
    use_harrison_scaling: bool = False,
    eta_override: Optional[float] = None,
) -> np.ndarray:
    """Vectorized orbital-space ``(M, n_orb, n_orb)`` hopping blocks for ``M`` relaxed bonds.

    Matches :func:`_hopping_orbital_block` and :func:`sk_angular_coefficients` to machine
    precision while evaluating arbitrary per-bond lengths ``dist_A`` and directional
    cosines ``dv_A / dist_A`` without Python loops over bonds.
    """
    orbs = params.orbitals
    n_orb = len(orbs)
    m_bonds = len(dist_A)
    B = np.zeros((m_bonds, n_orb, n_orb), dtype=np.float64)
    if m_bonds == 0:
        return B

    u = dv_A / dist_A[:, None]
    d0 = params.reference_bond_length_pair_A(el_i, el_j)
    ratio = d0 / dist_A if use_harrison_scaling else None

    ang_orbs = tuple("s" if o == "s*" else o for o in orbs)
    fams = tuple(orbital_family(o) for o in orbs)
    has_d = any(o[0] == "d" for o in ang_orbs)

    # Precompute radial SK vectors for active (fa, fb, kind) channels
    radial_cache: Dict[str, np.ndarray] = {}

    def _radial_vec(ch: str) -> np.ndarray:
        cached = radial_cache.get(ch)
        if cached is not None:
            return cached
        pair_key, cation, lookup_ch = params._resolve_pair_channel(el_i, el_j, ch)
        if pair_key is not None and params.pair_sk is not None:
            v0 = float(params.pair_sk[pair_key][lookup_ch])
        else:
            assert cation is not None
            v0 = float(params.sk[cation][lookup_ch])
        if use_harrison_scaling:
            assert ratio is not None
            eta: Optional[float] = None
            if eta_override is not None:
                eta = _require_finite(eta_override, "eta_override")
            elif pair_key is not None and params.pair_harrison_eta is not None and pair_key in params.pair_harrison_eta:
                eta = float(params.pair_harrison_eta[pair_key][lookup_ch])
            elif cation is not None and params.harrison_eta is not None:
                eta = float(params.harrison_eta[cation][lookup_ch])
            elif pair_key is not None and params.harrison_eta is not None and pair_key[1] in params.harrison_eta:
                eta = float(params.harrison_eta[pair_key[1]][lookup_ch])
            if eta is None:
                raise ValueError(
                    f"use_harrison_scaling=True requested on '{params.name}', "
                    "but harrison_eta is None (None != 0)."
                )
            vec = v0 * np.power(ratio, eta)
        else:
            vec = np.full(m_bonds, v0, dtype=np.float64)
        radial_cache[ch] = vec
        return vec

    # Precompute d-orbital projections if needed
    d_sig: Dict[str, np.ndarray] = {}
    d_proj: Dict[str, np.ndarray] = {}
    if has_d:
        eye3 = np.eye(3, dtype=np.float64)[None, :, :]
        sig_t = (3.0 * u[:, :, None] * u[:, None, :] - eye3) / _SQRT6
        for do in D_SHELL:
            D = _D_TENSORS[do]
            d_sig[do] = np.einsum("mij,ij->m", sig_t, D)
            Du = u @ D
            u_dot_Du = np.sum(u * Du, axis=1, keepdims=True)
            d_proj[do] = Du - u * u_dot_Du

    p_proj: Dict[str, np.ndarray] = {po: u @ _P_TENSORS[po] for po in P_SHELL}

    for a, (oa_ang, fa) in enumerate(zip(ang_orbs, fams)):
        sa = oa_ang[0]
        for b, (ob_ang, fb) in enumerate(zip(ang_orbs, fams)):
            sb = ob_ang[0]
            sigma: Optional[np.ndarray] = None
            pi: Optional[np.ndarray] = None
            delta: Optional[np.ndarray] = None

            if sa == "s" and sb == "s":
                sigma = np.ones(m_bonds, dtype=np.float64)
            elif sa == "s" and sb == "p":
                sigma = p_proj[ob_ang]
            elif sa == "p" and sb == "s":
                sigma = -p_proj[oa_ang]
            elif sa == "s" and sb == "d":
                sigma = d_sig[ob_ang]
            elif sa == "d" and sb == "s":
                sigma = d_sig[oa_ang]
            elif sa == "p" and sb == "p":
                sigma = p_proj[oa_ang] * p_proj[ob_ang]
                p_dot = float(_P_TENSORS[oa_ang] @ _P_TENSORS[ob_ang])
                pi = p_dot - sigma
            elif {sa, sb} == {"p", "d"}:
                po, do = (oa_ang, ob_ang) if sa == "p" else (ob_ang, oa_ang)
                sign = 1.0 if sa == "p" else -1.0
                sigma = sign * p_proj[po] * d_sig[do]
                pi = sign * _SQRT2 * (d_proj[do] @ _P_TENSORS[po])
            elif sa == "d" and sb == "d":
                sigma = d_sig[oa_ang] * d_sig[ob_ang]
                pi = 2.0 * np.sum(d_proj[oa_ang] * d_proj[ob_ang], axis=1)
                d_dot = float(np.sum(_D_TENSORS[oa_ang] * _D_TENSORS[ob_ang]))
                delta = d_dot - sigma - pi

            acc = np.zeros(m_bonds, dtype=np.float64)
            if sigma is not None:
                c = np.where(np.abs(sigma) <= ANGULAR_ZERO_TOL, 0.0, sigma)
                acc += c * _radial_vec(f"{fa}_{fb}_sigma")
            if pi is not None:
                c = np.where(np.abs(pi) <= ANGULAR_ZERO_TOL, 0.0, pi)
                acc += c * _radial_vec(f"{fa}_{fb}_pi")
            if delta is not None:
                c = np.where(np.abs(delta) <= ANGULAR_ZERO_TOL, 0.0, delta)
                acc += c * _radial_vec(f"{fa}_{fb}_delta")
            B[:, a, b] = acc
    return B


def _normalize_periodic(periodic: Sequence[bool]) -> Tuple[bool, bool, bool]:
    if isinstance(periodic, (str, bytes)):
        raise ValueError("periodic must be a 3-tuple of booleans.")
    items = tuple(periodic)
    if len(items) != 3 or not all(isinstance(x, (bool, np.bool_)) for x in items):
        raise ValueError(f"periodic must be a 3-tuple of booleans, got {periodic!r}.")
    return (bool(items[0]), bool(items[1]), bool(items[2]))


class AtomisticSKModel:
    """Vectorized atomistic Slater-Koster + atomic SOC supercell Hamiltonian.

    Pre-separates real-space translation CSR blocks ``H_R`` ONCE at construction
    time so ``hamiltonian(k_frac)`` performs only a fast sparse linear combination
    over the small boundary translation blocks (no geometry rebuild, no COO sort).

    Supports:
    - Periodic 3D supercells (bit-identical legacy fast path on ideal lattices).
    - Relaxed atomic coordinates (auto-detected when ``geometry.frac`` or
      ``coords_A`` deviates from ideal zincblende positions by ``> 1e-9 Å``),
      computing exact per-bond minimum-image displacement vectors, directional
      cosines ``(l, m, n)``, and Harrison bond-length scaling ``(d0 / d)^eta``.
    - Open or mixed boundary conditions (``periodic != (True, True, True)``) and
      carved vacuum-surrounded nanocrystals (``active_atoms`` / ``vacuum_mask``).
    - Facet-selective surface ligand passivation via ``apply_facet_ligand_passivation``
      (``ligand``, ``passivation``, or explicit ``passivation_shifts``).
    """

    def __init__(
        self,
        geometry: AtomisticSupercell,
        params: ZincblendeSKParams = HALASZ_BALENTS_2012_SP3S_STAR,
        *,
        spin: bool = True,
        atomic_soc: bool = True,
        use_harrison_scaling: bool = False,
        cutoff_A: Optional[float] = None,
        periodic: Tuple[bool, bool, bool] = (True, True, True),
        use_relaxed_coords: Optional[bool] = None,
        coords_A: Optional[np.ndarray] = None,
        eta_bond: Optional[float] = None,
        active_atoms: Optional[np.ndarray] = None,
        vacuum_mask: Optional[np.ndarray] = None,
        passivation: Optional[Union[Mapping[str, Any], bool, str]] = None,
        ligand: Optional[str] = None,
        passivation_shifts: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    ) -> None:
        if not isinstance(geometry, AtomisticSupercell):
            raise TypeError("geometry must be an AtomisticSupercell instance.")
        if not isinstance(params, ZincblendeSKParams):
            raise TypeError("params must be a ZincblendeSKParams instance.")
        if type(spin) is not bool or type(atomic_soc) is not bool:
            raise ValueError("spin and atomic_soc must be booleans.")
        if atomic_soc and not spin:
            raise ValueError("atomic_soc=True requires spin=True.")
        if use_relaxed_coords is not None and not isinstance(use_relaxed_coords, (bool, np.bool_)):
            raise ValueError("use_relaxed_coords must be None or a bool.")
        if active_atoms is not None and vacuum_mask is not None:
            raise ValueError("Specify at most one of active_atoms or vacuum_mask.")

        self.geometry = geometry
        self.params = params
        self.orbitals: Tuple[str, ...] = params.orbitals
        self.spin: int = 2 if spin else 1
        self.atomic_soc: bool = atomic_soc
        self.use_harrison_scaling: bool = bool(use_harrison_scaling)
        self.cutoff_A: float = (
            float(params.cutoff_A)
            if cutoff_A is None
            else _require_finite(cutoff_A, "cutoff_A", positive=True)
        )
        self.periodic: Tuple[bool, bool, bool] = _normalize_periodic(periodic)
        self.eta_bond: Optional[float] = (
            None if eta_bond is None else _require_finite(eta_bond, "eta_bond")
        )

        # Resolve active (non-vacuum) atoms
        n_geom = geometry.n_atoms
        if active_atoms is not None:
            arr = np.asarray(active_atoms)
            if arr.dtype == bool:
                if arr.shape != (n_geom,):
                    raise ValueError(f"active_atoms boolean mask must have shape ({n_geom},), got {arr.shape}.")
                active_mask = arr.copy()
            else:
                idx = np.asarray(arr, dtype=np.int64).ravel()
                if idx.size == 0 or np.any(idx < 0) or np.any(idx >= n_geom):
                    raise ValueError(f"active_atoms indices must lie in [0, {n_geom - 1}].")
                active_mask = np.zeros(n_geom, dtype=bool)
                active_mask[idx] = True
        elif vacuum_mask is not None:
            vm = np.asarray(vacuum_mask, dtype=bool)
            if vm.shape != (n_geom,):
                raise ValueError(f"vacuum_mask must have shape ({n_geom},), got {vm.shape}.")
            active_mask = ~vm
        else:
            active_mask = np.ones(n_geom, dtype=bool)

        if not np.any(active_mask):
            raise ValueError("At least one active (non-vacuum) atom is required.")
        self.active_mask: np.ndarray = active_mask
        self.active_atom_indices: np.ndarray = np.flatnonzero(active_mask).astype(np.int32)
        self._has_vacuum: bool = len(self.active_atom_indices) < n_geom

        self.local_dim: int = len(self.orbitals) * self.spin
        self.n_atoms: int = int(len(self.active_atom_indices))
        self.dimension: int = self.n_atoms * self.local_dim
        self.lattice: np.ndarray = geometry.vectors_A.copy()

        # Resolve actual atomic coordinates & fractional coordinates
        A = np.asarray(geometry.vectors_A, dtype=np.float64)
        A_inv = np.linalg.inv(A)
        if coords_A is not None:
            c_arr = np.asarray(coords_A, dtype=np.float64)
            if c_arr.shape != (n_geom, 3) or not np.isfinite(c_arr).all():
                raise ValueError(f"coords_A must be finite array of shape ({n_geom}, 3), got {c_arr.shape}.")
            self._coords_A: np.ndarray = c_arr.copy()
            self._actual_frac: np.ndarray = self._coords_A @ A_inv
        else:
            self._actual_frac = np.asarray(geometry.frac, dtype=np.float64)
            self._coords_A = self._actual_frac @ A

        # Build local onsite + atomic SOC blocks per active species
        self._onsite_blocks: Dict[str, np.ndarray] = {}
        for el in geometry.species:
            if el not in params.onsite:
                raise ValueError(
                    f"Element '{el}' present in supercell is missing from parameter card '{params.name}'."
                )
            self._onsite_blocks[el] = atomic_onsite_soc_block(
                params.onsite[el],
                params.soc[el],
                self.orbitals,
                spin=spin,
                atomic_soc=atomic_soc,
                element_label=el,
            )

        # Optional per-cation anion onsite+SOC blocks for common-anion heterostructures
        self._anion_onsite_by_cat_blocks: Optional[Dict[str, np.ndarray]] = None
        if params.anion_onsite_by_cation is not None or params.anion_soc_by_cation is not None:
            self._anion_onsite_by_cat_blocks = {}
            for cat in params.cations:
                an_ons = (
                    params.anion_onsite_by_cation[cat]
                    if params.anion_onsite_by_cation is not None
                    else params.onsite[params.anion]
                )
                an_soc = (
                    params.anion_soc_by_cation[cat]
                    if params.anion_soc_by_cation is not None
                    else params.soc[params.anion]
                )
                self._anion_onsite_by_cat_blocks[cat] = atomic_onsite_soc_block(
                    an_ons,
                    an_soc,
                    self.orbitals,
                    spin=spin,
                    atomic_soc=atomic_soc,
                    element_label=f"{params.anion}({cat})",
                )

        # Build reference conventional stencil
        self._stencil = _reference_bond_stencil(
            geometry.reference_vectors_A, geometry.reference_basis_frac, self.cutoff_A
        )
        if not self._stencil:
            raise ValueError(f"No zincblende bonds found within cutoff_A={self.cutoff_A} Å.")

        # Auto-detect deviation from ideal zincblende bond geometry (> 1e-9 Å)
        self.max_coord_deviation_A: float = self._compute_max_bond_deviation_A()
        if use_relaxed_coords is None:
            self.use_relaxed_coords: bool = bool(self.max_coord_deviation_A > 1e-9)
        else:
            self.use_relaxed_coords = bool(use_relaxed_coords)

        # Effective Harrison scaling policy:
        # - When relaxed coordinates are active, enable Harrison scaling per bond
        #   using explicit eta_bond, card harrison_eta, or default eta=2.0.
        # - When unrelaxed, preserve exact legacy behavior (None != 0).
        if self.use_relaxed_coords:
            self._effective_harrison_scaling: bool = True
            if self.eta_bond is not None:
                self._effective_eta_override: Optional[float] = self.eta_bond
            elif params.harrison_eta is None and params.pair_harrison_eta is None:
                self._effective_eta_override = 2.0
            else:
                self._effective_eta_override = None
        else:
            self._effective_harrison_scaling = self.use_harrison_scaling
            self._effective_eta_override = self.eta_bond

        self._passivation_cfg = passivation
        self._ligand_cfg = ligand
        self._passivation_shifts_cfg = passivation_shifts
        self.passivation_result: Optional[Dict[str, Any]] = None

        use_legacy_fast_path = (
            (not self.use_relaxed_coords)
            and (self.periodic == (True, True, True))
            and (not self._has_vacuum)
            and (self._anion_onsite_by_cat_blocks is None)
            and (self._effective_eta_override is None)
            and (passivation is None or passivation is False)
            and (ligand is None)
            and (passivation_shifts is None)
        )

        # Assemble pre-separated real-space translation CSR blocks H_R ONCE!
        if use_legacy_fast_path:
            self._blocks: Dict[Tuple[int, int, int], sp.csr_matrix] = self._assemble_real_space_blocks()
        else:
            self._blocks = self._assemble_real_space_blocks_general()

        # Precompute VCA single-cell stencils lazily on demand
        self._vca_params_cache: Optional[ZincblendeSKParams] = None
        self._vca_prim_cache: Optional[Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]] = None
        self._vca_conv_cache: Optional[Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]] = None

        self.report: Dict[str, Any] = deepcopy(geometry.report)
        self.report.update(
            dimension=self.dimension,
            local_dim=self.local_dim,
            active_atom_count=self.n_atoms,
            basis=params.basis,
            orbitals=list(self.orbitals),
            spin=bool(spin),
            atomic_soc=bool(atomic_soc),
            periodic=list(self.periodic),
            use_harrison_scaling=self._effective_harrison_scaling,
            use_relaxed_coords=self.use_relaxed_coords,
            max_coord_deviation_A=self.max_coord_deviation_A,
            eta_bond=self._effective_eta_override,
            passivated=bool(
                self.passivation_result is not None or passivation_shifts is not None
            ),
            cutoff_A=self.cutoff_A,
            parameter_card=params.name,
            parameter_provenance=params.provenance_status,
            real_space_block_count=len(self._blocks),
            total_csr_nnz=int(sum(b.nnz for b in self._blocks.values())),
            csr_storage_bytes=int(
                sum(b.data.nbytes + b.indices.nbytes + b.indptr.nbytes for b in self._blocks.values())
            ),
        )

    def _compute_max_bond_deviation_A(self) -> float:
        """Compute maximum deviation (Å) of actual minimum-image bond vectors from ideal zincblende."""
        g = self.geometry
        repeat = g.repeat
        repeat_tuple = tuple(int(r) for r in repeat)
        n_basis = len(g.reference_basis_frac)
        cell_i64 = g.cell_index.astype(np.int64)
        A = np.asarray(g.vectors_A, dtype=np.float64)
        max_dev = 0.0
        for ib, jb, R_ref, dv_ideal, _ in self._stencil:
            ia = np.flatnonzero(g.basis_index == ib).astype(np.int32)
            target = cell_i64[ia] + R_ref[None, :]
            mod_target = np.mod(target, repeat[None, :])
            key = np.ravel_multi_index(tuple(mod_target.T), repeat_tuple) * n_basis + jb
            ja = g.lookup[key]
            df = self._actual_frac[ja] - self._actual_frac[ia]
            df_mic = df - np.rint(df)
            dv_act = df_mic @ A
            dev = float(np.max(np.linalg.norm(dv_act - dv_ideal[None, :], axis=1)))
            if dev > max_dev:
                max_dev = dev
        return max_dev

    @classmethod
    def from_morphology(
        cls,
        morphology: str = "200_cage",
        n: int | Sequence[int] = 5,
        params: ZincblendeSKParams | str = HALASZ_BALENTS_2012_SP3S_STAR,
        *,
        a_ref_A: float = REFERENCE_A_ANGSTROM,
        xbar: float = 0.25,
        eta: Optional[float] = None,
        cut_center_frac: Sequence[float] = (0.25, 0.25, 0.25),
        bulk_cation: str = "Hg",
        qd_diameter_A: Optional[float] = None,
        barrier_anion: Optional[str] = None,
        spin: bool = True,
        atomic_soc: bool = True,
        use_harrison_scaling: bool = False,
        cutoff_A: Optional[float] = None,
        periodic: Tuple[bool, bool, bool] = (True, True, True),
        use_relaxed_coords: Optional[bool] = None,
        coords_A: Optional[np.ndarray] = None,
        eta_bond: Optional[float] = None,
        active_atoms: Optional[np.ndarray] = None,
        vacuum_mask: Optional[np.ndarray] = None,
        passivation: Optional[Union[Mapping[str, Any], bool, str]] = None,
        ligand: Optional[str] = None,
        passivation_shifts: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    ) -> "AtomisticSKModel":
        """Convenience constructor directly from morphology name, repeat ``n``, and params."""
        p = get_sk_preset(params) if isinstance(params, str) else params
        eff_barrier_anion = barrier_anion
        if eff_barrier_anion is None and p.anions is not None and len(p.anions) > 1:
            eff_barrier_anion = p.anions[1]
        geom = build_zincblende_supercell(
            morphology=morphology,
            n=n,
            a_ref_A=a_ref_A,
            xbar=xbar,
            eta=eta,
            cut_center_frac=cut_center_frac,
            bulk_cation=bulk_cation,
            qd_diameter_A=qd_diameter_A,
            anion=p.anion,
            barrier_anion=eff_barrier_anion,
            core_cation=p.cations[0],
            barrier_cation=p.cations[1] if len(p.cations) > 1 else p.cations[0],
        )
        return cls(
            geom,
            p,
            spin=spin,
            atomic_soc=atomic_soc,
            use_harrison_scaling=use_harrison_scaling,
            cutoff_A=cutoff_A,
            periodic=periodic,
            use_relaxed_coords=use_relaxed_coords,
            coords_A=coords_A,
            eta_bond=eta_bond,
            active_atoms=active_atoms,
            vacuum_mask=vacuum_mask,
            passivation=passivation,
            ligand=ligand,
            passivation_shifts=passivation_shifts,
        )

    def _assemble_real_space_blocks(self) -> Dict[Tuple[int, int, int], sp.csr_matrix]:
        """Vectorized assembly of per-translation CSR matrices H_R (ideal periodic fast path)."""
        g = self.geometry
        ldim = self.local_dim
        repeat = g.repeat
        repeat_tuple = tuple(int(r) for r in repeat)
        n_basis = len(g.reference_basis_frac)
        spin_eye = np.eye(self.spin, dtype=np.complex128)

        buckets: Dict[Tuple[int, int, int], Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]] = {}

        def _push(
            R_key: Tuple[int, int, int],
            atom_i: np.ndarray,
            atom_j: np.ndarray,
            block: np.ndarray,
            hc: bool,
        ) -> None:
            rr, cc = np.nonzero(block)
            if len(rr) == 0 or len(atom_i) == 0:
                return
            r = (atom_i[:, None] * ldim + rr[None, :]).ravel().astype(np.int32)
            c = (atom_j[:, None] * ldim + cc[None, :]).ravel().astype(np.int32)
            v = np.broadcast_to(block[rr, cc], (len(atom_i), len(rr))).ravel().astype(np.complex128, copy=True)
            b_r, b_c, b_v = buckets.setdefault(R_key, ([], [], []))
            b_r.append(r)
            b_c.append(c)
            b_v.append(v)
            if hc:
                neg_key = (-R_key[0], -R_key[1], -R_key[2])
                nb_r, nb_c, nb_v = buckets.setdefault(neg_key, ([], [], []))
                nb_r.append(c)
                nb_c.append(r)
                nb_v.append(v.conj())

        # Onsite + atomic SOC entries go into R = (0, 0, 0)
        R0 = (0, 0, 0)
        for code, el in enumerate(g.species):
            ix = np.flatnonzero(g.species_codes == code).astype(np.int32)
            _push(R0, ix, ix, self._onsite_blocks[el], hc=False)

        # Interatomic hopping entries grouped directly by translation vector R
        species_arr = np.asarray(g.species)
        cell_i64 = g.cell_index.astype(np.int64)
        for ib, jb, R_ref, dv, dist in self._stencil:
            ia = np.flatnonzero(g.basis_index == ib).astype(np.int32)
            target = cell_i64[ia] + R_ref[None, :]
            mod_target = np.mod(target, repeat[None, :])
            key = np.ravel_multi_index(tuple(mod_target.T), repeat_tuple) * n_basis + jb
            ja = g.lookup[key]
            tr = (target - cell_i64[ja]) // repeat[None, :]

            codepairs = np.stack((g.species_codes[ia], g.species_codes[ja]), axis=1)
            for cp in np.unique(codepairs, axis=0):
                sel_cp = (codepairs[:, 0] == cp[0]) & (codepairs[:, 1] == cp[1])
                ia_cp = ia[sel_cp]
                ja_cp = ja[sel_cp]
                tr_cp = tr[sel_cp]
                el_i, el_j = str(species_arr[cp[0]]), str(species_arr[cp[1]])
                B_orb = _hopping_orbital_block(
                    self.params, el_i, el_j, dv, dist,
                    use_harrison_scaling=self.use_harrison_scaling,
                )
                B_spin = np.kron(B_orb, spin_eye)
                # Partition by unique supercell translation (usually 1-4 per bond stencil)
                for tr_u in np.unique(tr_cp, axis=0):
                    sel_tr = (tr_cp[:, 0] == tr_u[0]) & (tr_cp[:, 1] == tr_u[1]) & (tr_cp[:, 2] == tr_u[2])
                    R_key = (int(tr_u[0]), int(tr_u[1]), int(tr_u[2]))
                    _push(R_key, ia_cp[sel_tr], ja_cp[sel_tr], B_spin, hc=True)

        blocks: Dict[Tuple[int, int, int], sp.csr_matrix] = {}
        for R_key in sorted(buckets.keys()):
            r_list, c_list, v_list = buckets.pop(R_key)
            r_all = np.concatenate(r_list)
            c_all = np.concatenate(c_list)
            v_all = np.concatenate(v_list)
            mat = sp.coo_matrix(
                (v_all, (r_all, c_all)),
                shape=(self.dimension, self.dimension),
                dtype=np.complex128,
            ).tocsr()
            mat.sum_duplicates()
            mat.eliminate_zeros()
            mat.sort_indices()
            if mat.nnz > 0 or R_key == R0:
                blocks[R_key] = mat
        return blocks

    def _build_passivation_matrix(
        self,
        active_bond_vecs: Optional[List[List[np.ndarray]]] = None,
    ) -> Optional[sp.csr_matrix]:
        """Build or resolve Hermitian surface passivation shift matrix ``Delta H_pass``."""
        dim = self.dimension
        ldim = self.local_dim
        total_delta: Optional[sp.csr_matrix] = None

        def _add_mat(m: sp.csr_matrix) -> None:
            nonlocal total_delta
            total_delta = m if total_delta is None else (total_delta + m)

        # 1. Explicit passivation_shifts array / sparse matrix
        if self._passivation_shifts_cfg is not None:
            ps = self._passivation_shifts_cfg
            if sp.issparse(ps):
                mat = ps.tocsr().astype(np.complex128)
                if mat.shape != (dim, dim):
                    raise ValueError(
                        f"passivation_shifts sparse matrix must have shape {(dim, dim)}, got {mat.shape}."
                    )
                _add_mat(mat)
            else:
                arr = np.asarray(ps, dtype=np.float64)
                if arr.ndim == 1 and arr.shape[0] == dim:
                    _add_mat(sp.diags(arr.astype(np.complex128), format="csr"))
                elif arr.ndim == 1 and arr.shape[0] == self.n_atoms:
                    diag = np.repeat(arr, ldim).astype(np.complex128)
                    _add_mat(sp.diags(diag, format="csr"))
                elif arr.ndim == 2 and arr.shape == (self.n_atoms, ldim):
                    _add_mat(sp.diags(arr.ravel().astype(np.complex128), format="csr"))
                elif arr.ndim == 2 and arr.shape == (dim, dim):
                    _add_mat(sp.csr_matrix(arr.astype(np.complex128)))
                else:
                    raise ValueError(
                        f"passivation_shifts array shape {arr.shape} incompatible with "
                        f"n_atoms={self.n_atoms}, local_dim={ldim}, dimension={dim}."
                    )

        # 2. Automatic or precomputed apply_facet_ligand_passivation
        pass_cfg = self._passivation_cfg
        lig_cfg = self._ligand_cfg
        if pass_cfg is False and lig_cfg is None:
            return total_delta

        if isinstance(pass_cfg, Mapping) and ("delta_H_sparse" in pass_cfg or "delta_H_diag" in pass_cfg):
            self.passivation_result = dict(pass_cfg)
            if "delta_H_sparse" in pass_cfg:
                mat = pass_cfg["delta_H_sparse"].tocsr().astype(np.complex128)
                if mat.shape != (dim, dim):
                    raise ValueError(
                        f"passivation['delta_H_sparse'] shape {mat.shape} != {(dim, dim)}."
                    )
                _add_mat(mat)
            else:
                diag = np.asarray(pass_cfg["delta_H_diag"], dtype=np.complex128)
                if diag.shape != (dim,):
                    raise ValueError(
                        f"passivation['delta_H_diag'] shape {diag.shape} != {(dim,)}."
                    )
                _add_mat(sp.diags(diag, format="csr"))
            return total_delta

        need_auto = (
            lig_cfg is not None
            or pass_cfg is True
            or isinstance(pass_cfg, str)
            or isinstance(pass_cfg, Mapping)
        )
        if not need_auto:
            return total_delta

        from kane3d.mechanics.vff_and_ligands import (
            DEFAULT_LIGAND_SHIFTS_EV,
            _infer_dangling_bond_vectors,
            apply_facet_ligand_passivation,
        )

        lig_name = "thiol"
        shift_overrides: Dict[str, float] = {}
        if isinstance(pass_cfg, str):
            lig_name = pass_cfg
        elif isinstance(pass_cfg, Mapping):
            if "ligand" in pass_cfg:
                lig_name = str(pass_cfg["ligand"])
            if "passivation_shifts_eV" in pass_cfg and pass_cfg["passivation_shifts_eV"] is not None:
                shift_overrides.update({str(k): float(v) for k, v in pass_cfg["passivation_shifts_eV"].items()})
            else:
                for k, v in pass_cfg.items():
                    if k != "ligand" and isinstance(v, numbers.Real) and not isinstance(v, bool):
                        shift_overrides[str(k)] = float(v)
        if lig_cfg is not None:
            lig_name = str(lig_cfg)

        # Ensure extra anions in multi-anion heterostructures (e.g. CdSe/ZnS) receive anion shifts
        lig_key = lig_name.strip().lower()
        if lig_key in DEFAULT_LIGAND_SHIFTS_EV and self.params.anions is not None:
            base_tbl = DEFAULT_LIGAND_SHIFTS_EV[lig_key]
            for extra_an in self.params.anions:
                if extra_an != self.geometry.anion:
                    for fl in ("111_polar", "110_nonpolar", "100", "isolated"):
                        k_el = f"{fl}_{extra_an}"
                        if k_el not in shift_overrides and f"{fl}_anion" in base_tbl:
                            shift_overrides[k_el] = float(base_tbl[f"{fl}_anion"])

        active_coords = self._coords_A[self.active_atom_indices]
        species_arr = np.asarray(self.geometry.species)
        active_species = [str(species_arr[c]) for c in self.geometry.species_codes[self.active_atom_indices]]

        if not any(self.periodic):
            res = apply_facet_ligand_passivation(
                active_coords,
                active_species,
                orbitals=self.orbitals,
                spin=(self.spin == 2),
                cutoff_A=self.cutoff_A,
                anion=self.geometry.anion,
                ligand=lig_name,
                passivation_shifts_eV=shift_overrides if shift_overrides else None,
            )
            self.passivation_result = res
            _add_mat(res["delta_H_sparse"].tocsr().astype(np.complex128))
            return total_delta

        # Mixed periodicity (slab/nanowire): build exact sp^3 dangling-bond shift from active bond graph
        if active_bond_vecs is None:
            return total_delta
        if lig_key not in DEFAULT_LIGAND_SHIFTS_EV:
            raise ValueError(
                f"Unknown ligand preset '{lig_name}'. Supported: {', '.join(sorted(DEFAULT_LIGAND_SHIFTS_EV))}."
            )
        shifts_table = dict(DEFAULT_LIGAND_SHIFTS_EV[lig_key])
        shifts_table.update(shift_overrides)
        orb_idx = {o: idx for idx, o in enumerate(self.orbitals)}
        sp3_req = ("s", "px", "py", "pz")
        if not all(o in orb_idx for o in sp3_req):
            raise ValueError(f"orbitals must contain {sp3_req} for sp^3 passivation, got {self.orbitals}.")
        sp3_indices = tuple(orb_idx[o] for o in sp3_req)
        sqrt3_half = 0.5 * math.sqrt(3.0)

        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []
        surface_idx_list: List[int] = []
        all_anions = set(self.params.anions) if self.params.anions is not None else {self.geometry.anion}

        for li in range(self.n_atoms):
            vecs = active_bond_vecs[li]
            z = len(vecs)
            if z >= 4:
                continue
            surface_idx_list.append(li)
            u_arr = np.asarray(vecs, dtype=np.float64) if z > 0 else np.zeros((0, 3), dtype=np.float64)
            el = active_species[li]
            is_an = el in all_anions
            db_vecs = _infer_dangling_bond_vectors(u_arr, is_anion_hint=is_an)
            flabel = "isolated" if z == 0 else ("100" if z == 2 else "111_polar")
            role = "anion" if is_an else "cation"
            sclass = f"{flabel}_{el}"
            if sclass in shifts_table:
                dE = float(shifts_table[sclass])
            elif f"{flabel}_{role}" in shifts_table:
                dE = float(shifts_table[f"{flabel}_{role}"])
            else:
                dE = float(shifts_table[f"111_polar_{role}"])
            P_sp3 = np.zeros((4, 4), dtype=np.float64)
            for dv_u in db_vecs:
                h = np.array([0.5, sqrt3_half * dv_u[0], sqrt3_half * dv_u[1], sqrt3_half * dv_u[2]])
                P_sp3 += np.outer(h, h)
            H_sp3 = dE * P_sp3
            base = li * ldim
            for a_loc, orb_a in enumerate(sp3_indices):
                for b_loc, orb_b in enumerate(sp3_indices):
                    val = float(H_sp3[a_loc, b_loc])
                    if abs(val) > 1e-15:
                        for s in range(self.spin):
                            rows.append(base + orb_a * self.spin + s)
                            cols.append(base + orb_b * self.spin + s)
                            vals.append(val)

        delta_sp = sp.csr_matrix(
            (np.asarray(vals, dtype=np.complex128), (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
            shape=(dim, dim),
            dtype=np.complex128,
        )
        self.passivation_result = {
            "surface_indices": np.asarray(surface_idx_list, dtype=np.int64),
            "delta_H_sparse": delta_sp,
        }
        _add_mat(delta_sp)
        return total_delta

    def _assemble_real_space_blocks_general(self) -> Dict[Tuple[int, int, int], sp.csr_matrix]:
        """Generalized vectorized CSR assembly supporting relaxed coords, open/mixed BCs, vacuum, and passivation."""
        g = self.geometry
        ldim = self.local_dim
        n_orb = len(self.orbitals)
        repeat = g.repeat
        repeat_tuple = tuple(int(r) for r in repeat)
        n_basis = len(g.reference_basis_frac)
        spin_eye = np.eye(self.spin, dtype=np.complex128)
        A = np.asarray(g.vectors_A, dtype=np.float64)
        species_arr = np.asarray(g.species)
        cell_i64 = g.cell_index.astype(np.int64)

        global_to_local = np.full(g.n_atoms, -1, dtype=np.int32)
        global_to_local[self.active_atom_indices] = np.arange(self.n_atoms, dtype=np.int32)

        buckets: Dict[Tuple[int, int, int], Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]] = {}

        def _push_const(
            R_key: Tuple[int, int, int],
            atom_i: np.ndarray,
            atom_j: np.ndarray,
            block: np.ndarray,
            hc: bool,
        ) -> None:
            rr, cc = np.nonzero(block)
            if len(rr) == 0 or len(atom_i) == 0:
                return
            r = (atom_i[:, None] * ldim + rr[None, :]).ravel().astype(np.int32)
            c = (atom_j[:, None] * ldim + cc[None, :]).ravel().astype(np.int32)
            v = np.broadcast_to(block[rr, cc], (len(atom_i), len(rr))).ravel().astype(np.complex128, copy=True)
            b_r, b_c, b_v = buckets.setdefault(R_key, ([], [], []))
            b_r.append(r)
            b_c.append(c)
            b_v.append(v)
            if hc:
                neg_key = (-R_key[0], -R_key[1], -R_key[2])
                nb_r, nb_c, nb_v = buckets.setdefault(neg_key, ([], [], []))
                nb_r.append(c)
                nb_c.append(r)
                nb_v.append(v.conj())

        def _push_batched_orb(
            R_key: Tuple[int, int, int],
            atom_i: np.ndarray,
            atom_j: np.ndarray,
            blocks_orb: np.ndarray,
            hc: bool,
        ) -> None:
            if len(atom_i) == 0:
                return
            flat_b = blocks_orb.reshape(len(atom_i), n_orb * n_orb)
            m_idx, p_idx = np.nonzero(np.abs(flat_b) > 1e-15)
            if len(m_idx) == 0:
                return
            v_nz = flat_b[m_idx, p_idx].astype(np.complex128, copy=False)
            oa_nz = (p_idx // n_orb).astype(np.int32)
            ob_nz = (p_idx % n_orb).astype(np.int32)
            ai_nz = atom_i[m_idx]
            aj_nz = atom_j[m_idx]
            b_r, b_c, b_v = buckets.setdefault(R_key, ([], [], []))
            neg_key = (-R_key[0], -R_key[1], -R_key[2])
            if hc:
                nb_r, nb_c, nb_v = buckets.setdefault(neg_key, ([], [], []))
            for s in range(self.spin):
                r = (ai_nz * ldim + oa_nz * self.spin + s).astype(np.int32)
                c = (aj_nz * ldim + ob_nz * self.spin + s).astype(np.int32)
                b_r.append(r)
                b_c.append(c)
                b_v.append(v_nz)
                if hc:
                    nb_r.append(c)
                    nb_c.append(r)
                    nb_v.append(v_nz.conj())

        # Optional tracking for neighbor-averaged anion onsite blocks & mixed-BC passivation
        need_anion_avg = self._anion_onsite_by_cat_blocks is not None
        need_mixed_bond_vecs = any(self.periodic) and not all(self.periodic) and (
            self._ligand_cfg is not None
            or self._passivation_cfg is True
            or isinstance(self._passivation_cfg, (str, Mapping))
        )
        cat_idx_map = {cat: idx for idx, cat in enumerate(self.params.cations)}
        anion_cat_counts = (
            np.zeros((self.n_atoms, len(self.params.cations)), dtype=np.int32)
            if need_anion_avg
            else None
        )
        active_bond_vecs: Optional[List[List[np.ndarray]]] = (
            [[] for _ in range(self.n_atoms)] if need_mixed_bond_vecs else None
        )

        # Interatomic hopping entries
        for ib, jb, R_ref, dv_ideal, dist_ideal in self._stencil:
            ia = np.flatnonzero(g.basis_index == ib).astype(np.int32)
            target = cell_i64[ia] + R_ref[None, :]
            mod_target = np.mod(target, repeat[None, :])
            key = np.ravel_multi_index(tuple(mod_target.T), repeat_tuple) * n_basis + jb
            ja = g.lookup[key]
            tr_ideal = (target - cell_i64[ja]) // repeat[None, :]

            keep = self.active_mask[ia] & self.active_mask[ja]
            for ax in range(3):
                if not self.periodic[ax]:
                    keep &= (tr_ideal[:, ax] == 0)
            if not np.any(keep):
                continue

            ia = ia[keep]
            ja = ja[keep]
            tr_ideal = tr_ideal[keep]
            li = global_to_local[ia]
            lj = global_to_local[ja]

            if self.use_relaxed_coords:
                df = self._actual_frac[ja] - self._actual_frac[ia]
                shift = -np.rint(df).astype(np.int64)
                dv_all = (df + shift) @ A
                dist_all = np.linalg.norm(dv_all, axis=1)
                if np.any(dist_all <= 1e-9):
                    raise ValueError("Relaxed geometry contains overlapping bonded atoms (d_ij <= 1e-9 Å).")
                tr_eff = shift.copy()
                for ax in range(3):
                    if not self.periodic[ax]:
                        tr_eff[:, ax] = 0
            else:
                dv_all = None
                dist_all = None
                tr_eff = tr_ideal

            if active_bond_vecs is not None:
                if dv_all is not None and dist_all is not None:
                    u_all = dv_all / dist_all[:, None]
                    for m_k in range(len(li)):
                        u_k = u_all[m_k]
                        active_bond_vecs[int(li[m_k])].append(u_k)
                        active_bond_vecs[int(lj[m_k])].append(-u_k)
                else:
                    u_const = dv_ideal / dist_ideal
                    for m_k in range(len(li)):
                        active_bond_vecs[int(li[m_k])].append(u_const)
                        active_bond_vecs[int(lj[m_k])].append(-u_const)

            codepairs = np.stack((g.species_codes[ia], g.species_codes[ja]), axis=1)
            for cp in np.unique(codepairs, axis=0):
                sel_cp = (codepairs[:, 0] == cp[0]) & (codepairs[:, 1] == cp[1])
                li_cp = li[sel_cp]
                lj_cp = lj[sel_cp]
                tr_cp = tr_eff[sel_cp]
                el_i, el_j = str(species_arr[cp[0]]), str(species_arr[cp[1]])

                if anion_cat_counts is not None:
                    if el_i == self.params.anion and el_j in cat_idx_map:
                        np.add.at(anion_cat_counts[:, cat_idx_map[el_j]], li_cp, 1)
                    elif el_j == self.params.anion and el_i in cat_idx_map:
                        np.add.at(anion_cat_counts[:, cat_idx_map[el_i]], lj_cp, 1)

                if self.use_relaxed_coords:
                    assert dv_all is not None and dist_all is not None
                    dv_cp = dv_all[sel_cp]
                    dist_cp = dist_all[sel_cp]
                    B_orb_batch = _vectorized_hopping_orbital_blocks(
                        self.params,
                        el_i,
                        el_j,
                        dv_cp,
                        dist_cp,
                        use_harrison_scaling=self._effective_harrison_scaling,
                        eta_override=self._effective_eta_override,
                    )
                    for tr_u in np.unique(tr_cp, axis=0):
                        sel_tr = (tr_cp[:, 0] == tr_u[0]) & (tr_cp[:, 1] == tr_u[1]) & (tr_cp[:, 2] == tr_u[2])
                        R_key = (int(tr_u[0]), int(tr_u[1]), int(tr_u[2]))
                        _push_batched_orb(R_key, li_cp[sel_tr], lj_cp[sel_tr], B_orb_batch[sel_tr], hc=True)
                else:
                    B_orb = _hopping_orbital_block(
                        self.params,
                        el_i,
                        el_j,
                        dv_ideal,
                        dist_ideal,
                        use_harrison_scaling=self._effective_harrison_scaling,
                        eta_override=self._effective_eta_override,
                    )
                    B_spin = np.kron(B_orb, spin_eye)
                    for tr_u in np.unique(tr_cp, axis=0):
                        sel_tr = (tr_cp[:, 0] == tr_u[0]) & (tr_cp[:, 1] == tr_u[1]) & (tr_cp[:, 2] == tr_u[2])
                        R_key = (int(tr_u[0]), int(tr_u[1]), int(tr_u[2]))
                        _push_const(R_key, li_cp[sel_tr], lj_cp[sel_tr], B_spin, hc=True)

        # Onsite + atomic SOC entries go into R = (0, 0, 0)
        R0 = (0, 0, 0)
        active_codes = g.species_codes[self.active_atom_indices]
        for code, el in enumerate(g.species):
            ix_local = np.flatnonzero(active_codes == code).astype(np.int32)
            if len(ix_local) == 0:
                continue
            if need_anion_avg and el == self.params.anion and self._anion_onsite_by_cat_blocks is not None:
                assert anion_cat_counts is not None
                counts_sub = anion_cat_counts[ix_local]
                cat_blocks = [self._anion_onsite_by_cat_blocks[cat] for cat in self.params.cations]
                # Group by identical neighbor-count tuples (at most ~15 distinct interface coordinations)
                for row_u in np.unique(counts_sub, axis=0):
                    sel_u = np.all(counts_sub == row_u[None, :], axis=1)
                    total_nbrs = int(np.sum(row_u))
                    if total_nbrs == 0:
                        blk = self._onsite_blocks[el]
                    else:
                        blk = np.zeros((ldim, ldim), dtype=np.complex128)
                        for c_idx, cnt in enumerate(row_u):
                            if cnt > 0:
                                blk += (float(cnt) / float(total_nbrs)) * cat_blocks[c_idx]
                    _push_const(R0, ix_local[sel_u], ix_local[sel_u], blk, hc=False)
            else:
                _push_const(R0, ix_local, ix_local, self._onsite_blocks[el], hc=False)

        blocks: Dict[Tuple[int, int, int], sp.csr_matrix] = {}
        for R_key in sorted(buckets.keys()):
            r_list, c_list, v_list = buckets.pop(R_key)
            r_all = np.concatenate(r_list)
            c_all = np.concatenate(c_list)
            v_all = np.concatenate(v_list)
            mat = sp.coo_matrix(
                (v_all, (r_all, c_all)),
                shape=(self.dimension, self.dimension),
                dtype=np.complex128,
            ).tocsr()
            mat.sum_duplicates()
            mat.eliminate_zeros()
            mat.sort_indices()
            if mat.nnz > 0 or R_key == R0:
                blocks[R_key] = mat

        if R0 not in blocks:
            blocks[R0] = sp.csr_matrix((self.dimension, self.dimension), dtype=np.complex128)

        # Apply optional surface passivation shift Delta H_pass to R = (0, 0, 0)
        delta_pass = self._build_passivation_matrix(active_bond_vecs=active_bond_vecs)
        if delta_pass is not None and delta_pass.nnz > 0:
            H0_new = (blocks[R0] + delta_pass).tocsr()
            H0_new.sum_duplicates()
            H0_new.eliminate_zeros()
            H0_new.sort_indices()
            blocks[R0] = H0_new

        return blocks

    def real_space_blocks(self, copy: bool = True) -> Dict[Tuple[int, int, int], sp.csr_matrix]:
        """Return pre-separated real-space translation CSR matrices ``{R: H_R}``."""
        if copy:
            return {R: blk.copy() for R, blk in self._blocks.items()}
        return self._blocks

    def hamiltonian(self, k_frac: Sequence[float] = (0.0, 0.0, 0.0), *, sparse: bool = True) -> sp.csr_matrix | np.ndarray:
        """Assemble Bloch Hamiltonian ``H(k_frac) = sum_R H_R exp(+2 pi i k_frac · R)``.

        Uses pre-separated CSR translation blocks so boundary phases are applied
        in milliseconds without rebuilding geometry or re-sorting interior entries.
        """
        k = np.asarray(k_frac, dtype=np.float64)
        if k.shape != (3,) or not np.isfinite(k).all():
            raise ValueError("k_frac must be a finite 3-element fractional momentum vector.")
        k = np.remainder(k, 1.0)
        if not sparse and self.dimension > 4096:
            raise ValueError(
                f"Refusing to convert {self.dimension}-dim Hamiltonian to dense array; pass sparse=True."
            )

        R0 = (0, 0, 0)
        H_bnd: Optional[sp.csr_matrix] = None
        is_gamma = bool(np.all(np.abs(k) < 1e-15))
        for R, blk in self._blocks.items():
            if R == R0:
                continue
            if is_gamma:
                term = blk
            else:
                phase = complex(np.exp(2j * np.pi * (k[0] * R[0] + k[1] * R[1] + k[2] * R[2])))
                term = blk * phase
            H_bnd = term if H_bnd is None else (H_bnd + term)

        H0 = self._blocks.get(R0)
        if H0 is None:
            H = sp.csr_matrix((self.dimension, self.dimension), dtype=np.complex128) if H_bnd is None else H_bnd.copy()
        elif H_bnd is None:
            H = H0.copy()
        else:
            H = H0 + H_bnd
        H.sort_indices()
        return H if sparse else H.toarray()

    def linear_operator(self, k_frac: Sequence[float] = (0.0, 0.0, 0.0)) -> LinearOperator:
        """Return a ``scipy.sparse.linalg.LinearOperator`` wrapping ``H(k_frac)``."""
        H = self.hamiltonian(k_frac, sparse=True)
        return LinearOperator(H.shape, matvec=H.dot, matmat=H.dot, rmatvec=H.dot, dtype=np.complex128)

    def basis_labels(self) -> List[str]:
        """Return human-readable basis labels matching TB_GUI ordering."""
        species_per_atom = np.asarray(self.geometry.species)[
            self.geometry.species_codes[self.active_atom_indices]
        ]
        if self.spin == 2:
            return [
                f"{el}{int(gidx) + 1}:{orb}" + ("↑" if s == 0 else "↓")
                for gidx, el in zip(self.active_atom_indices, species_per_atom)
                for orb in self.orbitals
                for s in range(2)
            ]
        return [
            f"{el}{int(gidx) + 1}:{orb}"
            for gidx, el in zip(self.active_atom_indices, species_per_atom)
            for orb in self.orbitals
        ]

    # -----------------------------------------------------------------------
    # Virtual Crystal Approximation (VCA) bulk & block-circulant Hamiltonians
    # -----------------------------------------------------------------------

    def vca_composition(self) -> Dict[str, float]:
        """Exact discrete cation fractions in the supercell (sum to 1.0)."""
        return self.geometry.cation_fractions()

    def vca_params(self) -> ZincblendeSKParams:
        """Return VCA-averaged ``ZincblendeSKParams`` weighted by discrete cation counts."""
        if self._vca_params_cache is None:
            self._vca_params_cache = self.params.make_vca(self.vca_composition())
        return self._vca_params_cache

    def _ensure_vca_primitive_terms(self) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        """Precompute 2-atom primitive-FCC VCA onsite block and directed bond terms."""
        if self._vca_prim_cache is not None:
            return self._vca_prim_cache
        vca = self.vca_params()
        cat_rep = vca.cations[0]
        ldim = self.local_dim
        spin_eye = np.eye(self.spin, dtype=np.complex128)

        H_onsite = np.zeros((2 * ldim, 2 * ldim), dtype=np.complex128)
        H_onsite[:ldim, :ldim] = atomic_onsite_soc_block(
            vca.onsite[vca.anion], vca.soc[vca.anion], self.orbitals,
            spin=self.spin == 2, atomic_soc=self.atomic_soc, element_label=vca.anion,
        )
        H_onsite[ldim:, ldim:] = atomic_onsite_soc_block(
            vca.onsite[cat_rep], vca.soc[cat_rep], self.orbitals,
            spin=self.spin == 2, atomic_soc=self.atomic_soc, element_label=cat_rep,
        )

        # Extract all bonds from primitive basis sites (ib=0 anion, ib=4 cation)
        # using the exact reference stencil (handles NN and arbitrary cutoffs!).
        a_ref = float(self.geometry.reference_vectors_A[0, 0])
        if not np.allclose(self.geometry.reference_vectors_A, np.eye(3) * a_ref, atol=1e-12):
            raise ValueError("primitive_fcc VCA requires cubic zincblende reference cell C = a * I_3.")

        terms_by_du: Dict[Tuple[int, int, int], np.ndarray] = {}

        def _add_term(du_key: Tuple[int, int, int], alpha_i: int, alpha_j: int, blk: np.ndarray) -> None:
            mat = terms_by_du.get(du_key)
            if mat is None:
                mat = np.zeros((2 * ldim, 2 * ldim), dtype=np.complex128)
                terms_by_du[du_key] = mat
            r0, c0 = alpha_i * ldim, alpha_j * ldim
            mat[r0:r0 + ldim, c0:c0 + ldim] += blk

        # Walk the reference stencil and collect every bond originating from sublattice s=0 (ib in {0, 4})
        # or ending at sublattice s=0 (jb in {0, 4}, taking its Hermitian conjugate).
        for ib, jb, R_ref, dv, dist in self._stencil:
            si, alpha_i = ib % 4, ib // 4
            sj, alpha_j = jb % 4, jb // 4
            el_i = vca.anion if alpha_i == 0 else cat_rep
            el_j = vca.anion if alpha_j == 0 else cat_rep
            # Exact FCC half-cell step Delta_u = 2 * (dv/a - 0.25*(alpha_j - alpha_i)*1)
            du_float = 2.0 * (dv / a_ref - 0.25 * (alpha_j - alpha_i))
            du = np.rint(du_float).astype(np.int64)
            if np.max(np.abs(du_float - du)) > 1e-7 or (int(du.sum()) % 2) != 0:
                raise RuntimeError(f"Non-FCC bond displacement {dv} in primitive_fcc VCA builder.")
            B_spin = np.kron(
                _hopping_orbital_block(vca, el_i, el_j, dv, dist, use_harrison_scaling=self.use_harrison_scaling),
                spin_eye,
            )
            if si == 0:
                _add_term((int(du[0]), int(du[1]), int(du[2])), alpha_i, alpha_j, B_spin)
            if sj == 0:
                _add_term((-int(du[0]), -int(du[1]), -int(du[2])), alpha_j, alpha_i, B_spin.conj().T)

        # Merge du = (0,0,0) into H_onsite for fewer runtime operations
        if (0, 0, 0) in terms_by_du:
            H_onsite = H_onsite + terms_by_du.pop((0, 0, 0))

        bond_terms = [
            (0.5 * np.asarray(du_key, dtype=np.float64), mat)
            for du_key, mat in sorted(terms_by_du.items())
            if np.any(mat != 0.0)
        ]
        self._vca_prim_cache = (H_onsite, bond_terms)
        return self._vca_prim_cache

    def _ensure_vca_conventional_terms(self) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        """Precompute 8-atom conventional-cell VCA onsite block and R-step hopping terms."""
        if self._vca_conv_cache is not None:
            return self._vca_conv_cache
        vca = self.vca_params()
        cat_rep = vca.cations[0]
        ldim = self.local_dim
        cdim = 8 * ldim
        spin_eye = np.eye(self.spin, dtype=np.complex128)

        ons_an = atomic_onsite_soc_block(
            vca.onsite[vca.anion], vca.soc[vca.anion], self.orbitals,
            spin=self.spin == 2, atomic_soc=self.atomic_soc, element_label=vca.anion,
        )
        ons_cat = atomic_onsite_soc_block(
            vca.onsite[cat_rep], vca.soc[cat_rep], self.orbitals,
            spin=self.spin == 2, atomic_soc=self.atomic_soc, element_label=cat_rep,
        )

        H0 = np.zeros((cdim, cdim), dtype=np.complex128)
        for ib in range(8):
            r0 = ib * ldim
            H0[r0:r0 + ldim, r0:r0 + ldim] = ons_an if ib < 4 else ons_cat

        terms_by_R: Dict[Tuple[int, int, int], np.ndarray] = {}

        def _add_R(R_key: Tuple[int, int, int], ib: int, jb: int, blk: np.ndarray) -> None:
            mat = terms_by_R.get(R_key)
            if mat is None:
                mat = np.zeros((cdim, cdim), dtype=np.complex128)
                terms_by_R[R_key] = mat
            r0, c0 = ib * ldim, jb * ldim
            mat[r0:r0 + ldim, c0:c0 + ldim] += blk

        for ib, jb, R_ref, dv, dist in self._stencil:
            el_i = vca.anion if ib < 4 else cat_rep
            el_j = vca.anion if jb < 4 else cat_rep
            B_spin = np.kron(
                _hopping_orbital_block(vca, el_i, el_j, dv, dist, use_harrison_scaling=self.use_harrison_scaling),
                spin_eye,
            )
            R_key = (int(R_ref[0]), int(R_ref[1]), int(R_ref[2]))
            neg_R = (-R_key[0], -R_key[1], -R_key[2])
            _add_R(R_key, ib, jb, B_spin)
            _add_R(neg_R, jb, ib, B_spin.conj().T)

        if (0, 0, 0) in terms_by_R:
            H0 = H0 + terms_by_R.pop((0, 0, 0))

        bond_terms = [
            (np.asarray(R_key, dtype=np.float64), mat)
            for R_key, mat in sorted(terms_by_R.items())
            if np.any(mat != 0.0)
        ]
        self._vca_conv_cache = (H0, bond_terms)
        return self._vca_conv_cache

    def supports_primitive_fcc_vca(self) -> bool:
        """Return True if the supercell repeat supports the exact 3D primitive-FCC FFT."""
        nx, ny, nz = (int(r) for r in self.geometry.repeat)
        a_ref = float(self.geometry.reference_vectors_A[0, 0])
        is_cubic_ref = bool(np.allclose(self.geometry.reference_vectors_A, np.eye(3) * a_ref, atol=1e-12))
        return is_cubic_ref and (nx % nz == 0) and (ny % nz == 0)

    def vca_bulk_hamiltonian(
        self,
        q_conv: np.ndarray | Sequence[float],
        block_mode: str = "primitive_fcc",
    ) -> np.ndarray:
        """Evaluate bulk VCA Hamiltonian at arbitrary conventional-cell momenta ``q_conv``.

        Parameters
        ----------
        q_conv:
            Array of shape ``(3,)`` or ``(..., 3)`` in conventional-cubic reciprocal
            units (``k_cart = (2*pi/a_ref) * q_conv``).
        block_mode:
            ``'primitive_fcc'`` (2-atom block, ``2*local_dim``) or
            ``'conventional'`` (8-atom block, ``8*local_dim``).

        Returns
        -------
        np.ndarray
            Complex Hermitian array of shape ``(..., d_block, d_block)``.
        """
        q = np.asarray(q_conv, dtype=np.float64)
        if q.ndim < 1 or q.shape[-1] != 3:
            raise ValueError(f"q_conv must have trailing dimension 3, got shape {q.shape}.")

        if block_mode == "primitive_fcc":
            H0, terms = self._ensure_vca_primitive_terms()
        elif block_mode == "conventional":
            H0, terms = self._ensure_vca_conventional_terms()
        else:
            raise ValueError(f"Unknown block_mode '{block_mode}'. Use 'primitive_fcc' or 'conventional'.")

        lead_shape = q.shape[:-1]
        q_flat = q.reshape(-1, 3)
        n_q = len(q_flat)
        d = H0.shape[0]
        out = np.broadcast_to(H0[None, :, :], (n_q, d, d)).astype(np.complex128, copy=True)
        for dr, mat in terms:
            phases = np.exp(2j * np.pi * (q_flat @ dr))
            out += phases[:, None, None] * mat[None, :, :]
        return out.reshape(*lead_shape, d, d)

    def vca_block_hamiltonian(
        self,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        block_mode: str = "primitive_fcc",
    ) -> np.ndarray:
        """Build the full 3D FFT-diagonalized VCA block array for supercell ``k_frac``.

        Returns
        -------
        np.ndarray
            - For ``block_mode='primitive_fcc'``: shape ``(2*nx, 2*ny, nz, 2*local_dim, 2*local_dim)``
            - For ``block_mode='conventional'``: shape ``(nx, ny, nz, 8*local_dim, 8*local_dim)``
        """
        k = np.remainder(np.asarray(k_frac, dtype=np.float64), 1.0)
        if k.shape != (3,) or not np.isfinite(k).all():
            raise ValueError("k_frac must be a finite 3-vector.")
        nx, ny, nz = (int(r) for r in self.geometry.repeat)

        if block_mode == "primitive_fcc":
            if not self.supports_primitive_fcc_vca():
                raise ValueError(
                    f"primitive_fcc block mode requires cubic reference cell and nz dividing nx, ny; "
                    f"got repeat={(nx, ny, nz)}. Use block_mode='conventional'."
                )
            g1 = np.arange(2 * nx, dtype=np.float64)[:, None, None]
            g2 = np.arange(2 * ny, dtype=np.float64)[None, :, None]
            g0 = np.arange(nz, dtype=np.float64)[None, None, :]
            qx = (g1 + k[0]) / nx + g0 / nz
            qy = (g2 + k[1]) / ny + g0 / nz
            qz = np.broadcast_to((g0 + k[2]) / nz, (2 * nx, 2 * ny, nz))
            q_grid = np.stack([np.broadcast_to(qx, (2 * nx, 2 * ny, nz)), np.broadcast_to(qy, (2 * nx, 2 * ny, nz)), qz], axis=-1)
            return self.vca_bulk_hamiltonian(q_grid, block_mode="primitive_fcc")

        if block_mode == "conventional":
            gx = np.arange(nx, dtype=np.float64)[:, None, None]
            gy = np.arange(ny, dtype=np.float64)[None, :, None]
            gz = np.arange(nz, dtype=np.float64)[None, None, :]
            qx = np.broadcast_to((gx + k[0]) / nx, (nx, ny, nz))
            qy = np.broadcast_to((gy + k[1]) / ny, (nx, ny, nz))
            qz = np.broadcast_to((gz + k[2]) / nz, (nx, ny, nz))
            q_grid = np.stack([qx, qy, qz], axis=-1)
            return self.vca_bulk_hamiltonian(q_grid, block_mode="conventional")

        raise ValueError(f"Unknown block_mode '{block_mode}'. Use 'primitive_fcc' or 'conventional'.")

    def vca_sparse_hamiltonian(self, k_frac: Sequence[float] = (0.0, 0.0, 0.0)) -> sp.csr_matrix:
        """Build the exact sparse CSR VCA supercell Hamiltonian (for verification/diagnostics)."""
        vca_model = AtomisticSKModel(
            self.geometry,
            self.vca_params(),
            spin=self.spin == 2,
            atomic_soc=self.atomic_soc,
            use_harrison_scaling=self.use_harrison_scaling,
            cutoff_A=self.cutoff_A,
        )
        return vca_model.hamiltonian(k_frac, sparse=True)

    # -----------------------------------------------------------------------
    # Lightweight serialization for spawn-safe multiprocessing
    # -----------------------------------------------------------------------

    def to_spec(self) -> Dict[str, Any]:
        """Serialize model parameters + geometry recipe (~2 KB) for worker reconstruction."""
        spec: Dict[str, Any] = {
            "geometry_spec": deepcopy(self.geometry.spec_args),
            "params": self.params.to_dict(),
            "spin": self.spin == 2,
            "atomic_soc": self.atomic_soc,
            "use_harrison_scaling": self.use_harrison_scaling,
            "cutoff_A": self.cutoff_A,
            "periodic": list(self.periodic),
        }
        if self.eta_bond is not None:
            spec["eta_bond"] = self.eta_bond
        return spec

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> "AtomisticSKModel":
        """Reconstruct an ``AtomisticSKModel`` from ``to_spec()``."""
        geom = build_zincblende_supercell(**spec["geometry_spec"])
        params = ZincblendeSKParams.from_dict(spec["params"])
        return cls(
            geom,
            params,
            spin=bool(spec["spin"]),
            atomic_soc=bool(spec["atomic_soc"]),
            use_harrison_scaling=bool(spec["use_harrison_scaling"]),
            cutoff_A=float(spec["cutoff_A"]),
            periodic=tuple(bool(x) for x in spec.get("periodic", (True, True, True))),  # type: ignore[arg-type]
            eta_bond=spec.get("eta_bond"),
        )


__all__ = [
    "REFERENCE_A_ANGSTROM",
    "CDTE_NATURAL_A_ANGSTROM",
    "SP3_ORBITALS",
    "SP3S_STAR_ORBITALS",
    "SP3D5_ORBITALS",
    "SP3D5S_STAR_ORBITALS",
    "ALL_ORBITALS",
    "P_SHELL",
    "D_SHELL",
    "CANONICAL_MORPHOLOGIES",
    "MORPHOLOGY_ALIASES",
    "FCC_SUBLATTICE_FRAC",
    "FCC_SUBLATTICE_HALF_INT",
    "PAULI_MATRICES",
    "normalize_orbital",
    "orbital_family",
    "normalize_morphology",
    "sk_angular_coefficients",
    "orbital_angular_momentum",
    "atomic_onsite_soc_block",
    "ZincblendeSKParams",
    "HALASZ_BALENTS_2012_SP3S_STAR",
    "HALASZ_BALENTS_2012_LITERAL_SOC",
    "HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE",
    "list_sk_presets",
    "get_sk_preset",
    "bulk_primitive_hamiltonian",
    "bulk_gamma_diagnostics",
    "AtomisticSupercell",
    "build_zincblende_supercell",
    "AtomisticSKModel",
]
