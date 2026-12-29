"""Memory-lean 2-bit QD, necked QDSL, and disordered CQD supercrystal mask generators.

Constructs packed 2-bit per-site masks ``(anion_codes, cation_codes)`` slice-by-slice
in ``p1`` with ``O(1)`` host working RAM (scaling cleanly to ``n = 256`` = 134.2M atoms
in ``32 MiB`` total mask memory and ``< 10 s`` on CPU) for both **zincblende**
(HgTe/CdTe, InAs/ZnS, ...) and **rocksalt** (PbS/CdS, PbSe, PbTe, ...) primitive-FCC
stencils:

2-bit codes (little-endian, 4 sites per ``uint8`` byte):
- ``0`` (``00``, ``SITE_VACUUM``): vacuum site (zero onsite, zero incident hopping)
- ``1`` (``01``, ``SITE_CORE``): core crystal site
- ``2`` (``10``, ``SITE_SHELL``): shell / barrier crystal site
- ``3`` (``11``, ``SITE_SURFACE``): ligand-passivated surface crystal site (active site
  adjacent to at least one ``00`` vacuum nearest neighbor)

Includes a memory-lean multi-region LDOS helper supporting simultaneous extraction of
``core``, ``interface_1ml``, ``neck``, ``shell_or_surface``, ``surface``, ``active``,
and ``trap`` regions (both slice-by-slice and full-mask / atom-index forms).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf

from kane3d.gpu_tb.stencil_cuda import (
    PRIMITIVE_BOND_OFFSETS,
    SITE_CORE,
    SITE_SHELL,
    SITE_SURFACE,
    SITE_VACUUM,
    count_2bit_codes,
    pack_2bit,
    unpack_2bit,
)
from kane3d.gpu_tb.stencil_rocksalt_cuda import RS_NN_OFFSETS
from kane3d.hamiltonians.atomistic_sk import (
    GEOMETRY_TOL_A,
    REFERENCE_A_ANGSTROM,
    _normalize_repeat,
)

_SQRT2: float = math.sqrt(2.0)
_SQRT3: float = math.sqrt(3.0)

SUPPORTED_LATTICES: Tuple[str, ...] = ("zincblende", "rocksalt", "perovskite_pm3m")
SUPPORTED_QD_SHAPES: Tuple[str, ...] = (
    "sphere",
    "cube",
    "truncated_cube",
    "truncated_octahedron",
    "cuboctahedron",
    "tetrahedron",
)
_SHAPE_ALIASES: Dict[str, str] = {
    "sphere": "sphere",
    "spherical": "sphere",
    "ball": "sphere",
    "cube": "cube",
    "cubic": "cube",
    "box": "cube",
    "truncated_cube": "truncated_cube",
    "kalesaki_cube": "truncated_cube",
    "truncated_octahedron": "truncated_octahedron",
    "wulff": "truncated_octahedron",
    "kelvin": "truncated_octahedron",
    "cuboctahedron": "cuboctahedron",
    "tetrahedron": "tetrahedron",
    "tetrahedral": "tetrahedron",
}


def _normalize_lattice(lattice: str) -> str:
    key = str(lattice).strip().lower()
    if key in ("zincblende", "zb"):
        return "zincblende"
    if key in ("rocksalt", "rs", "nacl"):
        return "rocksalt"
    if key in ("perovskite_pm3m", "perovskite", "pm3m", "abx3", "bx3"):
        return "perovskite_pm3m"
    raise ValueError(f"Unknown lattice {lattice!r}. Supported: {SUPPORTED_LATTICES}.")


def _require_fcc_lattice(lattice: str) -> str:
    lat = _normalize_lattice(lattice)
    if lat == "perovskite_pm3m":
        raise ValueError(
            "Primitive-FCC 2-bit builders support 'zincblende' and 'rocksalt'. "
            "For 'perovskite_pm3m', use build_perovskite_nanocube_mask() or "
            "build_perovskite_superlattice_mask()."
        )
    return lat


def _normalize_shape(shape: str) -> str:
    key = str(shape).strip().lower()
    if key not in _SHAPE_ALIASES:
        raise ValueError(f"Unknown QD shape {shape!r}. Supported: {SUPPORTED_QD_SHAPES}.")
    return _SHAPE_ALIASES[key]


def _validate_repeat_fcc(repeat: int | Sequence[int]) -> Tuple[int, int, int]:
    rep_arr = _normalize_repeat(repeat)
    nx, ny, nz = int(rep_arr[0]), int(rep_arr[1]), int(rep_arr[2])
    if (nx % nz != 0) or (ny % nz != 0):
        raise ValueError(
            f"Primitive-FCC grid requires nz dividing nx and ny; got repeat={(nx, ny, nz)}."
        )
    return nx, ny, nz


def _choose_chunk_p1(n1: int, n2: int, n0: int, target_cells: int = 1_048_576) -> int:
    """Choose chunk size along ``p1`` as a multiple of 4 so packed 2-bit bytes align cleanly."""
    slice_cells = max(1, n2 * n0)
    raw = max(4, (target_cells // slice_cells) // 4 * 4)
    chunk = min(n1, max(4, raw))
    if chunk < n1 and (chunk & 3) != 0:
        chunk = max(4, (chunk // 4) * 4)
    return chunk


def _unpack_2bit_p1_range(
    packed: np.ndarray,
    grid_shape: Tuple[int, int, int],
    p1_start: int,
    p1_end: int,
) -> np.ndarray:
    """Unpack a contiguous slice ``[p1_start, p1_end)`` from packed 2-bit codes (wrapping mod ``N1``)."""
    n1, n2, n0 = grid_shape
    slice_cells = n2 * n0
    count_p1 = p1_end - p1_start
    if count_p1 <= 0:
        return np.empty((0, n2, n0), dtype=np.uint8)

    if 0 <= p1_start and p1_end <= n1:
        c_s = p1_start * slice_cells
        c_e = p1_end * slice_cells
        b_s = c_s >> 2
        b_e = (c_e + 3) >> 2
        off = c_s - (b_s << 2)
        arr = unpack_2bit(packed[b_s:b_e], (b_e - b_s) * 4)[off : off + (c_e - c_s)]
        return arr.reshape(count_p1, n2, n0)

    out = np.empty((count_p1, n2, n0), dtype=np.uint8)
    for i, p1 in enumerate(range(p1_start, p1_end)):
        p1_w = p1 % n1
        c_s = p1_w * slice_cells
        c_e = c_s + slice_cells
        b_s = c_s >> 2
        b_e = (c_e + 3) >> 2
        off = c_s - (b_s << 2)
        out[i] = unpack_2bit(packed[b_s:b_e], (b_e - b_s) * 4)[off : off + slice_cells].reshape(n2, n0)
    return out


# ---------------------------------------------------------------------------
# Exact primitive-FCC real-space coordinate LUTs (ZB and Rocksalt)
# ---------------------------------------------------------------------------

def _axis_coord_luts_A(
    repeat: Tuple[int, int, int],
    a_ref_A: float,
    lattice: str,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return 1D coordinate LUTs ``((ax, ay, az), (cx, cy, cz))`` in ``[0, L_axis)`` Å.

    Maps half-integer FCC coordinates ``u_x in [0, 2*nx)``, ``u_y in [0, 2*ny)``,
    ``u_z in [0, 2*nz)`` to exact real-space anion and cation positions in Å.
    """
    nx, ny, nz = repeat
    ux = np.arange(2 * nx, dtype=np.float64)
    uy = np.arange(2 * ny, dtype=np.float64)
    uz = np.arange(2 * nz, dtype=np.float64)
    a = float(a_ref_A)
    Lx, Ly, Lz = nx * a, ny * a, nz * a

    if lattice == "zincblende":
        ax = 0.5 * a * ux
        ay = 0.5 * a * uy
        az = 0.5 * a * uz
        cx = (0.5 * ux + 0.25) * a
        cy = (0.5 * uy + 0.25) * a
        cz = (0.5 * uz + 0.25) * a
    else:  # rocksalt: cation at u*a/2, anion at (u + (1,0,0))*a/2 wrapped mod Lx
        cx = 0.5 * a * ux
        cy = 0.5 * a * uy
        cz = 0.5 * a * uz
        ax = np.mod((0.5 * ux + 0.5) * a, Lx)
        ay = 0.5 * a * uy
        az = 0.5 * a * uz
    return (ax, ay, az), (cx, cy, cz)


def atom_positions_slice_A(
    repeat: int | Sequence[int],
    p1_start: int,
    p1_end: int,
    a_ref_A: float = REFERENCE_A_ANGSTROM,
    lattice: str = "zincblende",
) -> np.ndarray:
    """Return exact Cartesian atom coordinates ``(c, N2, N0, 2, 3)`` in Å for ``p1 in [p1_start, p1_end)``."""
    nx, ny, nz = _validate_repeat_fcc(repeat)
    lat = _require_fcc_lattice(lattice)
    n1, n2, n0 = 2 * nx, 2 * ny, nz
    s1 = max(0, int(p1_start))
    e1 = min(n1, int(p1_end))
    c = max(0, e1 - s1)
    if c == 0:
        return np.empty((0, n2, n0, 2, 3), dtype=np.float64)

    (ax, ay, az), (cx, cy, cz) = _axis_coord_luts_A((nx, ny, nz), a_ref_A, lat)
    mod_z = 2 * nz
    p1_vec = np.arange(s1, e1, dtype=np.int32)[:, None, None]
    p2_col = np.arange(n2, dtype=np.int32)[None, :, None]
    two_p0 = (2 * np.arange(n0, dtype=np.int32))[None, None, :]
    uz_idx = np.mod(two_p0 - p2_col - p1_vec, mod_z)

    pos = np.empty((c, n2, n0, 2, 3), dtype=np.float64)
    pos[..., 0, 0] = ax[s1:e1, None, None]
    pos[..., 0, 1] = ay[None, :, None]
    pos[..., 0, 2] = az[uz_idx]
    pos[..., 1, 0] = cx[s1:e1, None, None]
    pos[..., 1, 1] = cy[None, :, None]
    pos[..., 1, 2] = cz[uz_idx]
    return pos


def atom_positions_A(
    repeat: int | Sequence[int],
    a_ref_A: float = REFERENCE_A_ANGSTROM,
    lattice: str = "zincblende",
) -> np.ndarray:
    """Return exact Cartesian atom coordinates ``(2*nx, 2*ny, nz, 2, 3)`` in Å."""
    nx, ny, nz = _validate_repeat_fcc(repeat)
    return atom_positions_slice_A((nx, ny, nz), 0, 2 * nx, a_ref_A=a_ref_A, lattice=lattice)


# ---------------------------------------------------------------------------
# Signed distance functions for faceted / spherical QD shapes (exact normal thickness)
# ---------------------------------------------------------------------------

def _shape_signed_distance_A(
    shape: str,
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    radius_A: np.ndarray | float,
    *,
    truncation_q: float = 0.45,
) -> np.ndarray:
    """Signed distance (Å, <= 0 inside) to a QD of nominal half-width ``radius_A``.

    Because every facet equation uses unit surface normals, adding a constant
    ``shell_thickness_A`` shifts ``d_signed <= shell_thickness_A`` by exact normal
    thickness across spheres, cubes, truncated cubes (Kalesaki 2013/2014 &
    Beugeling 2015), truncated octahedra, cuboctahedra, and tetrahedra!
    """
    if shape == "sphere":
        return np.sqrt(dx * dx + dy * dy + dz * dz) - radius_A
    ax = np.abs(dx)
    ay = np.abs(dy)
    az = np.abs(dz)
    if shape == "cube":
        return np.maximum(np.maximum(ax, ay), az) - radius_A
    if shape == "truncated_cube":
        # Exact Kalesaki (2013/2014) / Beugeling (2015) truncated cube with vertices
        # P[+-1, +-(1-q), +-(1-q)] * R (6 {100}, 12 {110}, 8 {111} facets):
        q = float(truncation_q)
        d100 = np.maximum(np.maximum(ax, ay), az) - radius_A
        d110 = (
            np.maximum(np.maximum(ax + ay, ay + az), az + ax) / _SQRT2
            - ((2.0 - q) / _SQRT2) * radius_A
        )
        d111 = (ax + ay + az) / _SQRT3 - ((3.0 - 2.0 * q) / _SQRT3) * radius_A
        return np.maximum(d100, np.maximum(d110, d111))
    if shape == "truncated_octahedron":
        # (100) planes at distance R; (111) planes at distance (sqrt(3)/2) * R -> |x|+|y|+|z| <= 1.5*R
        d100 = np.maximum(np.maximum(ax, ay), az) - radius_A
        d111 = (ax + ay + az) / _SQRT3 - (0.5 * _SQRT3) * radius_A
        return np.maximum(d100, d111)
    if shape == "cuboctahedron":
        # (100) planes at distance R; (111) planes at distance (2/sqrt(3)) * R -> |x|+|y|+|z| <= 2*R
        d100 = np.maximum(np.maximum(ax, ay), az) - radius_A
        d111 = (ax + ay + az) / _SQRT3 - (2.0 / _SQRT3) * radius_A
        return np.maximum(d100, d111)
    if shape == "tetrahedron":
        # Regular tetrahedron matching atomistic_sk.py: normal dist = -(s1*x+s2*y+s3*z)/sqrt(3) - R/sqrt(3)
        f0 = -(dx + dy + dz)
        f1 = -(dx - dy - dz)
        f2 = -(-dx + dy - dz)
        f3 = -(-dx - dy + dz)
        return (np.maximum(np.maximum(f0, f1), np.maximum(f2, f3)) - radius_A) / _SQRT3
    raise ValueError(f"Unsupported shape {shape!r}.")


# ---------------------------------------------------------------------------
# Slice-by-slice neighbor pruning & surface tagging (O(1) host RAM)
# ---------------------------------------------------------------------------

def _get_bond_offsets(lattice: str) -> Tuple[np.ndarray, int]:
    if lattice == "zincblende":
        return PRIMITIVE_BOND_OFFSETS, 1
    return RS_NN_OFFSETS, 2


def _finalize_2bit_masks(
    anion_codes: np.ndarray,
    cation_codes: np.ndarray,
    grid_shape: Tuple[int, int, int],
    lattice: str,
    *,
    min_coordination: int = 1,
    mark_surface_sites: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice-by-slice coordination pruning and surface tagging (``1/2 -> 3`` next to vacuum)."""
    n1, n2, n0 = grid_shape
    n_prim = n1 * n2 * n0
    an_vac = count_2bit_codes(anion_codes, n_prim)[0]
    cat_vac = count_2bit_codes(cation_codes, n_prim)[0]
    if an_vac == 0 and cat_vac == 0:
        return anion_codes, cation_codes

    offsets, halo = _get_bond_offsets(lattice)
    n_bonds = len(offsets)
    chunk_p1 = _choose_chunk_p1(n1, n2, n0)
    n_bytes = len(anion_codes)

    def _neighbor_vacuum_count(
        other_packed: np.ndarray,
        p1_s: int,
        p1_e: int,
        sign: int,
    ) -> np.ndarray:
        """Count how many NN in ``other_packed`` are vacuum for each cell in ``[p1_s, p1_e)``."""
        c = p1_e - p1_s
        pad = _unpack_2bit_p1_range(other_packed, grid_shape, p1_s - halo, p1_e + halo)
        n_vac_nb = np.zeros((c, n2, n0), dtype=np.uint8)
        for b in range(n_bonds):
            dp1 = sign * int(offsets[b, 0])
            dp2 = sign * int(offsets[b, 1])
            dp0 = sign * int(offsets[b, 2])
            sl = pad[halo + dp1 : halo + dp1 + c]
            if dp2 != 0 or dp0 != 0:
                sl = np.roll(sl, shift=(-dp2, -dp0), axis=(1, 2))
            n_vac_nb += (sl == SITE_VACUUM).astype(np.uint8)
        return n_vac_nb

    cur_an = anion_codes
    cur_cat = cation_codes

    # Pass 1: prune isolated / under-coordinated atoms if min_coordination >= 1
    min_c = int(min_coordination)
    if min_c >= 1:
        max_missing = n_bonds - min_c
        out_an = np.empty(n_bytes, dtype=np.uint8)
        out_cat = np.empty(n_bytes, dtype=np.uint8)
        byte_cur = 0
        for p1_s in range(0, n1, chunk_p1):
            p1_e = min(n1, p1_s + chunk_p1)
            an_sl = _unpack_2bit_p1_range(cur_an, grid_shape, p1_s, p1_e)
            cat_sl = _unpack_2bit_p1_range(cur_cat, grid_shape, p1_s, p1_e)
            miss_an = _neighbor_vacuum_count(cur_cat, p1_s, p1_e, +1)
            miss_cat = _neighbor_vacuum_count(cur_an, p1_s, p1_e, -1)
            an_sl[miss_an > max_missing] = SITE_VACUUM
            cat_sl[miss_cat > max_missing] = SITE_VACUUM
            p_an = pack_2bit(an_sl)
            p_cat = pack_2bit(cat_sl)
            out_an[byte_cur : byte_cur + len(p_an)] = p_an
            out_cat[byte_cur : byte_cur + len(p_cat)] = p_cat
            byte_cur += len(p_an)
        cur_an, cur_cat = out_an, out_cat

    # Pass 2: promote vacuum-adjacent crystal sites (1 or 2) -> SITE_SURFACE (3)
    if mark_surface_sites:
        out_an = np.empty(n_bytes, dtype=np.uint8)
        out_cat = np.empty(n_bytes, dtype=np.uint8)
        byte_cur = 0
        for p1_s in range(0, n1, chunk_p1):
            p1_e = min(n1, p1_s + chunk_p1)
            an_sl = _unpack_2bit_p1_range(cur_an, grid_shape, p1_s, p1_e)
            cat_sl = _unpack_2bit_p1_range(cur_cat, grid_shape, p1_s, p1_e)
            miss_an = _neighbor_vacuum_count(cur_cat, p1_s, p1_e, +1)
            miss_cat = _neighbor_vacuum_count(cur_an, p1_s, p1_e, -1)
            an_sl[(an_sl != SITE_VACUUM) & (miss_an > 0)] = SITE_SURFACE
            cat_sl[(cat_sl != SITE_VACUUM) & (miss_cat > 0)] = SITE_SURFACE
            p_an = pack_2bit(an_sl)
            p_cat = pack_2bit(cat_sl)
            out_an[byte_cur : byte_cur + len(p_an)] = p_an
            out_cat[byte_cur : byte_cur + len(p_cat)] = p_cat
            byte_cur += len(p_an)
        cur_an, cur_cat = out_an, out_cat

    return cur_an, cur_cat


# ---------------------------------------------------------------------------
# QDMaskResult + Multi-Region LDOS Helper
# ---------------------------------------------------------------------------

@dataclass
class QDMaskResult:
    """Packed 2-bit QD / QDSL / disordered supercrystal mask with multi-region LDOS helper."""

    repeat: Tuple[int, int, int]
    grid_shape: Tuple[int, int, int]
    lattice: str
    a_ref_A: float
    anion_codes: np.ndarray
    cation_codes: np.ndarray
    n_prim: int
    n_atoms: int
    n_active_atoms: int
    counts: Dict[str, int]
    geometry_kind: str
    trap_center_A: Optional[Tuple[float, float, float]] = None
    trap_radius_A: Optional[float] = None
    trap_atom_indices: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def mask_nbytes(self) -> int:
        return int(self.anion_codes.nbytes + self.cation_codes.nbytes)

    @property
    def has_vacuum(self) -> bool:
        return self.n_active_atoms < self.n_atoms

    @property
    def has_shell(self) -> bool:
        return bool(
            self.metadata.get("has_shell", False)
            or (self.counts.get("cation_shell", 0) + self.counts.get("anion_shell", 0)) > 0
        )

    @property
    def surface_material(self) -> str:
        """Recommended ``surface_material`` ('shell' or 'core') for 2-bit stencil construction."""
        return "shell" if self.has_shell else "core"

    def region_mask_slice(self, region: str, p1_start: int, p1_end: int) -> np.ndarray:
        """Return ``(c, N2, N0, 2)`` bool mask for ``region`` on ``p1 in [p1_start, p1_end)``.

        Supported regions: ``'active'``, ``'core'``, ``'shell'``, ``'surface'``,
        ``'shell_or_surface'``, ``'interface_1ml'``, ``'neck'``, ``'trap'``.
        """
        key = str(region).strip().lower()
        n1, n2, n0 = self.grid_shape
        s1 = max(0, int(p1_start))
        e1 = min(n1, int(p1_end))
        c = max(0, e1 - s1)
        if c == 0:
            return np.empty((0, n2, n0, 2), dtype=bool)

        an = _unpack_2bit_p1_range(self.anion_codes, self.grid_shape, s1, e1)
        cat = _unpack_2bit_p1_range(self.cation_codes, self.grid_shape, s1, e1)
        out = np.zeros((c, n2, n0, 2), dtype=bool)

        if key == "active":
            out[..., 0] = an != SITE_VACUUM
            out[..., 1] = cat != SITE_VACUUM
            return out
        if key == "core":
            out[..., 0] = an == SITE_CORE
            out[..., 1] = cat == SITE_CORE
            return out
        if key == "shell":
            out[..., 0] = an == SITE_SHELL
            out[..., 1] = cat == SITE_SHELL
            return out
        if key == "shell_or_surface":
            out[..., 0] = (an == SITE_SHELL) | (an == SITE_SURFACE)
            out[..., 1] = (cat == SITE_SHELL) | (cat == SITE_SURFACE)
            return out
        if key == "surface":
            if self.counts.get("anion_surface", 0) + self.counts.get("cation_surface", 0) > 0:
                out[..., 0] = an == SITE_SURFACE
                out[..., 1] = cat == SITE_SURFACE
                return out
            # Fallback if mark_surface_sites=False: detect vacuum neighbors directly
            offsets, halo = _get_bond_offsets(self.lattice)
            cat_pad = _unpack_2bit_p1_range(self.cation_codes, self.grid_shape, s1 - halo, e1 + halo)
            an_pad = _unpack_2bit_p1_range(self.anion_codes, self.grid_shape, s1 - halo, e1 + halo)
            an_surf = np.zeros((c, n2, n0), dtype=bool)
            cat_surf = np.zeros((c, n2, n0), dtype=bool)
            for b in range(len(offsets)):
                dp1, dp2, dp0 = (int(v) for v in offsets[b])
                sl_c = cat_pad[halo + dp1 : halo + dp1 + c]
                if dp2 != 0 or dp0 != 0:
                    sl_c = np.roll(sl_c, shift=(-dp2, -dp0), axis=(1, 2))
                an_surf |= (sl_c == SITE_VACUUM)
                sl_a = an_pad[halo - dp1 : halo - dp1 + c]
                if dp2 != 0 or dp0 != 0:
                    sl_a = np.roll(sl_a, shift=(dp2, dp0), axis=(1, 2))
                cat_surf |= (sl_a == SITE_VACUUM)
            out[..., 0] = (an != SITE_VACUUM) & an_surf
            out[..., 1] = (cat != SITE_VACUUM) & cat_surf
            return out

        if key == "interface_1ml":
            # Exact 1-monolayer core <-> shell heterointerface (using exact NN connectivity)
            offsets, halo = _get_bond_offsets(self.lattice)
            has_shell = self.has_shell
            cat_pad = _unpack_2bit_p1_range(self.cation_codes, self.grid_shape, s1 - halo, e1 + halo)
            an_pad = _unpack_2bit_p1_range(self.anion_codes, self.grid_shape, s1 - halo, e1 + halo)

            def _is_shell_code(arr: np.ndarray) -> np.ndarray:
                return (arr == SITE_SHELL) | ((arr == SITE_SURFACE) & has_shell)

            an_core = an == SITE_CORE
            an_sh = _is_shell_code(an)
            cat_core = cat == SITE_CORE
            cat_sh = _is_shell_code(cat)

            an_adj_core = np.zeros((c, n2, n0), dtype=bool)
            an_adj_sh = np.zeros((c, n2, n0), dtype=bool)
            cat_adj_core = np.zeros((c, n2, n0), dtype=bool)
            cat_adj_sh = np.zeros((c, n2, n0), dtype=bool)

            for b in range(len(offsets)):
                dp1, dp2, dp0 = (int(v) for v in offsets[b])
                sl_c = cat_pad[halo + dp1 : halo + dp1 + c]
                if dp2 != 0 or dp0 != 0:
                    sl_c = np.roll(sl_c, shift=(-dp2, -dp0), axis=(1, 2))
                an_adj_core |= (sl_c == SITE_CORE)
                an_adj_sh |= _is_shell_code(sl_c)

                sl_a = an_pad[halo - dp1 : halo - dp1 + c]
                if dp2 != 0 or dp0 != 0:
                    sl_a = np.roll(sl_a, shift=(dp2, dp0), axis=(1, 2))
                cat_adj_core |= (sl_a == SITE_CORE)
                cat_adj_sh |= _is_shell_code(sl_a)

            out[..., 0] = (an_core & an_adj_sh) | (an_sh & an_adj_core) | (
                (an != SITE_VACUUM) & an_adj_core & an_adj_sh
            )
            out[..., 1] = (cat_core & cat_adj_sh) | (cat_sh & cat_adj_core)
            return out

        if key == "neck":
            return self._neck_mask_slice(s1, e1, an, cat)

        if key == "trap":
            if self.trap_center_A is None or self.trap_radius_A is None:
                return out
            pos = atom_positions_slice_A(self.repeat, s1, e1, self.a_ref_A, self.lattice)
            nx, ny, nz = self.repeat
            L = np.array([nx * self.a_ref_A, ny * self.a_ref_A, nz * self.a_ref_A], dtype=np.float64)
            tc = np.asarray(self.trap_center_A, dtype=np.float64)
            r_trap = float(self.trap_radius_A) + GEOMETRY_TOL_A
            shape = str(self.metadata.get("shape", "sphere"))
            d = pos - tc[None, None, None, None, :]
            d -= np.round(d / L[None, None, None, None, :]) * L[None, None, None, None, :]
            inside = _shape_signed_distance_A(shape, d[..., 0], d[..., 1], d[..., 2], r_trap) <= 0.0
            out[..., 0] = inside[..., 0] & (an != SITE_VACUUM)
            out[..., 1] = inside[..., 1] & (cat != SITE_VACUUM)
            return out

        raise ValueError(
            f"Unknown region {region!r}. Supported: 'active', 'core', 'shell', 'surface', "
            "'shell_or_surface', 'interface_1ml', 'neck', 'trap'."
        )

    def _neck_mask_slice(self, s1: int, e1: int, an: np.ndarray, cat: np.ndarray) -> np.ndarray:
        c = e1 - s1
        _, n2, n0 = self.grid_shape
        out = np.zeros((c, n2, n0, 2), dtype=bool)
        neck_r = float(self.metadata.get("neck_radius_A", 0.0))
        if neck_r <= 0.0:
            return out

        pos = atom_positions_slice_A(self.repeat, s1, e1, self.a_ref_A, self.lattice)
        nx, ny, nz = self.repeat
        Lx, Ly, Lz = nx * self.a_ref_A, ny * self.a_ref_A, nz * self.a_ref_A
        shell_t = float(self.metadata.get("shell_thickness_A", 0.0))
        r_neck_outer = neck_r + shell_t + GEOMETRY_TOL_A

        if self.geometry_kind == "qdsl":
            geom = str(self.metadata.get("qdsl_geometry", "sc_necked"))
            r_dot_outer = float(self.metadata.get("core_radius_A", 0.0)) + shell_t + GEOMETRY_TOL_A
            if geom in ("square_2d", "honeycomb_2d"):
                dot_centers = np.asarray(self.metadata["dot_centers_A"], dtype=np.float64)
                neck_segs = self.metadata.get("neck_segments_A", ())
                dot_shp = str(self.metadata.get("dot_shape", "truncated_cube"))
                trunc_q = float(self.metadata.get("truncation_q", 0.45))
                sq_neck = bool(self.metadata.get("square_neck", False))
                in_dot = np.zeros(pos.shape[:-1], dtype=bool)
                for dc in dot_centers:
                    dx_k = pos[..., 0] - dc[0]
                    dx_k -= np.round(dx_k / Lx) * Lx
                    dy_k = pos[..., 1] - dc[1]
                    dy_k -= np.round(dy_k / Ly) * Ly
                    dz_k = pos[..., 2] - dc[2]
                    in_dot |= (
                        _shape_signed_distance_A(dot_shp, dx_k, dy_k, dz_k, r_dot_outer, truncation_q=trunc_q) <= 0.0
                    )
                in_n = np.zeros(pos.shape[:-1], dtype=bool)
                for p0_raw, p1_raw in neck_segs:
                    p0 = np.asarray(p0_raw, dtype=np.float64)
                    p1 = np.asarray(p1_raw, dtype=np.float64)
                    pm = 0.5 * (p0 + p1)
                    vec = p1 - p0
                    seg_len = float(np.linalg.norm(vec))
                    if seg_len <= 1e-12:
                        continue
                    u = vec / seg_len
                    half_l = 0.5 * seg_len
                    wx = pos[..., 0] - pm[0]
                    wx -= np.round(wx / Lx) * Lx
                    wy = pos[..., 1] - pm[1]
                    wy -= np.round(wy / Ly) * Ly
                    wz = pos[..., 2] - pm[2]
                    proj = np.clip(wx * u[0] + wy * u[1] + wz * u[2], -half_l, half_l)
                    tx = wx - proj * u[0]
                    ty = wy - proj * u[1]
                    tz = wz - proj * u[2]
                    if sq_neck:
                        in_n |= np.maximum(np.maximum(np.abs(tx), np.abs(ty)), np.abs(tz)) <= r_neck_outer
                    else:
                        in_n |= (tx * tx + ty * ty + tz * tz) <= (r_neck_outer * r_neck_outer)
                neck_flag = in_n & (~in_dot)
                out[..., 0] = neck_flag[..., 0] & (an != SITE_VACUUM)
                out[..., 1] = neck_flag[..., 1] & (cat != SITE_VACUUM)
                return out

            dx = pos[..., 0] - 0.5 * Lx
            dx -= np.round(dx / Lx) * Lx
            dy = pos[..., 1] - 0.5 * Ly
            dy -= np.round(dy / Ly) * Ly
            dz = pos[..., 2] - 0.5 * Lz
            dz -= np.round(dz / Lz) * Lz
            if geom == "sc_necked":
                in_dot = (dx * dx + dy * dy + dz * dz) <= r_dot_outer * r_dot_outer
                if self.metadata.get("neck_mode", "legacy_cylinder") != "legacy_cylinder":
                    # Menisci only exist next to the dot, so every active atom outside it is neck.
                    in_n = np.ones_like(in_dot)
                else:
                    r2_n = r_neck_outer * r_neck_outer
                    in_n = ((dy * dy + dz * dz) <= r2_n) | ((dx * dx + dz * dz) <= r2_n) | ((dx * dx + dy * dy) <= r2_n)
            elif geom == "200_cage":
                in_dot = (np.abs(dx) <= r_dot_outer) & (np.abs(dy) <= r_dot_outer) & (np.abs(dz) <= r_dot_outer)
                in_n = (
                    ((np.abs(dy) <= r_neck_outer) & (np.abs(dz) <= r_neck_outer))
                    | ((np.abs(dx) <= r_neck_outer) & (np.abs(dz) <= r_neck_outer))
                    | ((np.abs(dx) <= r_neck_outer) & (np.abs(dy) <= r_neck_outer))
                )
            else:  # 110_edge
                ax, ay, az = np.abs(dx), np.abs(dy), np.abs(dz)
                in_dot = (
                    ((ax + ay) / _SQRT2 <= r_dot_outer)
                    & ((ay + az) / _SQRT2 <= r_dot_outer)
                    & ((az + ax) / _SQRT2 <= r_dot_outer)
                )
                r2_n = r_neck_outer * r_neck_outer
                # 6 <110> directions: perpendicular distance squared to each line
                d2_xy_p = 0.5 * (dx - dy) ** 2 + dz * dz
                d2_xy_m = 0.5 * (dx + dy) ** 2 + dz * dz
                d2_yz_p = 0.5 * (dy - dz) ** 2 + dx * dx
                d2_yz_m = 0.5 * (dy + dz) ** 2 + dx * dx
                d2_zx_p = 0.5 * (dz - dx) ** 2 + dy * dy
                d2_zx_m = 0.5 * (dz + dx) ** 2 + dy * dy
                in_n = (
                    (d2_xy_p <= r2_n) | (d2_xy_m <= r2_n)
                    | (d2_yz_p <= r2_n) | (d2_yz_m <= r2_n)
                    | (d2_zx_p <= r2_n) | (d2_zx_m <= r2_n)
                )
            neck_flag = in_n & (~in_dot)
            out[..., 0] = neck_flag[..., 0] & (an != SITE_VACUUM)
            out[..., 1] = neck_flag[..., 1] & (cat != SITE_VACUUM)
            return out

        if self.geometry_kind == "disordered_supercrystal":
            mx, my, mz = self.metadata["n_dots_grid"]
            Px, Py, Pz = Lx / mx, Ly / my, Lz / mz
            dot_radii = self.metadata["dot_radii_A"]
            neck_x = self.metadata["neck_x"]
            neck_y = self.metadata["neck_y"]
            neck_z = self.metadata["neck_z"]
            shape = str(self.metadata.get("shape", "sphere"))
            r2_n = r_neck_outer * r_neck_outer

            for alpha, codes_sl in ((0, an), (1, cat)):
                x = pos[..., alpha, 0]
                y = pos[..., alpha, 1]
                z = pos[..., alpha, 2]
                ix = np.floor(x / Px).astype(np.int32) % mx
                iy = np.floor(y / Py).astype(np.int32) % my
                iz = np.floor(z / Pz).astype(np.int32) % mz
                dx = x - (ix + 0.5) * Px
                dy = y - (iy + 0.5) * Py
                dz = z - (iz + 0.5) * Pz
                r_dot = dot_radii[ix, iy, iz] + shell_t + GEOMETRY_TOL_A
                in_dot = _shape_signed_distance_A(shape, dx, dy, dz, r_dot) <= 0.0

                nx_pos = neck_x[ix, iy, iz]
                nx_neg = neck_x[(ix - 1) % mx, iy, iz]
                ny_pos = neck_y[ix, iy, iz]
                ny_neg = neck_y[ix, (iy - 1) % my, iz]
                nz_pos = neck_z[ix, iy, iz]
                nz_neg = neck_z[ix, iy, (iz - 1) % mz]

                in_nx = ((dx >= 0.0) & nx_pos | (dx < 0.0) & nx_neg) & ((dy * dy + dz * dz) <= r2_n)
                in_ny = ((dy >= 0.0) & ny_pos | (dy < 0.0) & ny_neg) & ((dx * dx + dz * dz) <= r2_n)
                in_nz = ((dz >= 0.0) & nz_pos | (dz < 0.0) & nz_neg) & ((dx * dx + dy * dy) <= r2_n)
                out[..., alpha] = (in_nx | in_ny | in_nz) & (~in_dot) & (codes_sl != SITE_VACUUM)
            return out

        return out

    def iter_region_slices(
        self,
        region: str,
        *,
        chunk_p1: Optional[int] = None,
    ) -> Iterator[Tuple[int, int, np.ndarray]]:
        """Stream ``(p1_start, p1_end, mask_slice)`` over ``p1`` with bounded host RAM."""
        n1, n2, n0 = self.grid_shape
        step = _choose_chunk_p1(n1, n2, n0) if chunk_p1 is None else max(1, int(chunk_p1))
        for s1 in range(0, n1, step):
            e1 = min(n1, s1 + step)
            yield s1, e1, self.region_mask_slice(region, s1, e1)

    def region_mask(self, region: str) -> np.ndarray:
        """Return full ``(*grid_shape, 2)`` boolean mask for ``region``."""
        return self.region_mask_slice(region, 0, self.grid_shape[0])

    def region_atom_indices(self, region: str) -> np.ndarray:
        """Return sorted 1D ``int64`` flat atom indices (in ``[0, n_atoms)``) belonging to ``region``."""
        _, n2, n0 = self.grid_shape
        atoms_per_p1 = n2 * n0 * 2
        chunks = []
        for s1, _e1, sl in self.iter_region_slices(region):
            loc = np.flatnonzero(sl.ravel())
            if loc.size:
                chunks.append(loc.astype(np.int64) + np.int64(s1 * atoms_per_p1))
        if not chunks:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(chunks)

    def region_masks(
        self,
        regions: Sequence[str] = ("core", "interface_1ml", "neck", "shell_or_surface"),
    ) -> Dict[str, np.ndarray]:
        """Return a dictionary ``{region_name: (*grid_shape, 2) bool}`` for multi-region LDOS."""
        return {str(r): self.region_mask(str(r)) for r in regions}


def _summarize_counts(anion_codes: np.ndarray, cation_codes: np.ndarray, n_prim: int) -> Tuple[int, Dict[str, int]]:
    a0, a1, a2, a3 = count_2bit_codes(anion_codes, n_prim)
    c0, c1, c2, c3 = count_2bit_codes(cation_codes, n_prim)
    act_an = a1 + a2 + a3
    act_cat = c1 + c2 + c3
    total_act = act_an + act_cat
    counts = {
        "anion_vacuum": a0,
        "anion_core": a1,
        "anion_shell": a2,
        "anion_surface": a3,
        "cation_vacuum": c0,
        "cation_core": c1,
        "cation_shell": c2,
        "cation_surface": c3,
        "active_anions": act_an,
        "active_cations": act_cat,
        "total_active": total_act,
        "total_vacuum": a0 + c0,
    }
    return total_act, counts


def _apply_interdiffusion_slice(
    codes_cat: np.ndarray,
    d_signed: np.ndarray,
    interdiffusion_A: float,
    rng: np.random.Generator,
) -> None:
    """Apply Fickian erf cation core<->shell intermixing in-place on non-vacuum sites."""
    if interdiffusion_A <= 0.0:
        return
    # Only mix within +- 3.5*w of the core/shell interface on crystal sites (code 1 or 2)
    elig = (codes_cat != SITE_VACUUM) & (np.abs(d_signed) <= 3.5 * interdiffusion_A)
    if not np.any(elig):
        return
    p_shell = 0.5 * (1.0 + erf(d_signed[elig] / (_SQRT2 * interdiffusion_A)))
    u = rng.random(p_shell.size, dtype=np.float64)
    codes_cat[elig] = np.where(u < p_shell, np.uint8(SITE_SHELL), np.uint8(SITE_CORE))


# ---------------------------------------------------------------------------
# 1. Single Finite QD in Vacuum
# ---------------------------------------------------------------------------

def build_single_qd_mask(
    *,
    shape: str = "sphere",
    core_diameter_nm: float = 4.0,
    shell_thickness_nm: float = 0.0,
    padding_nm: float = 1.0,
    n: Optional[int | Sequence[int]] = None,
    a_ref_A: float = REFERENCE_A_ANGSTROM,
    lattice: str = "zincblende",
    mark_surface_sites: bool = True,
    min_coordination: int = 1,
    interdiffusion_nm: float = 0.0,
    seed: int = 0,
) -> QDMaskResult:
    """Build a 2-bit mask for a single finite core or core-shell QD suspended in vacuum."""
    shp = _normalize_shape(shape)
    lat = _require_fcc_lattice(lattice)
    a_ref = float(a_ref_A)
    if not (math.isfinite(a_ref) and a_ref > 0.0):
        raise ValueError(f"a_ref_A must be finite and positive, got {a_ref_A!r}.")
    d_core_A = 10.0 * float(core_diameter_nm)
    t_shell_A = 10.0 * float(shell_thickness_nm)
    pad_A = 10.0 * float(padding_nm)
    w_diff_A = 10.0 * float(interdiffusion_nm)
    if not (math.isfinite(d_core_A) and d_core_A > 0.0):
        raise ValueError(f"core_diameter_nm must be > 0, got {core_diameter_nm!r}.")
    if not (math.isfinite(t_shell_A) and t_shell_A >= 0.0):
        raise ValueError(f"shell_thickness_nm must be >= 0, got {shell_thickness_nm!r}.")
    if not (math.isfinite(pad_A) and pad_A >= 0.0):
        raise ValueError(f"padding_nm must be >= 0, got {padding_nm!r}.")
    if not (math.isfinite(w_diff_A) and w_diff_A >= 0.0):
        raise ValueError(f"interdiffusion_nm must be >= 0, got {interdiffusion_nm!r}.")

    r_core_A = 0.5 * d_core_A
    r_outer_A = r_core_A + t_shell_A

    if n is None:
        # For tetrahedron, vertex extent reaches sqrt(3)*R along diagonals; keep comfortable vacuum margin
        outer_span = (2.0 * _SQRT3 * r_outer_A) if shp == "tetrahedron" else (2.0 * r_outer_A)
        n_auto = max(2, int(math.ceil((outer_span + 2.0 * pad_A) / a_ref)))
        nx = ny = nz = n_auto
    else:
        nx, ny, nz = _validate_repeat_fcc(n)

    grid_shape = (2 * nx, 2 * ny, nz)
    n1, n2, n0 = grid_shape
    n_prim = n1 * n2 * n0
    n_bytes = (n_prim + 3) // 4
    Lx, Ly, Lz = nx * a_ref, ny * a_ref, nz * a_ref

    (ax, ay, az), (cx, cy, cz) = _axis_coord_luts_A((nx, ny, nz), a_ref, lat)
    # Centered coordinates relative to box center (Lx/2, Ly/2, Lz/2)
    ax_c, ay_c, az_c = ax - 0.5 * Lx, ay - 0.5 * Ly, az - 0.5 * Lz
    cx_c, cy_c, cz_c = cx - 0.5 * Lx, cy - 0.5 * Ly, cz - 0.5 * Lz

    mod_z = 2 * nz
    p2_col = np.arange(n2, dtype=np.int32)[:, None]
    two_p0 = (2 * np.arange(n0, dtype=np.int32))[None, :]
    base_uz = np.mod(two_p0 - p2_col, mod_z)
    chunk_p1 = _choose_chunk_p1(n1, n2, n0)

    anion_codes = np.empty(n_bytes, dtype=np.uint8)
    cation_codes = np.empty(n_bytes, dtype=np.uint8)
    rng = np.random.default_rng(int(seed))
    tol = GEOMETRY_TOL_A
    byte_cur = 0

    for p1_s in range(0, n1, chunk_p1):
        p1_e = min(n1, p1_s + chunk_p1)
        p1_vec = np.arange(p1_s, p1_e, dtype=np.int32)[:, None, None]
        uz_idx = np.mod(base_uz[None, :, :] - p1_vec, mod_z)

        # Anion codes
        da = _shape_signed_distance_A(
            shp, ax_c[p1_s:p1_e, None, None], ay_c[None, :, None], az_c[uz_idx], r_core_A
        )
        an_sl = np.zeros(da.shape, dtype=np.uint8)
        an_sl[da <= tol] = SITE_CORE
        if t_shell_A > 0.0:
            an_sl[(da > tol) & (da <= t_shell_A + tol)] = SITE_SHELL

        # Cation codes
        dc = _shape_signed_distance_A(
            shp, cx_c[p1_s:p1_e, None, None], cy_c[None, :, None], cz_c[uz_idx], r_core_A
        )
        cat_sl = np.zeros(dc.shape, dtype=np.uint8)
        cat_sl[dc <= tol] = SITE_CORE
        if t_shell_A > 0.0:
            cat_sl[(dc > tol) & (dc <= t_shell_A + tol)] = SITE_SHELL
            if w_diff_A > 0.0:
                _apply_interdiffusion_slice(cat_sl, dc, w_diff_A, rng)

        p_an = pack_2bit(an_sl)
        p_cat = pack_2bit(cat_sl)
        anion_codes[byte_cur : byte_cur + len(p_an)] = p_an
        cation_codes[byte_cur : byte_cur + len(p_cat)] = p_cat
        byte_cur += len(p_an)

    anion_codes, cation_codes = _finalize_2bit_masks(
        anion_codes,
        cation_codes,
        grid_shape,
        lat,
        min_coordination=min_coordination,
        mark_surface_sites=mark_surface_sites,
    )
    total_act, counts = _summarize_counts(anion_codes, cation_codes, n_prim)

    return QDMaskResult(
        repeat=(nx, ny, nz),
        grid_shape=grid_shape,
        lattice=lat,
        a_ref_A=a_ref,
        anion_codes=anion_codes,
        cation_codes=cation_codes,
        n_prim=n_prim,
        n_atoms=2 * n_prim,
        n_active_atoms=total_act,
        counts=counts,
        geometry_kind="single_qd",
        metadata={
            "shape": shp,
            "core_diameter_nm": float(core_diameter_nm),
            "core_radius_A": r_core_A,
            "shell_thickness_nm": float(shell_thickness_nm),
            "shell_thickness_A": t_shell_A,
            "has_shell": bool(t_shell_A > 0.0),
            "outer_radius_A": r_outer_A,
            "padding_nm": float(padding_nm),
            "interdiffusion_nm": float(interdiffusion_nm),
            "box_A": (Lx, Ly, Lz),
            "center_A": (0.5 * Lx, 0.5 * Ly, 0.5 * Lz),
        },
    )


# ---------------------------------------------------------------------------
# 2. Periodic Necked QD Superlattice (QDSL)
# ---------------------------------------------------------------------------

NECK_MODES: Tuple[str, ...] = ("legacy_cylinder", "epitaxial_contact", "meniscus_threshold")


@dataclass(frozen=True)
class MeniscusBond:
    """Neck between two equal spheres (radius ``r_dot_A``, centers ``d_nn_A`` apart).

    ``status`` is ``"sphere_overlap"`` (the sphere lens already has waist >= ``r_neck_A``),
    ``"meniscus"`` (toroidal bridge of meridional radius ``rho_A``, tangent to both spheres
    at ``u = +/- u_t_A`` from the bond midplane), or ``"open_gap"`` (isolated dots).
    """

    d_nn_A: float
    r_dot_A: float
    r_neck_A: float
    status: str
    rho_A: float
    u_t_A: float
    r_waist_A: float
    gap_A: float


def resolve_meniscus_bond(
    *, r_dot_A: float, r_neck_A: float, d_nn_A: float, mode: str, max_gap_A: float
) -> MeniscusBond:
    """Resolve the C1 toroidal meniscus bridge joining two equal spheres."""
    R, r_n, d = float(r_dot_A), float(r_neck_A), float(d_nn_A)
    if not (R > 0.0 and r_n > 0.0 and d > 0.0):
        raise ValueError(f"r_dot_A, r_neck_A, d_nn_A must be positive, got {R}, {r_n}, {d}.")
    if r_n >= R:
        raise ValueError(f"r_neck_A ({r_n}) must be smaller than r_dot_A ({R}).")
    if mode not in ("epitaxial_contact", "meniscus_threshold"):
        raise ValueError(f"mode must be 'epitaxial_contact' or 'meniscus_threshold', got {mode!r}.")

    half = 0.5 * d
    gap = d - 2.0 * R
    excess = half * half + r_n * r_n - R * R
    if excess <= 0.0:
        return MeniscusBond(d, R, r_n, "sphere_overlap", 0.0, 0.0, math.sqrt(R * R - half * half), gap)
    if gap > max_gap_A:
        if mode == "epitaxial_contact":
            raise ValueError(
                f"Dot surfaces are {gap:.3f} A apart (> max gap {max_gap_A:.3f} A), so an epitaxial "
                "contact cannot form; reduce `n` or use `auto_epitaxial_repeat`."
            )
        return MeniscusBond(d, R, r_n, "open_gap", 0.0, 0.0, 0.0, gap)
    rho = excess / (2.0 * (R - r_n))
    u_t = half - R * half / (R + rho)
    return MeniscusBond(d, R, r_n, "meniscus", rho, u_t, r_n, gap)


def _bridge_signed_distance_A(u: np.ndarray, r_perp: np.ndarray, bond: MeniscusBond) -> np.ndarray:
    """Signed distance (negative inside) to a ``"meniscus"`` bridge in its meridional half plane."""
    r_c = bond.r_neck_A + bond.rho_A
    return np.maximum(
        np.maximum(bond.rho_A - np.hypot(u, r_c - r_perp), np.abs(u) - bond.u_t_A),
        r_perp - r_c,
    )


def auto_epitaxial_repeat(*, core_diameter_nm: float, neck_diameter_nm: float, a_ref_A: float) -> int:
    """Smallest ``n >= 2`` whose period ``n * a_ref_A`` reaches the waist-``r_n`` sphere chord.

    The midplane sphere chord is then at most ``r_n`` and the dot surface gap stays below
    one lattice constant, so ``epitaxial_contact`` always resolves.
    """
    R = 5.0 * float(core_diameter_nm)
    r_n = 5.0 * float(neck_diameter_nm)
    a = float(a_ref_A)
    if not (R > 0.0 and r_n > 0.0 and a > 0.0):
        raise ValueError("core_diameter_nm, neck_diameter_nm, a_ref_A must be positive.")
    if r_n >= R:
        raise ValueError(f"neck diameter ({neck_diameter_nm} nm) must be below core diameter ({core_diameter_nm} nm).")
    return max(2, math.ceil(2.0 * math.sqrt(R * R - r_n * r_n) / a))

def build_qdsl_mask(
    *,
    geometry: str = "sc_necked",
    n: Optional[int | Sequence[int]] = 8,
    core_diameter_nm: float = 3.5,
    shell_thickness_nm: float = 0.0,
    neck_diameter_nm: float = 1.5,
    vacuum_pores: bool = True,
    a_ref_A: float = REFERENCE_A_ANGSTROM,
    lattice: str = "zincblende",
    mark_surface_sites: bool = True,
    min_coordination: int = 1,
    interdiffusion_nm: float = 0.0,
    seed: int = 0,
    dot_shape: str = "truncated_cube",
    truncation_q: float = 0.45,
    buckling_nm: float = 0.0,
    honeycomb_cell: str = "orthorhombic_4dot",
    n_dots_xy: Optional[Tuple[int, int]] = None,
    vacuum_z_nm: float = 1.0,
    neck_mode: str = "legacy_cylinder",
    max_meniscus_gap_A: Optional[float] = None,
) -> QDMaskResult:
    """Build a 2-bit periodic necked QD superlattice mask.

    Supports 3D QDSLs (``sc_necked``, ``200_cage``, ``110_edge``) and 2D QDSL
    slabs with vacuum along ``z`` (``square_2d`` matching Kalesaki PRB 2013 and
    ``honeycomb_2d`` matching Kalesaki PRX 2014 / Beugeling Nat. Commun. 2015).

    ``neck_mode="legacy_cylinder"`` (default, used by every v2.1.0 benchmark) unions each
    dot with full-cell cylinders. ``"epitaxial_contact"`` and ``"meniscus_threshold"``
    (``sc_necked`` only) replace them with C1 toroidal menisci from
    :func:`resolve_meniscus_bond`; ``max_meniscus_gap_A=None`` means one ``a_ref_A``.
    """
    geom = str(geometry).strip().lower()
    mode = str(neck_mode).strip().lower()
    if mode not in NECK_MODES:
        raise ValueError(f"Unknown neck_mode {neck_mode!r}. Supported: {NECK_MODES}.")
    if mode != "legacy_cylinder" and geom != "sc_necked":
        raise ValueError(
            f"neck_mode={mode!r} is supported only for geometry='sc_necked', got {geometry!r}."
        )
    if geom in ("square_2d", "honeycomb_2d"):
        return build_2d_qdsl_mask(
            geometry=geom,
            n=n,
            n_dots_xy=n_dots_xy,
            core_diameter_nm=core_diameter_nm,
            shell_thickness_nm=shell_thickness_nm,
            neck_diameter_nm=neck_diameter_nm,
            dot_shape=dot_shape,
            truncation_q=truncation_q,
            buckling_nm=buckling_nm,
            honeycomb_cell=honeycomb_cell,
            vacuum_z_nm=vacuum_z_nm,
            vacuum_pores=vacuum_pores,
            a_ref_A=a_ref_A,
            lattice=lattice,
            mark_surface_sites=mark_surface_sites,
            min_coordination=min_coordination,
            interdiffusion_nm=interdiffusion_nm,
            seed=seed,
        )
    if geom not in ("sc_necked", "200_cage", "110_edge"):
        raise ValueError(
            f"Unsupported QDSL geometry {geometry!r}; use 'sc_necked', '200_cage', "
            "'110_edge', 'square_2d', or 'honeycomb_2d'."
        )
    if n is None:
        raise ValueError("n must be specified for 3D QDSL geometries.")
    lat = _require_fcc_lattice(lattice)
    nx, ny, nz = _validate_repeat_fcc(n)
    a_ref = float(a_ref_A)
    if not (math.isfinite(a_ref) and a_ref > 0.0):
        raise ValueError(f"a_ref_A must be finite and positive, got {a_ref_A!r}.")

    r_core_A = 5.0 * float(core_diameter_nm)
    t_shell_A = 10.0 * float(shell_thickness_nm)
    r_neck_A = 5.0 * float(neck_diameter_nm)
    w_diff_A = 10.0 * float(interdiffusion_nm)
    if r_core_A <= 0.0 or t_shell_A < 0.0 or r_neck_A < 0.0 or w_diff_A < 0.0:
        raise ValueError("Invalid negative or non-positive QDSL geometric dimensions.")

    grid_shape = (2 * nx, 2 * ny, nz)
    n1, n2, n0 = grid_shape
    n_prim = n1 * n2 * n0
    n_bytes = (n_prim + 3) // 4
    Lx, Ly, Lz = nx * a_ref, ny * a_ref, nz * a_ref

    # Per-axis neck bonds (one dot per periodic cell, so d_nn = L along each axis).
    bonds: Tuple[Optional[MeniscusBond], ...] = (None, None, None)
    exposed_rod_length_A: Optional[Tuple[float, float, float]] = None
    if mode == "legacy_cylinder":
        if geom == "sc_necked" and 0.0 < r_neck_A < r_core_A:
            chord = 2.0 * math.sqrt(r_core_A * r_core_A - r_neck_A * r_neck_A)
            exposed_rod_length_A = tuple(max(0.0, L - chord) for L in (Lx, Ly, Lz))
    else:
        max_gap = a_ref if max_meniscus_gap_A is None else float(max_meniscus_gap_A)
        bonds = tuple(
            resolve_meniscus_bond(r_dot_A=r_core_A, r_neck_A=r_neck_A, d_nn_A=L, mode=mode, max_gap_A=max_gap)
            for L in (Lx, Ly, Lz)
        )
        exposed_rod_length_A = (0.0, 0.0, 0.0)

    (ax, ay, az), (cx, cy, cz) = _axis_coord_luts_A((nx, ny, nz), a_ref, lat)

    def _wrap_c(arr: np.ndarray, L: float) -> np.ndarray:
        d = arr - 0.5 * L
        return d - np.round(d / L) * L

    ax_c, ay_c, az_c = _wrap_c(ax, Lx), _wrap_c(ay, Ly), _wrap_c(az, Lz)
    cx_c, cy_c, cz_c = _wrap_c(cx, Lx), _wrap_c(cy, Ly), _wrap_c(cz, Lz)

    mod_z = 2 * nz
    p2_col = np.arange(n2, dtype=np.int32)[:, None]
    two_p0 = (2 * np.arange(n0, dtype=np.int32))[None, :]
    base_uz = np.mod(two_p0 - p2_col, mod_z)
    chunk_p1 = _choose_chunk_p1(n1, n2, n0)

    def _eval_signed_dist(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
        if geom == "sc_necked":
            d_dot = np.sqrt(dx * dx + dy * dy + dz * dz) - r_core_A
            if mode != "legacy_cylinder":
                for bond, u_ax, p, q, L_ax in zip(bonds, (dx, dy, dz), (dy, dx, dx), (dz, dz, dy), (Lx, Ly, Lz)):
                    if bond.status == "meniscus":
                        u = np.abs(u_ax) - 0.5 * L_ax
                        d_dot = np.minimum(d_dot, _bridge_signed_distance_A(u, np.hypot(p, q), bond))
                return d_dot
            if r_neck_A > 0.0:
                dnx = np.sqrt(dy * dy + dz * dz) - r_neck_A
                dny = np.sqrt(dx * dx + dz * dz) - r_neck_A
                dnz = np.sqrt(dx * dx + dy * dy) - r_neck_A
                return np.minimum(d_dot, np.minimum(dnx, np.minimum(dny, dnz)))
            return d_dot
        if geom == "200_cage":
            d_dot = np.maximum(np.maximum(np.abs(dx), np.abs(dy)), np.abs(dz)) - r_core_A
            if r_neck_A > 0.0:
                dnx = np.maximum(np.abs(dy), np.abs(dz)) - r_neck_A
                dny = np.maximum(np.abs(dx), np.abs(dz)) - r_neck_A
                dnz = np.maximum(np.abs(dx), np.abs(dy)) - r_neck_A
                return np.minimum(d_dot, np.minimum(dnx, np.minimum(dny, dnz)))
            return d_dot
        # 110_edge: rhombic dodecahedron + <110> cylindrical necks
        ax_, ay_, az_ = np.abs(dx), np.abs(dy), np.abs(dz)
        d_dot = np.maximum(np.maximum(ax_ + ay_, ay_ + az_), az_ + ax_) / _SQRT2 - r_core_A
        if r_neck_A > 0.0:
            d_xy_p = np.sqrt(0.5 * (dx - dy) ** 2 + dz * dz) - r_neck_A
            d_xy_m = np.sqrt(0.5 * (dx + dy) ** 2 + dz * dz) - r_neck_A
            d_yz_p = np.sqrt(0.5 * (dy - dz) ** 2 + dx * dx) - r_neck_A
            d_yz_m = np.sqrt(0.5 * (dy + dz) ** 2 + dx * dx) - r_neck_A
            d_zx_p = np.sqrt(0.5 * (dz - dx) ** 2 + dy * dy) - r_neck_A
            d_zx_m = np.sqrt(0.5 * (dz + dx) ** 2 + dy * dy) - r_neck_A
            d_n = np.minimum(
                np.minimum(d_xy_p, d_xy_m),
                np.minimum(np.minimum(d_yz_p, d_yz_m), np.minimum(d_zx_p, d_zx_m)),
            )
            return np.minimum(d_dot, d_n)
        return d_dot

    anion_codes = np.empty(n_bytes, dtype=np.uint8)
    cation_codes = np.empty(n_bytes, dtype=np.uint8)
    rng = np.random.default_rng(int(seed))
    tol = GEOMETRY_TOL_A
    byte_cur = 0

    for p1_s in range(0, n1, chunk_p1):
        p1_e = min(n1, p1_s + chunk_p1)
        p1_vec = np.arange(p1_s, p1_e, dtype=np.int32)[:, None, None]
        uz_idx = np.mod(base_uz[None, :, :] - p1_vec, mod_z)

        da = _eval_signed_dist(ax_c[p1_s:p1_e, None, None], ay_c[None, :, None], az_c[uz_idx])
        dc = _eval_signed_dist(cx_c[p1_s:p1_e, None, None], cy_c[None, :, None], cz_c[uz_idx])

        if vacuum_pores:
            an_sl = np.zeros(da.shape, dtype=np.uint8)
            cat_sl = np.zeros(dc.shape, dtype=np.uint8)
            an_sl[da <= tol] = SITE_CORE
            cat_sl[dc <= tol] = SITE_CORE
            if t_shell_A > 0.0:
                an_sl[(da > tol) & (da <= t_shell_A + tol)] = SITE_SHELL
                cat_sl[(dc > tol) & (dc <= t_shell_A + tol)] = SITE_SHELL
        else:
            an_sl = np.where(da <= tol, np.uint8(SITE_CORE), np.uint8(SITE_SHELL))
            cat_sl = np.where(dc <= tol, np.uint8(SITE_CORE), np.uint8(SITE_SHELL))

        if w_diff_A > 0.0 and ((not vacuum_pores) or t_shell_A > 0.0):
            _apply_interdiffusion_slice(cat_sl, dc, w_diff_A, rng)

        p_an = pack_2bit(an_sl)
        p_cat = pack_2bit(cat_sl)
        anion_codes[byte_cur : byte_cur + len(p_an)] = p_an
        cation_codes[byte_cur : byte_cur + len(p_cat)] = p_cat
        byte_cur += len(p_an)

    if vacuum_pores:
        anion_codes, cation_codes = _finalize_2bit_masks(
            anion_codes,
            cation_codes,
            grid_shape,
            lat,
            min_coordination=min_coordination,
            mark_surface_sites=mark_surface_sites,
        )

    total_act, counts = _summarize_counts(anion_codes, cation_codes, n_prim)
    return QDMaskResult(
        repeat=(nx, ny, nz),
        grid_shape=grid_shape,
        lattice=lat,
        a_ref_A=a_ref,
        anion_codes=anion_codes,
        cation_codes=cation_codes,
        n_prim=n_prim,
        n_atoms=2 * n_prim,
        n_active_atoms=total_act,
        counts=counts,
        geometry_kind="qdsl",
        metadata={
            "qdsl_geometry": geom,
            "core_diameter_nm": float(core_diameter_nm),
            "core_radius_A": r_core_A,
            "shell_thickness_nm": float(shell_thickness_nm),
            "shell_thickness_A": t_shell_A,
            "has_shell": bool(t_shell_A > 0.0 or (not vacuum_pores)),
            "neck_diameter_nm": float(neck_diameter_nm),
            "neck_radius_A": r_neck_A,
            "vacuum_pores": bool(vacuum_pores),
            "interdiffusion_nm": float(interdiffusion_nm),
            "box_A": (Lx, Ly, Lz),
            "neck_mode": mode,
            "bonds": [asdict(b) for b in bonds if b is not None],
            "exposed_rod_length_A": exposed_rod_length_A,
        },
    )


# ---------------------------------------------------------------------------
# 3. Disordered Multi-Dot CQD Supercrystal Mask Generator (O(1) per atom!)
# ---------------------------------------------------------------------------

def build_disordered_cqd_supercrystal_mask(
    *,
    n: int | Sequence[int] = 16,
    n_dots_per_axis: int | Sequence[int] = 4,
    core_diameter_nm: Optional[float] = None,
    shell_thickness_nm: float = 0.0,
    neck_diameter_nm: Optional[float] = None,
    polydispersity_sigma: float = 0.08,
    neck_prob: float = 0.7,
    interdiffusion_nm: float = 0.0,
    vacuum_pores: bool = True,
    trap_dot_scale: Optional[float] = None,
    trap_dot_index: Optional[Tuple[int, int, int]] = None,
    shape: str = "sphere",
    a_ref_A: float = REFERENCE_A_ANGSTROM,
    lattice: str = "zincblende",
    mark_surface_sites: bool = True,
    min_coordination: int = 1,
    seed: int = 42,
) -> QDMaskResult:
    """Build a 2-bit disordered CQD supercrystal mask in ``O(1)`` ops/atom & ``O(1)`` RAM.

    Supports ``n_dots_per_axis`` (`e.g. 4, 8, 16, 32`) coupled QDs in an ``n x n x n``
    box with Gaussian radius polydispersity ``polydispersity_sigma``, Bernoulli bond
    percolation ``neck_prob in [0, 1]``, Fickian interface alloy intermixing
    ``interdiffusion_nm``, true colloidal ``vacuum_pores`` vs matrix-embedded films,
    and an optional oversized red-shifted ``trap_dot_scale`` QD at the supercrystal
    center (returning exact ``trap_center_A`` and ``trap_atom_indices``).
    """
    nx, ny, nz = _validate_repeat_fcc(n)
    lat = _require_fcc_lattice(lattice)
    shp = _normalize_shape(shape)
    a_ref = float(a_ref_A)
    if not (math.isfinite(a_ref) and a_ref > 0.0):
        raise ValueError(f"a_ref_A must be finite and positive, got {a_ref_A!r}.")

    if isinstance(n_dots_per_axis, (int, np.integer)):
        mx = my = mz = int(n_dots_per_axis)
    else:
        nd = tuple(int(v) for v in n_dots_per_axis)
        if len(nd) != 3:
            raise ValueError(f"n_dots_per_axis must be an int or 3-tuple, got {n_dots_per_axis!r}.")
        mx, my, mz = nd
    if min(mx, my, mz) < 1:
        raise ValueError(f"n_dots_per_axis entries must be >= 1, got {(mx, my, mz)}.")

    sigma = float(polydispersity_sigma)
    p_neck = float(neck_prob)
    t_shell_A = 10.0 * float(shell_thickness_nm)
    w_diff_A = 10.0 * float(interdiffusion_nm)
    if not (math.isfinite(sigma) and sigma >= 0.0):
        raise ValueError(f"polydispersity_sigma must be >= 0, got {polydispersity_sigma!r}.")
    if not (math.isfinite(p_neck) and 0.0 <= p_neck <= 1.0):
        raise ValueError(f"neck_prob must lie in [0, 1], got {neck_prob!r}.")
    if not (math.isfinite(t_shell_A) and t_shell_A >= 0.0):
        raise ValueError(f"shell_thickness_nm must be >= 0, got {shell_thickness_nm!r}.")
    if not (math.isfinite(w_diff_A) and w_diff_A >= 0.0):
        raise ValueError(f"interdiffusion_nm must be >= 0, got {interdiffusion_nm!r}.")

    Lx, Ly, Lz = nx * a_ref, ny * a_ref, nz * a_ref
    Px, Py, Pz = Lx / mx, Ly / my, Lz / mz
    P_min = min(Px, Py, Pz)

    if core_diameter_nm is None:
        d_core_A = max(0.35 * P_min, 0.78 * P_min - 2.0 * t_shell_A)
    else:
        d_core_A = 10.0 * float(core_diameter_nm)
        if not (math.isfinite(d_core_A) and d_core_A > 0.0):
            raise ValueError(f"core_diameter_nm must be > 0, got {core_diameter_nm!r}.")
    r_nom_A = 0.5 * d_core_A

    if neck_diameter_nm is None:
        r_neck_A = 0.35 * r_nom_A
    else:
        r_neck_A = 5.0 * float(neck_diameter_nm)
        if not (math.isfinite(r_neck_A) and r_neck_A >= 0.0):
            raise ValueError(f"neck_diameter_nm must be >= 0, got {neck_diameter_nm!r}.")

    rng = np.random.default_rng(int(seed))

    # Draw per-dot radii (Gaussian polydispersity clamped safely to [0.35, 1.75] * R_nom)
    if sigma > 0.0:
        rel = np.clip(1.0 + rng.normal(0.0, sigma, size=(mx, my, mz)), 0.35, 1.75)
        dot_radii_A = r_nom_A * rel
    else:
        dot_radii_A = np.full((mx, my, mz), r_nom_A, dtype=np.float64)

    # Optional oversized red-shifted trap QD at center (or specified cell)
    trap_idx: Optional[Tuple[int, int, int]] = None
    trap_center_A: Optional[Tuple[float, float, float]] = None
    trap_radius_A: Optional[float] = None
    if trap_dot_scale is not None:
        scale_val = float(trap_dot_scale)
        if not (math.isfinite(scale_val) and scale_val > 0.0):
            raise ValueError(f"trap_dot_scale must be finite and > 0, got {trap_dot_scale!r}.")
        if trap_dot_index is None:
            trap_idx = (mx // 2, my // 2, mz // 2)
        else:
            ti = tuple(int(v) for v in trap_dot_index)
            if len(ti) != 3 or not (0 <= ti[0] < mx and 0 <= ti[1] < my and 0 <= ti[2] < mz):
                raise ValueError(f"trap_dot_index {trap_dot_index!r} out of range {(mx, my, mz)}.")
            trap_idx = ti
        trap_radius_A = r_nom_A * scale_val
        dot_radii_A[trap_idx] = trap_radius_A
        trap_center_A = (
            (trap_idx[0] + 0.5) * Px,
            (trap_idx[1] + 0.5) * Py,
            (trap_idx[2] + 0.5) * Pz,
        )

    # Draw periodic random neck percolation matrices along x, y, z
    if r_neck_A > 0.0 and p_neck > 0.0:
        if p_neck >= 1.0:
            neck_x = np.ones((mx, my, mz), dtype=bool)
            neck_y = np.ones((mx, my, mz), dtype=bool)
            neck_z = np.ones((mx, my, mz), dtype=bool)
        else:
            neck_x = rng.random((mx, my, mz)) < p_neck
            neck_y = rng.random((mx, my, mz)) < p_neck
            neck_z = rng.random((mx, my, mz)) < p_neck
    else:
        neck_x = np.zeros((mx, my, mz), dtype=bool)
        neck_y = np.zeros((mx, my, mz), dtype=bool)
        neck_z = np.zeros((mx, my, mz), dtype=bool)

    has_any_necks = bool(r_neck_A > 0.0 and (np.any(neck_x) or np.any(neck_y) or np.any(neck_z)))

    # Precompute 1D coordinate + supercrystal-cell LUTs along x, y, z (O(N) tiny arrays!)
    grid_shape = (2 * nx, 2 * ny, nz)
    n1, n2, n0 = grid_shape
    n_prim = n1 * n2 * n0
    n_bytes = (n_prim + 3) // 4
    (ax, ay, az), (cx, cy, cz) = _axis_coord_luts_A((nx, ny, nz), a_ref, lat)

    def _cell_lut(coord: np.ndarray, period: float, m_dots: int) -> Tuple[np.ndarray, np.ndarray]:
        ic = np.floor(coord / period).astype(np.int32) % m_dots
        dc = coord - (ic + 0.5) * period
        return ic, dc

    a_ix, a_dx = _cell_lut(ax, Px, mx)
    a_iy, a_dy = _cell_lut(ay, Py, my)
    a_iz, a_dz = _cell_lut(az, Pz, mz)

    c_ix, c_dx = _cell_lut(cx, Px, mx)
    c_iy, c_dy = _cell_lut(cy, Py, my)
    c_iz, c_dz = _cell_lut(cz, Pz, mz)

    # Precompute previous-cell index LUTs for negative-side half-necks
    a_ix_m = (a_ix - 1) % mx
    a_iy_m = (a_iy - 1) % my
    a_iz_m = (a_iz - 1) % mz
    c_ix_m = (c_ix - 1) % mx
    c_iy_m = (c_iy - 1) % my
    c_iz_m = (c_iz - 1) % mz

    # Check whether oversized trap dot overflows its own cell boundary
    trap_overflows = (
        trap_radius_A is not None
        and (trap_radius_A + t_shell_A + GEOMETRY_TOL_A) > 0.5 * P_min
    )
    trap_r_outer = (trap_radius_A + t_shell_A + GEOMETRY_TOL_A) if trap_radius_A is not None else 0.0

    mod_z = 2 * nz
    p2_col = np.arange(n2, dtype=np.int32)[:, None]
    two_p0 = (2 * np.arange(n0, dtype=np.int32))[None, :]
    base_uz = np.mod(two_p0 - p2_col, mod_z)
    chunk_p1 = _choose_chunk_p1(n1, n2, n0)

    anion_codes = np.empty(n_bytes, dtype=np.uint8)
    cation_codes = np.empty(n_bytes, dtype=np.uint8)
    tol = GEOMETRY_TOL_A
    byte_cur = 0

    def _eval_sublattice_chunk(
        p1_s: int,
        p1_e: int,
        uz_idx: np.ndarray,
        x_lut: np.ndarray,
        y_lut: np.ndarray,
        z_lut: np.ndarray,
        ix_lut: np.ndarray,
        iy_lut: np.ndarray,
        iz_lut: np.ndarray,
        ix_m_lut: np.ndarray,
        iy_m_lut: np.ndarray,
        iz_m_lut: np.ndarray,
        dx_lut: np.ndarray,
        dy_lut: np.ndarray,
        dz_lut: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ix = ix_lut[p1_s:p1_e, None, None]
        iy = iy_lut[None, :, None]
        iz = iz_lut[uz_idx]
        dx = dx_lut[p1_s:p1_e, None, None]
        dy = dy_lut[None, :, None]
        dz = dz_lut[uz_idx]

        r_cell = dot_radii_A[ix, iy, iz]
        d_signed = _shape_signed_distance_A(shp, dx, dy, dz, r_cell)

        # If an oversized trap dot overflows neighboring cells, include its exact min-image distance
        if trap_overflows and trap_center_A is not None and trap_radius_A is not None:
            tx_c = x_lut[p1_s:p1_e] - trap_center_A[0]
            tx_c -= np.round(tx_c / Lx) * Lx
            if np.any(np.abs(tx_c) <= trap_r_outer + 3.5 * w_diff_A):
                ty_c = y_lut - trap_center_A[1]
                ty_c -= np.round(ty_c / Ly) * Ly
                tz_c = z_lut - trap_center_A[2]
                tz_c -= np.round(tz_c / Lz) * Lz
                d_trap = _shape_signed_distance_A(
                    shp, tx_c[:, None, None], ty_c[None, :, None], tz_c[uz_idx], trap_radius_A
                )
                d_signed = np.minimum(d_signed, d_trap)

        # Periodic O(1) half-neck evaluation along x, y, z
        if has_any_necks:
            dx2 = dx * dx
            dy2 = dy * dy
            dz2 = dz * dz

            ix_m = ix_m_lut[p1_s:p1_e, None, None]
            iy_m = iy_m_lut[None, :, None]
            iz_m = iz_m_lut[uz_idx]

            open_x = np.where(dx >= 0.0, neck_x[ix, iy, iz], neck_x[ix_m, iy, iz])
            open_y = np.where(dy >= 0.0, neck_y[ix, iy, iz], neck_y[ix, iy_m, iz])
            open_z = np.where(dz >= 0.0, neck_z[ix, iy, iz], neck_z[ix, iy, iz_m])

            if np.any(open_x):
                dnx = np.sqrt(dy2 + dz2) - r_neck_A
                d_signed = np.where(open_x, np.minimum(d_signed, dnx), d_signed)
            if np.any(open_y):
                dny = np.sqrt(dx2 + dz2) - r_neck_A
                d_signed = np.where(open_y, np.minimum(d_signed, dny), d_signed)
            if np.any(open_z):
                dnz = np.sqrt(dx2 + dy2) - r_neck_A
                d_signed = np.where(open_z, np.minimum(d_signed, dnz), d_signed)

        if vacuum_pores:
            codes = np.zeros(d_signed.shape, dtype=np.uint8)
            codes[d_signed <= tol] = SITE_CORE
            if t_shell_A > 0.0:
                codes[(d_signed > tol) & (d_signed <= t_shell_A + tol)] = SITE_SHELL
        else:
            codes = np.where(d_signed <= tol, np.uint8(SITE_CORE), np.uint8(SITE_SHELL))
        return codes, d_signed

    for p1_s in range(0, n1, chunk_p1):
        p1_e = min(n1, p1_s + chunk_p1)
        p1_vec = np.arange(p1_s, p1_e, dtype=np.int32)[:, None, None]
        uz_idx = np.mod(base_uz[None, :, :] - p1_vec, mod_z)

        an_sl, _ = _eval_sublattice_chunk(
            p1_s, p1_e, uz_idx,
            ax, ay, az, a_ix, a_iy, a_iz, a_ix_m, a_iy_m, a_iz_m, a_dx, a_dy, a_dz,
        )
        cat_sl, dc = _eval_sublattice_chunk(
            p1_s, p1_e, uz_idx,
            cx, cy, cz, c_ix, c_iy, c_iz, c_ix_m, c_iy_m, c_iz_m, c_dx, c_dy, c_dz,
        )

        if w_diff_A > 0.0 and ((not vacuum_pores) or t_shell_A > 0.0):
            _apply_interdiffusion_slice(cat_sl, dc, w_diff_A, rng)

        p_an = pack_2bit(an_sl)
        p_cat = pack_2bit(cat_sl)
        anion_codes[byte_cur : byte_cur + len(p_an)] = p_an
        cation_codes[byte_cur : byte_cur + len(p_cat)] = p_cat
        byte_cur += len(p_an)

    if vacuum_pores:
        anion_codes, cation_codes = _finalize_2bit_masks(
            anion_codes,
            cation_codes,
            grid_shape,
            lat,
            min_coordination=min_coordination,
            mark_surface_sites=mark_surface_sites,
        )

    total_act, counts = _summarize_counts(anion_codes, cation_codes, n_prim)

    # Fast bounding-box p1 scan for exact trap_atom_indices (O(trap_volume) even at n=256!)
    trap_atom_indices: Optional[np.ndarray] = None
    if trap_center_A is not None and trap_radius_A is not None:
        r_scan = trap_radius_A + tol
        dx_a = np.abs(ax - trap_center_A[0] - np.round((ax - trap_center_A[0]) / Lx) * Lx)
        dx_c = np.abs(cx - trap_center_A[0] - np.round((cx - trap_center_A[0]) / Lx) * Lx)
        p1_hits = np.flatnonzero((dx_a <= r_scan) | (dx_c <= r_scan))
        trap_chunks = []
        atoms_per_p1 = n2 * n0 * 2
        L_vec = np.array([Lx, Ly, Lz], dtype=np.float64)
        tc_vec = np.asarray(trap_center_A, dtype=np.float64)
        for p1_val in p1_hits:
            p1_i = int(p1_val)
            pos_sl = atom_positions_slice_A((nx, ny, nz), p1_i, p1_i + 1, a_ref, lat)
            an_sl = _unpack_2bit_p1_range(anion_codes, grid_shape, p1_i, p1_i + 1)
            cat_sl = _unpack_2bit_p1_range(cation_codes, grid_shape, p1_i, p1_i + 1)
            d = pos_sl - tc_vec[None, None, None, None, :]
            d -= np.round(d / L_vec[None, None, None, None, :]) * L_vec[None, None, None, None, :]
            inside = _shape_signed_distance_A(shp, d[..., 0], d[..., 1], d[..., 2], r_scan) <= 0.0
            active_sl = np.stack([an_sl != SITE_VACUUM, cat_sl != SITE_VACUUM], axis=-1)
            loc = np.flatnonzero((inside & active_sl).ravel())
            if loc.size:
                trap_chunks.append(loc.astype(np.int64) + np.int64(p1_i * atoms_per_p1))
        trap_atom_indices = np.concatenate(trap_chunks) if trap_chunks else np.empty(0, dtype=np.int64)

    # Dot centers array (mx, my, mz, 3)
    gx = (np.arange(mx, dtype=np.float64) + 0.5) * Px
    gy = (np.arange(my, dtype=np.float64) + 0.5) * Py
    gz = (np.arange(mz, dtype=np.float64) + 0.5) * Pz
    dot_centers_A = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1)

    n_necks_open = int(np.count_nonzero(neck_x) + np.count_nonzero(neck_y) + np.count_nonzero(neck_z))
    n_necks_total = 3 * mx * my * mz

    return QDMaskResult(
        repeat=(nx, ny, nz),
        grid_shape=grid_shape,
        lattice=lat,
        a_ref_A=a_ref,
        anion_codes=anion_codes,
        cation_codes=cation_codes,
        n_prim=n_prim,
        n_atoms=2 * n_prim,
        n_active_atoms=total_act,
        counts=counts,
        geometry_kind="disordered_supercrystal",
        trap_center_A=trap_center_A,
        trap_radius_A=trap_radius_A,
        trap_atom_indices=trap_atom_indices,
        metadata={
            "shape": shp,
            "n_dots_grid": (mx, my, mz),
            "n_dots_total": mx * my * mz,
            "period_A": (Px, Py, Pz),
            "box_A": (Lx, Ly, Lz),
            "nominal_core_radius_A": r_nom_A,
            "shell_thickness_A": t_shell_A,
            "has_shell": bool(t_shell_A > 0.0 or (not vacuum_pores)),
            "neck_radius_A": r_neck_A,
            "polydispersity_sigma": sigma,
            "neck_prob": p_neck,
            "n_necks_open": n_necks_open,
            "n_necks_total": n_necks_total,
            "percolation_fraction": float(n_necks_open) / float(max(1, n_necks_total)),
            "interdiffusion_nm": float(interdiffusion_nm),
            "vacuum_pores": bool(vacuum_pores),
            "dot_centers_A": dot_centers_A,
            "dot_radii_A": dot_radii_A,
            "neck_x": neck_x,
            "neck_y": neck_y,
            "neck_z": neck_z,
            "trap_dot_scale": float(trap_dot_scale) if trap_dot_scale is not None else None,
            "trap_dot_index": trap_idx,
            "trap_center_A": trap_center_A,
            "trap_radius_A": trap_radius_A,
        },
    )


# ---------------------------------------------------------------------------
# 2b. 2D Square & Honeycomb QDSL Slabs (Kalesaki 2013/2014 & Beugeling 2015)
# ---------------------------------------------------------------------------

def _auto_2d_qdsl_repeat(
    geom: str,
    honeycomb_cell: str,
    n_dots_xy: Tuple[int, int],
    d_outer_A: float,
    buckling_A: float,
    vacuum_z_A: float,
    a_ref: float,
) -> Tuple[int, int, int]:
    """Choose minimal primitive-FCC-compatible ``(nx, ny, nz)`` with ``nz | nx, nz | ny`` and ``z`` vacuum."""
    mx, my = n_dots_xy
    nz = max(2, int(math.ceil((d_outer_A + buckling_A + max(vacuum_z_A, a_ref)) / a_ref)))
    # Ensure comfortable spacing between dots in-plane
    if geom == "square_2d":
        cells_per_dot = max(nz, int(math.ceil((1.25 * d_outer_A) / a_ref)))
        nx = mx * cells_per_dot
        ny = my * cells_per_dot
        # Round nx, ny up to multiples of nz
        nx = ((nx + nz - 1) // nz) * nz
        ny = ((ny + nz - 1) // nz) * nz
        return int(nx), int(ny), int(nz)

    # honeycomb_2d
    if honeycomb_cell == "rectangular_2dot":
        min_xy = max(nz, int(math.ceil((1.8 * d_outer_A) / a_ref)))
        nx = ((mx * min_xy + nz - 1) // nz) * nz
        ny = ((my * min_xy + nz - 1) // nz) * nz
        return int(nx), int(ny), int(nz)

    # orthorhombic_4dot: Lx = sqrt(3)*d_nn, Ly = 3*d_nn -> Ly/Lx = sqrt(3) ~ 1.732
    d_nn_min = 1.25 * d_outer_A
    nx_raw = max(nz, int(math.ceil((mx * _SQRT3 * d_nn_min) / a_ref)))
    nx = ((nx_raw + nz - 1) // nz) * nz
    ny_target = int(round((my / float(mx)) * _SQRT3 * nx))
    ny = max(nz, ((ny_target + nz // 2) // nz) * nz)
    return int(nx), int(ny), int(nz)


def build_2d_qdsl_mask(
    *,
    geometry: str = "square_2d",
    n: Optional[int | Sequence[int]] = None,
    n_dots_xy: Optional[Tuple[int, int]] = None,
    core_diameter_nm: float = 2.0,
    shell_thickness_nm: float = 0.0,
    neck_diameter_nm: float = 0.9,
    dot_shape: str = "truncated_cube",
    truncation_q: float = 0.45,
    buckling_nm: float = 0.0,
    honeycomb_cell: str = "orthorhombic_4dot",
    vacuum_z_nm: float = 1.0,
    vacuum_pores: bool = True,
    a_ref_A: float = REFERENCE_A_ANGSTROM,
    lattice: str = "zincblende",
    mark_surface_sites: bool = True,
    min_coordination: int = 1,
    interdiffusion_nm: float = 0.0,
    seed: int = 0,
) -> QDMaskResult:
    """Build a 2-bit 2D Square or Honeycomb QDSL slab with vacuum along ``z``.

    Matches the two canonical experimental/theoretical 2D CQD superlattice geometries:
    - ``geometry='square_2d'``: 2D square array of truncated cubes / spheres in
      ``(x, y)`` connected by ``{100}`` necks with vacuum along ``z`` (Kalesaki et al.,
      *PRB* 88, 115431, 2013 — ``PbSe`` ``n=7, 8`` parity-alternating square QDSLs).
    - ``geometry='honeycomb_2d'``: 2D 3-fold-coordinated honeycomb array in ``(x, y)``
      with vacuum along ``z`` (Kalesaki et al., *PRX* 4, 011010, 2014 ``PbSe``/``CdSe``
      & Beugeling et al., *Nat. Commun.* 6, 6316, 2015 ``HgTe`` honeycomb QDSLs).
      Supports ``honeycomb_cell='orthorhombic_4dot'`` (standard 4-dot orthorhombic
      honeycomb cell with 6 necks at 120 deg) and ``honeycomb_cell='rectangular_2dot'``
      (compact 2-dot cell with dots at ``(1/6, 1/6)`` and ``(2/3, 2/3)`` and 3 necks),
      plus optional ``buckling_nm`` for silicene-type A/B sublattice buckling.
    """
    geom = str(geometry).strip().lower()
    if geom not in ("square_2d", "honeycomb_2d"):
        raise ValueError(f"Unsupported 2D QDSL geometry {geometry!r}; use 'square_2d' or 'honeycomb_2d'.")
    lat = _require_fcc_lattice(lattice)
    shp = _normalize_shape(dot_shape)
    hc_mode = str(honeycomb_cell).strip().lower()
    if hc_mode not in ("orthorhombic_4dot", "rectangular_2dot"):
        raise ValueError(
            f"honeycomb_cell must be 'orthorhombic_4dot' or 'rectangular_2dot', got {honeycomb_cell!r}."
        )
    a_ref = float(a_ref_A)
    if not (math.isfinite(a_ref) and a_ref > 0.0):
        raise ValueError(f"a_ref_A must be finite and positive, got {a_ref_A!r}.")

    r_core_A = 5.0 * float(core_diameter_nm)
    t_shell_A = 10.0 * float(shell_thickness_nm)
    r_neck_A = 5.0 * float(neck_diameter_nm)
    w_diff_A = 10.0 * float(interdiffusion_nm)
    buck_A = 10.0 * float(buckling_nm)
    vac_z_A = 10.0 * float(vacuum_z_nm)
    q_val = float(truncation_q)
    if r_core_A <= 0.0 or t_shell_A < 0.0 or r_neck_A < 0.0 or w_diff_A < 0.0 or buck_A < 0.0 or vac_z_A < 0.0:
        raise ValueError("Invalid negative or non-positive 2D QDSL geometric dimensions.")
    if not (0.0 <= q_val <= 1.0):
        raise ValueError(f"truncation_q must lie in [0, 1], got {truncation_q!r}.")

    if n_dots_xy is None:
        mx, my = 1, 1
    else:
        if len(n_dots_xy) != 2:
            raise ValueError(f"n_dots_xy must be a 2-tuple (mx, my), got {n_dots_xy!r}.")
        mx, my = int(n_dots_xy[0]), int(n_dots_xy[1])
        if mx < 1 or my < 1:
            raise ValueError(f"n_dots_xy entries must be >= 1, got {(mx, my)}.")

    d_outer_A = 2.0 * (r_core_A + t_shell_A)
    if n is None:
        nx, ny, nz = _auto_2d_qdsl_repeat(geom, hc_mode, (mx, my), d_outer_A, buck_A, vac_z_A, a_ref)
    else:
        nx, ny, nz = _validate_repeat_fcc(n)

    grid_shape = (2 * nx, 2 * ny, nz)
    n1, n2, n0 = grid_shape
    n_prim = n1 * n2 * n0
    n_bytes = (n_prim + 3) // 4
    Lx, Ly, Lz = nx * a_ref, ny * a_ref, nz * a_ref
    Px, Py = Lx / float(mx), Ly / float(my)
    z_mid = 0.5 * Lz

    # Construct exact dot centers (n_dots, 3) and undirected neck segments ((p0, p1), ...) in A
    dot_centers_list: list[Tuple[float, float, float]] = []
    dot_sublattice: list[str] = []
    neck_segments: list[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = []
    square_neck = bool(geom == "square_2d" and shp in ("truncated_cube", "cube"))

    if geom == "square_2d":
        coord_num = 4
        for ix in range(mx):
            for iy in range(my):
                cx_i = (ix + 0.5) * Px
                cy_i = (iy + 0.5) * Py
                p0 = (cx_i, cy_i, z_mid)
                dot_centers_list.append(p0)
                dot_sublattice.append("A")
                if r_neck_A > 0.0:
                    neck_segments.append((p0, (cx_i + Px, cy_i, z_mid)))
                    neck_segments.append((p0, (cx_i, cy_i + Py, z_mid)))
    else:
        coord_num = 3
        z_a = z_mid - 0.5 * buck_A
        z_b = z_mid + 0.5 * buck_A
        if hc_mode == "orthorhombic_4dot":
            # Standard 4-dot orthorhombic honeycomb cell:
            # A0=(1/4, 1/12), B0=(1/4, 5/12), A1=(3/4, 7/12), B1=(3/4, 11/12)
            # Every dot has exactly 3 nearest-neighbor necks (6 unique necks/tile).
            for ix in range(mx):
                for iy in range(my):
                    ox, oy = ix * Px, iy * Py
                    p_a0 = (ox + 0.25 * Px, oy + (1.0 / 12.0) * Py, z_a)
                    p_b0 = (ox + 0.25 * Px, oy + (5.0 / 12.0) * Py, z_b)
                    p_a1 = (ox + 0.75 * Px, oy + (7.0 / 12.0) * Py, z_a)
                    p_b1 = (ox + 0.75 * Px, oy + (11.0 / 12.0) * Py, z_b)
                    dot_centers_list.extend([p_a0, p_b0, p_a1, p_b1])
                    dot_sublattice.extend(["A", "B", "A", "B"])
                    if r_neck_A > 0.0:
                        neck_segments.extend(
                            [
                                (p_a0, p_b0),
                                (p_a1, p_b1),
                                (p_b0, p_a1),
                                (p_b0, (p_a1[0] - Px, p_a1[1], z_a)),
                                (p_b1, (p_a0[0], p_a0[1] + Py, z_a)),
                                (p_b1, (p_a0[0] + Px, p_a0[1] + Py, z_a)),
                            ]
                        )
        else:
            # Compact 2-dot rectangular cell: A0=(1/6, 1/6), B0=(2/3, 2/3) with 3 necks/tile
            for ix in range(mx):
                for iy in range(my):
                    ox, oy = ix * Px, iy * Py
                    p_a0 = (ox + (1.0 / 6.0) * Px, oy + (1.0 / 6.0) * Py, z_a)
                    p_b0 = (ox + (2.0 / 3.0) * Px, oy + (2.0 / 3.0) * Py, z_b)
                    dot_centers_list.extend([p_a0, p_b0])
                    dot_sublattice.extend(["A", "B"])
                    if r_neck_A > 0.0:
                        neck_segments.extend(
                            [
                                (p_a0, p_b0),
                                (p_a0, (p_b0[0] - Px, p_b0[1], z_b)),
                                (p_a0, (p_b0[0], p_b0[1] - Py, z_b)),
                            ]
                        )

    dot_centers_A = np.asarray(dot_centers_list, dtype=np.float64)
    # Precompute neck segment descriptors (pm, u, half_len) for fast slice evaluation
    neck_desc: list[Tuple[np.ndarray, np.ndarray, float]] = []
    neck_lengths_A: list[float] = []
    for p0_t, p1_t in neck_segments:
        p0 = np.asarray(p0_t, dtype=np.float64)
        p1 = np.asarray(p1_t, dtype=np.float64)
        vec = p1 - p0
        seg_len = float(np.linalg.norm(vec))
        if seg_len > 1e-12:
            neck_desc.append((0.5 * (p0 + p1), vec / seg_len, 0.5 * seg_len))
            neck_lengths_A.append(seg_len)

    (ax, ay, az), (cx, cy, cz) = _axis_coord_luts_A((nx, ny, nz), a_ref, lat)
    mod_z = 2 * nz
    p2_col = np.arange(n2, dtype=np.int32)[:, None]
    two_p0 = (2 * np.arange(n0, dtype=np.int32))[None, :]
    base_uz = np.mod(two_p0 - p2_col, mod_z)
    chunk_p1 = _choose_chunk_p1(n1, n2, n0)

    def _eval_2d_signed_dist(x_sl: np.ndarray, y_sl: np.ndarray, z_sl: np.ndarray) -> np.ndarray:
        d_min = np.full(z_sl.shape, np.inf, dtype=np.float64)
        for dc in dot_centers_A:
            dx_k = x_sl - dc[0]
            dx_k = dx_k - np.round(dx_k / Lx) * Lx
            dy_k = y_sl - dc[1]
            dy_k = dy_k - np.round(dy_k / Ly) * Ly
            dz_k = z_sl - dc[2]  # Non-periodic along z!
            d_k = _shape_signed_distance_A(shp, dx_k, dy_k, dz_k, r_core_A, truncation_q=q_val)
            d_min = np.minimum(d_min, d_k)

        for pm, u, half_l in neck_desc:
            wx = x_sl - pm[0]
            wx = wx - np.round(wx / Lx) * Lx
            wy = y_sl - pm[1]
            wy = wy - np.round(wy / Ly) * Ly
            wz = z_sl - pm[2]  # Non-periodic along z!
            proj = np.clip(wx * u[0] + wy * u[1] + wz * u[2], -half_l, half_l)
            tx = wx - proj * u[0]
            ty = wy - proj * u[1]
            tz = wz - proj * u[2]
            if square_neck:
                d_s = np.maximum(np.maximum(np.abs(tx), np.abs(ty)), np.abs(tz)) - r_neck_A
            else:
                d_s = np.sqrt(tx * tx + ty * ty + tz * tz) - r_neck_A
            d_min = np.minimum(d_min, d_s)
        return d_min

    anion_codes = np.empty(n_bytes, dtype=np.uint8)
    cation_codes = np.empty(n_bytes, dtype=np.uint8)
    rng = np.random.default_rng(int(seed))
    tol = GEOMETRY_TOL_A
    byte_cur = 0

    for p1_s in range(0, n1, chunk_p1):
        p1_e = min(n1, p1_s + chunk_p1)
        p1_vec = np.arange(p1_s, p1_e, dtype=np.int32)[:, None, None]
        uz_idx = np.mod(base_uz[None, :, :] - p1_vec, mod_z)

        da = _eval_2d_signed_dist(ax[p1_s:p1_e, None, None], ay[None, :, None], az[uz_idx])
        dc = _eval_2d_signed_dist(cx[p1_s:p1_e, None, None], cy[None, :, None], cz[uz_idx])

        if vacuum_pores:
            an_sl = np.zeros(da.shape, dtype=np.uint8)
            cat_sl = np.zeros(dc.shape, dtype=np.uint8)
            an_sl[da <= tol] = SITE_CORE
            cat_sl[dc <= tol] = SITE_CORE
            if t_shell_A > 0.0:
                an_sl[(da > tol) & (da <= t_shell_A + tol)] = SITE_SHELL
                cat_sl[(dc > tol) & (dc <= t_shell_A + tol)] = SITE_SHELL
        else:
            # Even if vacuum_pores=False in-plane, preserve vacuum slab along z outside slab thickness
            z_half_slab = r_core_A + t_shell_A + 0.5 * buck_A + tol
            an_in_z = np.abs(az[uz_idx] - z_mid) <= z_half_slab
            cat_in_z = np.abs(cz[uz_idx] - z_mid) <= z_half_slab
            an_sl = np.where(
                an_in_z,
                np.where(da <= tol, np.uint8(SITE_CORE), np.uint8(SITE_SHELL)),
                np.uint8(SITE_VACUUM),
            )
            cat_sl = np.where(
                cat_in_z,
                np.where(dc <= tol, np.uint8(SITE_CORE), np.uint8(SITE_SHELL)),
                np.uint8(SITE_VACUUM),
            )

        if w_diff_A > 0.0 and ((not vacuum_pores) or t_shell_A > 0.0):
            _apply_interdiffusion_slice(cat_sl, dc, w_diff_A, rng)

        p_an = pack_2bit(an_sl)
        p_cat = pack_2bit(cat_sl)
        anion_codes[byte_cur : byte_cur + len(p_an)] = p_an
        cation_codes[byte_cur : byte_cur + len(p_cat)] = p_cat
        byte_cur += len(p_an)

    anion_codes, cation_codes = _finalize_2bit_masks(
        anion_codes,
        cation_codes,
        grid_shape,
        lat,
        min_coordination=min_coordination,
        mark_surface_sites=mark_surface_sites,
    )
    total_act, counts = _summarize_counts(anion_codes, cation_codes, n_prim)

    # Measure exact active z-bounds and verify z-vacuum slab isolation (slice-by-slice)
    z_min_act = math.inf
    z_max_act = -math.inf
    for p1_s in range(0, n1, chunk_p1):
        p1_e = min(n1, p1_s + chunk_p1)
        p1_vec = np.arange(p1_s, p1_e, dtype=np.int32)[:, None, None]
        uz_idx = np.mod(base_uz[None, :, :] - p1_vec, mod_z)
        an_sl = _unpack_2bit_p1_range(anion_codes, grid_shape, p1_s, p1_e)
        cat_sl = _unpack_2bit_p1_range(cation_codes, grid_shape, p1_s, p1_e)
        if np.any(an_sl != SITE_VACUUM):
            za_act = az[uz_idx][an_sl != SITE_VACUUM]
            z_min_act = min(z_min_act, float(np.min(za_act)))
            z_max_act = max(z_max_act, float(np.max(za_act)))
        if np.any(cat_sl != SITE_VACUUM):
            zc_act = cz[uz_idx][cat_sl != SITE_VACUUM]
            z_min_act = min(z_min_act, float(np.min(zc_act)))
            z_max_act = max(z_max_act, float(np.max(zc_act)))

    if math.isfinite(z_min_act) and math.isfinite(z_max_act):
        vac_slab_z_A = max(0.0, Lz - (z_max_act - z_min_act))
        z_bounds_active_A: Optional[Tuple[float, float]] = (z_min_act, z_max_act)
        # No 1NN bond can cross z=0/Lz if the gap across z exceeds the maximum 1NN z-step (a0/2)
        min_bond_z_A = (0.5 * a_ref) if lat == "rocksalt" else (0.25 * a_ref)
        has_z_vacuum_slab = bool(vac_slab_z_A > min_bond_z_A + 1e-6)
    else:
        vac_slab_z_A = Lz
        z_bounds_active_A = None
        has_z_vacuum_slab = True

    return QDMaskResult(
        repeat=(nx, ny, nz),
        grid_shape=grid_shape,
        lattice=lat,
        a_ref_A=a_ref,
        anion_codes=anion_codes,
        cation_codes=cation_codes,
        n_prim=n_prim,
        n_atoms=2 * n_prim,
        n_active_atoms=total_act,
        counts=counts,
        geometry_kind="qdsl",
        metadata={
            "qdsl_geometry": geom,
            "is_2d_slab": True,
            "honeycomb_cell": hc_mode if geom == "honeycomb_2d" else None,
            "n_dots_xy": (mx, my),
            "n_dots": int(len(dot_centers_A)),
            "coordination_number": coord_num,
            "dot_shape": shp,
            "truncation_q": q_val,
            "buckling_nm": float(buckling_nm),
            "buckling_A": buck_A,
            "square_neck": square_neck,
            "dot_centers_A": dot_centers_A,
            "dot_sublattice": tuple(dot_sublattice),
            "neck_segments_A": tuple(neck_segments),
            "neck_lengths_A": tuple(neck_lengths_A),
            "core_diameter_nm": float(core_diameter_nm),
            "core_radius_A": r_core_A,
            "shell_thickness_nm": float(shell_thickness_nm),
            "shell_thickness_A": t_shell_A,
            "has_shell": bool(t_shell_A > 0.0 or (not vacuum_pores)),
            "neck_diameter_nm": float(neck_diameter_nm),
            "neck_radius_A": r_neck_A,
            "vacuum_pores": bool(vacuum_pores),
            "interdiffusion_nm": float(interdiffusion_nm),
            "box_A": (Lx, Ly, Lz),
            "z_bounds_active_A": z_bounds_active_A,
            "vacuum_slab_z_A": vac_slab_z_A,
            "has_z_vacuum_slab": has_z_vacuum_slab,
        },
    )


# ---------------------------------------------------------------------------
# 4. Cubic Pm-3m Perovskite Nanocube & Superlattice 1-Bit BX3 Mask Builders
# ---------------------------------------------------------------------------

SUPPORTED_PEROVSKITE_TERMINATIONS: Tuple[str, ...] = (
    "pb_terminated",
    "x_terminated",
    "bx3_stoichiometric",
)


@dataclass
class PerovskiteMaskResult:
    """Packed 1-bit active-site mask for cubic ``Pm-3m`` 4-site ``BX3`` perovskite structures.

    Grid layout: simple-cubic ``(nx, ny, nz)`` unit cells, ``4`` active ``BX3``
    sublattice sites per cell (``sub=0: B (Pb)``, ``sub=1: X_x``, ``sub=2: X_y``,
    ``sub=3: X_z``), bit-packed little-endian (``2`` unit cells = ``8`` sites per byte).
    Exposes transparent accounting of BOTH active ``BX3`` sites in the Hamiltonian
    and total ``ABX3`` atoms including spectator ``Cs`` A-sites.
    """

    repeat: Tuple[int, int, int]
    grid_shape: Tuple[int, int, int]
    lattice: str
    a_ref_A: float
    site_bits: np.ndarray
    n_cells: int
    n_active_B: int
    n_active_X: int
    n_active_bx3_atoms: int
    n_spectator_a_sites: int
    n_total_abx3_atoms: int
    box_equivalent_bx3_atoms: int
    box_equivalent_abx3_atoms: int
    geometry_kind: str
    termination: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def mask_nbytes(self) -> int:
        return int(self.site_bits.nbytes)

    @property
    def has_vacuum(self) -> bool:
        return self.n_active_bx3_atoms < self.box_equivalent_bx3_atoms

    @property
    def n_occ_stoichiometric(self) -> int:
        """Exact formal valence electron count ``2 * N_B + 8 * N_X`` (26 per bulk ``BX3`` cell)."""
        return 2 * int(self.n_active_B) + 8 * int(self.n_active_X)

    def site_mask_slice(self, ix_start: int, ix_end: int) -> np.ndarray:
        """Unpack ``(c, ny, nz, 4)`` bool active mask for ``ix in [ix_start, ix_end)``."""
        nx, ny, nz = self.grid_shape
        s = max(0, int(ix_start))
        e = min(nx, int(ix_end))
        if e <= s:
            return np.empty((0, ny, nz, 4), dtype=bool)
        sites_per_x = ny * nz * 4
        bit_s = s * sites_per_x
        bit_e = e * sites_per_x
        byte_s = bit_s >> 3
        byte_e = (bit_e + 7) >> 3
        off = bit_s - (byte_s << 3)
        unpacked = np.unpackbits(self.site_bits[byte_s:byte_e], bitorder="little")
        return unpacked[off : off + (bit_e - bit_s)].astype(bool, copy=False).reshape(e - s, ny, nz, 4)

    def unpack_active_mask(self) -> np.ndarray:
        """Unpack full ``(nx, ny, nz, 4)`` boolean active mask."""
        return self.site_mask_slice(0, self.grid_shape[0])


def _normalize_perovskite_termination(termination: str) -> str:
    key = str(termination).strip().lower()
    aliases = {
        "pb_terminated": "pb_terminated",
        "pbx2": "pb_terminated",
        "pbx2_terminated": "pb_terminated",
        "b_terminated": "pb_terminated",
        "x_terminated": "x_terminated",
        "csx": "x_terminated",
        "csx_terminated": "x_terminated",
        "halide_terminated": "x_terminated",
        "bx3_stoichiometric": "bx3_stoichiometric",
        "stoichiometric": "bx3_stoichiometric",
        "bx3": "bx3_stoichiometric",
    }
    if key not in aliases:
        raise ValueError(
            f"Unknown perovskite termination {termination!r}. Supported: {SUPPORTED_PEROVSKITE_TERMINATIONS}."
        )
    return aliases[key]


def build_perovskite_nanocube_mask(
    n_uc_cube: int | Sequence[int],
    *,
    pad_cells: int = 1,
    termination: str = "pb_terminated",
    a_ref_A: float = 5.865,
    block_size: Optional[int] = None,
) -> PerovskiteMaskResult:
    """Build a 1-bit ``BX3`` active mask for a finite ``{100}``-faceted cubic perovskite nanocube.

    Parameters
    ----------
    n_uc_cube:
        Number of ``B`` (``Pb``) planes along each edge (int or 3-tuple ``(Nx, Ny, Nz)``).
        For ``pb_terminated`` (Nestoklon 2021/2023 convention), ``n_uc_cube=3`` gives
        ``3x3x3 Pb + 54 X = 81`` active ``BX3`` sites (``2x2x2`` Cs cages, edge
        ``2 * a0 = 1.173 nm`` for ``CsPbBr3`` with exact ``Eg = 4.0885 eV``).
    pad_cells:
        Vacuum padding cells on each side (default ``1``; guarantees zero periodic
        wrap-around bonds across the box boundary for all terminations).
    termination:
        ``'pb_terminated'`` (``PbX2`` outer ``{100}`` planes), ``'x_terminated'``
        (complete ``BX6`` octahedra / ``CsX`` outer planes), or ``'bx3_stoichiometric'``
        (exact ``N_x * N_y * N_z`` stoichiometric ``BX3`` cells).
    a_ref_A:
        Cubic ``Pm-3m`` lattice constant in Angstrom (default ``5.865`` for ``CsPbBr3``).
    block_size:
        Optional macro-block size ``B`` (e.g. ``4``); rounds ``(nx, ny, nz)`` up to
        multiples of ``B`` for zero-overhead block-sparse stencil construction.
    """
    term = _normalize_perovskite_termination(termination)
    a_ref = float(a_ref_A)
    if not (math.isfinite(a_ref) and a_ref > 0.0):
        raise ValueError(f"a_ref_A must be finite and positive, got {a_ref_A!r}.")
    pad = int(pad_cells)
    if pad < 0:
        raise ValueError(f"pad_cells must be >= 0, got {pad_cells!r}.")
    if pad == 0 and term != "pb_terminated":
        raise ValueError(
            f"pad_cells >= 1 is required for vacuum isolation with termination={term!r}."
        )

    if isinstance(n_uc_cube, (int, np.integer)):
        cx = cy = cz = int(n_uc_cube)
    else:
        arr_c = tuple(int(v) for v in n_uc_cube)
        if len(arr_c) != 3:
            raise ValueError(f"n_uc_cube must be an int or 3-tuple, got {n_uc_cube!r}.")
        cx, cy, cz = arr_c
    if min(cx, cy, cz) < 1:
        raise ValueError(f"n_uc_cube entries must be >= 1, got {(cx, cy, cz)}.")

    nx = cx + 2 * pad
    ny = cy + 2 * pad
    nz = cz + 2 * pad
    if block_size is not None:
        bs = int(block_size)
        if bs < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size!r}.")
        nx = ((nx + bs - 1) // bs) * bs
        ny = ((ny + bs - 1) // bs) * bs
        nz = ((nz + bs - 1) // bs) * bs

    ox = max(pad, (nx - cx) // 2)
    oy = max(pad, (ny - cy) // 2)
    oz = max(pad, (nz - cz) // 2)
    # Keep x_terminated upper X plane strictly isolated from periodic wrap-around
    if ox + cx > nx - pad:
        ox = pad
    if oy + cy > ny - pad:
        oy = pad
    if oz + cz > nz - pad:
        oz = pad

    mask = np.zeros((nx, ny, nz, 4), dtype=bool)
    # B (Pb) sites at sub=0
    mask[ox : ox + cx, oy : oy + cy, oz : oz + cz, 0] = True

    if term == "pb_terminated":
        if cx > 1:
            mask[ox : ox + cx - 1, oy : oy + cy, oz : oz + cz, 1] = True
        if cy > 1:
            mask[ox : ox + cx, oy : oy + cy - 1, oz : oz + cz, 2] = True
        if cz > 1:
            mask[ox : ox + cx, oy : oy + cy, oz : oz + cz - 1, 3] = True
        n_spec_a = max(0, cx - 1) * max(0, cy - 1) * max(0, cz - 1)
    elif term == "x_terminated":
        mask[ox - 1 : ox + cx, oy : oy + cy, oz : oz + cz, 1] = True
        mask[ox : ox + cx, oy - 1 : oy + cy, oz : oz + cz, 2] = True
        mask[ox : ox + cx, oy : oy + cy, oz - 1 : oz + cz, 3] = True
        n_spec_a = (cx + 1) * (cy + 1) * (cz + 1)
    else:  # bx3_stoichiometric
        mask[ox : ox + cx, oy : oy + cy, oz : oz + cz, 1] = True
        mask[ox : ox + cx, oy : oy + cy, oz : oz + cz, 2] = True
        mask[ox : ox + cx, oy : oy + cy, oz : oz + cz, 3] = True
        n_spec_a = cx * cy * cz

    n_b = int(np.count_nonzero(mask[..., 0]))
    n_x = int(np.count_nonzero(mask[..., 1:]))
    n_bx3 = n_b + n_x
    site_bits = np.ascontiguousarray(np.packbits(mask.ravel(), bitorder="little"), dtype=np.uint8)
    n_cells = nx * ny * nz

    edge_uc = (cx - 1, cy - 1, cz - 1) if term == "pb_terminated" else (cx, cy, cz)
    edge_nm = tuple(round(float(e) * a_ref / 10.0, 4) for e in edge_uc)

    return PerovskiteMaskResult(
        repeat=(nx, ny, nz),
        grid_shape=(nx, ny, nz),
        lattice="perovskite_pm3m",
        a_ref_A=a_ref,
        site_bits=site_bits,
        n_cells=n_cells,
        n_active_B=n_b,
        n_active_X=n_x,
        n_active_bx3_atoms=n_bx3,
        n_spectator_a_sites=int(n_spec_a),
        n_total_abx3_atoms=n_bx3 + int(n_spec_a),
        box_equivalent_bx3_atoms=4 * n_cells,
        box_equivalent_abx3_atoms=5 * n_cells,
        geometry_kind="perovskite_nanocube",
        termination=term,
        metadata={
            "n_pb_edge": (cx, cy, cz),
            "cube_origin_cells": (ox, oy, oz),
            "pad_cells": pad,
            "edge_length_nm": edge_nm,
            "box_A": (nx * a_ref, ny * a_ref, nz * a_ref),
        },
    )


def build_perovskite_superlattice_mask(
    *,
    n_cubes_per_axis: int | Sequence[int] = 2,
    cube_n_pb: int = 6,
    gap_cells: int = 2,
    termination: str = "pb_terminated",
    neck_width_cells: int = 0,
    neck_prob: float = 1.0,
    polydispersity_sigma: float = 0.0,
    a_ref_A: float = 5.865,
    block_size: Optional[int] = None,
    seed: int = 42,
) -> PerovskiteMaskResult:
    """Build a memory-lean 1-bit 3D simple-cubic perovskite nanocube superlattice mask.

    Models ``{100}``-faceted ``CsPbBr3`` / ``CsPbI3`` / ``CsPbCl3`` nanocube
    superlattices (Rainò *Nature* 2018 / Cherniukh *Nature* 2021) with optional
    size polydispersity, inter-cube vacuum pores, and epitaxial ``{100}`` necks.
    Constructed slice-by-slice in ``O(1)`` RAM so ``288x288x288`` (119.4M ``ABX3``
    box-equivalent atoms) builds in seconds with ``11.9 MiB`` total mask memory.
    """
    term = _normalize_perovskite_termination(termination)
    a_ref = float(a_ref_A)
    if not (math.isfinite(a_ref) and a_ref > 0.0):
        raise ValueError(f"a_ref_A must be finite and positive, got {a_ref_A!r}.")
    if isinstance(n_cubes_per_axis, (int, np.integer)):
        mx = my = mz = int(n_cubes_per_axis)
    else:
        mc = tuple(int(v) for v in n_cubes_per_axis)
        if len(mc) != 3:
            raise ValueError(f"n_cubes_per_axis must be int or 3-tuple, got {n_cubes_per_axis!r}.")
        mx, my, mz = mc
    if min(mx, my, mz) < 1:
        raise ValueError(f"n_cubes_per_axis entries must be >= 1, got {(mx, my, mz)}.")

    c_pb = int(cube_n_pb)
    gap = int(gap_cells)
    n_w = int(neck_width_cells)
    p_neck = float(neck_prob)
    sigma = float(polydispersity_sigma)
    if c_pb < 1:
        raise ValueError(f"cube_n_pb must be >= 1, got {cube_n_pb!r}.")
    if gap < 0:
        raise ValueError(f"gap_cells must be >= 0, got {gap_cells!r}.")
    if term == "x_terminated" and gap < 2 and n_w == 0:
        raise ValueError("x_terminated superlattice without necks requires gap_cells >= 2 for vacuum separation.")
    if n_w < 0:
        raise ValueError(f"neck_width_cells must be >= 0, got {neck_width_cells!r}.")
    if not (0.0 <= p_neck <= 1.0):
        raise ValueError(f"neck_prob must lie in [0, 1], got {neck_prob!r}.")
    if not (math.isfinite(sigma) and sigma >= 0.0):
        raise ValueError(f"polydispersity_sigma must be >= 0, got {polydispersity_sigma!r}.")

    period = c_pb + gap
    if block_size is not None:
        bs = int(block_size)
        if bs < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size!r}.")
        if (mx * period) % bs != 0 or (my * period) % bs != 0 or (mz * period) % bs != 0:
            period = ((period + bs - 1) // bs) * bs

    nx, ny, nz = mx * period, my * period, mz * period
    n_cells = nx * ny * nz
    rng = np.random.default_rng(int(seed))

    max_pb = max(1, period - (2 if term == "x_terminated" else 1)) if gap > 0 else period
    if sigma > 0.0:
        raw_sizes = np.rint(c_pb * (1.0 + rng.normal(0.0, sigma, size=(mx, my, mz)))).astype(np.int32)
        cube_sizes = np.clip(raw_sizes, min(2, max_pb), max_pb)
    else:
        cube_sizes = np.full((mx, my, mz), min(c_pb, max_pb), dtype=np.int32)

    # Center each cube inside its period x period x period tile; when block_size is
    # given for pb_terminated/bx3_stoichiometric, snap start to a block boundary
    # (pure periodic translation) to maximize void-block skipping in VRAM!
    cube_starts = (period - cube_sizes) // 2
    if block_size is not None and term != "x_terminated":
        bs_align = int(block_size)
        if bs_align > 1:
            cube_starts = (cube_starts // bs_align) * bs_align
    cube_ends = cube_starts + cube_sizes  # exclusive upper bound in [0, period]

    if n_w > 0 and p_neck > 0.0:
        if p_neck >= 1.0:
            neck_x = np.ones((mx, my, mz), dtype=bool)
            neck_y = np.ones((mx, my, mz), dtype=bool)
            neck_z = np.ones((mx, my, mz), dtype=bool)
        else:
            neck_x = rng.random((mx, my, mz)) < p_neck
            neck_y = rng.random((mx, my, mz)) < p_neck
            neck_z = rng.random((mx, my, mz)) < p_neck
    else:
        neck_x = np.zeros((mx, my, mz), dtype=bool)
        neck_y = np.zeros((mx, my, mz), dtype=bool)
        neck_z = np.zeros((mx, my, mz), dtype=bool)

    has_necks = bool(n_w > 0 and (np.any(neck_x) or np.any(neck_y) or np.any(neck_z)))
    n_w_eff = min(n_w, period)
    nom_start = ((period - min(c_pb, max_pb)) // 2)
    if block_size is not None and term != "x_terminated" and int(block_size) > 1:
        nom_start = (nom_start // int(block_size)) * int(block_size)
    neck_lo = max(0, min(period - n_w_eff, nom_start + (min(c_pb, max_pb) - n_w_eff) // 2))
    neck_hi = neck_lo + n_w_eff

    # Precompute 1D tile-index and local-coordinate LUTs along x, y, z
    ix_arr = np.arange(nx, dtype=np.int32)
    iy_arr = np.arange(ny, dtype=np.int32)
    iz_arr = np.arange(nz, dtype=np.int32)
    tx_lut, lx_lut = ix_arr // period, ix_arr % period
    ty_lut, ly_lut = iy_arr // period, iy_arr % period
    tz_lut, lz_lut = iz_arr // period, iz_arr % period
    tx_m_lut = (tx_lut - 1) % mx
    ty_m_lut = (ty_lut - 1) % my
    tz_m_lut = (tz_lut - 1) % mz

    # Process slice-by-slice in x chunks (strictly even when < nx so every chunk starts byte-aligned!)
    slice_sites = ny * nz * 4
    chunk_x = max(2, (4_194_304 // max(1, slice_sites)) // 2 * 2)
    chunk_x = min(nx, chunk_x)
    if chunk_x < nx and (chunk_x & 1) != 0:
        chunk_x = max(2, chunk_x - 1)

    n_bytes = (n_cells * 4 + 7) // 8
    site_bits = np.empty(n_bytes, dtype=np.uint8)
    n_b_total = 0
    n_x_total = 0
    n_a_enclosed = 0

    def _eval_b_chunk(xs: int, xe: int) -> np.ndarray:
        tx = tx_lut[xs:xe, None, None]
        ty = ty_lut[None, :, None]
        tz = tz_lut[None, None, :]
        lx = lx_lut[xs:xe, None, None]
        ly = ly_lut[None, :, None]
        lz = lz_lut[None, None, :]
        cs = cube_starts[tx, ty, tz]
        ce = cube_ends[tx, ty, tz]
        b_mask = (lx >= cs) & (lx < ce) & (ly >= cs) & (ly < ce) & (lz >= cs) & (lz < ce)
        if has_necks:
            in_nyz = (ly >= neck_lo) & (ly < neck_hi) & (lz >= neck_lo) & (lz < neck_hi)
            in_nxz = (lx >= neck_lo) & (lx < neck_hi) & (lz >= neck_lo) & (lz < neck_hi)
            in_nxy = (lx >= neck_lo) & (lx < neck_hi) & (ly >= neck_lo) & (ly < neck_hi)
            open_x = np.where(lx >= ce, neck_x[tx, ty, tz], np.where(lx < cs, neck_x[tx_m_lut[xs:xe, None, None], ty, tz], False))
            open_y = np.where(ly >= ce, neck_y[tx, ty, tz], np.where(ly < cs, neck_y[tx, ty_m_lut[None, :, None], tz], False))
            open_z = np.where(lz >= ce, neck_z[tx, ty, tz], np.where(lz < cs, neck_z[tx, ty, tz_m_lut[None, None, :]], False))
            b_mask |= (open_x & in_nyz) | (open_y & in_nxz) | (open_z & in_nxy)
        return b_mask

    # Pre-evaluate B slice 0 for periodic wrap-around in x
    b_first = _eval_b_chunk(0, 1)[0]
    bit_cursor = 0

    for xs in range(0, nx, chunk_x):
        xe = min(nx, xs + chunk_x)
        c = xe - xs
        # Need B on [xs, xe] (with periodic wrap at xe == nx) to decide bridging/octahedral X_x!
        b_cur = _eval_b_chunk(xs, xe)
        b_next = b_first[None, :, :] if xe == nx else _eval_b_chunk(xe, xe + 1)
        b_xp = np.concatenate([b_cur[1:], b_next], axis=0) if c > 1 else b_next
        b_yp = np.roll(b_cur, shift=-1, axis=1)
        b_zp = np.roll(b_cur, shift=-1, axis=2)

        sl = np.empty((c, ny, nz, 4), dtype=bool)
        sl[..., 0] = b_cur
        if term == "pb_terminated":
            # Bridging X_alpha sits ONLY between two active B neighbors!
            sl[..., 1] = b_cur & b_xp
            sl[..., 2] = b_cur & b_yp
            sl[..., 3] = b_cur & b_zp
        elif term == "x_terminated":
            # Complete BX6 octahedra: X_alpha is active if EITHER adjacent B is active!
            sl[..., 1] = b_cur | b_xp
            sl[..., 2] = b_cur | b_yp
            sl[..., 3] = b_cur | b_zp
        else:  # bx3_stoichiometric
            sl[..., 1] = b_cur
            sl[..., 2] = b_cur
            sl[..., 3] = b_cur

        n_b_total += int(np.count_nonzero(sl[..., 0]))
        n_x_total += int(np.count_nonzero(sl[..., 1:]))
        # Exact enclosed Cs cages: all 8 corner B atoms active
        c_xy = b_cur & b_yp
        c_xy_xp = b_xp & np.roll(b_xp, shift=-1, axis=1)
        c_8 = c_xy & np.roll(c_xy, shift=-1, axis=2) & c_xy_xp & np.roll(c_xy_xp, shift=-1, axis=2)
        n_a_enclosed += int(np.count_nonzero(c_8))

        p_sl = np.packbits(sl.ravel(), bitorder="little")
        b_byte = bit_cursor >> 3
        site_bits[b_byte : b_byte + len(p_sl)] = p_sl
        bit_cursor += sl.size

    n_bx3 = n_b_total + n_x_total
    n_spec_a = n_b_total if term == "bx3_stoichiometric" else n_a_enclosed
    n_necks_open = int(np.count_nonzero(neck_x) + np.count_nonzero(neck_y) + np.count_nonzero(neck_z))
    n_necks_total = 3 * mx * my * mz

    return PerovskiteMaskResult(
        repeat=(nx, ny, nz),
        grid_shape=(nx, ny, nz),
        lattice="perovskite_pm3m",
        a_ref_A=a_ref,
        site_bits=site_bits,
        n_cells=n_cells,
        n_active_B=n_b_total,
        n_active_X=n_x_total,
        n_active_bx3_atoms=n_bx3,
        n_spectator_a_sites=int(n_spec_a),
        n_total_abx3_atoms=n_bx3 + int(n_spec_a),
        box_equivalent_bx3_atoms=4 * n_cells,
        box_equivalent_abx3_atoms=5 * n_cells,
        geometry_kind="perovskite_superlattice",
        termination=term,
        metadata={
            "n_cubes_grid": (mx, my, mz),
            "n_cubes_total": mx * my * mz,
            "period_cells": period,
            "cube_n_pb": c_pb,
            "gap_cells": period - c_pb,
            "polydispersity_sigma": sigma,
            "neck_width_cells": n_w,
            "neck_prob": p_neck,
            "n_necks_open": n_necks_open,
            "n_necks_total": n_necks_total,
            "cube_sizes_pb": cube_sizes,
            "box_A": (nx * a_ref, ny * a_ref, nz * a_ref),
        },
    )


__all__ = [
    "SITE_VACUUM",
    "SITE_CORE",
    "SITE_SHELL",
    "SITE_SURFACE",
    "SUPPORTED_LATTICES",
    "SUPPORTED_QD_SHAPES",
    "SUPPORTED_PEROVSKITE_TERMINATIONS",
    "QDMaskResult",
    "PerovskiteMaskResult",
    "atom_positions_slice_A",
    "atom_positions_A",
    "build_single_qd_mask",
    "build_qdsl_mask",
    "build_2d_qdsl_mask",
    "build_disordered_cqd_supercrystal_mask",
    "build_perovskite_nanocube_mask",
    "build_perovskite_superlattice_mask",
]
