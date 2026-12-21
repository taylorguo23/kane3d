"""Continuous 3D periodic heterostructure composition fields and exact Fourier coefficients.

Lengths are in nanometers (nm). The field ``field_x`` represents the local wall/barrier
material fraction ``x(r) in [0, 1]`` where ``x = 0`` is pure core (e.g. HgTe) and
``x = 1`` is pure wall/barrier (e.g. CdTe), sampled on cell-centered cubic voxels:
    c[j] = (j + 0.5) * (a_nm / N) - a_nm / 2,   j = 0, ..., N - 1.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.ndimage import label as _nd_label
from scipy.optimize import brentq

from kane3d.gpu_tb.qd_geometries_necked import (
    evaluate_epitaxial_bond_sdf_nm,
    resolve_epitaxial_qdsl_geometry,
)
from kane3d.schema.spec import GeometrySpec, normalize_neck_mode

_MORPHOLOGY_ALIASES: Dict[str, str] = {
    "200_cage": "200_cage",
    "cage": "200_cage",
    "100_cage": "200_cage",
    "triple_neck": "triple_neck",
    "waveguide": "triple_neck",
    "sc_necked": "sc_necked",
    "110_edge": "110_edge",
    "110_cage": "110_edge",
    "111_corner": "111_corner",
    "111_cage": "111_corner",
    "cdte_antidot": "cdte_antidot",
    "antidot": "cdte_antidot",
    "1d_qw": "1d_qw",
    "qw": "1d_qw",
    "spherical_qd": "spherical_qd",
    "tetrahedral_qd": "tetrahedral_qd",
    "square_2d": "square_2d",
    "honeycomb_2d": "honeycomb_2d",
}

SUPPORTED_MORPHOLOGIES = (
    "200_cage",
    "triple_neck",
    "sc_necked",
    "110_edge",
    "111_corner",
    "cdte_antidot",
    "1d_qw",
    "spherical_qd",
    "tetrahedral_qd",
    "square_2d",
    "honeycomb_2d",
)


@dataclass
class CompositionField:
    """3D periodic composition field x(r) in [0, 1] with exact metadata."""

    field_x: np.ndarray
    a_nm: float
    morphology: str
    xbar: float
    w_inter_nm: float
    lam: float
    diagnostics: Dict[str, Any]


def _validate_positive(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Geometry parameter '{name}' must be finite and > 0, got {val}.")
    return fval


def _validate_range(val: float, name: str, lo: float, hi: float) -> float:
    fval = float(val)
    if not math.isfinite(fval) or fval < lo or fval > hi:
        raise ValueError(f"Geometry parameter '{name}' must lie in [{lo}, {hi}], got {val}.")
    return fval


def _canonical_morphology(name: str) -> str:
    key = str(name).strip().lower()
    if key not in _MORPHOLOGY_ALIASES:
        raise ValueError(
            f"Unsupported morphology '{name}'. Supported: {', '.join(SUPPORTED_MORPHOLOGIES)}."
        )
    return _MORPHOLOGY_ALIASES[key]


def _voxel_fraction_1d(coords: np.ndarray, half_width: float, h: float) -> np.ndarray:
    """Exact 1D voxel-averaged indicator of [-half_width, +half_width] on cell centers."""
    return np.clip(
        (np.minimum(coords + 0.5 * h, half_width) - np.maximum(coords - 0.5 * h, -half_width)) / h,
        0.0,
        1.0,
    )


def _periodic_network_is_connected(chi_arr: np.ndarray, topo_name: str) -> bool:
    """Verify actual 26-neighbor periodic core connectivity (chi < 0.5) across nearest neighbors."""
    n_g = int(chi_arr.shape[0])
    occ = np.asarray(chi_arr < 0.5, dtype=bool)
    if not np.any(occ):
        return False
    is_2d = topo_name in ("square_2d", "honeycomb_2d")
    tiles = (2, 2, 1) if is_2d else (2, 2, 2)
    tiled = np.tile(occ, tiles)
    lbl, _ = _nd_label(tiled, structure=np.ones((3, 3, 3), dtype=np.int8))

    def _nearest_core_label(fx: float, fy: float, fz: float, tx: int = 0, ty: int = 0, tz: int = 0) -> int:
        ix = int(np.clip(round((fx + tx) * n_g - 0.5), 0, tiled.shape[0] - 1))
        iy = int(np.clip(round((fy + ty) * n_g - 0.5), 0, tiled.shape[1] - 1))
        iz = int(np.clip(round((fz + tz) * n_g - 0.5), 0, tiled.shape[2] - 1))
        if lbl[ix, iy, iz] > 0:
            return int(lbl[ix, iy, iz])
        # Check immediate 3x3x3 neighborhood around center for even grid_n where center sits on a vertex
        x0, x1 = max(0, ix - 1), min(tiled.shape[0], ix + 2)
        y0, y1 = max(0, iy - 1), min(tiled.shape[1], iy + 2)
        z0, z1 = max(0, iz - 1), min(tiled.shape[2], iz + 2)
        sub = lbl[x0:x1, y0:y1, z0:z1]
        nz_vals = sub[sub > 0]
        return int(nz_vals[0]) if nz_vals.size > 0 else 0

    l0 = _nearest_core_label(0.5, 0.5, 0.5, 0, 0, 0)
    if l0 <= 0:
        return False
    if topo_name == "sc_necked":
        targets = ((0.5, 0.5, 0.5, 1, 0, 0), (0.5, 0.5, 0.5, 0, 1, 0), (0.5, 0.5, 0.5, 0, 0, 1))
    elif topo_name == "square_2d":
        targets = ((0.5, 0.5, 0.5, 1, 0, 0), (0.5, 0.5, 0.5, 0, 1, 0))
    elif topo_name == "110_edge":
        targets = (
            (0.5, 0.0, 0.0, 0, 1, 1),
            (0.0, 0.5, 0.0, 1, 0, 1),
            (0.0, 0.0, 0.5, 1, 1, 0),
            (0.5, 0.5, 0.5, 1, 0, 0),
            (0.5, 0.5, 0.5, 0, 1, 0),
            (0.5, 0.5, 0.5, 0, 0, 1),
        )
    elif topo_name == "honeycomb_2d":
        targets = (
            (0.5, 5.0 / 6.0, 0.5, 0, 0, 0),
            (0.0, 0.0, 0.5, 1, 1, 0),
            (0.0, 1.0 / 3.0, 0.5, 1, 0, 0),
            (0.5, 0.5, 0.5, 1, 0, 0),
            (0.5, 0.5, 0.5, 0, 1, 0),
        )
    else:
        return False
    return all(_nearest_core_label(*t_args) == l0 for t_args in targets)


def _apply_periodic_gaussian(
    chi: np.ndarray,
    h: float | tuple[float, float, float],
    w_inter_nm: float,
) -> np.ndarray:
    """Apply separable normalized periodic Gaussian smoothing (matches tb_continuum_geometry)."""
    if w_inter_nm <= 0.0:
        return chi
    N = chi.shape[0]
    hx, hy, hz = (h, h, h) if isinstance(h, (int, float)) else (float(h[0]), float(h[1]), float(h[2]))
    idx = np.minimum(np.arange(N), N - np.arange(N))

    def _axis_ft(step_nm: float) -> np.ndarray:
        dist = idx * step_nm
        kern = np.exp(-0.5 * (dist / w_inter_nm) ** 2)
        kern /= kern.sum()
        return np.fft.fft(kern)

    ft_x = _axis_ft(hx)
    ft_y = ft_x if abs(hy - hx) <= 1e-15 else _axis_ft(hy)
    ft_z = ft_x if abs(hz - hx) <= 1e-15 else _axis_ft(hz)
    smoothed = np.fft.ifftn(
        np.fft.fftn(chi) * ft_x[:, None, None] * ft_y[None, :, None] * ft_z[None, None, :]
    ).real
    return np.clip(smoothed, 0.0, 1.0)


def generate_composition_field(
    spec: GeometrySpec,
    *,
    neck_mode: Optional[str] = None,
) -> CompositionField:
    """Generate a 3D cell-centered composition field matching GeometrySpec.

    Supports the 5 periodic 3D morphologies of TB_GUI v8.6 (``200_cage``, ``triple_neck``,
    ``110_edge``, ``111_corner``, ``cdte_antidot``), plus ``1d_qw``, ``spherical_qd``,
    non-centrosymmetric ``<111>`` ``tetrahedral_qd``, and epitaxial QDSL topologies
    (``sc_necked``, ``square_2d``, ``honeycomb_2d``).
    """
    morph = _canonical_morphology(spec.morphology)
    eff_neck_mode = normalize_neck_mode(spec.neck_mode if neck_mode is None else neck_mode)
    a = _validate_positive(spec.a_nm, "a_nm")
    xb = _validate_range(spec.xbar, "xbar", 0.0, 1.0)
    lam = _validate_range(spec.lam, "lam", 0.0, 1.0)
    w_inter = float(spec.w_inter_nm)
    if not math.isfinite(w_inter) or w_inter < 0.0:
        raise ValueError(f"w_inter_nm must be finite and >= 0, got {spec.w_inter_nm}.")
    N = int(spec.grid_n)
    if N < 3:
        raise ValueError(f"grid_n must be an integer >= 3, got {spec.grid_n}.")

    h = a / N
    Lx_nm = a
    Ly_nm = (math.sqrt(3.0) * a) if morph == "honeycomb_2d" else a
    Lz_nm = a
    hx, hy, hz = Lx_nm / N, Ly_nm / N, Lz_nm / N
    c = (np.arange(N, dtype=np.float64) + 0.5) * h - 0.5 * a
    cy = (np.arange(N, dtype=np.float64) + 0.5) * hy - 0.5 * Ly_nm
    X, Y, Z = np.meshgrid(c, cy, c, indexing="ij")

    ramp_shift: Optional[float] = None
    nominal: Dict[str, Any] = {
        "a_nm": a,
        "neck_mode": eff_neck_mode,
        "cell_lengths_nm": (Lx_nm, Ly_nm, Lz_nm),
        "voxel_spacings_nm": (hx, hy, hz),
    }
    xbar_target = xb
    neck_diag = None
    is_necked_epitaxial_branch = False

    if morph == "1d_qw":
        if spec.qw_well_nm is not None:
            d_well = _validate_range(spec.qw_well_nm, "qw_well_nm", 0.0, a)
            xbar_target = 1.0 - d_well / a
        else:
            d_well = a * (1.0 - xb)
            xbar_target = xb
        fz = _voxel_fraction_1d(c, 0.5 * d_well, h)
        chi_z = 1.0 - fz
        chi = np.broadcast_to(chi_z[None, None, :], (N, N, N)).copy()
        nominal.update(
            qw_well_nm=d_well,
            barrier_nm=a - d_well,
        )
    elif morph == "spherical_qd":
        r_grid = np.sqrt(X * X + Y * Y + Z * Z)
        if spec.qd_radius_nm is not None:
            R = _validate_range(spec.qd_radius_nm, "qd_radius_nm", 0.0, 0.5 * math.sqrt(3.0) * a)
            if R <= 0.0:
                chi = np.ones((N, N, N), dtype=np.float64)
                xbar_target = 1.0
            elif R <= 0.5 * a:
                vol_frac = (4.0 / 3.0) * math.pi * (R / a) ** 3
                xbar_target = float(np.clip(1.0 - vol_frac, 0.0, 1.0))
                phi = R - r_grid
                ramp_shift = float(
                    brentq(
                        lambda s: (1.0 - np.clip(0.5 + (phi - s) / h, 0.0, 1.0)).mean() - xbar_target,
                        -a,
                        a,
                        xtol=1e-15,
                    )
                )
                chi = 1.0 - np.clip(0.5 + (phi - ramp_shift) / h, 0.0, 1.0)
            else:
                phi = R - r_grid
                chi = 1.0 - np.clip(0.5 + phi / h, 0.0, 1.0)
                xbar_target = float(chi.mean())
        else:
            if xb <= 1e-12:
                R = 0.5 * math.sqrt(3.0) * a
                chi = np.zeros((N, N, N), dtype=np.float64)
            elif xb >= 1.0 - 1e-12:
                R = 0.0
                chi = np.ones((N, N, N), dtype=np.float64)
            else:
                R = a * (3.0 * (1.0 - xb) / (4.0 * math.pi)) ** (1.0 / 3.0)
                phi = R - r_grid
                ramp_shift = float(
                    brentq(
                        lambda s: (1.0 - np.clip(0.5 + (phi - s) / h, 0.0, 1.0)).mean() - xb,
                        -math.sqrt(3.0) * a,
                        math.sqrt(3.0) * a,
                        xtol=1e-15,
                    )
                )
                chi = 1.0 - np.clip(0.5 + (phi - ramp_shift) / h, 0.0, 1.0)
        nominal.update(qd_radius_nm=float(R), diameter_nm=float(2.0 * R))
    elif morph == "tetrahedral_qd":
        # Non-centrosymmetric <111> regular tetrahedron bounded by 4 {111} planes:
        #   x + y + z <= R,  x - y - z <= R,  -x + y - z <= R,  -x - y + z <= R.
        # Outward perpendicular distance from boundary is (max_plane - R) / sqrt(3).
        inv_s3 = 1.0 / math.sqrt(3.0)
        max_plane = np.maximum.reduce(
            [X + Y + Z, X - Y - Z, -X + Y - Z, -X - Y + Z]
        )
        if spec.qd_radius_nm is not None:
            R = _validate_range(spec.qd_radius_nm, "qd_radius_nm", 0.0, 1.5 * a)
            if R <= 0.0:
                chi = np.ones((N, N, N), dtype=np.float64)
                xbar_target = 1.0
            else:
                phi = (R - max_plane) * inv_s3
                if R <= 0.5 * a:
                    # Exact volume of regular tetrahedron inscribed in [-R, R]^3 is (8/3) R^3
                    vol_frac = (8.0 / 3.0) * (R / a) ** 3
                    xbar_target = float(np.clip(1.0 - vol_frac, 0.0, 1.0))
                    ramp_shift = float(
                        brentq(
                            lambda s: (1.0 - np.clip(0.5 + (phi - s) / h, 0.0, 1.0)).mean() - xbar_target,
                            -a,
                            a,
                            xtol=1e-15,
                        )
                    )
                    chi = 1.0 - np.clip(0.5 + (phi - ramp_shift) / h, 0.0, 1.0)
                else:
                    chi = 1.0 - np.clip(0.5 + phi / h, 0.0, 1.0)
                    xbar_target = float(chi.mean())
        else:
            if xb <= 1e-12:
                R = 1.5 * a
                chi = np.zeros((N, N, N), dtype=np.float64)
            elif xb >= 1.0 - 1e-12:
                R = 0.0
                chi = np.ones((N, N, N), dtype=np.float64)
            else:
                # Solve directly for R in [0, 1.5*a] so cell-averaged wall fraction == xb
                R = float(
                    brentq(
                        lambda r_val: (
                            1.0 - np.clip(0.5 + ((r_val - max_plane) * inv_s3) / h, 0.0, 1.0)
                        ).mean()
                        - xb,
                        -h * math.sqrt(3.0),
                        1.5 * a + h * math.sqrt(3.0),
                        xtol=1e-15,
                    )
                )
                phi = (R - max_plane) * inv_s3
                chi = 1.0 - np.clip(0.5 + phi / h, 0.0, 1.0)
                ramp_shift = 0.0
        nominal.update(
            qd_radius_nm=float(R),
            edge_length_nm=float(2.0 * math.sqrt(2.0) * R),
            centrosymmetric=False,
        )
    elif morph in ("sc_necked", "square_2d", "honeycomb_2d") or (
        morph in ("triple_neck", "110_edge") and eff_neck_mode != "legacy_cylinder"
    ):
        is_necked_epitaxial_branch = eff_neck_mode != "legacy_cylinder"
        eta_val = _validate_range(spec.eta, "eta", 1e-10, 1.0)
        if morph == "triple_neck" and xb > 3.0 * eta_val * eta_val - 2.0 * eta_val ** 3 + 1e-14:
            raise ValueError(
                f"triple_neck requires xbar <= 3*eta^2 - 2*eta^3 ({3*eta_val**2 - 2*eta_val**3:.6f}), got {xb}."
            )
        topo = "sc_necked" if morph == "triple_neck" else morph
        is_2d_topo = topo in ("square_2d", "honeycomb_2d")
        n_uc_est = max(2, int(round(a / 0.64615)))
        a0_eff_A = 10.0 * a / float(n_uc_est)
        if topo == "honeycomb_2d":
            pitch_factor = math.sqrt(3.0)
        elif topo == "110_edge":
            pitch_factor = math.sqrt(2.0)
        else:
            pitch_factor = 1.0
        d_nn_est = a / pitch_factor
        min_2d_z_clear_nm = max(0.15, h, 0.5 * h + 2.0 * w_inter)
        if is_necked_epitaxial_branch:
            nominal["origin_convention"] = "cell_centered"
            if topo == "110_edge":
                nominal["dot_centers_box_frac"] = (
                    (0.5, 0.5, 0.5),
                    (0.5, 0.0, 0.0),
                    (0.0, 0.5, 0.0),
                    (0.0, 0.0, 0.5),
                )
            elif topo == "honeycomb_2d":
                # 4-dot orthorhombic honeycomb supercell (Lx = a, Ly = sqrt(3)*a, Lz = a)
                # generated by hexagonal Bravais vectors L1 = (a, 0), L2 = (a/2, sqrt(3)*a/2):
                # A0=(0.5, 0.5), B0=(0.5, 5/6), A1=(0.0, 0.0), B1=(0.0, 1/3).
                # Every nearest-neighbor A-B bond has exact Euclidean length a / sqrt(3).
                nominal["dot_centers_box_frac"] = (
                    (0.5, 0.5, 0.5),
                    (0.5, 5.0 / 6.0, 0.5),
                    (0.0, 0.0, 0.5),
                    (0.0, 1.0 / 3.0, 0.5),
                )
            else:
                nominal["dot_centers_box_frac"] = ((0.5, 0.5, 0.5),)

        def _resolve_field_diag(r_core_nm: float, t_shell_nm: float, d_neck_nm: float):
            if is_2d_topo and eff_neck_mode != "legacy_cylinder":
                raw_d = resolve_epitaxial_qdsl_geometry(
                    topology="sc_necked",
                    core_diameter_nm=2.0 * r_core_nm,
                    shell_thickness_nm=t_shell_nm,
                    neck_diameter_nm=d_neck_nm,
                    a0_A=a0_eff_A / pitch_factor,
                    n_uc=n_uc_est,
                    max_n_uc=None,
                    neck_mode=eff_neck_mode,
                    max_meniscus_gap_uc=1.0 * pitch_factor,
                )
                return replace(
                    raw_d,
                    topology=topo,
                    a0_A=a0_eff_A,
                    a0_nm=0.1 * a0_eff_A,
                    pitch_factor=pitch_factor,
                    pitch_nm=a,
                    coordination_number=3 if topo == "honeycomb_2d" else 4,
                    is_2d=True,
                )
            return resolve_epitaxial_qdsl_geometry(
                topology=topo,
                core_diameter_nm=2.0 * r_core_nm,
                shell_thickness_nm=t_shell_nm,
                neck_diameter_nm=d_neck_nm,
                a0_A=a0_eff_A,
                n_uc=n_uc_est,
                max_n_uc=None,
                neck_mode=eff_neck_mode,
            )

        def _eval_field_sdf(X_g: np.ndarray, Y_g: np.ndarray, Z_g: np.ndarray, r_core_nm: float, diag_obj) -> np.ndarray:
            if diag_obj.topology == "110_edge":
                d_acc = np.full(X_g.shape, np.inf, dtype=np.float64)
                for fx, fy, fz in (
                    (0.0, 0.0, 0.0),
                    (0.0, 0.5, 0.5),
                    (0.5, 0.0, 0.5),
                    (0.5, 0.5, 0.0),
                ):
                    sx = np.mod(X_g - fx * a + 0.5 * a, a) - 0.5 * a
                    sy = np.mod(Y_g - fy * a + 0.5 * a, a) - 0.5 * a
                    sz = np.mod(Z_g - fz * a + 0.5 * a, a) - 0.5 * a
                    d_acc = np.minimum(
                        d_acc,
                        evaluate_epitaxial_bond_sdf_nm(sx, sy, sz, r_dot_nm=r_core_nm, diag=diag_obj),
                    )
                return d_acc
            if diag_obj.topology == "honeycomb_2d":
                # Complete 4-dot orthorhombic honeycomb basis on [-Lx/2, +Lx/2) x [-Ly/2, +Ly/2)
                # with Lx = a, Ly = sqrt(3)*a: A-sublattice centers at fractional (0, 0) and (0.5, 0.5),
                # wrapped modulo (Lx, Ly) and summed over exact orthorhombic Bravais translations
                # (kx * Lx, ky * Ly) in Lambda_hex (strictly kz = 0) so every nearest-neighbor
                # separation is identically a / sqrt(3) with zero unintended periodic dot overlap.
                d_acc = np.full(X_g.shape, np.inf, dtype=np.float64)
                for fx, fy in ((0.0, 0.0), (0.5, 0.5)):
                    ux = np.mod(X_g - fx * Lx_nm + 0.5 * Lx_nm, Lx_nm) - 0.5 * Lx_nm
                    uy = np.mod(Y_g - fy * Ly_nm + 0.5 * Ly_nm, Ly_nm) - 0.5 * Ly_nm
                    for kx in (-1.0, 0.0, 1.0):
                        sx = ux - kx * Lx_nm
                        for ky in (-1.0, 0.0, 1.0):
                            sy = uy - ky * Ly_nm
                            d_acc = np.minimum(
                                d_acc,
                                evaluate_epitaxial_bond_sdf_nm(sx, sy, Z_g, r_dot_nm=r_core_nm, diag=diag_obj),
                            )
                return d_acc
            if diag_obj.topology == "square_2d":
                d_acc = np.full(X_g.shape, np.inf, dtype=np.float64)
                for kx in (-1.0, 0.0, 1.0):
                    sx = X_g - kx * a
                    for ky in (-1.0, 0.0, 1.0):
                        sy = Y_g - ky * a
                        d_acc = np.minimum(
                            d_acc,
                            evaluate_epitaxial_bond_sdf_nm(sx, sy, Z_g, r_dot_nm=r_core_nm, diag=diag_obj),
                        )
                return d_acc
            return evaluate_epitaxial_bond_sdf_nm(X_g, Y_g, Z_g, r_dot_nm=r_core_nm, diag=diag_obj)

        if spec.qd_radius_nm is not None:
            R_dot = _validate_range(spec.qd_radius_nm, "qd_radius_nm", 0.0, 0.5 * math.sqrt(3.0) * a)
            if R_dot <= 0.0:
                chi = np.ones((N, N, N), dtype=np.float64)
                xbar_target = 1.0
                d_neck = 0.0
            else:
                d_neck = 0.0 if eta_val >= 1.0 - 1e-12 else min((1.0 - eta_val) * (2.0 * R_dot), (2.0 * R_dot) * 0.95)
                t_sh = max(0.0, float(spec.shell_thickness_nm)) if spec.shell_thickness_nm is not None else 0.0
                if is_2d_topo and eff_neck_mode != "legacy_cylinder":
                    if 0.5 * a - (R_dot + t_sh) < min_2d_z_clear_nm - 1e-12:
                        raise ValueError(
                            f"2D continuum morphology {morph!r} with qd_radius_nm={R_dot} "
                            f"(shell_thickness_nm={t_sh}) violates out-of-plane z-vacuum clearance "
                            f"(>= {min_2d_z_clear_nm:.4f} nm) inside domain a_nm={a}."
                        )
                neck_diag = _resolve_field_diag(R_dot, t_sh, d_neck)
                sdf_nm = _eval_field_sdf(X, Y, Z, R_dot, neck_diag)
                phi = -sdf_nm
                chi = 1.0 - np.clip(0.5 + phi / h, 0.0, 1.0)
                xbar_target = float(chi.mean())
            nominal.update(
                qd_radius_nm=float(R_dot),
                diameter_nm=float(2.0 * R_dot),
                d_neck_nm=float(d_neck),
            )
        elif xb <= 1e-12:
            if is_2d_topo and eff_neck_mode != "legacy_cylinder":
                raise ValueError(
                    f"2D continuum morphology {morph!r} cannot satisfy xbar={xb} without "
                    "eliminating out-of-plane z-vacuum isolation."
                )
            chi = np.zeros((N, N, N), dtype=np.float64)
            nominal.update(L_cav_nm=a, b_wall_nm=0.0, d_neck_nm=0.0)
        elif xb >= 1.0 - 1e-12:
            chi = np.ones((N, N, N), dtype=np.float64)
            nominal.update(L_cav_nm=0.0, b_wall_nm=a, d_neck_nm=0.0)
        else:
            t_sh = max(0.0, float(spec.shell_thickness_nm)) if spec.shell_thickness_nm is not None else 0.0
            if is_2d_topo and eff_neck_mode != "legacy_cylinder":
                r_max_solve = 0.5 * a - min_2d_z_clear_nm - t_sh
                if r_max_solve <= 1e-4:
                    raise ValueError(
                        f"2D continuum domain a_nm={a} (grid_n={N}) is too small to preserve "
                        f"out-of-plane z-vacuum clearance (>= {min_2d_z_clear_nm:.4f} nm)."
                    )
            elif topo == "110_edge":
                r_max_solve = 0.5 * a + 2.0 * h
            else:
                r_max_solve = 0.5 * math.sqrt(3.0) * a + 2.0 * h

            def _eval_radius_state(r_cand: float):
                dn_cand = (
                    0.0
                    if eta_val >= 1.0 - 1e-12
                    else min((1.0 - eta_val) * (2.0 * r_cand), (2.0 * r_cand) * 0.95)
                )
                dg_cand = _resolve_field_diag(r_cand, t_sh, dn_cand)
                sdf_cand = _eval_field_sdf(X, Y, Z, r_cand, dg_cand)
                chi_cand = 1.0 - np.clip(0.5 + (-sdf_cand) / h, 0.0, 1.0)
                return float(chi_cand.mean()), chi_cand, dg_cand, dn_cand, sdf_cand

            r_min_solve = 1e-5
            mx_at_rmin = _eval_radius_state(r_min_solve)[0]
            mx_at_rmax = _eval_radius_state(r_max_solve)[0]
            if xb > mx_at_rmin + 1e-9:
                raise ValueError(
                    f"Target composition xbar={xb} is unreachable on grid_n={N} for {morph!r} "
                    f"(maximum achievable positive-radius xbar={mx_at_rmin:.6f}); increase grid_n or use xbar=1.0."
                )
            elif xb < mx_at_rmax - 1e-9:
                if is_2d_topo and eff_neck_mode != "legacy_cylinder":
                    raise ValueError(
                        f"2D continuum morphology {morph!r} with xbar={xb} at a_nm={a} cannot be "
                        f"satisfied without breaching periodic z-boundary isolation (minimum "
                        f"z-isolated xbar={mx_at_rmax:.4f} at max R={r_max_solve:.4f} nm)."
                    )
                raise ValueError(
                    f"Target composition xbar={xb} is unreachable on grid_n={N} for {morph!r} "
                    f"(minimum achievable xbar={mx_at_rmax:.6f})."
                )
            else:
                # Solve directly for R_dot with ramp_shift = 0.0 so the resolved bridge geometry
                # and returned diagnostics describe the exact final unshifted SDF.
                has_meniscus_jump = bool(eta_val < 1.0 - 1e-12 and eff_neck_mode != "legacy_cylinder")
                bracket_lo, bracket_hi = r_min_solve, r_max_solve
                if has_meniscus_jump:
                    r_probe = max(1e-4, 0.25 * d_nn_est)
                    probe_dg = _resolve_field_diag(r_probe, t_sh, 0.1 * r_probe)
                    r_on = 0.5 * (float(probe_dg.d_nn_nm) - float(probe_dg.max_meniscus_gap_nm)) - t_sh
                    eps_r = 1e-7
                    if (r_min_solve + eps_r) < r_on < (r_max_solve - eps_r):
                        mx_unbridged_min = _eval_radius_state(r_on - eps_r)[0]
                        mx_bridged_max = _eval_radius_state(r_on + eps_r)[0]
                        if xb >= mx_unbridged_min - 1e-12:
                            bracket_lo, bracket_hi = r_min_solve, r_on - eps_r
                        elif xb <= mx_bridged_max + 1e-12:
                            bracket_lo, bracket_hi = r_on + eps_r, r_max_solve
                        else:
                            raise ValueError(
                                f"Incompatible composition target xbar={xb} for {morph!r} at a_nm={a}, "
                                f"eta={eta_val}, neck_mode={eff_neck_mode!r}: target lies inside the "
                                f"meniscus-nucleation discontinuity (bridged xbar <= {mx_bridged_max:.4f}, "
                                f"unbridged xbar >= {mx_unbridged_min:.4f})."
                            )
                f_lo = _eval_radius_state(bracket_lo)[0] - xb
                f_hi = _eval_radius_state(bracket_hi)[0] - xb
                if abs(f_lo) <= 1e-12:
                    R_dot = bracket_lo
                elif abs(f_hi) <= 1e-12:
                    R_dot = bracket_hi
                else:
                    R_dot = float(
                        brentq(
                            lambda r_c: _eval_radius_state(r_c)[0] - xb,
                            bracket_lo,
                            bracket_hi,
                            xtol=1e-13,
                        )
                    )

            ramp_shift = 0.0
            _, chi, neck_diag, d_neck, sdf_nm = _eval_radius_state(R_dot)
            if is_2d_topo and eff_neck_mode != "legacy_cylinder":
                z_top_sdf = _eval_field_sdf(
                    X[:, :, :1],
                    Y[:, :, :1],
                    np.full_like(X[:, :, :1], 0.5 * a),
                    R_dot,
                    neck_diag,
                )
                eff_z_clear_nm = float(np.min(z_top_sdf))
                if eff_z_clear_nm < min_2d_z_clear_nm - 1e-12:
                    raise ValueError(
                        f"2D continuum morphology {morph!r} with xbar={xb} at a_nm={a} reduces "
                        f"z-boundary clearance to {eff_z_clear_nm:.4f} nm (< {min_2d_z_clear_nm:.4f} nm) "
                        "and connects across the periodic z boundary."
                    )
            if eff_neck_mode != "legacy_cylinder":
                chi_connected = _periodic_network_is_connected(chi, topo)
                if chi_connected != bool(neck_diag.neck_bridged):
                    raise ValueError(
                        f"Continuum grid_n={N} (h={h:.4f} nm) is too coarse to faithfully resolve "
                        f"the epitaxial {'neck throat' if neck_diag.neck_bridged else 'inter-dot separation gap'} "
                        f"for {morph!r} at xbar={xb}."
                    )
            nominal.update(
                qd_radius_nm=float(R_dot),
                L_cav_nm=float(2.0 * R_dot),
                b_wall_nm=float(max(0.0, a - 2.0 * R_dot)),
                d_neck_nm=float(d_neck),
            )
    else:
        # Exact parity with TB_GUI v8.6 tb_continuum_geometry.py
        if morph == "cdte_antidot" and xb > math.pi / 6.0 + 1e-14:
            raise ValueError(
                f"cdte_antidot requires non-overlapping spheres xbar <= pi/6 ({math.pi/6:.6f}), got {xb}."
            )
        eta = _validate_range(spec.eta, "eta", 1e-10, 1.0) if morph == "triple_neck" else 1.0
        if morph == "triple_neck" and xb > 3.0 * eta * eta - 2.0 * eta ** 3 + 1e-14:
            raise ValueError(
                f"triple_neck requires xbar <= 3*eta^2 - 2*eta^3 ({3*eta**2 - 2*eta**3:.6f}), got {xb}."
            )

        if xb <= 1e-12:
            chi = np.zeros((N, N, N), dtype=np.float64)
            nominal.update(L_cav_nm=a, b_wall_nm=0.0, d_neck_nm=0.0)
        elif xb >= 1.0 - 1e-12:
            chi = np.ones((N, N, N), dtype=np.float64)
            nominal.update(L_cav_nm=0.0, b_wall_nm=a, d_neck_nm=0.0)
        elif morph == "cdte_antidot":
            R_dot = a * (3.0 * xb / (4.0 * math.pi)) ** (1.0 / 3.0)
            distance = np.sqrt(
                (0.5 * a - np.abs(X)) ** 2
                + (0.5 * a - np.abs(Y)) ** 2
                + (0.5 * a - np.abs(Z)) ** 2
            )
            phi = R_dot - distance
            ramp_shift = float(
                brentq(lambda s: np.clip(0.5 + (phi - s) / h, 0.0, 1.0).mean() - xb, -a, a, xtol=1e-15)
            )
            chi = np.clip(0.5 + (phi - ramp_shift) / h, 0.0, 1.0)
            nominal.update(R_dot_nm=R_dot, diameter_nm=2.0 * R_dot, d_neck_nm=a - 2.0 * R_dot)
        elif morph in ("110_edge", "111_corner"):
            if morph == "110_edge":
                W = np.maximum.reduce([np.abs(X) + np.abs(Y), np.abs(Y) + np.abs(Z), np.abs(Z) + np.abs(X)]) / math.sqrt(2.0)
                upper = math.sqrt(2.0) * a
                if xb <= 0.75:
                    s_val = brentq(lambda q: 6.0 * q * q * (1.0 - q) - xb, 0.0, 0.5, xtol=1e-15)
                    d_val = 1.0 - s_val
                else:
                    d_val = ((1.0 - xb) / 2.0) ** (1.0 / 3.0)
                    s_val = 1.0 - d_val
                D_110 = d_val * a
                nominal.update(
                    D_110_nm=D_110,
                    L_cav_nm=math.sqrt(2.0) * D_110,
                    b_wall_nm=math.sqrt(2.0) * s_val * a,
                    d_neck_nm=max(0.0, 2.0 * D_110 - a),
                )
            else:
                W = (np.abs(X) + np.abs(Y) + np.abs(Z)) / math.sqrt(3.0)
                upper = math.sqrt(3.0) * a
                def _vol_111(d_q: float) -> float:
                    return (4.0 / 3.0) * (
                        max(0.0, 1.5 - d_q) ** 3
                        - 3.0 * max(0.0, 1.0 - d_q) ** 3
                        + 3.0 * max(0.0, 0.5 - d_q) ** 3
                    )
                d_val = brentq(lambda q: _vol_111(q) - xb, 0.0, 1.5, xtol=1e-15)
                D_111 = d_val * a
                nominal.update(
                    D_111_nm=D_111,
                    L_cav_nm=2.0 * D_111 / math.sqrt(3.0),
                    b_wall_nm=math.sqrt(3.0) * a - 2.0 * D_111 / math.sqrt(3.0),
                    d_neck_nm=min(a, math.sqrt(2.0) * max(0.0, D_111 - 0.5 * a)),
                )
            ramp_shift = float(
                brentq(lambda q: (1.0 - np.clip(0.5 + (q - W) / h, 0.0, 1.0)).mean() - xb, 0.0, upper, xtol=1e-15)
            )
            chi = 1.0 - np.clip(0.5 + (ramp_shift - W) / h, 0.0, 1.0)
        else:
            # 200_cage or legacy_cylinder triple_neck
            if morph == "triple_neck" and eta < 1.0:
                delta = brentq(
                    lambda q: 8.0 * q ** 3 - 12.0 * q * q + 6.0 * eta * (2.0 - eta) * q - xb,
                    0.0,
                    0.5 * eta,
                    xtol=1e-15,
                )
                L_cav = a * (1.0 - 2.0 * delta)
                b_wall = 2.0 * a * delta
                d_neck = (1.0 - eta) * a
            else:
                L_cav = a * (1.0 - xb) ** (1.0 / 3.0)
                b_wall = a - L_cav
                d_neck = 0.0
            nominal.update(L_cav_nm=L_cav, b_wall_nm=b_wall, d_neck_nm=d_neck)
            f = _voxel_fraction_1d(c, 0.5 * L_cav, h)
            core = f[:, None, None] * f[None, :, None] * f[None, None, :]
            if d_neck > 1e-9:
                wall = 1.0 - f
                nk = _voxel_fraction_1d(c, 0.5 * d_neck, h)
                core = (
                    core
                    + wall[:, None, None] * nk[None, :, None] * nk[None, None, :]
                    + nk[:, None, None] * wall[None, :, None] * nk[None, None, :]
                    + nk[:, None, None] * nk[None, :, None] * wall[None, None, :]
                )
            chi = np.clip(1.0 - core, 0.0, 1.0)

    chi = _apply_periodic_gaussian(chi, (hx, hy, hz), w_inter)
    xbar_eff = float(chi.mean())
    field_x = (xbar_eff + lam * (chi - xbar_eff)).astype(np.float64, copy=False)
    if morph in ("square_2d", "honeycomb_2d") and eff_neck_mode != "legacy_cylinder":
        if (
            np.any(chi[:, :, 0] < 0.95)
            or np.any(chi[:, :, -1] < 0.95)
            or np.any(field_x[:, :, 0] <= 0.5)
            or np.any(field_x[:, :, -1] <= 0.5)
        ):
            raise ValueError(
                f"2D continuum morphology {morph!r} breaches periodic z-boundary isolation "
                f"in final composition field (w_inter_nm={w_inter}, lam={lam}, a_nm={a})."
            )

    mean_error = float(abs(xbar_eff - xbar_target))
    if is_necked_epitaxial_branch and spec.qd_radius_nm is None and mean_error > 1e-7:
        raise ValueError(
            f"Composition solver failed to match target xbar={xbar_target} within tolerance "
            f"for {morph!r} on grid_n={N} (achieved {xbar_eff:.8f}, mean_error={mean_error:.3e})."
        )
    diagnostics: Dict[str, Any] = {
        "grid_N": N,
        "voxel_count": N ** 3,
        "h_nm": h,
        "mean_chi": xbar_eff,
        "mean_x": float(field_x.mean()),
        "min_x": float(field_x.min()),
        "max_x": float(field_x.max()),
        "mean_error": mean_error,
        "ramp_shift_nm": ramp_shift,
        "neck_mode": eff_neck_mode,
        "nominal": nominal,
    }
    if neck_diag is not None:
        if eff_neck_mode != "legacy_cylinder":
            # Always evaluate actual periodic core connectivity on the returned final field_x
            # (after Gaussian smoothing and lam contrast scaling) in both bridged and unbridged regimes.
            final_bridged = _periodic_network_is_connected(field_x, neck_diag.topology)
        else:
            final_bridged = bool(neck_diag.neck_bridged)
        diagnostics["exposed_rod_length_nm"] = neck_diag.exposed_rod_length_nm
        diagnostics["neck_bridged"] = bool(final_bridged)
        diagnostics["meniscus_active"] = bool(neck_diag.meniscus_active and final_bridged)
    elif is_necked_epitaxial_branch:
        deg_topo = "sc_necked" if morph == "triple_neck" else morph
        diagnostics["exposed_rod_length_nm"] = 0.0
        diagnostics["neck_bridged"] = bool(_periodic_network_is_connected(field_x, deg_topo))
        diagnostics["meniscus_active"] = False
    if "qw_well_nm" in nominal:
        diagnostics["qw_well_nm"] = nominal["qw_well_nm"]
    if "qd_radius_nm" in nominal:
        diagnostics["qd_radius_nm"] = nominal["qd_radius_nm"]

    return CompositionField(
        field_x=field_x,
        a_nm=a,
        morphology=morph,
        xbar=xbar_eff,
        w_inter_nm=w_inter,
        lam=lam,
        diagnostics=diagnostics,
    )


def _analytic_200_cage_fourier(
    n_vecs: np.ndarray, a_nm: float, xbar: float, w_inter_nm: float, lam: float
) -> np.ndarray:
    """Exact continuum Fourier coefficients for 200_cage with periodic Gaussian smoothing."""
    L_cav = a_nm * (1.0 - xbar) ** (1.0 / 3.0)
    r_frac = L_cav / a_nm
    sinc_prod = (
        (r_frac ** 3)
        * np.sinc(n_vecs[..., 0] * r_frac)
        * np.sinc(n_vecs[..., 1] * r_frac)
        * np.sinc(n_vecs[..., 2] * r_frac)
    )
    is_zero = np.all(n_vecs == 0, axis=-1)
    chi_sharp = np.where(is_zero, 1.0, 0.0) - sinc_prod
    if w_inter_nm > 0.0:
        n2 = np.sum(n_vecs.astype(np.float64) ** 2, axis=-1)
        gauss = np.exp(-2.0 * (math.pi ** 2) * (w_inter_nm / a_nm) ** 2 * n2)
        chi_tilde = chi_sharp * gauss
    else:
        chi_tilde = chi_sharp
    x_tilde = lam * chi_tilde + np.where(is_zero, xbar * (1.0 - lam), 0.0)
    return x_tilde.astype(np.complex128)


def _analytic_1d_qw_fourier(
    n_vecs: np.ndarray, a_nm: float, xbar: float, w_inter_nm: float, lam: float, d_well_nm: float
) -> np.ndarray:
    """Exact continuum Fourier coefficients for 1D quantum well along z."""
    r_frac = d_well_nm / a_nm
    in_plane_zero = (n_vecs[..., 0] == 0) & (n_vecs[..., 1] == 0)
    is_zero = in_plane_zero & (n_vecs[..., 2] == 0)
    sinc_z = r_frac * np.sinc(n_vecs[..., 2] * r_frac)
    chi_sharp = np.where(in_plane_zero, np.where(is_zero, 1.0, 0.0) - sinc_z, 0.0)
    if w_inter_nm > 0.0:
        nz2 = n_vecs[..., 2].astype(np.float64) ** 2
        gauss = np.exp(-2.0 * (math.pi ** 2) * (w_inter_nm / a_nm) ** 2 * nz2)
        chi_tilde = chi_sharp * gauss
    else:
        chi_tilde = chi_sharp
    x_tilde = lam * chi_tilde + np.where(is_zero, xbar * (1.0 - lam), 0.0)
    return x_tilde.astype(np.complex128)


def fourier_coeffs(
    comp_field: CompositionField,
    n_vecs: np.ndarray,
    *,
    force_fft: bool = False,
) -> np.ndarray:
    """Return exact Fourier coefficients x_tilde(G) = (1/a^3) int x(r) exp(-i G.r) d^3r.

    Uses exact closed-form analytical expressions for ``200_cage`` and ``1d_qw``
    (unless ``force_fft=True``), and cell-centered 3D FFT with exact phase shift
    ``exp(-i * pi * sum(n) * (1/N - 1))`` for arbitrary 3D morphologies.

    Parameters
    ----------
    comp_field : CompositionField
        Composition field descriptor.
    n_vecs : np.ndarray
        Integer Miller indices of shape ``(..., 3)`` where ``G = (2*pi/a_nm) * n``.
    force_fft : bool, default False
        If True, evaluate via cell-centered 3D FFT even for analytical morphologies.

    Returns
    -------
    np.ndarray
        Complex128 array of shape ``n_vecs.shape[:-1]``.
    """
    n_arr = np.asarray(n_vecs, dtype=np.int64)
    if n_arr.ndim < 1 or n_arr.shape[-1] != 3:
        raise ValueError(f"n_vecs must have shape (..., 3), got {n_arr.shape}.")

    morph = comp_field.morphology
    if not force_fft and morph == "200_cage":
        return _analytic_200_cage_fourier(
            n_arr, comp_field.a_nm, comp_field.xbar, comp_field.w_inter_nm, comp_field.lam
        )
    if not force_fft and morph == "1d_qw":
        d_well = float(
            comp_field.diagnostics.get("qw_well_nm", comp_field.a_nm * (1.0 - comp_field.xbar))
        )
        return _analytic_1d_qw_fourier(
            n_arr, comp_field.a_nm, comp_field.xbar, comp_field.w_inter_nm, comp_field.lam, d_well
        )

    fx = np.asarray(comp_field.field_x, dtype=np.float64)
    if fx.ndim != 3 or fx.shape[0] != fx.shape[1] or fx.shape[0] != fx.shape[2]:
        raise ValueError(f"field_x must be cubic (N, N, N), got {fx.shape}.")
    N = fx.shape[0]
    fft_x = np.fft.fftn(fx) / float(N ** 3)

    # Cell centers are r_j = (j + 0.5 - N/2) * (a/N)
    # => exp(-i * 2*pi * n . r / a) = exp(-i * 2*pi * n . j / N) * exp(-i * pi * sum(n) * (1/N - 1))
    ix = np.mod(n_arr[..., 0], N)
    iy = np.mod(n_arr[..., 1], N)
    iz = np.mod(n_arr[..., 2], N)
    phase = np.exp(-1j * math.pi * np.sum(n_arr, axis=-1) * (1.0 / N - 1.0))
    out = fft_x[ix, iy, iz] * phase

    # Zero out modes at or above Nyquist (2*|n_i| >= N) to guarantee exact
    # conjugate symmetry x_tilde(-G) = conj(x_tilde(G)) and exact Hermiticity.
    nyq_mask = np.any(2 * np.abs(n_arr) >= N, axis=-1)
    if np.any(nyq_mask):
        out = np.where(nyq_mask, 0.0 + 0.0j, out)
    return out.astype(np.complex128, copy=False)
