"""Continuous 3D periodic heterostructure composition fields and exact Fourier coefficients.

Lengths are in nanometers (nm). The field ``field_x`` represents the local wall/barrier
material fraction ``x(r) in [0, 1]`` where ``x = 0`` is pure core (e.g. HgTe) and
``x = 1`` is pure wall/barrier (e.g. CdTe), sampled on cell-centered cubic voxels:
    c[j] = (j + 0.5) * (a_nm / N) - a_nm / 2,   j = 0, ..., N - 1.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.optimize import brentq

from kane3d.schema.spec import GeometrySpec

_MORPHOLOGY_ALIASES: Dict[str, str] = {
    "200_cage": "200_cage",
    "cage": "200_cage",
    "100_cage": "200_cage",
    "triple_neck": "triple_neck",
    "waveguide": "triple_neck",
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
}

SUPPORTED_MORPHOLOGIES = (
    "200_cage",
    "triple_neck",
    "110_edge",
    "111_corner",
    "cdte_antidot",
    "1d_qw",
    "spherical_qd",
    "tetrahedral_qd",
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


def _apply_periodic_gaussian(chi: np.ndarray, h: float, w_inter_nm: float) -> np.ndarray:
    """Apply separable normalized periodic Gaussian smoothing (matches tb_continuum_geometry)."""
    if w_inter_nm <= 0.0:
        return chi
    N = chi.shape[0]
    distance = np.minimum(np.arange(N), N - np.arange(N)) * h
    kernel = np.exp(-0.5 * (distance / w_inter_nm) ** 2)
    kernel /= kernel.sum()
    ft = np.fft.fft(kernel)
    smoothed = np.fft.ifftn(
        np.fft.fftn(chi) * ft[:, None, None] * ft[None, :, None] * ft[None, None, :]
    ).real
    return np.clip(smoothed, 0.0, 1.0)


def generate_composition_field(spec: GeometrySpec) -> CompositionField:
    """Generate a 3D cell-centered composition field matching GeometrySpec.

    Supports the 5 periodic 3D morphologies of TB_GUI v8.6 (`200_cage`, `triple_neck`,
    `110_edge`, `111_corner`, `cdte_antidot`), plus `1d_qw`, `spherical_qd`, and
    non-centrosymmetric `<111>` `tetrahedral_qd`.
    """
    morph = _canonical_morphology(spec.morphology)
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
    c = (np.arange(N, dtype=np.float64) + 0.5) * h - 0.5 * a
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")

    ramp_shift: Optional[float] = None
    nominal: Dict[str, Any] = {"a_nm": a}
    xbar_target = xb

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
            # 200_cage or triple_neck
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

    chi = _apply_periodic_gaussian(chi, h, w_inter)
    xbar_eff = float(chi.mean())
    field_x = (xbar_eff + lam * (chi - xbar_eff)).astype(np.float64, copy=False)

    mean_error = float(abs(xbar_eff - xbar_target))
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
        "nominal": nominal,
    }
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
