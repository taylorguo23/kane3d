"""3D FFT Anisotropic Cubic Khachaturyan / Eshelby Elasticity Solver.

Solves mechanical equilibrium div(sigma) = 0 for a coherent 3D periodic cubic
heterostructure with Voigt-averaged elastic stiffness (C11, C12, C44) and
dilatational lattice-mismatch eigenstrain:
    eps_0(r) = ((a_wall - a_core) / a_bar) * (x(r) - xbar),
    eps*_ij(r) = eps_0(r) * delta_ij.

Supports:
  - ``eshelby_3d``: free-standing periodic superlattice (zero macroscopic stress).
  - ``epitaxial_001``: coherently clamped in-plane to ``wall_mat`` (001) substrate
    with traction-free normal stress sigma_zz = 0 on the G = 0 mode + full 3D FFT
    elastic relaxation for G != 0.
  - ``none``: identically zero strain field.

All shear strains follow the standard continuum tensor convention
``eps_ij = 0.5 * (du_i/dx_j + du_j/dx_i)`` (so ``sigma_xy = 2 * C44 * eps_xy``).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Tuple

import numpy as np
from scipy import fft as sp_fft

from kane3d.materials.database import Kane8Material


@dataclass
class StrainField:
    """3D periodic elastic strain tensor field (tensor shear convention)."""

    exx: np.ndarray
    eyy: np.ndarray
    ezz: np.ndarray
    eyz: np.ndarray
    exz: np.ndarray
    exy: np.ndarray
    a_nm: float
    mode: str
    diagnostics: Dict[str, Any]

    @property
    def trace(self) -> np.ndarray:
        """Hydrostatic (volumetric) strain Tr(eps) = exx + eyy + ezz."""
        return self.exx + self.eyy + self.ezz

    @property
    def biaxial_tetragonal(self) -> np.ndarray:
        """Tetragonal distortion eps_zz - 0.5*(eps_xx + eps_yy)."""
        return self.ezz - 0.5 * (self.exx + self.eyy)


def _voigt_elastic_constants(
    xbar: float, core_mat: Kane8Material, wall_mat: Kane8Material
) -> Tuple[float, float, float, float, float]:
    """Return (C11, C12, C44, a_bar, eps_m) for Voigt-averaged cubic medium."""
    if not core_mat.has_elasticity():
        raise ValueError(
            f"Core material '{core_mat.name}' is missing required elastic constants (a0_A, C11, C12, C44)."
        )
    if not wall_mat.has_elasticity():
        raise ValueError(
            f"Wall material '{wall_mat.name}' is missing required elastic constants (a0_A, C11, C12, C44)."
        )
    c11 = (1.0 - xbar) * float(core_mat.C11_GPa) + xbar * float(wall_mat.C11_GPa)
    c12 = (1.0 - xbar) * float(core_mat.C12_GPa) + xbar * float(wall_mat.C12_GPa)
    c44 = (1.0 - xbar) * float(core_mat.C44_GPa) + xbar * float(wall_mat.C44_GPa)
    a_core = float(core_mat.a0_A)
    a_wall = float(wall_mat.a0_A)
    a_bar = (1.0 - xbar) * a_core + xbar * a_wall
    eps_m = (a_wall - a_core) / a_bar
    return c11, c12, c44, a_bar, eps_m


def _spectral_wavevectors(shape: Tuple[int, int, int], a_nm: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return skew-Hermitian spectral gradient wavevectors (kx, ky, kz) in nm^-1.

    For even grid lengths, the unpaired Nyquist frequency is set to 0 so that
    k(-n mod N) == -k(n) holds identically at every grid point, ensuring real
    elastic fields have zero imaginary leakage and exact discrete div(sigma) = 0.
    """
    ks = []
    for n in shape:
        h = a_nm / float(n)
        k1d = (2.0 * math.pi) * np.fft.fftfreq(n, d=h)
        if n % 2 == 0:
            k1d[n // 2] = 0.0
        ks.append(k1d)
    kx, ky, kz = np.meshgrid(ks[0], ks[1], ks[2], indexing="ij")
    return kx, ky, kz


def equilibrium_residual(
    strain: StrainField,
    field_x: np.ndarray,
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
) -> float:
    """Compute relative mechanical equilibrium residual ||div(sigma)||_2 / ||div(sigma*)||_2.

    Uses the Voigt-averaged cubic stiffness tensor and the exact spectral divergence
    operator matching the 3D FFT Eshelby solver.
    """
    fx = np.asarray(field_x, dtype=np.float64)
    if fx.ndim != 3:
        raise ValueError(f"field_x must be 3D, got shape {fx.shape}.")
    xbar = float(fx.mean())
    c11, c12, c44, _, eps_m = _voigt_elastic_constants(xbar, core_mat, wall_mat)

    sxx = c11 * strain.exx + c12 * (strain.eyy + strain.ezz)
    syy = c11 * strain.eyy + c12 * (strain.exx + strain.ezz)
    szz = c11 * strain.ezz + c12 * (strain.exx + strain.eyy)
    syz = 2.0 * c44 * strain.eyz
    sxz = 2.0 * c44 * strain.exz
    sxy = 2.0 * c44 * strain.exy

    kx, ky, kz = _spectral_wavevectors(fx.shape, strain.a_nm)

    sxx_k = sp_fft.fftn(sxx)
    syy_k = sp_fft.fftn(syy)
    szz_k = sp_fft.fftn(szz)
    syz_k = sp_fft.fftn(syz)
    sxz_k = sp_fft.fftn(sxz)
    sxy_k = sp_fft.fftn(sxy)

    div_x = 1j * (kx * sxx_k + ky * sxy_k + kz * sxz_k)
    div_y = 1j * (kx * sxy_k + ky * syy_k + kz * syz_k)
    div_z = 1j * (kx * sxz_k + ky * syz_k + kz * szz_k)

    num_sq = float(
        np.sum(np.abs(div_x) ** 2) + np.sum(np.abs(div_y) ** 2) + np.sum(np.abs(div_z) ** 2)
    )

    eps0 = eps_m * (fx - xbar)
    sigma_star_k = (c11 + 2.0 * c12) * sp_fft.fftn(eps0)
    den_sq = float(np.sum((kx ** 2 + ky ** 2 + kz ** 2) * (np.abs(sigma_star_k) ** 2)))

    if den_sq <= 1e-30:
        return 0.0 if num_sq <= 1e-30 else float("inf")
    return float(math.sqrt(num_sq / den_sq))


def solve_3d_eshelby_strain(
    field_x: np.ndarray,
    a_nm: float,
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    mode: str = "eshelby_3d",
) -> StrainField:
    """Solve 3D anisotropic cubic Khachaturyan / Eshelby elasticity via 3D FFT.

    Parameters
    ----------
    field_x : np.ndarray
        3D composition field ``x(r) in [0, 1]`` of shape ``(Nx, Ny, Nz)``.
    a_nm : float
        Supercell period in nm.
    core_mat : Kane8Material
        Core (x = 0) material card with lattice constant and cubic elastic constants.
    wall_mat : Kane8Material
        Wall/barrier (x = 1) material card with lattice constant and cubic elastic constants.
    mode : {"eshelby_3d", "epitaxial_001", "none"}, default "eshelby_3d"
        Macroscopic boundary condition on the G = 0 mode.

    Returns
    -------
    StrainField
        3D elastic strain tensor components and mechanical equilibrium diagnostics.
    """
    fx = np.asarray(field_x, dtype=np.float64)
    if fx.ndim != 3:
        raise ValueError(f"field_x must be 3D (N, N, N), got shape {fx.shape}.")
    a_val = float(a_nm)
    if not math.isfinite(a_val) or a_val <= 0.0:
        raise ValueError(f"a_nm must be finite and > 0, got {a_nm}.")

    mode_key = str(mode).strip().lower()
    if mode_key == "none":
        zeros = np.zeros_like(fx, dtype=np.float64)
        return StrainField(
            exx=zeros.copy(),
            eyy=zeros.copy(),
            ezz=zeros.copy(),
            eyz=zeros.copy(),
            exz=zeros.copy(),
            exy=zeros.copy(),
            a_nm=a_val,
            mode="none",
            diagnostics={"mode": "none", "equilibrium_residual": 0.0},
        )
    if mode_key not in ("eshelby_3d", "epitaxial_001"):
        raise ValueError(
            f"Unknown strain mode '{mode}'. Expected 'eshelby_3d', 'epitaxial_001', or 'none'."
        )

    xbar = float(fx.mean())
    c11, c12, c44, a_bar, eps_m = _voigt_elastic_constants(xbar, core_mat, wall_mat)

    # Dilatational eigenstrain relative to coherent average lattice a_bar
    eps0 = eps_m * (fx - xbar)
    eps0_k = sp_fft.fftn(eps0)

    kx, ky, kz = _spectral_wavevectors(fx.shape, a_val)
    k2 = kx * kx + ky * ky + kz * kz
    nonzero = k2 > 0.0
    k_norm = np.where(nonzero, np.sqrt(np.where(nonzero, k2, 1.0)), 1.0)
    khx = np.where(nonzero, kx / k_norm, 0.0)
    khy = np.where(nonzero, ky / k_norm, 0.0)
    khz = np.where(nonzero, kz / k_norm, 0.0)

    # Cubic Christoffel acoustic tensor:
    #   Omega_ij(k_hat) = C44*delta_ij + (C12 + C44)*k_hat_i*k_hat_j + (C11 - C12 - 2*C44)*k_hat_i^2*delta_ij
    c_iso = c12 + c44
    c_ani = c11 - c12 - 2.0 * c44

    omega = np.empty((*fx.shape, 3, 3), dtype=np.float64)
    omega[..., 0, 0] = c44 + c_iso * khx * khx + c_ani * khx * khx
    omega[..., 1, 1] = c44 + c_iso * khy * khy + c_ani * khy * khy
    omega[..., 2, 2] = c44 + c_iso * khz * khz + c_ani * khz * khz
    omega[..., 0, 1] = c_iso * khx * khy
    omega[..., 1, 0] = omega[..., 0, 1]
    omega[..., 0, 2] = c_iso * khx * khz
    omega[..., 2, 0] = omega[..., 0, 2]
    omega[..., 1, 2] = c_iso * khy * khz
    omega[..., 2, 1] = omega[..., 1, 2]

    # Avoid singular acoustic tensor at k_tilde == 0 (DC and even-grid Nyquist corners)
    zero_mask = ~nonzero
    omega[zero_mask] = np.eye(3, dtype=np.float64)

    k_hat = np.stack([khx, khy, khz], axis=-1)
    # Solve Omega(k_hat) @ w = k_hat (real float64 batched 3x3 solve)
    w = np.linalg.solve(omega, k_hat[..., None])[..., 0]
    w[zero_mask] = 0.0
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]

    # Total strain in Fourier space:
    #   eps_tot_mn(k) = 0.5 * (C11 + 2*C12) * eps0_k * (k_hat_m * w_n + k_hat_n * w_m)
    # Elastic strain: eps_el_mn(k) = eps_tot_mn(k) - eps0_k * delta_mn
    bulk3 = c11 + 2.0 * c12
    factor = bulk3 * eps0_k

    exx_k = factor * (khx * wx) - eps0_k
    eyy_k = factor * (khy * wy) - eps0_k
    ezz_k = factor * (khz * wz) - eps0_k
    eyz_k = 0.5 * factor * (khy * wz + khz * wy)
    exz_k = 0.5 * factor * (khx * wz + khz * wx)
    exy_k = 0.5 * factor * (khx * wy + khy * wx)

    # Zero DC mode explicitly (macroscopic mode handled below)
    exx_k[0, 0, 0] = 0.0
    eyy_k[0, 0, 0] = 0.0
    ezz_k[0, 0, 0] = 0.0
    eyz_k[0, 0, 0] = 0.0
    exz_k[0, 0, 0] = 0.0
    exy_k[0, 0, 0] = 0.0

    exx_c = sp_fft.ifftn(exx_k)
    eyy_c = sp_fft.ifftn(eyy_k)
    ezz_c = sp_fft.ifftn(ezz_k)
    eyz_c = sp_fft.ifftn(eyz_k)
    exz_c = sp_fft.ifftn(exz_k)
    exy_c = sp_fft.ifftn(exy_k)

    max_imag = float(
        max(
            np.max(np.abs(arr.imag))
            for arr in (exx_c, eyy_c, ezz_c, eyz_c, exz_c, exy_c)
        )
    )

    exx = exx_c.real.astype(np.float64, copy=False)
    eyy = eyy_c.real.astype(np.float64, copy=False)
    ezz = ezz_c.real.astype(np.float64, copy=False)
    eyz = eyz_c.real.astype(np.float64, copy=False)
    exz = exz_c.real.astype(np.float64, copy=False)
    exy = exy_c.real.astype(np.float64, copy=False)

    # Apply macroscopic G = 0 boundary condition
    if mode_key == "epitaxial_001":
        # Substrate clamped in-plane to wall_mat (a_wall), traction-free sigma_zz = 0:
        #   eps_bar_xx = eps_bar_yy = (a_wall - a_bar) / a_bar = eps_m * (1 - xbar)
        #   eps_bar_zz = -(2*C12 / C11) * eps_bar_xx
        eps_macro_inplane = eps_m * (1.0 - xbar)
        eps_macro_zz = -(2.0 * c12 / c11) * eps_macro_inplane
        exx = exx + eps_macro_inplane
        eyy = eyy + eps_macro_inplane
        ezz = ezz + eps_macro_zz
    else:
        eps_macro_inplane = 0.0
        eps_macro_zz = 0.0

    strain = StrainField(
        exx=exx,
        eyy=eyy,
        ezz=ezz,
        eyz=eyz,
        exz=exz,
        exy=exy,
        a_nm=a_val,
        mode=mode_key,
        diagnostics={},
    )
    eq_res = equilibrium_residual(strain, fx, core_mat, wall_mat)

    strain.diagnostics = {
        "mode": mode_key,
        "xbar": xbar,
        "a_bar_A": a_bar,
        "lattice_mismatch_eps_m": eps_m,
        "C11_GPa": c11,
        "C12_GPa": c12,
        "C44_GPa": c44,
        "zener_anisotropy": 2.0 * c44 / (c11 - c12),
        "macro_inplane_strain": eps_macro_inplane,
        "macro_zz_strain": eps_macro_zz,
        "max_ifft_imag": max_imag,
        "equilibrium_residual": eq_res,
        "max_abs_diag_strain": float(
            max(np.max(np.abs(exx)), np.max(np.abs(eyy)), np.max(np.abs(ezz)))
        ),
        "max_abs_shear_strain": float(
            max(np.max(np.abs(eyz)), np.max(np.abs(exz)), np.max(np.abs(exy)))
        ),
    }
    return strain
