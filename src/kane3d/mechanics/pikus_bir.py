"""Exact 8x8 Pikus-Bir strain Hamiltonian in the verified Novik et al. (2005) basis.

Constructed in the Cartesian basis ``(S_up, S_dn, X_up, Y_up, Z_up, X_dn, Y_dn, Z_dn)``:
    H_SS = a_c * (exx + eyy + ezz),
    H_XX = (a_v + 2*b)*exx + (a_v - b)*(eyy + ezz),
    H_YY = (a_v + 2*b)*eyy + (a_v - b)*(exx + ezz),
    H_ZZ = (a_v + 2*b)*ezz + (a_v - b)*(exx + eyy),
    H_XY = sqrt(3) * d * exy,  (and cyclic permutations for XZ, YZ),
and rotated into the exact Novik |J, mJ> basis via ``U_CART_TO_NOVIK^H H_cart U_CART_TO_NOVIK``.
"""
from __future__ import annotations

import math
from typing import Union

import numpy as np
from scipy import fft as sp_fft

from kane3d.materials.database import Kane8Material, U_CART_TO_NOVIK
from kane3d.mechanics.elasticity import StrainField

_SQRT3 = math.sqrt(3.0)
_U = U_CART_TO_NOVIK
_UH = U_CART_TO_NOVIK.conj().T


def pikus_bir_8x8(
    exx: Union[float, np.ndarray],
    eyy: Union[float, np.ndarray],
    ezz: Union[float, np.ndarray],
    eyz: Union[float, np.ndarray],
    exz: Union[float, np.ndarray],
    exy: Union[float, np.ndarray],
    mat: Kane8Material,
) -> np.ndarray:
    """Return exact ``(..., 8, 8)`` Hermitian Pikus-Bir strain matrix in Novik basis.

    Parameters
    ----------
    exx, eyy, ezz, eyz, exz, exy : float or np.ndarray
        Tensor strain components (broadcastable to a common batch shape).
    mat : Kane8Material
        Material card supplying ``ac_eV, av_eV, b_eV, d_eV``.

    Returns
    -------
    np.ndarray
        Complex128 Hermitian array of shape ``(*batch_shape, 8, 8)``.
    """
    if not mat.has_pikus_bir():
        raise ValueError(
            f"Material '{mat.name}' is missing Pikus-Bir deformation potentials (ac_eV, av_eV, b_eV, d_eV)."
        )

    b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy = np.broadcast_arrays(
        np.asarray(exx, dtype=np.float64),
        np.asarray(eyy, dtype=np.float64),
        np.asarray(ezz, dtype=np.float64),
        np.asarray(eyz, dtype=np.float64),
        np.asarray(exz, dtype=np.float64),
        np.asarray(exy, dtype=np.float64),
    )
    batch_shape = b_exx.shape

    ac = float(mat.ac_eV)
    av = float(mat.av_eV)
    b = float(mat.b_eV)
    d = float(mat.d_eV)

    tr = b_exx + b_eyy + b_ezz
    h_ss = ac * tr
    h_xx = (av + 2.0 * b) * b_exx + (av - b) * (b_eyy + b_ezz)
    h_yy = (av + 2.0 * b) * b_eyy + (av - b) * (b_exx + b_ezz)
    h_zz = (av + 2.0 * b) * b_ezz + (av - b) * (b_exx + b_eyy)
    h_xy = (_SQRT3 * d) * b_exy
    h_xz = (_SQRT3 * d) * b_exz
    h_yz = (_SQRT3 * d) * b_eyz

    h_cart = np.zeros((*batch_shape, 8, 8), dtype=np.complex128)
    # Conduction S (up=0, dn=1)
    h_cart[..., 0, 0] = h_ss
    h_cart[..., 1, 1] = h_ss

    # Valence P spin-up (X=2, Y=3, Z=4) and spin-down (X=5, Y=6, Z=7)
    for offset in (2, 5):
        h_cart[..., offset + 0, offset + 0] = h_xx
        h_cart[..., offset + 1, offset + 1] = h_yy
        h_cart[..., offset + 2, offset + 2] = h_zz
        h_cart[..., offset + 0, offset + 1] = h_xy
        h_cart[..., offset + 1, offset + 0] = h_xy
        h_cart[..., offset + 0, offset + 2] = h_xz
        h_cart[..., offset + 2, offset + 0] = h_xz
        h_cart[..., offset + 1, offset + 2] = h_yz
        h_cart[..., offset + 2, offset + 1] = h_yz

    h_novik = _UH @ h_cart @ _U
    # Enforce exact numerical Hermiticity
    return 0.5 * (h_novik + np.swapaxes(h_novik.conj(), -1, -2))


def _local_cartesian_pb_scalars(
    strain_field: StrainField,
    field_x: np.ndarray,
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
) -> np.ndarray:
    """Return the 7 local real Cartesian Pikus-Bir fields [ss, xx, yy, zz, xy, xz, yz] of shape (7, Nx, Ny, Nz)."""
    if not core_mat.has_pikus_bir():
        raise ValueError(
            f"Core material '{core_mat.name}' is missing Pikus-Bir deformation potentials."
        )
    if not wall_mat.has_pikus_bir():
        raise ValueError(
            f"Wall material '{wall_mat.name}' is missing Pikus-Bir deformation potentials."
        )
    fx = np.asarray(field_x, dtype=np.float64)
    if fx.shape != strain_field.exx.shape:
        raise ValueError(
            f"field_x shape {fx.shape} does not match strain_field shape {strain_field.exx.shape}."
        )

    ac = (1.0 - fx) * float(core_mat.ac_eV) + fx * float(wall_mat.ac_eV)
    av = (1.0 - fx) * float(core_mat.av_eV) + fx * float(wall_mat.av_eV)
    b = (1.0 - fx) * float(core_mat.b_eV) + fx * float(wall_mat.b_eV)
    d = (1.0 - fx) * float(core_mat.d_eV) + fx * float(wall_mat.d_eV)

    exx, eyy, ezz = strain_field.exx, strain_field.eyy, strain_field.ezz
    eyz, exz, exy = strain_field.eyz, strain_field.exz, strain_field.exy
    tr = exx + eyy + ezz

    out = np.empty((7, *fx.shape), dtype=np.float64)
    out[0] = ac * tr
    out[1] = (av + 2.0 * b) * exx + (av - b) * (eyy + ezz)
    out[2] = (av + 2.0 * b) * eyy + (av - b) * (exx + ezz)
    out[3] = (av + 2.0 * b) * ezz + (av - b) * (exx + eyy)
    out[4] = (_SQRT3 * d) * exy
    out[5] = (_SQRT3 * d) * exz
    out[6] = (_SQRT3 * d) * eyz
    return out


def _assemble_novik_from_cart_scalars(scalars: np.ndarray) -> np.ndarray:
    """Assemble ``(*batch, 8, 8)`` Novik Pikus-Bir matrices from 7 Cartesian scalars ``(7, *batch)``."""
    batch_shape = scalars.shape[1:]
    h_cart = np.zeros((*batch_shape, 8, 8), dtype=np.complex128)
    h_cart[..., 0, 0] = scalars[0]
    h_cart[..., 1, 1] = scalars[0]
    for offset in (2, 5):
        h_cart[..., offset + 0, offset + 0] = scalars[1]
        h_cart[..., offset + 1, offset + 1] = scalars[2]
        h_cart[..., offset + 2, offset + 2] = scalars[3]
        h_cart[..., offset + 0, offset + 1] = scalars[4]
        h_cart[..., offset + 1, offset + 0] = scalars[4]
        h_cart[..., offset + 0, offset + 2] = scalars[5]
        h_cart[..., offset + 2, offset + 0] = scalars[5]
        h_cart[..., offset + 1, offset + 2] = scalars[6]
        h_cart[..., offset + 2, offset + 1] = scalars[6]
    return _UH @ h_cart @ _U


def compute_local_pikus_bir_field(
    strain_field: StrainField,
    field_x: np.ndarray,
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
) -> np.ndarray:
    """Evaluate local 8x8 Pikus-Bir strain potential H_PB(r) on the 3D grid.

    Deformation potentials are linearly interpolated in local composition x(r):
        H_PB(r) = (1 - x(r)) * H_PB_core(eps(r)) + x(r) * H_PB_wall(eps(r)).
    """
    scalars = _local_cartesian_pb_scalars(strain_field, field_x, core_mat, wall_mat)
    h_novik = _assemble_novik_from_cart_scalars(scalars)
    return 0.5 * (h_novik + np.swapaxes(h_novik.conj(), -1, -2))


def strain_fourier_coeffs(
    strain_field: StrainField,
    field_x: np.ndarray,
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    n_vecs: np.ndarray,
) -> np.ndarray:
    """Compute exact cell-centered 3D Fourier coefficients H_PB_tilde(G) for Miller vectors n_vecs.

    Exploits linearity of the constant unitary rotation U_CART_TO_NOVIK to FFT only
    the 7 real Cartesian scalar fields (18x lower memory and ~15x faster than FFTing
    the full 8x8 complex tensor), then rotates only at the requested Miller vectors.

    Parameters
    ----------
    strain_field : StrainField
        3D elastic strain tensor on the cell-centered cubic grid ``(N, N, N)``.
    field_x : np.ndarray
        3D composition field of shape ``(N, N, N)``.
    core_mat, wall_mat : Kane8Material
        Endpoint material cards with Pikus-Bir parameters.
    n_vecs : np.ndarray
        Integer Miller vectors of shape ``(..., 3)``.

    Returns
    -------
    np.ndarray
        Complex128 array of shape ``(*n_vecs.shape[:-1], 8, 8)`` satisfying
        ``H_PB_tilde(-G) == H_PB_tilde(G)^H`` to machine precision.
    """
    n_arr = np.asarray(n_vecs, dtype=np.int64)
    if n_arr.ndim < 1 or n_arr.shape[-1] != 3:
        raise ValueError(f"n_vecs must have shape (..., 3), got {n_arr.shape}.")

    scalars_r = _local_cartesian_pb_scalars(strain_field, field_x, core_mat, wall_mat)
    grid_shape = scalars_r.shape[1:]
    if grid_shape[0] != grid_shape[1] or grid_shape[0] != grid_shape[2]:
        raise ValueError(f"Strain grid must be cubic (N, N, N), got {grid_shape}.")
    N = grid_shape[0]
    fft_7 = sp_fft.fftn(scalars_r, axes=(1, 2, 3)) / float(N ** 3)  # (7, N, N, N)

    ix = np.mod(n_arr[..., 0], N)
    iy = np.mod(n_arr[..., 1], N)
    iz = np.mod(n_arr[..., 2], N)
    phase = np.exp(-1j * math.pi * np.sum(n_arr, axis=-1) * (1.0 / N - 1.0))
    sampled = fft_7[:, ix, iy, iz] * phase[None, ...]

    # Zero Nyquist and beyond to preserve exact Hermiticity H_tilde(-G) = H_tilde(G)^H
    nyq_mask = np.any(2 * np.abs(n_arr) >= N, axis=-1)
    if np.any(nyq_mask):
        sampled = np.where(nyq_mask[None, ...], 0.0 + 0.0j, sampled)

    return _assemble_novik_from_cart_scalars(sampled).astype(np.complex128, copy=False)


def build_strain_pw_matrix(
    strain_field: StrainField,
    field_x: np.ndarray,
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    n_vecs: np.ndarray,
) -> np.ndarray:
    """Build exact local 3D strain potential matrix H_PB_tilde(G_a - G_b) of shape ``(N_pw, N_pw, 8, 8)``."""
    n_arr = np.asarray(n_vecs, dtype=np.int64)
    if n_arr.ndim != 2 or n_arr.shape[1] != 3:
        raise ValueError(f"n_vecs must have shape (N_pw, 3), got {n_arr.shape}.")
    diff = n_arr[:, None, :] - n_arr[None, :, :]  # (N_pw, N_pw, 3)
    h_pw = strain_fourier_coeffs(strain_field, field_x, core_mat, wall_mat, diff)
    # Enforce exact Hermitian block symmetry H[b, a]^H == H[a, b]
    return 0.5 * (h_pw + np.transpose(h_pw.conj(), (1, 0, 3, 2)))
