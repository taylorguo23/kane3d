"""Differentiable GPU-ready JAX 3D Plane-Wave 8-band Kane k·p + Eshelby/Pikus-Bir Engine.

Provides exact parity (<1e-12 eV in float64/complex128) with the NumPy/SciPy
reference modules:
  - ``kane3d.mechanics.elasticity.solve_3d_eshelby_strain``
  - ``kane3d.mechanics.pikus_bir.build_strain_pw_matrix``
  - ``kane3d.hamiltonians.kane8_pw.PlaneWaveKane8``

Key numerical physics features:
  - Pure differentiable 3D anisotropic cubic Khachaturyan / Eshelby FFT elasticity.
  - Pure differentiable 7-channel FFT Pikus-Bir potential rotation into Novik basis.
  - Pure differentiable Burt-Foreman and symmetric 8-band Kane matrix & velocity assembly.
  - ``safe_eigh``: custom-VJP Kramers- and quartet-safe Hermitian eigendecomposition
    eliminating NaN / O(1)-corrupted gradients on degenerate subspaces.
  - ``solve_k_path_jax_vmap``: JIT + vmap k-path solver supporting both exact ``c128``
    and GPU-turbo ``c64_ritz128`` (complex64 eigensolve + 1-step complex128 Rayleigh-Ritz).
"""
from __future__ import annotations

from functools import lru_cache, partial
import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8, _material_operator_tensors
from kane3d.materials.database import Kane8Material, U_CART_TO_NOVIK
from kane3d.mechanics.elasticity import StrainField

_SQRT3: float = math.sqrt(3.0)


def enable_x64(enabled: bool = True) -> None:
    """Enable or disable 64-bit floating-point precision in JAX."""
    jax.config.update("jax_enable_x64", bool(enabled))


def _resolve_dtypes(dtype: Any = None) -> Tuple[Any, Any]:
    """Return consistent ``(real_dtype, complex_dtype)`` respecting ``jax_enable_x64``."""
    x64 = bool(jax.config.jax_enable_x64)
    if dtype is None:
        return (jnp.float64, jnp.complex128) if x64 else (jnp.float32, jnp.complex64)
    dt = jnp.dtype(dtype)
    if dt in (jnp.float32, jnp.complex64):
        return jnp.float32, jnp.complex64
    if dt in (jnp.float64, jnp.complex128):
        if not x64:
            return jnp.float32, jnp.complex64
        return jnp.float64, jnp.complex128
    raise ValueError(f"Unsupported dtype {dtype!r}; expected float32/float64/complex64/complex128.")


def make_3d_pw_basis(M: int, basis_mode: str = "3d") -> np.ndarray:
    """Construct integer Miller vectors ``n_vecs`` matching ``PlaneWaveKane8``."""
    m_int = int(M)
    if m_int < 0:
        raise ValueError(f"Plane-wave cutoff M must be >= 0, got {M}.")
    if basis_mode == "1d_z":
        nz = np.arange(-m_int, m_int + 1, dtype=np.int64)
        zeros = np.zeros_like(nz)
        return np.stack([zeros, zeros, nz], axis=-1)
    if basis_mode == "3d":
        rng = np.arange(-m_int, m_int + 1, dtype=np.int64)
        gx, gy, gz = np.meshgrid(rng, rng, rng, indexing="ij")
        grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
        mask = np.sum(grid**2, axis=-1) <= m_int * m_int
        return grid[mask]
    raise ValueError(f"Unknown basis_mode '{basis_mode}'. Expected '3d' or '1d_z'.")


def _build_pb_basis_novik() -> np.ndarray:
    """Precompute the 7 constant 8x8 Hermitian Novik-basis Pikus-Bir channel matrices.

    Channel order matches ``kane3d.mechanics.pikus_bir._local_cartesian_pb_scalars``:
      0: SS, 1: XX, 2: YY, 3: ZZ, 4: XY+YX, 5: XZ+ZX, 6: YZ+ZY.
    """
    U = U_CART_TO_NOVIK
    UH = U.conj().T
    basis = np.zeros((7, 8, 8), dtype=np.complex128)

    # 0: S_up, S_dn
    e0 = np.zeros((8, 8), dtype=np.complex128)
    e0[0, 0] = 1.0
    e0[1, 1] = 1.0
    basis[0] = UH @ e0 @ U

    # 1..3: XX, YY, ZZ for both spin-up (offset 2) and spin-down (offset 5)
    for c, axis in enumerate((0, 1, 2), start=1):
        ec = np.zeros((8, 8), dtype=np.complex128)
        for off in (2, 5):
            ec[off + axis, off + axis] = 1.0
        basis[c] = UH @ ec @ U

    # 4..6: XY+YX, XZ+ZX, YZ+ZY
    for c, (a, b) in enumerate(((0, 1), (0, 2), (1, 2)), start=4):
        ec = np.zeros((8, 8), dtype=np.complex128)
        for off in (2, 5):
            ec[off + a, off + b] = 1.0
            ec[off + b, off + a] = 1.0
        basis[c] = UH @ ec @ U

    # Enforce exact Hermiticity per channel
    basis = 0.5 * (basis + np.swapaxes(basis.conj(), -1, -2))
    return basis


_PB_BASIS_NOVIK_NP: np.ndarray = _build_pb_basis_novik()


@lru_cache(maxsize=64)
def _cached_material_tables(
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    ordering: str,
    include_bia: bool,
) -> Dict[str, Any]:
    """Cache static Novik operator tensors for a material pair and ordering."""
    V_c, Ll_c, Lr_c, A_c = _material_operator_tensors(
        core_mat, ordering=ordering, include_bia=include_bia
    )
    V_w, Ll_w, Lr_w, A_w = _material_operator_tensors(
        wall_mat, ordering=ordering, include_bia=include_bia
    )
    dV = V_w - V_c
    dLl = Ll_w - Ll_c
    dLr = Lr_w - Lr_c
    dA = A_w - A_c

    d_all = np.concatenate(
        [dV[None, :, :], dLl, dLr, dA.reshape(9, 8, 8)],
        axis=0,
    )  # (16, 8, 8)
    active_d_idx = tuple(int(i) for i in np.flatnonzero(np.max(np.abs(d_all), axis=(1, 2)) > 0.0))
    D_active = d_all[list(active_d_idx)].copy() if active_d_idx else np.zeros((0, 8, 8), dtype=np.complex128)
    D_core_bulk = PlaneWaveKane8._pack_bulk_terms(V_c, Ll_c + Lr_c, A_c)

    # Prepack velocity operator tensors for mu = 0, 1, 2
    dL_tot = dLl + dLr
    L_c_tot = Ll_c + Lr_c
    vel_D_het = []
    vel_act = []
    vel_D_core = []
    for mu in range(3):
        D_mu = np.stack(
            [
                dL_tot[mu],
                dA[0, mu],
                dA[1, mu],
                dA[2, mu],
                dA[mu, 0],
                dA[mu, 1],
                dA[mu, 2],
            ],
            axis=0,
        )  # (7, 8, 8)
        act = tuple(int(i) for i in np.flatnonzero(np.max(np.abs(D_mu), axis=(1, 2)) > 0.0))
        vel_act.append(act)
        vel_D_het.append(D_mu[list(act)].copy() if act else np.zeros((0, 8, 8), dtype=np.complex128))
        vel_D_core.append(
            np.stack(
                [
                    L_c_tot[mu],
                    A_c[mu, 0] + A_c[0, mu],
                    A_c[mu, 1] + A_c[1, mu],
                    A_c[mu, 2] + A_c[2, mu],
                ],
                axis=0,
            )
        )

    return {
        "active_d_idx": active_d_idx,
        "D_active": D_active,
        "D_core_bulk": D_core_bulk,
        "vel_act": tuple(vel_act),
        "vel_D_het": tuple(vel_D_het),
        "vel_D_core": tuple(vel_D_core),
    }


def _spectral_wavevectors_np(shape: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit-period skew-Hermitian spectral wavevectors (scale by 2*pi / a_nm).

    Matches ``kane3d.mechanics.elasticity._spectral_wavevectors`` identically,
    including zeroing the unpaired Nyquist frequency on even grid lengths.
    """
    ks = []
    for n in shape:
        k1d = (2.0 * math.pi) * np.fft.fftfreq(n, d=1.0 / float(n))
        if n % 2 == 0:
            k1d[n // 2] = 0.0
        ks.append(k1d)
    kx, ky, kz = np.meshgrid(ks[0], ks[1], ks[2], indexing="ij")
    return kx, ky, kz


# ---------------------------------------------------------------------------
# 1. Kramers- and Quartet-Safe Differentiable Hermitian Eigendecomposition
# ---------------------------------------------------------------------------


@partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def safe_eigh(
    H: jnp.ndarray,
    deg_tol: float = 1e-7,
    eps: float = 1e-12,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Hermitian eigendecomposition with Kramers- and quartet-safe degenerate VJP.

    Standard ``jnp.linalg.eigh`` produces ``NaN`` (or O(1)-corrupted gradients when
    floating-point noise splits exact degeneracies at ~1e-15) whenever eigenvalues
    coincide, which ALWAYS occurs in 8-band Kane Hamiltonians due to Kramers
    doublets and cubic O_h quartets.

    This custom VJP replaces ``1 / (E_j - E_i)`` with the Lorentzian-regularized,
    degeneracy-masked kernel:
        F_{ij} = (E_j - E_i) / ((E_j - E_i)^2 + eps^2)   if |E_j - E_i| > deg_tol,
                 0.0                                      otherwise.

    Setting ``F_{ij} = 0`` inside degenerate subspaces is mathematically exact for
    any gauge-invariant scalar objective (such as Kramers-pair averaged energies,
    subspace projectors, orbital character sums, and subspace-summed dipole
    oscillator strengths).

    Parameters
    ----------
    H : jnp.ndarray
        Hermitian (or real symmetric) array of shape ``(..., N, N)``.
    deg_tol : float, default 1e-7
        Eigenvalue gap threshold below which pairs are treated as degenerate.
    eps : float, default 1e-12
        Lorentzian denominator stabilizer preventing any 0/0 in JAX ``where``
        branches and smoothing near-crossings.

    Returns
    -------
    w : jnp.ndarray
        Ascending real eigenvalues of shape ``(..., N)``.
    v : jnp.ndarray
        Corresponding orthonormal eigenvectors of shape ``(..., N, N)``.
    """
    H_herm = 0.5 * (H + jnp.swapaxes(jnp.conj(H), -1, -2))
    w, v = jnp.linalg.eigh(H_herm)
    return (w, v)


def _safe_eigh_fwd(
    H: jnp.ndarray,
    deg_tol: float,
    eps: float,
) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]]:
    H_herm = 0.5 * (H + jnp.swapaxes(jnp.conj(H), -1, -2))
    w, v = jnp.linalg.eigh(H_herm)
    return (w, v), (w, v)


def _safe_eigh_bwd(
    deg_tol: float,
    eps: float,
    res: Tuple[jnp.ndarray, jnp.ndarray],
    g: Tuple[jnp.ndarray, jnp.ndarray],
) -> Tuple[jnp.ndarray]:
    w, v = res
    gw, gv = g
    is_complex = jnp.iscomplexobj(v)

    # JAX uses the unconjugated bilinear pairing Re(sum(g * dZ)), so Euclidean grad is conj(g).
    v_h = jnp.swapaxes(jnp.conj(v), -1, -2)
    bar_v = jnp.conj(gv) if is_complex else gv
    G = v_h @ bar_v  # V^H bar_V
    G_skew = 0.5 * (G - jnp.swapaxes(jnp.conj(G), -1, -2))

    # diff[..., i, j] = E_j - E_i (real, antisymmetric)
    diff = w[..., None, :] - w[..., :, None]
    min_eps = 1e-7 if w.dtype == jnp.float32 else 1e-15
    eps_eff = jnp.maximum(jnp.asarray(eps, dtype=w.dtype), jnp.asarray(min_eps, dtype=w.dtype))
    denom = diff * diff + eps_eff * eps_eff
    F = jnp.where(jnp.abs(diff) > deg_tol, diff / denom, jnp.zeros_like(diff))

    # Diagonal eigenvalue cotangent + off-diagonal eigenvector cotangent
    n = w.shape[-1]
    idx = jnp.arange(n)
    diag_gw = jnp.zeros_like(G_skew).at[..., idx, idx].set(jnp.asarray(gw, dtype=G_skew.dtype))
    X = diag_gw + F * G_skew  # Exactly Hermitian: X^H == X

    bar_H = v @ X @ v_h
    bar_H = 0.5 * (bar_H + jnp.swapaxes(jnp.conj(bar_H), -1, -2))

    # Convert Euclidean gradient back to JAX cotangent g_H = conj(bar_H)
    g_H = jnp.conj(bar_H) if is_complex else bar_H
    return (g_H,)


safe_eigh.defvjp(_safe_eigh_fwd, _safe_eigh_bwd)


# ---------------------------------------------------------------------------
# 2. Pure Differentiable 3D Anisotropic Cubic Khachaturyan / Eshelby Elasticity
# ---------------------------------------------------------------------------


def jax_eshelby_strain_3d(
    field_x: jnp.ndarray,
    a_nm: Union[float, jnp.ndarray],
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    mode: str = "eshelby_3d",
    dtype: Any = None,
) -> jnp.ndarray:
    """Solve 3D anisotropic cubic Khachaturyan/Eshelby elasticity via differentiable 3D FFT.

    Exact parity (<1e-13) with ``kane3d.mechanics.elasticity.solve_3d_eshelby_strain``
    for ``mode`` in ``{"eshelby_3d", "epitaxial_001", "none"}``.

    Parameters
    ----------
    field_x : jnp.ndarray
        3D composition field ``x(r) in [0, 1]`` of shape ``(Nx, Ny, Nz)``.
    a_nm : float or scalar jnp.ndarray
        Supercell lattice period in nm.
    core_mat, wall_mat : Kane8Material
        Endpoint material cards supplying ``a0_A, C11_GPa, C12_GPa, C44_GPa``.
    mode : {"eshelby_3d", "epitaxial_001", "none"}, default "eshelby_3d"
        Macroscopic boundary condition on the G = 0 mode.
    dtype : optional
        Optional real/complex precision override.

    Returns
    -------
    jnp.ndarray
        Real strain tensor array ``strain_6`` of shape ``(6, Nx, Ny, Nz)`` ordered
        as ``[exx, eyy, ezz, eyz, exz, exy]`` (continuum tensor shear convention).
    """
    if not core_mat.has_elasticity():
        raise ValueError(
            f"Core material '{core_mat.name}' is missing required elastic constants (a0_A, C11, C12, C44)."
        )
    if not wall_mat.has_elasticity():
        raise ValueError(
            f"Wall material '{wall_mat.name}' is missing required elastic constants (a0_A, C11, C12, C44)."
        )

    rdtype, _ = _resolve_dtypes(dtype)
    fx = jnp.asarray(field_x, dtype=rdtype)
    if fx.ndim != 3:
        raise ValueError(f"field_x must be 3D (Nx, Ny, Nz), got shape {fx.shape}.")

    mode_key = str(mode).strip().lower()
    if mode_key == "none":
        return jnp.zeros((6, *fx.shape), dtype=rdtype)
    if mode_key not in ("eshelby_3d", "epitaxial_001"):
        raise ValueError(
            f"Unknown strain mode '{mode}'. Expected 'eshelby_3d', 'epitaxial_001', or 'none'."
        )

    a_val = jnp.asarray(a_nm, dtype=rdtype)
    xbar = jnp.mean(fx)

    c11 = (1.0 - xbar) * float(core_mat.C11_GPa) + xbar * float(wall_mat.C11_GPa)
    c12 = (1.0 - xbar) * float(core_mat.C12_GPa) + xbar * float(wall_mat.C12_GPa)
    c44 = (1.0 - xbar) * float(core_mat.C44_GPa) + xbar * float(wall_mat.C44_GPa)
    a_core = float(core_mat.a0_A)
    a_wall = float(wall_mat.a0_A)
    a_bar = (1.0 - xbar) * a_core + xbar * a_wall
    eps_m = (a_wall - a_core) / a_bar

    eps0 = eps_m * (fx - xbar)
    eps0_k = jnp.fft.fftn(eps0)

    kx_u, ky_u, kz_u = _spectral_wavevectors_np(tuple(int(s) for s in fx.shape))
    inv_a = 1.0 / a_val
    kx = jnp.asarray(kx_u, dtype=rdtype) * inv_a
    ky = jnp.asarray(ky_u, dtype=rdtype) * inv_a
    kz = jnp.asarray(kz_u, dtype=rdtype) * inv_a

    k2 = kx * kx + ky * ky + kz * kz
    nonzero = k2 > 0.0
    k_norm = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, k2, 1.0)), 1.0)
    khx = jnp.where(nonzero, kx / k_norm, 0.0)
    khy = jnp.where(nonzero, ky / k_norm, 0.0)
    khz = jnp.where(nonzero, kz / k_norm, 0.0)

    # Cubic Christoffel acoustic tensor Omega_ij(k_hat)
    c_iso = c12 + c44
    c_ani = c11 - c12 - 2.0 * c44

    o00 = c44 + (c_iso + c_ani) * khx * khx
    o11 = c44 + (c_iso + c_ani) * khy * khy
    o22 = c44 + (c_iso + c_ani) * khz * khz
    o01 = c_iso * khx * khy
    o02 = c_iso * khx * khz
    o12 = c_iso * khy * khz

    row0 = jnp.stack([o00, o01, o02], axis=-1)
    row1 = jnp.stack([o01, o11, o12], axis=-1)
    row2 = jnp.stack([o02, o12, o22], axis=-1)
    omega = jnp.stack([row0, row1, row2], axis=-2)  # (*shape, 3, 3)

    eye3 = jnp.eye(3, dtype=rdtype)
    omega = jnp.where(nonzero[..., None, None], omega, eye3)

    k_hat = jnp.stack([khx, khy, khz], axis=-1)
    w = jnp.linalg.solve(omega, k_hat[..., None])[..., 0]
    w = jnp.where(nonzero[..., None], w, 0.0)
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]

    bulk3 = c11 + 2.0 * c12
    factor = bulk3 * eps0_k

    exx_k = (factor * (khx * wx) - eps0_k).at[0, 0, 0].set(0.0)
    eyy_k = (factor * (khy * wy) - eps0_k).at[0, 0, 0].set(0.0)
    ezz_k = (factor * (khz * wz) - eps0_k).at[0, 0, 0].set(0.0)
    eyz_k = (0.5 * factor * (khy * wz + khz * wy)).at[0, 0, 0].set(0.0)
    exz_k = (0.5 * factor * (khx * wz + khz * wx)).at[0, 0, 0].set(0.0)
    exy_k = (0.5 * factor * (khx * wy + khy * wx)).at[0, 0, 0].set(0.0)

    e_k = jnp.stack([exx_k, eyy_k, ezz_k, eyz_k, exz_k, exy_k], axis=0)
    strain_6 = jnp.fft.ifftn(e_k, axes=(1, 2, 3)).real.astype(rdtype)

    if mode_key == "epitaxial_001":
        eps_macro_inplane = eps_m * (1.0 - xbar)
        eps_macro_zz = -(2.0 * c12 / c11) * eps_macro_inplane
        macro = jnp.stack(
            [
                eps_macro_inplane,
                eps_macro_inplane,
                eps_macro_zz,
                jnp.zeros_like(eps_macro_inplane),
                jnp.zeros_like(eps_macro_inplane),
                jnp.zeros_like(eps_macro_inplane),
            ],
            axis=0,
        )[:, None, None, None]
        strain_6 = strain_6 + macro

    return strain_6


# ---------------------------------------------------------------------------
# 3. Pure Differentiable 7-Channel FFT Pikus-Bir Strain Potential Matrix
# ---------------------------------------------------------------------------


def jax_pikus_bir_pw_matrix(
    strain_6: Union[jnp.ndarray, StrainField],
    field_x: jnp.ndarray,
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    n_vecs: Union[np.ndarray, jnp.ndarray],
    dtype: Any = None,
) -> jnp.ndarray:
    """Build exact differentiable 3D Pikus-Bir plane-wave matrix ``(N_pw, N_pw, 8, 8)``.

    Exact parity (<1e-13) with ``kane3d.mechanics.pikus_bir.build_strain_pw_matrix``.
    FFTs only the 7 real Cartesian Pikus-Bir scalar fields and contracts against the
    precomputed constant ``(7, 8, 8)`` Novik basis tensor.
    """
    if not core_mat.has_pikus_bir():
        raise ValueError(
            f"Core material '{core_mat.name}' is missing Pikus-Bir deformation potentials."
        )
    if not wall_mat.has_pikus_bir():
        raise ValueError(
            f"Wall material '{wall_mat.name}' is missing Pikus-Bir deformation potentials."
        )

    rdtype, cdtype = _resolve_dtypes(dtype)

    if isinstance(strain_6, StrainField):
        s6 = jnp.stack(
            [
                jnp.asarray(strain_6.exx, dtype=rdtype),
                jnp.asarray(strain_6.eyy, dtype=rdtype),
                jnp.asarray(strain_6.ezz, dtype=rdtype),
                jnp.asarray(strain_6.eyz, dtype=rdtype),
                jnp.asarray(strain_6.exz, dtype=rdtype),
                jnp.asarray(strain_6.exy, dtype=rdtype),
            ],
            axis=0,
        )
    else:
        s6 = jnp.asarray(strain_6, dtype=rdtype)

    fx = jnp.asarray(field_x, dtype=rdtype)
    if fx.ndim != 3 or fx.shape[0] != fx.shape[1] or fx.shape[0] != fx.shape[2]:
        raise ValueError(f"field_x must be cubic (N, N, N), got shape {fx.shape}.")
    if s6.shape != (6, *fx.shape):
        raise ValueError(f"strain_6 must have shape (6, {fx.shape[0]}, {fx.shape[1]}, {fx.shape[2]}), got {s6.shape}.")

    n_arr = jnp.asarray(n_vecs, dtype=jnp.int32)
    if n_arr.ndim != 2 or n_arr.shape[1] != 3:
        raise ValueError(f"n_vecs must have shape (N_pw, 3), got {n_arr.shape}.")

    ac = (1.0 - fx) * float(core_mat.ac_eV) + fx * float(wall_mat.ac_eV)
    av = (1.0 - fx) * float(core_mat.av_eV) + fx * float(wall_mat.av_eV)
    b = (1.0 - fx) * float(core_mat.b_eV) + fx * float(wall_mat.b_eV)
    d = (1.0 - fx) * float(core_mat.d_eV) + fx * float(wall_mat.d_eV)

    exx, eyy, ezz, eyz, exz, exy = s6[0], s6[1], s6[2], s6[3], s6[4], s6[5]
    tr = exx + eyy + ezz

    scalars_r = jnp.stack(
        [
            ac * tr,
            (av + 2.0 * b) * exx + (av - b) * (eyy + ezz),
            (av + 2.0 * b) * eyy + (av - b) * (exx + ezz),
            (av + 2.0 * b) * ezz + (av - b) * (exx + eyy),
            (_SQRT3 * d) * exy,
            (_SQRT3 * d) * exz,
            (_SQRT3 * d) * eyz,
        ],
        axis=0,
    )  # (7, N, N, N)

    N = int(fx.shape[0])
    fft_7 = jnp.fft.fftn(scalars_r, axes=(1, 2, 3)) / float(N**3)

    diff = n_arr[:, None, :] - n_arr[None, :, :]  # (N_pw, N_pw, 3)
    ix = jnp.mod(diff[..., 0], N)
    iy = jnp.mod(diff[..., 1], N)
    iz = jnp.mod(diff[..., 2], N)

    sum_diff = jnp.sum(diff.astype(rdtype), axis=-1)
    phase = jnp.exp((-1j * math.pi * (1.0 / float(N) - 1.0)) * sum_diff).astype(cdtype)
    sampled = fft_7[:, ix, iy, iz].astype(cdtype) * phase[None, :, :]

    nyq_mask = jnp.any(2 * jnp.abs(diff) >= N, axis=-1)
    sampled = jnp.where(nyq_mask[None, :, :], jnp.zeros((), dtype=cdtype), sampled)

    pb_basis = jnp.asarray(_PB_BASIS_NOVIK_NP, dtype=cdtype)
    h_pw = jnp.tensordot(sampled, pb_basis, axes=([0], [0]))  # (N_pw, N_pw, 8, 8)
    # Enforce exact Hermitian block symmetry H[b, a]^H == H[a, b]
    return 0.5 * (h_pw + jnp.transpose(jnp.conj(h_pw), (1, 0, 3, 2)))


# ---------------------------------------------------------------------------
# 4. Pure Differentiable Composition Fourier Coefficients & Kane-8 Assembly
# ---------------------------------------------------------------------------


def jax_fourier_coeffs_from_field(
    field_x: jnp.ndarray,
    n_vecs: Union[np.ndarray, jnp.ndarray],
    dtype: Any = None,
) -> jnp.ndarray:
    """Compute exact cell-centered 3D Fourier coefficients ``x_tilde(G)`` via JAX FFT.

    Matches ``kane3d.geometry.fields.fourier_coeffs(..., force_fft=True)`` to <1e-15.
    """
    rdtype, cdtype = _resolve_dtypes(dtype)
    fx = jnp.asarray(field_x, dtype=rdtype)
    if fx.ndim != 3 or fx.shape[0] != fx.shape[1] or fx.shape[0] != fx.shape[2]:
        raise ValueError(f"field_x must be cubic (N, N, N), got shape {fx.shape}.")
    n_arr = jnp.asarray(n_vecs, dtype=jnp.int32)
    if n_arr.ndim < 1 or n_arr.shape[-1] != 3:
        raise ValueError(f"n_vecs must have shape (..., 3), got {n_arr.shape}.")

    N = int(fx.shape[0])
    fft_x = jnp.fft.fftn(fx) / float(N**3)

    ix = jnp.mod(n_arr[..., 0], N)
    iy = jnp.mod(n_arr[..., 1], N)
    iz = jnp.mod(n_arr[..., 2], N)

    sum_n = jnp.sum(n_arr.astype(rdtype), axis=-1)
    phase = jnp.exp((-1j * math.pi * (1.0 / float(N) - 1.0)) * sum_n).astype(cdtype)
    out = fft_x[ix, iy, iz].astype(cdtype) * phase

    nyq_mask = jnp.any(2 * jnp.abs(n_arr) >= N, axis=-1)
    return jnp.where(nyq_mask, jnp.zeros((), dtype=cdtype), out)


def jax_fourier_matrix_from_field(
    field_x: jnp.ndarray,
    n_vecs: Union[np.ndarray, jnp.ndarray],
    dtype: Any = None,
) -> jnp.ndarray:
    """Build exact Hermitian Fourier composition matrix ``X[a, b] = x_tilde(G_a - G_b)``."""
    n_arr = jnp.asarray(n_vecs, dtype=jnp.int32)
    diff = n_arr[:, None, :] - n_arr[None, :, :]
    X = jax_fourier_coeffs_from_field(field_x, diff, dtype=dtype)
    return 0.5 * (X + jnp.conj(X.T))


def build_kane8_pw_matrix_from_tables_jax(
    X_mat: jnp.ndarray,
    k_frac: Union[Sequence[float], jnp.ndarray],
    a_nm: Union[float, jnp.ndarray],
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    n_vecs: Union[np.ndarray, jnp.ndarray],
    ordering: str = "burt_foreman",
    h_pb_pw: Optional[jnp.ndarray] = None,
    include_bia: bool = False,
    dtype: Any = None,
) -> jnp.ndarray:
    """Assemble ``(8*N_pw, 8*N_pw)`` Hermitian 8-band Kane matrix from precomputed ``X_mat`` and ``h_pb_pw``.

    Performs zero 3D FFTs, making it ideal inside ``jax.vmap`` over ``k_fracs``.
    """
    rdtype, cdtype = _resolve_dtypes(dtype)
    tables = _cached_material_tables(core_mat, wall_mat, ordering, bool(include_bia))

    X = jnp.asarray(X_mat, dtype=cdtype)
    n_arr = jnp.asarray(n_vecs, dtype=rdtype)
    n_pw = int(n_arr.shape[0])
    a_val = jnp.asarray(a_nm, dtype=rdtype)
    kf = jnp.asarray(k_frac, dtype=rdtype)

    scale = (2.0 * math.pi) / a_val
    q = scale * (n_arr + kf[None, :])  # (N_pw, 3)

    active_idx = tables["active_d_idx"]
    if len(active_idx) > 0:
        S_list = []
        for ch in active_idx:
            if ch == 0:
                S_list.append(X)
            elif 1 <= ch <= 3:
                j = ch - 1
                S_list.append(q[:, j : j + 1] * X)
            elif 4 <= ch <= 6:
                j = ch - 4
                S_list.append(q[None, :, j] * X)
            else:
                i, j = divmod(ch - 7, 3)
                S_list.append((q[:, i : i + 1] * q[None, :, j]) * X)
        S = jnp.stack(S_list, axis=0)  # (n_act, N_pw, N_pw)
        D_active = jnp.asarray(tables["D_active"], dtype=cdtype)
        H4 = jnp.tensordot(S, D_active, axes=([0], [0]))  # (N_pw, N_pw, 8, 8)
    else:
        H4 = jnp.zeros((n_pw, n_pw, 8, 8), dtype=cdtype)

    # Bulk core diagonal blocks H_core(q_a)
    c_diag = jnp.stack(
        [
            jnp.ones((n_pw,), dtype=rdtype),
            q[:, 0],
            q[:, 1],
            q[:, 2],
            q[:, 0] * q[:, 0],
            q[:, 1] * q[:, 1],
            q[:, 2] * q[:, 2],
            q[:, 0] * q[:, 1],
            q[:, 0] * q[:, 2],
            q[:, 1] * q[:, 2],
        ],
        axis=1,
    )  # (N_pw, 10)
    D_core = jnp.asarray(tables["D_core_bulk"], dtype=cdtype)
    H_core_diag = jnp.tensordot(c_diag, D_core, axes=([1], [0]))  # (N_pw, 8, 8)

    idx = jnp.arange(n_pw)
    H4 = H4.at[idx, idx].add(H_core_diag)

    if h_pb_pw is not None:
        H4 = H4 + jnp.asarray(h_pb_pw, dtype=cdtype)

    H = jnp.transpose(H4, (0, 2, 1, 3)).reshape(8 * n_pw, 8 * n_pw)
    return 0.5 * (H + jnp.conj(H.T))


def build_kane8_pw_matrix_jax(
    field_x: jnp.ndarray,
    k_frac: Union[Sequence[float], jnp.ndarray],
    a_nm: Union[float, jnp.ndarray],
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    n_vecs: Union[np.ndarray, jnp.ndarray],
    ordering: str = "burt_foreman",
    include_strain: bool = True,
    strain_mode: str = "eshelby_3d",
    include_bia: bool = False,
    dtype: Any = None,
) -> jnp.ndarray:
    """Build exact differentiable Hermitian ``(8*N_pw, 8*N_pw)`` 8-band Kane matrix.

    Accepts either:
      - a 3D continuous composition field ``field_x`` of shape ``(N, N, N)``
        (with optional differentiable 3D Eshelby + Pikus-Bir strain coupling), or
      - a precomputed Hermitian Fourier matrix ``x_tilde`` of shape ``(N_pw, N_pw)``
        (when ``include_strain=False`` or ``strain_mode="none"``).

    Matches ``kane3d.hamiltonians.kane8_pw.PlaneWaveKane8.build_matrix(k_frac)``
    to ``<1e-12 eV`` in ``float64``/``complex128``.
    """
    rdtype, cdtype = _resolve_dtypes(dtype)
    fx = jnp.asarray(field_x)
    mode_key = str(strain_mode).strip().lower()
    use_strain = bool(include_strain) and (mode_key != "none")

    if fx.ndim == 2:
        if use_strain:
            raise ValueError(
                "include_strain=True requires a 3D real-space field_x (N, N, N), "
                f"got 2D Fourier matrix of shape {fx.shape}."
            )
        X_mat = 0.5 * (fx.astype(cdtype) + jnp.conj(fx.astype(cdtype).T))
        h_pb = None
    elif fx.ndim == 3:
        fx_real = fx.astype(rdtype)
        X_mat = jax_fourier_matrix_from_field(fx_real, n_vecs, dtype=cdtype)
        if use_strain:
            strain_6 = jax_eshelby_strain_3d(
                fx_real, a_nm, core_mat, wall_mat, mode=mode_key, dtype=rdtype
            )
            h_pb = jax_pikus_bir_pw_matrix(
                strain_6, fx_real, core_mat, wall_mat, n_vecs, dtype=cdtype
            )
        else:
            h_pb = None
    else:
        raise ValueError(
            f"field_x must be a 3D real-space array (N, N, N) or 2D Fourier matrix (N_pw, N_pw), got shape {fx.shape}."
        )

    return build_kane8_pw_matrix_from_tables_jax(
        X_mat=X_mat,
        k_frac=k_frac,
        a_nm=a_nm,
        core_mat=core_mat,
        wall_mat=wall_mat,
        n_vecs=n_vecs,
        ordering=ordering,
        h_pb_pw=h_pb,
        include_bia=include_bia,
        dtype=cdtype,
    )


def build_kane8_velocity_matrices_from_xmat_jax(
    X_mat: jnp.ndarray,
    k_frac: Union[Sequence[float], jnp.ndarray],
    a_nm: Union[float, jnp.ndarray],
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    n_vecs: Union[np.ndarray, jnp.ndarray],
    ordering: str = "burt_foreman",
    include_bia: bool = False,
    dtype: Any = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Assemble exact differentiable velocity matrices ``(vx, vy, vz) = dH/dk`` in eV*nm from ``X_mat``."""
    rdtype, cdtype = _resolve_dtypes(dtype)
    tables = _cached_material_tables(core_mat, wall_mat, ordering, bool(include_bia))

    X = jnp.asarray(X_mat, dtype=cdtype)
    n_arr = jnp.asarray(n_vecs, dtype=rdtype)
    n_pw = int(n_arr.shape[0])
    a_val = jnp.asarray(a_nm, dtype=rdtype)
    kf = jnp.asarray(k_frac, dtype=rdtype)

    scale = (2.0 * math.pi) / a_val
    q = scale * (n_arr + kf[None, :])  # (N_pw, 3)

    S_all = jnp.stack(
        [
            X,
            q[:, 0:1] * X,
            q[:, 1:2] * X,
            q[:, 2:3] * X,
            q[None, :, 0] * X,
            q[None, :, 1] * X,
            q[None, :, 2] * X,
        ],
        axis=0,
    )  # (7, N_pw, N_pw)

    c_diag = jnp.stack(
        [jnp.ones((n_pw,), dtype=rdtype), q[:, 0], q[:, 1], q[:, 2]],
        axis=1,
    )  # (N_pw, 4)
    idx = jnp.arange(n_pw)

    mats = []
    for mu in range(3):
        act = tables["vel_act"][mu]
        if len(act) > 0:
            D_mu = jnp.asarray(tables["vel_D_het"][mu], dtype=cdtype)
            act_idx = jnp.asarray(act, dtype=jnp.int32)
            V4 = jnp.tensordot(S_all[act_idx], D_mu, axes=([0], [0]))
        else:
            V4 = jnp.zeros((n_pw, n_pw, 8, 8), dtype=cdtype)

        D_c_mu = jnp.asarray(tables["vel_D_core"][mu], dtype=cdtype)
        V4 = V4.at[idx, idx].add(jnp.tensordot(c_diag, D_c_mu, axes=([1], [0])))
        V_mat = jnp.transpose(V4, (0, 2, 1, 3)).reshape(8 * n_pw, 8 * n_pw)
        mats.append(0.5 * (V_mat + jnp.conj(V_mat.T)))

    return mats[0], mats[1], mats[2]


def build_kane8_velocity_matrices_jax(
    field_x: jnp.ndarray,
    k_frac: Union[Sequence[float], jnp.ndarray],
    a_nm: Union[float, jnp.ndarray],
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    n_vecs: Union[np.ndarray, jnp.ndarray],
    ordering: str = "burt_foreman",
    include_bia: bool = False,
    dtype: Any = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build exact differentiable velocity matrices ``(vx, vy, vz) = dH/dk`` in eV*nm.

    Strain potential is k-independent and contributes zero to ``dH/dk``.
    Matches ``PlaneWaveKane8.velocity_matrices(k_frac)`` to ``<1e-13 eV*nm``.
    """
    rdtype, cdtype = _resolve_dtypes(dtype)
    fx = jnp.asarray(field_x)
    if fx.ndim == 2:
        X_mat = 0.5 * (fx.astype(cdtype) + jnp.conj(fx.astype(cdtype).T))
    elif fx.ndim == 3:
        X_mat = jax_fourier_matrix_from_field(fx.astype(rdtype), n_vecs, dtype=cdtype)
    else:
        raise ValueError(f"field_x must be 2D or 3D, got shape {fx.shape}.")

    return build_kane8_velocity_matrices_from_xmat_jax(
        X_mat=X_mat,
        k_frac=k_frac,
        a_nm=a_nm,
        core_mat=core_mat,
        wall_mat=wall_mat,
        n_vecs=n_vecs,
        ordering=ordering,
        include_bia=include_bia,
        dtype=cdtype,
    )


# ---------------------------------------------------------------------------
# 5. JIT + vmap Multi-k Path Solver (c128 and GPU-Turbo c64 + c128 Ritz Polish)
# ---------------------------------------------------------------------------


def _select_bands_around_sigma(
    evals: jnp.ndarray,
    evecs: jnp.ndarray,
    num_bands: int,
    sigma_eV: Optional[float],
    n_val: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Select ``num_bands`` eigenvalues/vectors sorted ascending around ``sigma_eV`` or ``n_val``."""
    dim = int(evals.shape[0])
    k_req = min(int(num_bands), dim)
    if sigma_eV is None:
        n_below = k_req // 2
        start = max(0, min(dim - k_req, n_val - n_below))
        return evals[start : start + k_req], evecs[:, start : start + k_req]
    order = jnp.argsort(jnp.abs(evals - sigma_eV))[:k_req]
    sel = jnp.sort(order)
    return evals[sel], evecs[:, sel]


@lru_cache(maxsize=64)
def _get_compiled_vmap_solver(
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    ordering: str,
    use_strain: bool,
    mode_key: str,
    include_bia: bool,
    prec: str,
    num_bands: Optional[int],
    sigma_eV: Optional[float],
    sub_dim: int,
    deg_tol: float,
    n_pw: int,
    x64_enabled: bool,
):
    """Build and cache a JIT-compiled vmapped k-path solver to prevent repeated XLA recompilation."""
    dim = 8 * n_pw
    n_val = 6 * n_pw
    k_req = dim if num_bands is None else min(int(num_bands), dim)
    if prec == "c64" or not x64_enabled:
        rdtype, cdtype = jnp.float32, jnp.complex64
    else:
        rdtype, cdtype = jnp.float64, jnp.complex128

    @jax.jit
    def _run_vmap(fx_in: jnp.ndarray, k_in: jnp.ndarray, a_in: jnp.ndarray, nv_in: jnp.ndarray):
        if fx_in.ndim == 2:
            if use_strain:
                raise ValueError("include_strain=True requires 3D field_x (N, N, N).")
            X_mat = 0.5 * (fx_in.astype(cdtype) + jnp.conj(fx_in.astype(cdtype).T))
            h_pb = None
        else:
            fx_r = fx_in.astype(rdtype)
            X_mat = jax_fourier_matrix_from_field(fx_r, nv_in, dtype=cdtype)
            if use_strain:
                s6 = jax_eshelby_strain_3d(fx_r, a_in, core_mat, wall_mat, mode=mode_key, dtype=rdtype)
                h_pb = jax_pikus_bir_pw_matrix(s6, fx_r, core_mat, wall_mat, nv_in, dtype=cdtype)
            else:
                h_pb = None

        def _solve_one_k(kf: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
            H = build_kane8_pw_matrix_from_tables_jax(
                X_mat=X_mat,
                k_frac=kf,
                a_nm=a_in,
                core_mat=core_mat,
                wall_mat=wall_mat,
                n_vecs=nv_in,
                ordering=ordering,
                h_pb_pw=h_pb,
                include_bia=include_bia,
                dtype=cdtype,
            )
            if prec == "c64_ritz128":
                # Fast c64 eigensolve -> fixed-size subspace -> 1-step c128 Rayleigh-Ritz polish
                H32 = H.astype(jnp.complex64)
                w32, v32 = jnp.linalg.eigh(H32)
                if sub_dim < dim:
                    _, v_sub32 = _select_bands_around_sigma(w32, v32, sub_dim, sigma_eV, n_val)
                else:
                    v_sub32 = v32
                Q_init = v_sub32.astype(cdtype)
                Q, _ = jnp.linalg.qr(Q_init, mode="reduced")
                HQ = H @ Q
                T = Q.conj().T @ HQ
                T = 0.5 * (T + jnp.conj(T.T))
                w_ritz, U = safe_eigh(T, deg_tol=deg_tol)
                V_ritz = Q @ U
                if num_bands is not None and k_req < sub_dim:
                    if sigma_eV is None:
                        n_below_sub = sub_dim // 2
                        start_sub = max(0, min(dim - sub_dim, n_val - n_below_sub))
                        rel_n_val = n_val - start_sub
                    else:
                        rel_n_val = sub_dim // 2
                    return _select_bands_around_sigma(w_ritz, V_ritz, k_req, sigma_eV, rel_n_val)
                return w_ritz, V_ritz

            tol_eff = max(float(deg_tol), 1e-5) if prec == "c64" else float(deg_tol)
            w, v = safe_eigh(H, deg_tol=tol_eff)
            if num_bands is not None and k_req < dim:
                return _select_bands_around_sigma(w, v, k_req, sigma_eV, n_val)
            return w, v

        return jax.vmap(_solve_one_k)(k_in)

    return _run_vmap


def solve_k_path_jax_vmap(
    field_x: jnp.ndarray,
    k_fracs: Union[Sequence[Sequence[float]], jnp.ndarray],
    a_nm: Union[float, jnp.ndarray],
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    n_vecs: Union[np.ndarray, jnp.ndarray],
    ordering: str = "burt_foreman",
    include_strain: bool = True,
    strain_mode: str = "eshelby_3d",
    include_bia: bool = False,
    precision: str = "c128",
    num_bands: Optional[int] = None,
    sigma_eV: Optional[float] = None,
    ritz_subspace_dim: Optional[int] = None,
    deg_tol: float = 1e-7,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Solve 8-band Kane eigenstates across ``k_fracs`` via ``jax.jit`` + ``jax.vmap``.

    Computes the k-independent composition Fourier matrix ``X_mat`` and 3D Eshelby /
    Pikus-Bir strain matrix ``H_pb`` ONCE, then maps Hamiltonian assembly and
    diagonalization across all ``k_fracs`` in parallel.

    Parameters
    ----------
    field_x : jnp.ndarray
        3D composition field ``(N, N, N)`` or 2D Hermitian Fourier matrix ``(N_pw, N_pw)``.
    k_fracs : array-like of shape ``(n_k, 3)``
        Fractional reciprocal wavevectors.
    a_nm : float or scalar jnp.ndarray
        Supercell period in nm.
    core_mat, wall_mat : Kane8Material
        Endpoint material cards.
    n_vecs : array-like of shape ``(N_pw, 3)``
        Plane-wave Miller vectors.
    ordering : {"burt_foreman", "symmetric"}, default "burt_foreman"
        Differential operator ordering.
    include_strain : bool, default True
        Whether to include 3D Eshelby + Pikus-Bir strain coupling.
    strain_mode : {"eshelby_3d", "epitaxial_001", "none"}, default "eshelby_3d"
        Macroscopic elasticity boundary condition.
    include_bia : bool, default False
        Whether to include Dresselhaus BIA ``B_{8v}^+``.
    precision : {"c128", "c64_ritz128", "c64"}, default "c128"
        - ``"c128"``: full ``complex128`` assembly + ``safe_eigh`` (fully differentiable).
        - ``"c64_ritz128"``: GPU-turbo ``complex64`` eigensolve + 1-step ``complex128``
          Rayleigh-Ritz polish (~1e-12 eV eigenvalue accuracy at ~2-4x GPU speedup).
        - ``"c64"``: pure ``complex64`` + ``safe_eigh``.
    num_bands : int, optional
        If provided, return ``num_bands`` bands around ``sigma_eV`` (or centered at
        charge neutrality ``n_val = 6 * N_pw`` if ``sigma_eV is None``). If ``None``,
        return all ``8 * N_pw`` bands (in ``c128``/``c64``) or the Ritz subspace.
    sigma_eV : float, optional
        Target energy center in eV for band selection; defaults to neutrality index ``6*N_pw``.
    ritz_subspace_dim : int, optional
        Subspace size polished in ``c64_ritz128`` mode (defaults to ``min(dim, max((num_bands or 16)+16, 48))``).
    deg_tol : float, default 1e-7
        Degeneracy tolerance passed to ``safe_eigh``.

    Returns
    -------
    energies : jnp.ndarray
        Shape ``(n_k, n_out)`` ascending eigenenergies in eV.
    eigvecs : jnp.ndarray
        Shape ``(n_k, 8 * N_pw, n_out)`` corresponding orthonormal eigenvectors.
    """
    prec = str(precision).strip().lower()
    if prec not in ("c128", "c64_ritz128", "c64"):
        raise ValueError(f"Unknown precision '{precision}'. Expected 'c128', 'c64_ritz128', or 'c64'.")

    n_vecs_jnp = jnp.asarray(n_vecs, dtype=jnp.int32)
    n_pw = int(n_vecs_jnp.shape[0])
    dim = 8 * n_pw
    mode_key = str(strain_mode).strip().lower()
    use_strain = bool(include_strain) and (mode_key != "none")

    k_arr = jnp.asarray(k_fracs)
    if k_arr.ndim == 1:
        k_arr = k_arr[None, :]
    if k_arr.ndim != 2 or k_arr.shape[1] != 3:
        raise ValueError(f"k_fracs must have shape (n_k, 3), got {k_arr.shape}.")

    x64_enabled = bool(jax.config.jax_enable_x64)
    rdtype = jnp.float32 if (prec == "c64" or not x64_enabled) else jnp.float64
    k_arr = k_arr.astype(rdtype)
    a_val = jnp.asarray(a_nm, dtype=rdtype)
    fx = jnp.asarray(field_x)

    if prec == "c64_ritz128":
        k_req = dim if num_bands is None else min(int(num_bands), dim)
        if ritz_subspace_dim is None:
            sub_dim = min(dim, max(k_req + 16, 48))
        else:
            sub_dim = min(dim, max(int(ritz_subspace_dim), k_req))
    else:
        sub_dim = dim

    solver = _get_compiled_vmap_solver(
        core_mat=core_mat,
        wall_mat=wall_mat,
        ordering=ordering,
        use_strain=use_strain,
        mode_key=mode_key,
        include_bia=bool(include_bia),
        prec=prec,
        num_bands=None if num_bands is None else int(num_bands),
        sigma_eV=None if sigma_eV is None else float(sigma_eV),
        sub_dim=int(sub_dim),
        deg_tol=float(deg_tol),
        n_pw=n_pw,
        x64_enabled=x64_enabled,
    )
    return solver(fx, k_arr, a_val, n_vecs_jnp)
