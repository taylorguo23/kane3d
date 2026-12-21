"""Spurious-free 3D Plane-Wave 8-band Kane k·p Hamiltonian (Novik basis).

Features:
- Exact parity with TB_GUI v8.6 ``tb_kane8.bulk_hamiltonian`` (<1e-14 eV) in the
  Novik et al. (PRB 72, 035321, 2005) basis.
- Automatic Veprek-Steiger-Witzigmann (PRB 76, 165320, 2007) continuum ellipticity
  verification on both endpoint materials.
- Exact Burt-Foreman (1993/1997) operator ordering:
    * Valence mixed-derivative split N_+(r), N_-(r) determined by modified kappa:
          N_+ - N_- = -2 * (3*kappa + 1) * (hbar^2 / 2 m0),  N_+ + N_- = -6*gamma3*(hbar^2/2m0).
    * Asymmetric Hermitian S-P momentum coupling H_{S,alpha} = P(r) k_alpha,
      H_{alpha,S} = k_alpha P(r) when P_core != P_wall.
- Full symmetric operator ordering mode (exact parity with tb_kane8.py).
- Full 3D anisotropic Khachaturyan/Eshelby + epitaxial (001) Pikus-Bir strain coupling.
- Optional zincblende Dresselhaus Bulk Inversion Asymmetry (BIA, B_{8v}^+).
- Vectorized BLAS3 dense matrix assembly, exact analytic velocity operators dH/dk (eV*nm),
  matrix-free 3D-FFT Hamiltonian action (<1e-13 match to explicit H@v), and O(N_pw)
  exact 8x8 bulk-block preconditioner (zero FFTs).

Eigenvector layout is ``"pw_major"``: index ``g * 8 + a`` (reshaped as ``(n_pw, 8)``),
matching contiguous 8x8 bulk blocks per plane wave G.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import fft as sp_fft

from kane3d.geometry.fields import CompositionField, fourier_coeffs
from kane3d.materials.database import (
    EllipticityReport,
    HBAR2_OVER_2M0,
    Kane8Material,
    U_CART_TO_NOVIK,
    check_ellipticity,
)
from kane3d.mechanics.elasticity import StrainField, solve_3d_eshelby_strain
from kane3d.mechanics.pikus_bir import (
    build_strain_pw_matrix,
    pikus_bir_8x8,
    strain_fourier_coeffs,
)

_U = U_CART_TO_NOVIK
_UH = U_CART_TO_NOVIK.conj().T


def _parse_strain_tensor(
    strain_tensor: Union[Sequence[float], np.ndarray, Dict[str, float]],
) -> Tuple[float, float, float, float, float, float]:
    """Parse strain tensor given as 6-tuple (exx,eyy,ezz,eyz,exz,exy), 3x3 array, or dict."""
    if isinstance(strain_tensor, dict):
        return (
            float(strain_tensor["exx"]),
            float(strain_tensor["eyy"]),
            float(strain_tensor["ezz"]),
            float(strain_tensor.get("eyz", 0.0)),
            float(strain_tensor.get("exz", 0.0)),
            float(strain_tensor.get("exy", 0.0)),
        )
    arr = np.asarray(strain_tensor, dtype=np.float64)
    if arr.shape == (6,):
        return tuple(float(v) for v in arr)  # type: ignore[return-value]
    if arr.shape == (3, 3):
        return (
            float(arr[0, 0]),
            float(arr[1, 1]),
            float(arr[2, 2]),
            float(0.5 * (arr[1, 2] + arr[2, 1])),
            float(0.5 * (arr[0, 2] + arr[2, 0])),
            float(0.5 * (arr[0, 1] + arr[1, 0])),
        )
    raise ValueError(
        f"strain_tensor must be a 6-tuple (exx,eyy,ezz,eyz,exz,exy), 3x3 matrix, or dict; got shape {arr.shape}."
    )


def _material_operator_tensors(
    mat: Kane8Material,
    ordering: str = "burt_foreman",
    include_bia: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return exact Novik-basis 8x8 operator tensors (V, L_left, L_right, A) for one material.

    Defines the Hermitian heterogeneous differential operator:
        H = V(r)
            + sum_{j=0..2} [ k_j L_left[j](r) + L_right[j](r) k_j ]
            + sum_{i,j=0..2} k_i A[i, j](r) k_j

    Satisfies:
      - V^H == V
      - L_left[j]^H == L_right[j]
      - A[i, j]^H == A[j, i]
      - In the homogeneous bulk limit, H(k) == bulk_kane8_hamiltonian(k, mat, include_bia=include_bia)
        to machine precision (~1e-16 eV).
    """
    if ordering not in ("burt_foreman", "symmetric"):
        raise ValueError(f"Unknown ordering '{ordering}'. Expected 'burt_foreman' or 'symmetric'.")

    # 1. Exact diagonal potential V in Novik basis
    ev = float(mat.ev_eV)
    ec = float(mat.ec_eV)
    ev_so = ev - float(mat.delta_so_eV)
    V = np.diag(np.array([ec, ec, ev, ev, ev, ev, ev_so, ev_so], dtype=np.complex128))

    # 2. First-order S-P Kane coupling
    P = float(mat.kane_P_eV_nm)
    L_left = np.zeros((3, 8, 8), dtype=np.complex128)
    L_right = np.zeros((3, 8, 8), dtype=np.complex128)
    for j in range(3):
        lr_cart = np.zeros((8, 8), dtype=np.complex128)
        # H_{S, P_j} = P(r) k_j (right operator), H_{P_j, S} = k_j P(r) (left operator)
        lr_cart[0, 2 + j] = P
        lr_cart[1, 5 + j] = P
        ll_cart = lr_cart.conj().T

        lr_nov = _UH @ lr_cart @ _U
        ll_nov = _UH @ ll_cart @ _U
        if ordering == "burt_foreman":
            L_right[j] = lr_nov
            L_left[j] = ll_nov
        else:
            l_sym = 0.5 * (lr_nov + ll_nov)
            l_sym = 0.5 * (l_sym + l_sym.conj().T)
            L_right[j] = l_sym
            L_left[j] = l_sym

    # 3. Second-order kinetic & Burt-Foreman valence ordering + optional BIA
    c0 = HBAR2_OVER_2M0
    ac = c0 * (1.0 + 2.0 * float(mat.F))
    L_val = -c0 * (float(mat.gamma1) + 4.0 * float(mat.gamma2))
    M_val = -c0 * (float(mat.gamma1) - 2.0 * float(mat.gamma2))
    N_val = -6.0 * c0 * float(mat.gamma3)

    if ordering == "burt_foreman":
        diff = -2.0 * c0 * (3.0 * float(mat.effective_kappa) + 1.0)
        n_plus = 0.5 * (N_val + diff)
        n_minus = 0.5 * (N_val - diff)
    else:
        n_plus = 0.5 * N_val
        n_minus = 0.5 * N_val

    b8v_plus = 0.0
    if include_bia:
        if mat.bia_b8v_plus is None:
            raise ValueError(
                f"Material '{mat.name}' has bia_b8v_plus=None; cannot enable include_bia=True."
            )
        b8v_plus = float(mat.bia_b8v_plus)

    A = np.zeros((3, 3, 8, 8), dtype=np.complex128)
    for i in range(3):
        for j in range(3):
            a_cart = np.zeros((8, 8), dtype=np.complex128)
            if i == j:
                a_cart[0, 0] = ac
                a_cart[1, 1] = ac
                for offset in (2, 5):
                    for alpha in range(3):
                        a_cart[offset + alpha, offset + alpha] = L_val if alpha == i else M_val
            else:
                for offset in (2, 5):
                    a_cart[offset + i, offset + j] = n_plus
                    a_cart[offset + j, offset + i] = n_minus
                if include_bia and b8v_plus != 0.0:
                    # Zincblende Dresselhaus BIA: H_{S, alpha} = i * B8v+ * k_beta * k_gamma
                    # Split symmetrically across (beta, gamma) and (gamma, beta) => (A_ij)^H == A_ji
                    third = 3 - i - j
                    val_bia = 0.5j * b8v_plus
                    a_cart[0, 2 + third] += val_bia
                    a_cart[1, 5 + third] += val_bia
                    a_cart[2 + third, 0] += np.conj(val_bia)
                    a_cart[5 + third, 1] += np.conj(val_bia)
            A[i, j] = _UH @ a_cart @ _U

    return V, L_left, L_right, A


def bulk_kane8_hamiltonian(
    k_nm_inv: Sequence[float] | np.ndarray,
    mat: Kane8Material,
    strain_tensor: Optional[Union[Sequence[float], np.ndarray, Dict[str, float]]] = None,
    include_bia: bool = False,
) -> np.ndarray:
    """Return the exact homogeneous 8x8 Novik Kane Hamiltonian for Cartesian k in nm^-1.

    Matches ``tb_kane8.bulk_hamiltonian`` to <1e-14 eV when ``strain_tensor=None``
    and ``include_bia=False``. Optionally adds 8x8 Pikus-Bir strain and Dresselhaus BIA.
    """
    k = np.asarray(k_nm_inv, dtype=np.float64)
    if k.shape != (3,) or not np.all(np.isfinite(k)):
        raise ValueError(f"k_nm_inv must be a finite 3-vector in nm^-1, got {k_nm_inv}.")

    V, L_left, L_right, A = _material_operator_tensors(
        mat, ordering="symmetric", include_bia=include_bia
    )
    L_tot = L_left + L_right  # (3, 8, 8)
    H = V.copy()
    for j in range(3):
        if k[j] != 0.0:
            H = H + k[j] * L_tot[j]
    for i in range(3):
        if k[i] == 0.0:
            continue
        for j in range(3):
            if k[j] != 0.0:
                H = H + (k[i] * k[j]) * A[i, j]

    if strain_tensor is not None:
        exx, eyy, ezz, eyz, exz, exy = _parse_strain_tensor(strain_tensor)
        H = H + pikus_bir_8x8(exx, eyy, ezz, eyz, exz, exy, mat)

    return 0.5 * (H + H.conj().T)


class PlaneWaveKane8:
    """Spurious-free 3D Plane-Wave 8-band Kane k·p Hamiltonian.

    Parameters
    ----------
    comp_field : CompositionField
        3D periodic composition field ``x(r) in [0, 1]``.
    core_mat, wall_mat : Kane8Material
        Endpoint material parameter cards.
    M : int, default 4
        Spherical plane-wave cutoff ``|n|^2 <= M^2``.
    ordering : {"burt_foreman", "symmetric"}, default "burt_foreman"
        Heterostructure differential operator ordering.
    include_strain : bool, default False
        Include 3D Eshelby / epitaxial Pikus-Bir strain coupling.
    strain_mode : {"eshelby_3d", "epitaxial_001", "none"}, default "eshelby_3d"
        Elasticity boundary condition when ``include_strain=True``.
    strain_field : StrainField, optional
        Precomputed strain field overriding ``solve_3d_eshelby_strain``.
    include_bia : bool, default False
        Include zincblende Dresselhaus bulk inversion asymmetry (BIA).
    enforce_ellipticity : bool, default True
        Raise ``ValueError`` if Veprek-Steiger-Witzigmann ellipticity fails.
    basis_mode : {"auto", "3d", "1d_z"}, default "auto"
        Plane-wave basis dimensionality.
    n_fft : int, optional
        Override alias-free 3D-FFT grid size (must satisfy ``n_fft >= 4*M + 1``).
    force_fft : bool, default False
        Forwarded to ``fourier_coeffs(comp_field, ..., force_fft=force_fft)``
        in both dense matrix assembly and matrix-free 3D-FFT setup.
        When ``False`` (default), uses closed-form analytic Fourier coefficients
        for sharp box/slab morphologies (``200_cage``, ``1d_qw``).
        When ``True``, uses the cell-centered 3D FFT of ``comp_field.field_x``
        for all morphologies, achieving ``<1e-15 eV`` bit-exact parity with
        ``kane3d.jax_backend.kane8_jax``.
    """

    layout: str = "pw_major"

    def __init__(
        self,
        comp_field: CompositionField,
        core_mat: Kane8Material,
        wall_mat: Kane8Material,
        M: int = 4,
        ordering: str = "burt_foreman",
        include_strain: bool = False,
        strain_mode: str = "eshelby_3d",
        strain_field: Optional[StrainField] = None,
        include_bia: bool = False,
        enforce_ellipticity: bool = True,
        basis_mode: str = "auto",
        n_fft: Optional[int] = None,
        force_fft: bool = False,
    ) -> None:
        if ordering not in ("burt_foreman", "symmetric"):
            raise ValueError(
                f"Unknown ordering '{ordering}'. Expected 'burt_foreman' or 'symmetric'."
            )
        if int(M) < 0:
            raise ValueError(f"Plane-wave cutoff M must be >= 0, got {M}.")
        if basis_mode not in ("auto", "3d", "1d_z"):
            raise ValueError(
                f"Unknown basis_mode '{basis_mode}'. Expected 'auto', '3d', or '1d_z'."
            )

        # Veprek-Steiger-Witzigmann (2007) continuum ellipticity check
        rep_core = check_ellipticity(core_mat, ordering=ordering)
        rep_wall = check_ellipticity(wall_mat, ordering=ordering)
        self.ellipticity_reports: Dict[str, EllipticityReport] = {
            "core": rep_core,
            "wall": rep_wall,
        }
        if enforce_ellipticity and (not rep_core.is_elliptic or not rep_wall.is_elliptic):
            msgs = list(rep_core.warnings) + list(rep_wall.warnings)
            raise ValueError(
                "Non-elliptic 8-band Kane material parameters detected (risk of spurious wing bands): "
                + "; ".join(msgs)
            )

        self.comp_field = comp_field
        self.core_mat = core_mat
        self.wall_mat = wall_mat
        self.a_nm = float(comp_field.a_nm)
        self.xbar = float(comp_field.xbar)
        self.M = int(M)
        self.ordering = ordering
        self.include_bia = bool(include_bia)
        self.enforce_ellipticity = bool(enforce_ellipticity)
        self.force_fft = bool(force_fft)

        # Determine 1D vs 3D plane-wave basis
        resolved_basis = (
            "1d_z" if (basis_mode == "auto" and comp_field.morphology == "1d_qw") else
            ("3d" if basis_mode == "auto" else basis_mode)
        )
        self.basis_mode = resolved_basis

        if resolved_basis == "1d_z":
            nz = np.arange(-self.M, self.M + 1, dtype=np.int64)
            zeros = np.zeros_like(nz)
            self.n_vecs = np.stack([zeros, zeros, nz], axis=-1)
        else:
            rng = np.arange(-self.M, self.M + 1, dtype=np.int64)
            gx, gy, gz = np.meshgrid(rng, rng, rng, indexing="ij")
            grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
            mask = np.sum(grid ** 2, axis=-1) <= self.M * self.M
            self.n_vecs = grid[mask]

        self.n_pw = int(len(self.n_vecs))
        self.dim = 8 * self.n_pw
        self.G_vecs = (2.0 * math.pi / self.a_nm) * self.n_vecs.astype(np.float64)

        # Operator tensors for core, wall, mean, and delta (linear in local x)
        self._V_c, self._Ll_c, self._Lr_c, self._A_c = _material_operator_tensors(
            core_mat, ordering=ordering, include_bia=self.include_bia
        )
        V_w, Ll_w, Lr_w, A_w = _material_operator_tensors(
            wall_mat, ordering=ordering, include_bia=self.include_bia
        )
        self._dV = V_w - self._V_c
        self._dLl = Ll_w - self._Ll_c
        self._dLr = Lr_w - self._Lr_c
        self._dA = A_w - self._A_c

        self._V_m = self._V_c + self.xbar * self._dV
        self._Ll_m = self._Ll_c + self.xbar * self._dLl
        self._Lr_m = self._Lr_c + self.xbar * self._dLr
        self._A_m = self._A_c + self.xbar * self._dA

        # Flatten the 16 delta operators [dV, dLl(3), dLr(3), dA(9)] and prune exact zeros
        d_all = np.concatenate(
            [
                self._dV[None, :, :],
                self._dLl,
                self._dLr,
                self._dA.reshape(9, 8, 8),
            ],
            axis=0,
        )  # (16, 8, 8)
        self._active_d_idx = np.flatnonzero(np.max(np.abs(d_all), axis=(1, 2)) > 0.0)
        self._D_active = d_all[self._active_d_idx].copy()

        # Bulk core (and mean) flattened 16-operator tables for fast diagonal assembly
        # Bulk only depends on 1 + 3 + 9 -> actually 1 + 3 + 6 (symmetric q_i q_j),
        # using 10 terms [V, L_tot(3), A_ii(3), A_ij+A_ji (3)]
        self._D_core_bulk = self._pack_bulk_terms(self._V_c, self._Ll_c + self._Lr_c, self._A_c)
        self._D_mean_bulk = self._pack_bulk_terms(self._V_m, self._Ll_m + self._Lr_m, self._A_m)

        # Strain setup
        self.strain_mode = str(strain_mode).strip().lower()
        self.include_strain = bool(include_strain) and (self.strain_mode != "none")
        if self.include_strain:
            if strain_field is not None:
                self.strain_field: Optional[StrainField] = strain_field
            else:
                self.strain_field = solve_3d_eshelby_strain(
                    comp_field.field_x,
                    self.a_nm,
                    core_mat,
                    wall_mat,
                    mode=self.strain_mode,
                )
        else:
            self.strain_field = None

        # Choose alias-free FFT shape (L >= 4*M + 1 guarantees exact circular convolution for all G_a - G_b)
        min_len = max(1, 4 * self.M + 1)
        if n_fft is not None:
            if int(n_fft) < min_len:
                raise ValueError(
                    f"n_fft={n_fft} is smaller than alias-free minimum 4*M+1={min_len} for M={self.M}."
                )
            fft_len = int(n_fft)
        else:
            fft_len = int(sp_fft.next_fast_len(min_len))

        if self.basis_mode == "1d_z":
            self.n_fft_shape: Tuple[int, int, int] = (1, 1, fft_len)
        else:
            self.n_fft_shape = (fft_len, fft_len, fft_len)

        # Lazy caches (avoid allocating dense N_pw x N_pw unless explicit build_matrix is called)
        self._X_mat: Optional[np.ndarray] = None
        self._H_pb_pw: Optional[np.ndarray] = None
        self._H_pb_dc: Optional[np.ndarray] = None
        self._dx_real: Optional[np.ndarray] = None
        self._dH_pb_real: Optional[np.ndarray] = None
        self._mffft_k_cache: Dict[Tuple[float, float, float], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @staticmethod
    def _pack_bulk_terms(V: np.ndarray, L_tot: np.ndarray, A: np.ndarray) -> np.ndarray:
        """Pack 10 bulk Hermitian operators: [V, Lx, Ly, Lz, Axx, Ayy, Azz, Axy+Ayx, Axz+Azx, Ayz+Azy]."""
        return np.stack(
            [
                V,
                L_tot[0],
                L_tot[1],
                L_tot[2],
                A[0, 0],
                A[1, 1],
                A[2, 2],
                A[0, 1] + A[1, 0],
                A[0, 2] + A[2, 0],
                A[1, 2] + A[2, 1],
            ],
            axis=0,
        )

    def _eval_bulk_diag(self, q: np.ndarray, D_bulk: np.ndarray) -> np.ndarray:
        """Evaluate bulk 8x8 blocks (N_pw, 8, 8) at wavevectors q (N_pw, 3)."""
        c = np.empty((self.n_pw, 10), dtype=np.float64)
        c[:, 0] = 1.0
        c[:, 1:4] = q
        c[:, 4:7] = q * q
        c[:, 7] = q[:, 0] * q[:, 1]
        c[:, 8] = q[:, 0] * q[:, 2]
        c[:, 9] = q[:, 1] * q[:, 2]
        return np.tensordot(c, D_bulk, axes=([1], [0]))

    def _q_vecs(self, k_frac: Sequence[float]) -> np.ndarray:
        kf = np.asarray(k_frac, dtype=np.float64)
        if kf.shape != (3,) or not np.all(np.isfinite(kf)):
            raise ValueError(f"k_frac must be a finite 3-vector, got {k_frac}.")
        k_cart = (2.0 * math.pi / self.a_nm) * kf
        return self.G_vecs + k_cart[None, :]

    def _ensure_dense_tables(self) -> None:
        if self._X_mat is None:
            diff = self.n_vecs[:, None, :] - self.n_vecs[None, :, :]
            X = fourier_coeffs(self.comp_field, diff, force_fft=self.force_fft)
            # Enforce exact Hermitian matrix symmetry X[b, a]* == X[a, b]
            self._X_mat = 0.5 * (X + X.conj().T)
        if self.include_strain and self._H_pb_pw is None:
            assert self.strain_field is not None
            self._H_pb_pw = build_strain_pw_matrix(
                self.strain_field,
                self.comp_field.field_x,
                self.core_mat,
                self.wall_mat,
                self.n_vecs,
            )
            # DC component H_PB(0) is on the diagonal [0, 0]
            self._H_pb_dc = self._H_pb_pw[0, 0].copy()

    def _ensure_pb_dc(self) -> Optional[np.ndarray]:
        if not self.include_strain:
            return None
        if self._H_pb_dc is None:
            assert self.strain_field is not None
            dc = strain_fourier_coeffs(
                self.strain_field,
                self.comp_field.field_x,
                self.core_mat,
                self.wall_mat,
                np.array([[0, 0, 0]], dtype=np.int64),
            )[0]
            self._H_pb_dc = 0.5 * (dc + dc.conj().T)
        return self._H_pb_dc

    def _ensure_mffft_grids(self) -> None:
        if self._dx_real is not None:
            return
        nx, ny, nz = self.n_fft_shape
        n_tot = float(nx * ny * nz)

        # Build integer frequency table for all active differences |dn_i| <= 2*M
        rng_x = np.array([0], dtype=np.int64) if nx == 1 else np.arange(-2 * self.M, 2 * self.M + 1, dtype=np.int64)
        rng_y = np.array([0], dtype=np.int64) if ny == 1 else np.arange(-2 * self.M, 2 * self.M + 1, dtype=np.int64)
        rng_z = np.arange(-2 * self.M, 2 * self.M + 1, dtype=np.int64)

        gx, gy, gz = np.meshgrid(rng_x, rng_y, rng_z, indexing="ij")
        diff_grid = np.stack([gx, gy, gz], axis=-1)  # (Dx, Dy, Dz, 3)

        dx_vals = fourier_coeffs(self.comp_field, diff_grid, force_fft=self.force_fft)
        # Remove DC mean xbar (handled analytically inside H_mean)
        zero_idx = (
            0 if nx == 1 else 2 * self.M,
            0 if ny == 1 else 2 * self.M,
            2 * self.M,
        )
        dx_vals[zero_idx] -= self.xbar

        dx_k = np.zeros((nx, ny, nz), dtype=np.complex128)
        ix_d = np.mod(gx, nx)
        iy_d = np.mod(gy, ny)
        iz_d = np.mod(gz, nz)
        dx_k[ix_d, iy_d, iz_d] = dx_vals
        self._dx_real = (sp_fft.ifftn(dx_k) * n_tot).real.astype(np.float64, copy=False)

        if self.include_strain:
            assert self.strain_field is not None
            pb_vals = strain_fourier_coeffs(
                self.strain_field,
                self.comp_field.field_x,
                self.core_mat,
                self.wall_mat,
                diff_grid,
            )
            dc = pb_vals[zero_idx].copy()
            self._H_pb_dc = 0.5 * (dc + dc.conj().T)
            pb_vals[zero_idx] = 0.0

            pb_k = np.zeros((nx, ny, nz, 8, 8), dtype=np.complex128)
            pb_k[ix_d, iy_d, iz_d] = pb_vals
            pb_r = sp_fft.ifftn(pb_k, axes=(0, 1, 2)) * n_tot
            # Enforce pointwise Hermiticity in real space
            self._dH_pb_real = 0.5 * (pb_r + np.swapaxes(pb_r.conj(), -1, -2))

    def build_matrix(self, k_frac: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
        """Assemble the exact Hermitian (8*N_pw, 8*N_pw) complex128 plane-wave Hamiltonian."""
        self._ensure_dense_tables()
        assert self._X_mat is not None
        q = self._q_vecs(k_frac)  # (N_pw, 3)
        N = self.n_pw
        X = self._X_mat

        # Build scalar coefficient matrices only for active non-zero operator channels
        n_act = len(self._active_d_idx)
        S = np.empty((n_act, N, N), dtype=np.complex128)
        for pos, ch in enumerate(self._active_d_idx):
            if ch == 0:
                S[pos] = X
            elif 1 <= ch <= 3:
                j = int(ch - 1)
                S[pos] = q[:, j : j + 1] * X
            elif 4 <= ch <= 6:
                j = int(ch - 4)
                S[pos] = q[None, :, j] * X
            else:
                flat = int(ch - 7)
                i, j = divmod(flat, 3)
                S[pos] = (q[:, i : i + 1] * q[None, :, j]) * X

        if n_act > 0:
            H4 = np.tensordot(S, self._D_active, axes=([0], [0]))  # (N, N, 8, 8)
        else:
            H4 = np.zeros((N, N, 8, 8), dtype=np.complex128)

        # Add bulk core diagonal blocks H_core(q_a)
        H_core_diag = self._eval_bulk_diag(q, self._D_core_bulk)
        idx = np.arange(N)
        H4[idx, idx] += H_core_diag

        if self.include_strain:
            assert self._H_pb_pw is not None
            H4 += self._H_pb_pw

        H = H4.transpose(0, 2, 1, 3).reshape(8 * N, 8 * N)
        return H

    def velocity_matrices(
        self, k_frac: Sequence[float] = (0.0, 0.0, 0.0)
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return exact analytic velocity operators (dH/dk_x, dH/dk_y, dH/dk_z) in eV*nm.

        Differentiates ``build_matrix(k_frac)`` analytically with respect to Cartesian
        wavevector k (in nm^-1), supporting both symmetric and Burt-Foreman ordering
        and optional BIA. Strain potential is k-independent and contributes zero.
        """
        self._ensure_dense_tables()
        assert self._X_mat is not None
        q = self._q_vecs(k_frac)  # (N_pw, 3)
        N = self.n_pw
        X = self._X_mat
        idx = np.arange(N)

        dL_tot = self._dLl + self._dLr  # (3, 8, 8)
        L_c_tot = self._Ll_c + self._Lr_c  # (3, 8, 8)

        # Precompute 7 scalar matrices: [X, q_{a,0}X, q_{a,1}X, q_{a,2}X, q_{b,0}X, q_{b,1}X, q_{b,2}X]
        S_all = np.empty((7, N, N), dtype=np.complex128)
        S_all[0] = X
        for j in range(3):
            S_all[1 + j] = q[:, j : j + 1] * X
            S_all[4 + j] = q[None, :, j] * X

        mats = []
        for mu in range(3):
            # Heterostructure contribution:
            #   dH_het / dk_mu = dL_tot[mu]*X + sum_i (q_{a,i} X) dA[i, mu] + sum_j (q_{b,j} X) dA[mu, j]
            D_mu = np.stack(
                [
                    dL_tot[mu],
                    self._dA[0, mu],
                    self._dA[1, mu],
                    self._dA[2, mu],
                    self._dA[mu, 0],
                    self._dA[mu, 1],
                    self._dA[mu, 2],
                ],
                axis=0,
            )  # (7, 8, 8)
            act = np.flatnonzero(np.max(np.abs(D_mu), axis=(1, 2)) > 0.0)
            if len(act) > 0:
                V4 = np.tensordot(S_all[act], D_mu[act], axes=([0], [0]))
            else:
                V4 = np.zeros((N, N, 8, 8), dtype=np.complex128)

            # Bulk core diagonal derivative: L_c_tot[mu] + sum_j q_{a,j} (A_c[mu, j] + A_c[j, mu])
            c_diag = np.empty((N, 4), dtype=np.float64)
            c_diag[:, 0] = 1.0
            c_diag[:, 1:4] = q
            D_c_mu = np.stack(
                [
                    L_c_tot[mu],
                    self._A_c[mu, 0] + self._A_c[0, mu],
                    self._A_c[mu, 1] + self._A_c[1, mu],
                    self._A_c[mu, 2] + self._A_c[2, mu],
                ],
                axis=0,
            )
            V4[idx, idx] += np.tensordot(c_diag, D_c_mu, axes=([1], [0]))
            mats.append(V4.transpose(0, 2, 1, 3).reshape(8 * N, 8 * N))

        return mats[0], mats[1], mats[2]

    def _prepare_mffft_k(
        self, k_frac: Sequence[float]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Prepare (and cache) per-k arrays (q, H_mean, B_stack) for matrix-free FFT matvec."""
        self._ensure_mffft_grids()
        kf_tuple = (float(k_frac[0]), float(k_frac[1]), float(k_frac[2]))
        cached = self._mffft_k_cache.get(kf_tuple)
        if cached is not None:
            return cached

        q = self._q_vecs(kf_tuple)  # (N_pw, 3)
        H_mean = self._eval_bulk_diag(q, self._D_mean_bulk)  # (N_pw, 8, 8)
        pb_dc = self._ensure_pb_dc()
        if pb_dc is not None:
            H_mean = H_mean + pb_dc[None, :, :]

        # Channel 0 (post-multiplied by 1): dV + sum_j q_{b,j} * dLr[j]
        B0 = np.broadcast_to(self._dV[None, :, :], (self.n_pw, 8, 8)).copy()
        for j in range(3):
            B0 += q[:, j, None, None] * self._dLr[j][None, :, :]

        # Channels 1..3 (post-multiplied by q_{a,i}): dLl[i] + sum_j q_{b,j} * dA[i, j]
        B_list = [B0]
        for i in range(3):
            Bi = np.broadcast_to(self._dLl[i][None, :, :], (self.n_pw, 8, 8)).copy()
            for j in range(3):
                Bi += q[:, j, None, None] * self._dA[i, j][None, :, :]
            B_list.append(Bi)

        B_stack = np.concatenate(B_list, axis=1)  # (N_pw, 32, 8)
        if len(self._mffft_k_cache) >= 16:
            self._mffft_k_cache.clear()
        self._mffft_k_cache[kf_tuple] = (q, H_mean, B_stack)
        return q, H_mean, B_stack

    def make_mffft_operator(
        self,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        fft_workers: int = 1,
    ) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], np.ndarray]:
        """Build fast matrix-free 3D-FFT matvec/matmat callables and exact H_mean blocks."""
        q, H_mean, B_stack = self._prepare_mffft_k(k_frac)
        nx, ny, nz = self.n_fft_shape
        ix = np.mod(self.n_vecs[:, 0], nx)
        iy = np.mod(self.n_vecs[:, 1], ny)
        iz = np.mod(self.n_vecs[:, 2], nz)
        dx = self._dx_real
        assert dx is not None
        dH_pb = self._dH_pb_real
        has_strain = self.include_strain and (dH_pb is not None)
        n_pw = self.n_pw
        qx, qy, qz = q[:, 0:1], q[:, 1:2], q[:, 2:3]

        buf_1d = np.zeros((32, nx, ny, nz), dtype=np.complex128)
        pbuf_1d = np.zeros((8, nx, ny, nz), dtype=np.complex128) if has_strain else None

        def apply_1d(v: np.ndarray) -> np.ndarray:
            psi = np.asarray(v, dtype=np.complex128).reshape(n_pw, 8, 1)
            out = (H_mean @ psi)[:, :, 0]  # (n_pw, 8)
            chi = (B_stack @ psi)[:, :, 0]  # (n_pw, 32)

            buf_1d.fill(0.0)
            buf_1d[:, ix, iy, iz] = chi.T
            rb = sp_fft.ifftn(buf_1d, axes=(1, 2, 3), workers=fft_workers)
            rb *= dx[None, :, :, :]

            if has_strain:
                assert pbuf_1d is not None
                pbuf_1d.fill(0.0)
                pbuf_1d[:, ix, iy, iz] = psi[:, :, 0].T
                pr = sp_fft.ifftn(pbuf_1d, axes=(1, 2, 3), workers=fft_workers)  # (8, nx, ny, nz)
                # Pointwise 8x8 local strain potential: sum_b dH_pb[x,y,z,a,b] * pr[b,x,y,z]
                rb[:8] += np.einsum("xyzab,bxyz->axyz", dH_pb, pr, optimize=True)

            kb = sp_fft.fftn(rb, axes=(1, 2, 3), workers=fft_workers)
            g = kb[:, ix, iy, iz].T.reshape(n_pw, 4, 8)
            out += g[:, 0, :] + qx * g[:, 1, :] + qy * g[:, 2, :] + qz * g[:, 3, :]
            return out.ravel()

        def apply_mat(X: np.ndarray) -> np.ndarray:
            arr = np.asarray(X, dtype=np.complex128)
            if arr.ndim == 1:
                return apply_1d(arr)
            cols = arr.shape[1]
            psi = arr.reshape(n_pw, 8, cols)
            out = H_mean @ psi  # (n_pw, 8, cols)
            chi = B_stack @ psi  # (n_pw, 32, cols)

            chunk = 4
            for s in range(0, cols, chunk):
                e = min(cols, s + chunk)
                m = e - s
                buf = np.zeros((m, 32, nx, ny, nz), dtype=np.complex128)
                buf[:, :, ix, iy, iz] = chi[:, :, s:e].transpose(2, 1, 0)
                rb = sp_fft.ifftn(buf, axes=(2, 3, 4), workers=fft_workers)
                rb *= dx[None, None, :, :, :]

                if has_strain:
                    pbuf = np.zeros((m, 8, nx, ny, nz), dtype=np.complex128)
                    pbuf[:, :, ix, iy, iz] = psi[:, :, s:e].transpose(2, 1, 0)
                    pr = sp_fft.ifftn(pbuf, axes=(2, 3, 4), workers=fft_workers)
                    rb[:, :8] += np.einsum("xyzab,mbxyz->maxyz", dH_pb, pr, optimize=True)

                kb = sp_fft.fftn(rb, axes=(2, 3, 4), workers=fft_workers)
                g = kb[:, :, ix, iy, iz].transpose(2, 1, 0).reshape(n_pw, 4, 8, m)
                out[:, :, s:e] += (
                    g[:, 0]
                    + qx[:, :, None] * g[:, 1]
                    + qy[:, :, None] * g[:, 2]
                    + qz[:, :, None] * g[:, 3]
                )
            return out.reshape(8 * n_pw, cols)

        return apply_1d, apply_mat, H_mean

    def matvec_mffft(
        self,
        k_frac: Sequence[float],
        vec: np.ndarray,
        fft_workers: int = 1,
    ) -> np.ndarray:
        """Apply H(k_frac) to vector(s) ``vec`` via exact matrix-free 3D-FFT."""
        apply_1d, apply_mat, _ = self.make_mffft_operator(k_frac, fft_workers=fft_workers)
        arr = np.asarray(vec, dtype=np.complex128)
        if arr.ndim == 1:
            return apply_1d(arr)
        return apply_mat(arr)

    def bulk_preconditioner(
        self,
        k_frac: Sequence[float],
        shift_z: complex,
        power: int = 1,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return an O(N_pw) exact 8x8 bulk-block inverse (H_xbar(k+G) - z I)^{-1} callable (zero FFTs)."""
        q = self._q_vecs(k_frac)
        H_mean = self._eval_bulk_diag(q, self._D_mean_bulk)
        pb_dc = self._ensure_pb_dc()
        if pb_dc is not None:
            H_mean = H_mean + pb_dc[None, :, :]

        eye8 = np.eye(8, dtype=np.complex128)[None, :, :]
        shifted = H_mean - complex(shift_z) * eye8
        try:
            invA = np.linalg.inv(shifted)
        except np.linalg.LinAlgError:
            # Tiny imaginary safeguard if real shift coincides with an exact bulk eigenvalue
            invA = np.linalg.inv(shifted - 1e-10j * eye8)

        if power == 2:
            invA = invA @ invA.conj().transpose(0, 2, 1)
        elif power != 1:
            raise ValueError(f"power must be 1 or 2, got {power}.")

        n_pw = self.n_pw

        def apply_prec(X: np.ndarray) -> np.ndarray:
            arr = np.asarray(X, dtype=np.complex128)
            if arr.ndim == 1:
                return (invA @ arr.reshape(n_pw, 8, 1)).ravel()
            cols = arr.shape[1]
            return (invA @ arr.reshape(n_pw, 8, cols)).reshape(8 * n_pw, cols)

        return apply_prec

    def orbital_weights(self, eigvecs: np.ndarray) -> Dict[str, np.ndarray]:
        """Project pw_major eigenvectors ``(8*N_pw, n_states)`` onto Γ6, Γ8 (HH/LH), Γ7."""
        arr = np.asarray(eigvecs, dtype=np.complex128)
        single = arr.ndim == 1
        if single:
            arr = arr[:, None]
        v = arr.reshape(self.n_pw, 8, -1)
        w = np.sum(np.abs(v) ** 2, axis=0, dtype=np.float64)  # (8, n_states)
        tot = np.sum(w, axis=0, keepdims=True)
        w = w / np.where(tot > 0.0, tot, 1.0)
        out = {
            "g6": w[0] + w[1],
            "g8_hh": w[2] + w[5],
            "g8_lh": w[3] + w[4],
            "g8": w[2] + w[3] + w[4] + w[5],
            "g7": w[6] + w[7],
        }
        if single:
            return {k: val[0] for k, val in out.items()}
        return out

    def high_k_weights(
        self, eigvecs: np.ndarray, k_frac: Sequence[float] = (0.0, 0.0, 0.0)
    ) -> Dict[str, np.ndarray]:
        """Compute outer-PW-shell weight (|n| > M - 0.5) and FD-N=8 Nyquist-cutoff weight."""
        arr = np.asarray(eigvecs, dtype=np.complex128)
        if arr.ndim == 1:
            arr = arr[:, None]
        v = arr.reshape(self.n_pw, 8, -1)
        pw_prob = np.sum(np.abs(v) ** 2, axis=1, dtype=np.float64)  # (N_pw, n_states)
        norm = np.sum(pw_prob, axis=0, keepdims=True)
        pw_prob = pw_prob / np.where(norm > 0.0, norm, 1.0)

        if self.M > 0:
            n_norm = np.linalg.norm(self.n_vecs.astype(np.float64), axis=1)
            outer_mask = n_norm > (self.M - 0.5)
            outer_w = np.sum(pw_prob[outer_mask], axis=0)
        else:
            outer_w = np.zeros(pw_prob.shape[1], dtype=np.float64)

        q_abs = np.abs(self._q_vecs(k_frac))
        fd8_cut = 3.0 * math.pi / (4.0 * (self.a_nm / 8.0))
        fd8_mask = np.any(q_abs >= fd8_cut, axis=1)
        fd8_w = np.sum(pw_prob[fd8_mask], axis=0) if np.any(fd8_mask) else np.zeros_like(outer_w)

        return {
            "outer_shell": outer_w,
            "fd8_cutoff": fd8_w,
        }

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        # Drop transient per-k cache when pickling for spawn worker pools
        state["_mffft_k_cache"] = {}
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._mffft_k_cache = {}
