"""Quantum geometry, nonlinear optical/Hall responses, surface Green's functions, and spectral localizer.

Phase-2 topological and quantum-geometric analysis suite:
- ``compute_quantum_geometric_tensor``: exact multiband Kubo formula for the
  Quantum Geometric Tensor ``Q_{ab} = g_{ab} - (i/2) Omega_{ab}``, returning the
  symmetric positive-semidefinite quantum metric ``g_{ab}``, antisymmetric Berry
  curvature ``Omega_{ab}``, axial vector ``omega_vec = (Omega_yz, Omega_zx, Omega_xy)``,
  and quantum-geometry determinant bound margin ``det(g_2x2) - (1/4) Omega_xy^2 >= 0``.
- ``compute_berry_curvature_dipole``: Sodemann-Fu Berry Curvature Dipole (BCD)
  tensor ``D_{ab} = int (d^3k/(2pi)^3) (-df/dE) v_a Omega_b`` governing the
  nonlinear Hall effect in inversion-broken TR-symmetric materials.
- ``compute_cpge_injection_tensor``: Circular Photogalvanic Effect (CPGE)
  injection-current tensor ``beta_{ab}(omega)`` using exact interband position
  matrix elements ``r_{nm}^a = v_{nm}^a / (i(E_n - E_m))``.
- ``sancho_rubio_surface_greens_function``: exact iterative Sancho-Rubio
  decimation for semi-infinite slab surface Green's function ``G_surf(E)`` and
  surface/bulk spectral functions ``A_surf(E)``, ``A_bulk(E)``.
- ``compute_spectral_localizer``: Terry Loring's Clifford Spectral Localizer
  ``L_kappa(r_0, E_0)`` in 2D (Class A/AII) and 3D (Class AII/AIII), returning
  the localizer gap ``mu_loc = sigma_min(L_kappa)`` and real-space topological index.

Conventions
-----------
- Energies in eV, lengths in nm, wavevectors in ``nm^-1``.
- Velocity operators ``vx, vy, vz`` are ``dH/dk_alpha = hbar * v_alpha`` in ``eV * nm``
  (matching ``PlaneWaveKane8.velocity_matrices`` and ``kane3d.observables.optics``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg, sparse as sp
from scipy.sparse.linalg import eigsh

from kane3d.observables.optics import (
    _apply_velocity_operator,
    _broadened_delta,
    _fermi_dirac,
    _minus_df_de,
)
from kane3d.topology.invariants import _normalize_occupied_indices

# Fundamental SI constants (CODATA 2018)
_E_CHARGE: float = 1.602176634e-19         # C
_HBAR_SI: float = 1.0545718176461565e-34   # J * s
_KB_EV_PER_K: float = 8.617333262145e-5    # eV / K

# CPGE SI prefactor: pi * e^3 / hbar^2 in A * V^-2 * s^-1 when (dv, r, delta, V) are in (eV, nm)
CPGE_PREFACTOR_SI: float = math.pi * (_E_CHARGE**3) / (_HBAR_SI**2)

# Pauli matrices
_SX: np.ndarray = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY: np.ndarray = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
_SZ: np.ndarray = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_I2: np.ndarray = np.eye(2, dtype=np.complex128)

# 3D Dirac Clifford representation (matching spectral_localizer.py):
#   Gamma_1 = sx kron sx, Gamma_2 = sy kron sx, Gamma_3 = sz kron sx, Gamma_0 = I2 kron sz
_GAMMA1: np.ndarray = np.kron(_SX, _SX)
_GAMMA2: np.ndarray = np.kron(_SY, _SX)
_GAMMA3: np.ndarray = np.kron(_SZ, _SX)
_GAMMA0: np.ndarray = np.kron(_I2, _SZ)

# Levi-Civita tensor epsilon_{bcd}
_LEVI_CIVITA: np.ndarray = np.zeros((3, 3, 3), dtype=np.float64)
_LEVI_CIVITA[0, 1, 2] = _LEVI_CIVITA[1, 2, 0] = _LEVI_CIVITA[2, 0, 1] = 1.0
_LEVI_CIVITA[0, 2, 1] = _LEVI_CIVITA[2, 1, 0] = _LEVI_CIVITA[1, 0, 2] = -1.0


def compute_quantum_geometric_tensor(
    energies: np.ndarray,
    eigvecs: np.ndarray,
    vx: Any,
    vy: Any,
    vz: Any,
    occupied_indices: Union[Sequence[int], np.ndarray],
    eta_eV: float = 1e-4,
) -> Dict[str, Any]:
    """Compute the exact multiband Quantum Geometric Tensor (QGT) via the Kubo formula.

    Evaluates:

        Q_{ab} = sum_{n in occ, m not in occ}
                    <n|v_a|m> <m|v_b|n> / ((E_m - E_n)^2 + eta^2)

    where ``v_a = dH/dk_a`` (in ``eV * nm``). Decomposes ``Q_{ab} = g_{ab} - (i/2) Omega_{ab}``
    into the real symmetric positive-semidefinite quantum metric ``g_{ab} = Re(Q_{ab})``
    and real antisymmetric Berry curvature ``Omega_{ab} = -2 Im(Q_{ab})`` (in ``nm^2``),
    and verifies the fundamental quantum-geometry determinant bound
    ``det(g_{2x2}) - (1/4) Omega_{xy}^2 >= 0``.

    Supports both single-k inputs (``energies`` 1D, ``eigvecs`` 2D) and batched
    multi-k inputs (``energies`` 2D, ``eigvecs`` 3D).

    Parameters
    ----------
    energies : np.ndarray
        Eigenenergies in eV, shape ``(n_bands,)`` or ``(n_k, n_bands)``.
    eigvecs : np.ndarray
        Eigenvectors, shape ``(n_dim, n_bands)`` or ``(n_k, n_dim, n_bands)``.
    vx, vy, vz : array, sparse matrix, LinearOperator, sequence, callable, or None
        Velocity operators ``dH/dk_a`` in ``eV * nm`` (None treated as zero).
    occupied_indices : sequence of int or bool mask
        Occupied band indices.
    eta_eV : float, default 1e-4
        Non-negative regularization parameter ``eta`` in eV.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys:
        - ``"qgt"``: complex128 ``(3, 3)`` (or ``(n_k, 3, 3)``) tensor ``Q_{ab}``
        - ``"metric_g"``: float64 ``(3, 3)`` (or ``(n_k, 3, 3)``) quantum metric ``g_{ab}``
        - ``"berry_curvature"``: float64 ``(3, 3)`` (or ``(n_k, 3, 3)``) ``Omega_{ab}``
        - ``"omega_vec"``: float64 ``(3,)`` (or ``(n_k, 3)``) ``(Omega_yz, Omega_zx, Omega_xy)``
        - ``"inequality_margin"``: float (or ``(n_k,)``) ``det(g_xy) - 0.25 * Omega_xy^2``
        - ``"inequality_margins_all"``: ``(3,)`` (or ``(n_k, 3)``) for ``(xy, yz, zx)`` planes
        - ``"trace_bound_margin"``: float (or ``(n_k,)``) ``(g_xx + g_yy) - |Omega_xy|``
    """
    eta = float(eta_eV)
    if not math.isfinite(eta) or eta < 0.0:
        raise ValueError(f"eta_eV must be finite and >= 0, got {eta_eV}.")

    e_arr = np.asarray(energies, dtype=np.float64)
    v_arr = np.asarray(eigvecs, dtype=np.complex128)
    single_k = e_arr.ndim == 1
    if single_k:
        if v_arr.ndim != 2:
            raise ValueError(f"For 1D energies {e_arr.shape}, eigvecs must be 2D, got {v_arr.shape}.")
        e_arr = e_arr[None, :]
        v_arr = v_arr[None, :, :]
    elif e_arr.ndim == 2:
        if v_arr.ndim != 3 or v_arr.shape[0] != e_arr.shape[0]:
            raise ValueError(f"eigvecs shape {v_arr.shape} incompatible with energies {e_arr.shape}.")
    else:
        raise ValueError(f"energies must be 1D or 2D, got shape {e_arr.shape}.")

    n_k, n_bands = e_arr.shape
    if v_arr.shape[2] != n_bands:
        raise ValueError(f"eigvecs band count {v_arr.shape[2]} != energies band count {n_bands}.")

    occ = _normalize_occupied_indices(occupied_indices, n_bands)
    occ_mask = np.zeros(n_bands, dtype=bool)
    occ_mask[occ] = True
    unocc = np.flatnonzero(~occ_mask)

    qgt_all = np.zeros((n_k, 3, 3), dtype=np.complex128)
    eta2 = eta * eta

    if unocc.size > 0:
        for ki in range(n_k):
            u_occ = v_arr[ki][:, occ]      # (n_dim, n_occ)
            u_unocc = v_arr[ki][:, unocc]  # (n_dim, n_unocc)
            e_occ = e_arr[ki, occ]
            e_unocc = e_arr[ki, unocc]

            # Denominator (E_m - E_n)^2 + eta^2, shape (n_occ, n_unocc)
            de = e_unocc[None, :] - e_occ[:, None]
            denom = de * de + eta2
            if eta == 0.0 and np.any(denom == 0.0):
                raise ZeroDivisionError("Zero energy denominator with eta_eV=0.0.")
            inv_sqrt_denom = 1.0 / np.sqrt(denom)

            # Build M[a, n, m] = <n | v_a | m> / sqrt((E_m - E_n)^2 + eta^2)
            # Then Q_{ab} = sum_{n,m} M[a, n, m] * conj(M[b, n, m])
            # (since <m | v_b | n> = <n | v_b | m>^*)
            m_stack = np.empty((3, occ.size, unocc.size), dtype=np.complex128)
            for a, op in enumerate((vx, vy, vz)):
                v_unocc = _apply_velocity_operator(op, u_unocc, ki, single_k)
                v_nm = u_occ.conj().T @ v_unocc  # (n_occ, n_unocc)
                m_stack[a] = v_nm * inv_sqrt_denom

            # Exact Hermitian positive-semidefinite Gram matrix
            m_flat = m_stack.reshape(3, -1)
            q_k = m_flat @ m_flat.conj().T
            qgt_all[ki] = 0.5 * (q_k + q_k.conj().T)

    metric_g = qgt_all.real
    metric_g = 0.5 * (metric_g + np.swapaxes(metric_g, -1, -2))
    berry_curv = -2.0 * qgt_all.imag
    berry_curv = 0.5 * (berry_curv - np.swapaxes(berry_curv, -1, -2))

    # Axial vector (Omega_yz, Omega_zx, Omega_xy)
    omega_vec = np.stack(
        [berry_curv[:, 1, 2], berry_curv[:, 2, 0], berry_curv[:, 0, 1]],
        axis=-1,
    )

    # Quantum-geometry determinant inequality: det(g_{ab}) - (1/4) Omega_{ab}^2 >= 0
    margin_xy = (
        metric_g[:, 0, 0] * metric_g[:, 1, 1]
        - metric_g[:, 0, 1] ** 2
        - 0.25 * berry_curv[:, 0, 1] ** 2
    )
    margin_yz = (
        metric_g[:, 1, 1] * metric_g[:, 2, 2]
        - metric_g[:, 1, 2] ** 2
        - 0.25 * berry_curv[:, 1, 2] ** 2
    )
    margin_zx = (
        metric_g[:, 2, 2] * metric_g[:, 0, 0]
        - metric_g[:, 2, 0] ** 2
        - 0.25 * berry_curv[:, 2, 0] ** 2
    )
    margins_all = np.stack([margin_xy, margin_yz, margin_zx], axis=-1)
    trace_margin = (metric_g[:, 0, 0] + metric_g[:, 1, 1]) - np.abs(berry_curv[:, 0, 1])

    if single_k:
        return {
            "qgt": qgt_all[0],
            "metric_g": metric_g[0],
            "berry_curvature": berry_curv[0],
            "omega_vec": omega_vec[0],
            "inequality_margin": float(margin_xy[0]),
            "inequality_margins_all": margins_all[0],
            "trace_bound_margin": float(trace_margin[0]),
        }
    return {
        "qgt": qgt_all,
        "metric_g": metric_g,
        "berry_curvature": berry_curv,
        "omega_vec": omega_vec,
        "inequality_margin": margin_xy,
        "inequality_margins_all": margins_all,
        "trace_bound_margin": trace_margin,
    }


def compute_berry_curvature_dipole(
    omega_grid: np.ndarray,
    energies_grid: np.ndarray,
    fermi_eV: Union[float, Sequence[float], np.ndarray],
    k_grid_spacing_nm_inv: Union[float, Sequence[float]],
    temperature_K: float = 20.0,
    *,
    velocities_grid: Optional[np.ndarray] = None,
    broadening_eV: float = 0.005,
) -> Dict[str, Any]:
    """Compute the Sodemann-Fu Berry Curvature Dipole (BCD) tensor ``D_{ab}``.

    Evaluates the Fermi-surface integral:

        D_{ab} = int_{BZ} (d^d k / (2 pi)^d) sum_n (-df_0/dE) (dE_n/dk_a) Omega_{n, b}

    which is dimensionless in 3D (``d = 3``, lengths in nm, energies in eV) and has
    units of nm in 2D (``d = 2``). Vanishes identically under inversion symmetry and
    is non-zero in inversion-broken time-reversal-symmetric crystals.

    Parameters
    ----------
    omega_grid : np.ndarray
        Berry curvature axial vector ``(Omega_x, Omega_y, Omega_z) = (Omega_yz, Omega_zx, Omega_xy)``
        in ``nm^2`` on a uniform periodic k-mesh:
        - 3D: shape ``(Nx, Ny, Nz, n_bands, 3)`` or ``(Nx, Ny, Nz, 3)`` (single band)
        - 2D: shape ``(Nx, Ny, n_bands, 3)`` or ``(Nx, Ny, 3)`` or ``(Nx, Ny, n_bands)`` (``Omega_z`` only)
    energies_grid : np.ndarray
        Band energies in eV on the matching k-mesh:
        - 3D: ``(Nx, Ny, Nz, n_bands)`` or ``(Nx, Ny, Nz)``
        - 2D: ``(Nx, Ny, n_bands)`` or ``(Nx, Ny)``
    fermi_eV : float or 1D array of floats
        Chemical potential(s) in eV.
    k_grid_spacing_nm_inv : float or sequence of floats
        Uniform reciprocal-space grid spacing(s) ``dk`` in ``nm^-1`` (scalar, 2-tuple, or 3-tuple).
    temperature_K : float, default 20.0
        Electronic temperature in Kelvin (uses exact Fermi-Dirac ``-df/dE`` when ``T > 0``,
        or Gaussian broadening ``broadening_eV`` when ``T == 0``).
    velocities_grid : np.ndarray, optional
        Optional exact analytic band velocities ``dE_n/dk_a`` in ``eV * nm`` with shape
        matching ``omega_grid``. If omitted, computed via periodic central finite differences.
    broadening_eV : float, default 0.005
        Gaussian broadening width used only when ``temperature_K <= 0``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``"bcd_tensor"`` (``(3, 3)`` or ``(n_mu, 3, 3)``),
        ``"bcd_antisym_vec"``, ``"bcd_trace"``, ``"fermi_eV"``, ``"temperature_K"``,
        and ``"dimension"`` (2 or 3).
    """
    e_raw = np.asarray(energies_grid, dtype=np.float64)
    o_raw = np.asarray(omega_grid, dtype=np.float64)

    # Normalize input dimensions to (Nx, Ny, Nz, n_bands) and (Nx, Ny, Nz, n_bands, 3)
    if e_raw.ndim == 4:
        dim = 3
        e_4d = e_raw
        if o_raw.shape != (*e_4d.shape, 3):
            raise ValueError(f"omega_grid shape {o_raw.shape} must match {(*e_4d.shape, 3)}.")
        o_5d = o_raw
    elif e_raw.ndim == 3:
        # Either 3D single-band (Nx, Ny, Nz) or 2D multi-band (Nx, Ny, n_bands)
        if o_raw.ndim == 4 and o_raw.shape == (*e_raw.shape, 3):
            if np.ndim(k_grid_spacing_nm_inv) > 0 and len(np.asarray(k_grid_spacing_nm_inv).ravel()) == 2:
                dim = 2
                e_4d = e_raw[:, :, None, :]
                o_5d = o_raw[:, :, None, :, :]
            else:
                # Disambiguate: check if omega_grid has 3 components on a 3D single-band grid
                dim = 3
                e_4d = e_raw[:, :, :, None]
                o_5d = o_raw[:, :, :, None, :]
        elif o_raw.ndim == 3 and o_raw.shape == e_raw.shape:
            # 2D multi-band with scalar Omega_z
            dim = 2
            e_4d = e_raw[:, :, None, :]
            o_5d = np.zeros((*e_4d.shape, 3), dtype=np.float64)
            o_5d[..., 2] = o_raw[:, :, None, :]
        else:
            raise ValueError(
                f"Incompatible energies_grid shape {e_raw.shape} and omega_grid shape {o_raw.shape}."
            )
    elif e_raw.ndim == 2:
        dim = 2
        e_4d = e_raw[:, :, None, None]
        if o_raw.shape == (*e_raw.shape, 3):
            o_5d = o_raw[:, :, None, None, :]
        elif o_raw.shape == e_raw.shape:
            o_5d = np.zeros((*e_4d.shape, 3), dtype=np.float64)
            o_5d[..., 2] = o_raw[:, :, None, None]
        else:
            raise ValueError(
                f"For 2D single-band energies {e_raw.shape}, omega_grid must be {e_raw.shape} or {(*e_raw.shape, 3)}."
            )
    else:
        raise ValueError(f"energies_grid must have 2, 3, or 4 dimensions, got shape {e_raw.shape}.")

    # Parse k-grid spacings
    if np.ndim(k_grid_spacing_nm_inv) == 0:
        dk = float(k_grid_spacing_nm_inv)
        if not math.isfinite(dk) or dk <= 0.0:
            raise ValueError(f"k_grid_spacing_nm_inv must be positive and finite, got {dk}.")
        dk_vec = np.array([dk, dk, dk], dtype=np.float64)
    else:
        dk_arr = np.asarray(k_grid_spacing_nm_inv, dtype=np.float64).ravel()
        if dk_arr.size == 2:
            dk_vec = np.array([dk_arr[0], dk_arr[1], 1.0], dtype=np.float64)
            dim = 2
        elif dk_arr.size == 3:
            dk_vec = dk_arr.copy()
        else:
            raise ValueError(
                f"k_grid_spacing_nm_inv must be scalar, 2-element, or 3-element, got shape {dk_arr.shape}."
            )
        if not np.all(np.isfinite(dk_vec)) or np.any(dk_vec <= 0.0):
            raise ValueError(f"k_grid_spacing_nm_inv entries must be positive and finite, got {dk_vec}.")

    # Band velocities dE/dk_a in eV * nm
    if velocities_grid is not None:
        v_raw = np.asarray(velocities_grid, dtype=np.float64)
        v_5d = v_raw.reshape(o_5d.shape)
    else:
        v_5d = np.zeros_like(o_5d, dtype=np.float64)
        for axis in range(3):
            n_ax = e_4d.shape[axis]
            if n_ax >= 3:
                v_5d[..., axis] = (
                    np.roll(e_4d, -1, axis=axis) - np.roll(e_4d, 1, axis=axis)
                ) / (2.0 * dk_vec[axis])
            elif n_ax == 2:
                v_5d[..., axis] = (np.roll(e_4d, -1, axis=axis) - e_4d) / dk_vec[axis]
            else:
                v_5d[..., axis] = 0.0

    # Integration measure d^d k / (2 pi)^d
    if dim == 3:
        measure = float(dk_vec[0] * dk_vec[1] * dk_vec[2]) / ((2.0 * math.pi) ** 3)
    else:
        measure = float(dk_vec[0] * dk_vec[1]) / ((2.0 * math.pi) ** 2)

    single_mu = np.ndim(fermi_eV) == 0
    mu_arr = np.atleast_1d(np.asarray(fermi_eV, dtype=np.float64))
    if not np.all(np.isfinite(mu_arr)):
        raise ValueError(f"fermi_eV must be finite, got {fermi_eV}.")

    # Precompute v_a * Omega_b product: shape (Nx, Ny, Nz, n_bands, 3, 3) -> flatten leading dims
    n_pts = e_4d.size
    e_flat = e_4d.reshape(n_pts)
    v_flat = v_5d.reshape(n_pts, 3)
    o_flat = o_5d.reshape(n_pts, 3)

    d_tensors = np.zeros((mu_arr.size, 3, 3), dtype=np.float64)
    for mi, mu in enumerate(mu_arr):
        w_fs = _minus_df_de(e_flat, float(mu), float(temperature_K), float(broadening_eV))
        # D_{ab} = measure * sum_{k, n} w_fs * v_a * Omega_b
        d_tensors[mi] = measure * ((w_fs[:, None] * v_flat).T @ o_flat)

    antisym = 0.5 * np.stack(
        [
            d_tensors[:, 1, 2] - d_tensors[:, 2, 1],
            d_tensors[:, 2, 0] - d_tensors[:, 0, 2],
            d_tensors[:, 0, 1] - d_tensors[:, 1, 0],
        ],
        axis=-1,
    )
    traces = np.trace(d_tensors, axis1=1, axis2=2)

    return {
        "bcd_tensor": d_tensors[0] if single_mu else d_tensors,
        "bcd_antisym_vec": antisym[0] if single_mu else antisym,
        "bcd_trace": float(traces[0]) if single_mu else traces,
        "fermi_eV": float(mu_arr[0]) if single_mu else mu_arr,
        "temperature_K": float(temperature_K),
        "dimension": dim,
    }


def compute_cpge_injection_tensor(
    energies: np.ndarray,
    eigvecs: np.ndarray,
    vx: Any,
    vy: Any,
    vz: Any,
    fermi_eV: float,
    photon_eV_grid: np.ndarray,
    broadening_eV: float = 0.015,
    cell_volume_nm3: float = 1.0,
    *,
    temperature_K: float = 0.0,
    k_weights: Optional[np.ndarray] = None,
    lineshape: str = "gaussian",
    deg_tol_eV: float = 1e-10,
) -> Dict[str, Any]:
    """Compute the Circular Photogalvanic Effect (CPGE) injection-current tensor ``beta_{ab}(omega)``.

    Evaluates the exact interband Sipe-Shkrebtii / de Juan injection tensor:

        beta_{ab}(omega) = (pi e^3 / (hbar^2 V_cell)) * (1/N_k) sum_{k, n, m}
            (f_n - f_m) * Delta_v_{mn}^a * Im[r_{nm}^c r_{mn}^d eps_{bcd}] * delta(hbar*omega - E_{mn})

    using exact interband position (Berry connection) matrix elements
    ``r_{nm}^c = v_{nm}^c / (i (E_n - E_m))`` (in nm) and group velocity difference
    ``Delta_v_{mn}^a = v_{mm}^a - v_{nn}^a`` (with ``v^a = dH/dk_a`` in ``eV * nm``).

    Vanishes identically in centrosymmetric (inversion-symmetric) crystals and is
    finite in non-centrosymmetric nanostructures (e.g. ``<111>`` tetrahedral QDs or BIA).

    Parameters
    ----------
    energies : np.ndarray
        Eigenenergies in eV, shape ``(n_bands,)`` or ``(n_k, n_bands)``.
    eigvecs : np.ndarray
        Eigenvectors, shape ``(n_dim, n_bands)`` or ``(n_k, n_dim, n_bands)``.
    vx, vy, vz : array, sparse matrix, LinearOperator, sequence, callable, or None
        Velocity operators ``dH/dk_a`` in ``eV * nm``.
    fermi_eV : float
        Chemical potential / Fermi level in eV.
    photon_eV_grid : np.ndarray
        1D photon energy grid ``hbar * omega`` in eV.
    broadening_eV : float, default 0.015
        Broadening width in eV for ``delta(hbar*omega - E_{mn})``.
    cell_volume_nm3 : float, default 1.0
        Supercell / unit-cell volume in ``nm^3``.
    temperature_K : float, default 0.0
        Electronic temperature in Kelvin for Fermi-Dirac occupations.
    k_weights : np.ndarray, optional
        Normalized k-point weights of shape ``(n_k,)``. Defaults to uniform ``1/n_k``.
    lineshape : {"gaussian", "lorentzian"}, default "gaussian"
        Broadening lineshape.
    deg_tol_eV : float, default 1e-10
        Minimum ``|E_m - E_n|`` included in interband position matrix elements.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``"photon_eV"``: 1D float array ``(n_omega,)``
        - ``"beta_tensor_SI"``: ``(n_omega, 3, 3)`` float64 array in ``A * V^-2 * s^-1``
        - ``"beta_raw_nm_per_eV"``: ``(n_omega, 3, 3)`` float64 geometric tensor prior to SI prefactor
        - ``"beta_trace_SI"``: ``(n_omega,)`` trace ``sum_a beta_{aa}(omega)`` in ``A * V^-2 * s^-1``
        - ``"max_abs_beta_SI"``: float peak magnitude across all components and frequencies
    """
    if broadening_eV <= 0.0 or not math.isfinite(float(broadening_eV)):
        raise ValueError(f"broadening_eV must be positive and finite, got {broadening_eV}.")
    if cell_volume_nm3 <= 0.0 or not math.isfinite(float(cell_volume_nm3)):
        raise ValueError(f"cell_volume_nm3 must be positive and finite, got {cell_volume_nm3}.")

    omega = np.asarray(photon_eV_grid, dtype=np.float64)
    if omega.ndim != 1 or omega.size == 0:
        raise ValueError(f"photon_eV_grid must be a non-empty 1D array, got shape {omega.shape}.")

    e_arr = np.asarray(energies, dtype=np.float64)
    v_arr = np.asarray(eigvecs, dtype=np.complex128)
    single_k = e_arr.ndim == 1
    if single_k:
        if v_arr.ndim != 2:
            raise ValueError(f"For 1D energies {e_arr.shape}, eigvecs must be 2D, got {v_arr.shape}.")
        e_arr = e_arr[None, :]
        v_arr = v_arr[None, :, :]
    elif e_arr.ndim == 2:
        if v_arr.ndim != 3 or v_arr.shape[0] != e_arr.shape[0]:
            raise ValueError(f"eigvecs shape {v_arr.shape} incompatible with energies {e_arr.shape}.")
    else:
        raise ValueError(f"energies must be 1D or 2D, got shape {e_arr.shape}.")

    n_k, n_bands = e_arr.shape
    if v_arr.shape[2] != n_bands:
        raise ValueError(f"eigvecs band count {v_arr.shape[2]} != energies band count {n_bands}.")

    if k_weights is None:
        wk = np.full(n_k, 1.0 / n_k, dtype=np.float64)
    else:
        wk = np.asarray(k_weights, dtype=np.float64).reshape(-1)
        if wk.shape != (n_k,):
            raise ValueError(f"k_weights must have shape ({n_k},), got {wk.shape}.")
        wsum = float(np.sum(wk))
        if wsum <= 0.0:
            raise ValueError("k_weights must have positive sum.")
        wk = wk / wsum

    n_omega = omega.size
    beta_raw = np.zeros((n_omega, 3, 3), dtype=np.float64)

    for ki in range(n_k):
        vecs_k = v_arr[ki]  # (n_dim, n_bands)
        ek = e_arr[ki]
        fk = _fermi_dirac(ek, float(fermi_eV), float(temperature_K))

        # Velocity matrix elements V[a, n, m] = <n | v_a | m> in eV * nm
        v_mat = np.empty((3, n_bands, n_bands), dtype=np.complex128)
        for a, op in enumerate((vx, vy, vz)):
            v_psi = _apply_velocity_operator(op, vecs_k, ki, single_k)
            v_mat[a] = vecs_k.conj().T @ v_psi

        # Diagonal group velocities v_nn^a (real)
        v_diag = np.real(np.diagonal(v_mat, axis1=1, axis2=2))  # (3, n_bands)

        # Pairwise transition energies E_mn = E_m - E_n and occupation differences f_n - f_m
        de_mat = ek[None, :] - ek[:, None]   # (n_bands, n_bands): E_m - E_n
        df_mat = fk[:, None] - fk[None, :]   # (n_bands, n_bands): f_n - f_m

        # Active absorption/emission pairs with E_m - E_n > deg_tol and f_n != f_m
        active = (de_mat > float(deg_tol_eV)) & (np.abs(df_mat) > 1e-12)
        n_idx, m_idx = np.nonzero(active)
        if n_idx.size == 0:
            continue

        de_act = de_mat[n_idx, m_idx]  # E_m - E_n > 0
        df_act = df_mat[n_idx, m_idx]  # f_n - f_m

        # Exact interband position matrix elements:
        #   r_{nm}^c = v_{nm}^c / (i * (E_n - E_m)) = i * v_{nm}^c / (E_m - E_n)
        #   r_{mn}^d = (r_{nm}^d)^*
        v_nm = v_mat[:, n_idx, m_idx]            # (3, n_trans)
        r_nm = (1j * v_nm) / de_act[None, :]     # (3, n_trans) in nm
        r_mn = np.conj(r_nm)                     # (3, n_trans)

        # Circular dichroism axial vector:
        #   C_b = Im[ sum_{c,d} eps_{bcd} r_{nm}^c r_{mn}^d ] = 2 * Im[ r_{nm}^{c} r_{mn}^{d} ]
        # for cyclic (b, c, d) = (0,1,2), (1,2,0), (2,0,1)
        circ_vec = np.empty((3, n_idx.size), dtype=np.float64)
        circ_vec[0] = 2.0 * np.imag(r_nm[1] * r_mn[2])
        circ_vec[1] = 2.0 * np.imag(r_nm[2] * r_mn[0])
        circ_vec[2] = 2.0 * np.imag(r_nm[0] * r_mn[1])

        # Group velocity change Delta_v_{mn}^a = v_{mm}^a - v_{nn}^a
        dv_mn = v_diag[:, m_idx] - v_diag[:, n_idx]  # (3, n_trans)

        # Tensor weight per transition: W[t, a, b] = (f_n - f_m) * dv_{mn}^a * C_b
        w_ab = (df_act[None, None, :] * dv_mn[:, None, :] * circ_vec[None, :, :]).transpose(2, 0, 1)

        # Broadened energy-conserving delta(hbar*omega - E_mn): (n_omega, n_trans)
        kernels = _broadened_delta(
            omega[:, None] - de_act[None, :],
            broadening_eV=float(broadening_eV),
            lineshape=lineshape,
        )
        # Contract over transitions -> (n_omega, 3, 3)
        beta_raw += (wk[ki] / float(cell_volume_nm3)) * np.tensordot(kernels, w_ab, axes=([1], [0]))

    beta_si = CPGE_PREFACTOR_SI * beta_raw
    beta_trace = np.trace(beta_si, axis1=1, axis2=2)

    return {
        "photon_eV": omega,
        "beta_tensor_SI": beta_si,
        "beta_raw_nm_per_eV": beta_raw,
        "beta_trace_SI": beta_trace,
        "max_abs_beta_SI": float(np.max(np.abs(beta_si))) if beta_si.size > 0 else 0.0,
    }


def sancho_rubio_surface_greens_function(
    H0: np.ndarray,
    H1: np.ndarray,
    energy_grid: np.ndarray,
    eta: float = 1e-3,
    max_iter: int = 60,
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """Exact iterative Sancho-Rubio decimation for a semi-infinite slab surface Green's function.

    Computes the retarded surface Green's function ``G_surf(E + i*eta)`` (both top
    and bottom terminations) and bulk Green's function ``G_bulk(E + i*eta)`` for a
    semi-infinite principal-layer Hamiltonian with intra-layer block ``H0`` and
    nearest-layer coupling ``H1`` (from layer ``l`` to ``l + 1``), achieving
    exponential ``2^N`` layer convergence per iteration.

    Reference: M. P. Lopez Sancho, J. M. Lopez Sancho, and J. Rubio,
    J. Phys. F: Met. Phys. 14, 1205 (1984); 15, 851 (1985).

    Parameters
    ----------
    H0 : np.ndarray
        Hermitian intra-layer Hamiltonian matrix of shape ``(N, N)``.
    H1 : np.ndarray
        Inter-layer hopping matrix from layer ``l`` to layer ``l + 1``, shape ``(N, N)``.
    energy_grid : np.ndarray
        1D array of energies ``E`` in eV, shape ``(n_E,)``.
    eta : float, default 1e-3
        Positive infinitesimal broadening ``eta > 0`` in eV.
    max_iter : int, default 60
        Maximum number of decimation iterations (``2^60`` effective layers).
    tol : float, default 1e-10
        Frobenius-norm convergence tolerance on effective inter-layer couplings ``alpha, beta``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``"energy_eV"``: ``(n_E,)`` float64 energy grid
        - ``"G_surf"``: ``(n_E, N, N)`` top/right semi-infinite surface Green's function
        - ``"G_surf_bot"``: ``(n_E, N, N)`` bottom/left semi-infinite surface Green's function
        - ``"G_bulk"``: ``(n_E, N, N)`` infinite bulk Green's function
        - ``"A_surf"``: ``(n_E,)`` surface spectral function ``-(1/pi) Im Tr G_surf(E)``
        - ``"A_surf_bot"``: ``(n_E,)`` opposite-surface spectral function
        - ``"A_bulk"``: ``(n_E,)`` bulk spectral function ``-(1/pi) Im Tr G_bulk(E)``
        - ``"iterations"``: ``(n_E,)`` iteration count per energy
        - ``"converged"``: bool indicating all energies met ``tol``
    """
    h0 = np.asarray(H0, dtype=np.complex128)
    h1 = np.asarray(H1, dtype=np.complex128)
    if h0.ndim != 2 or h0.shape[0] != h0.shape[1] or h0.shape[0] == 0:
        raise ValueError(f"H0 must be a non-empty square matrix, got shape {h0.shape}.")
    if h1.shape != h0.shape:
        raise ValueError(f"H1 shape {h1.shape} must match H0 shape {h0.shape}.")
    if eta <= 0.0 or not math.isfinite(float(eta)):
        raise ValueError(f"eta must be strictly positive and finite, got {eta}.")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
    if tol <= 0.0 or not math.isfinite(float(tol)):
        raise ValueError(f"tol must be positive and finite, got {tol}.")

    energies = np.atleast_1d(np.asarray(energy_grid, dtype=np.float64))
    if energies.ndim != 1 or energies.size == 0:
        raise ValueError(f"energy_grid must be a non-empty 1D array, got shape {energies.shape}.")

    # Enforce exact Hermiticity of H0
    h0 = 0.5 * (h0 + h0.conj().T)
    n_dim = h0.shape[0]
    n_e = energies.size
    eye_n = np.eye(n_dim, dtype=np.complex128)
    h1_dag = h1.conj().T

    z_all = energies.astype(np.complex128) + 1j * float(eta)
    eps = np.broadcast_to(h0[None, :, :], (n_e, n_dim, n_dim)).copy()
    eps_s = np.broadcast_to(h0[None, :, :], (n_e, n_dim, n_dim)).copy()
    eps_sb = np.broadcast_to(h0[None, :, :], (n_e, n_dim, n_dim)).copy()
    alpha = np.broadcast_to(h1[None, :, :], (n_e, n_dim, n_dim)).copy()
    beta = np.broadcast_to(h1_dag[None, :, :], (n_e, n_dim, n_dim)).copy()

    active = np.ones(n_e, dtype=bool)
    iters = np.zeros(n_e, dtype=np.int64)

    for it in range(1, int(max_iter) + 1):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break

        z_act = z_all[idx][:, None, None] * eye_n[None, :, :]
        denom = z_act - eps[idx]
        a_act = alpha[idx]
        b_act = beta[idx]

        # Solve (zI - eps) X = [alpha, beta] simultaneously via batched LU
        rhs = np.concatenate([a_act, b_act], axis=2)  # (m, N, 2N)
        sol = np.linalg.solve(denom, rhs)
        g_alpha = sol[:, :, :n_dim]
        g_beta = sol[:, :, n_dim:]

        a_g_b = a_act @ g_beta
        b_g_a = b_act @ g_alpha
        a_new = a_act @ g_alpha
        b_new = b_act @ g_beta

        eps_s[idx] += a_g_b
        eps_sb[idx] += b_g_a
        eps[idx] += a_g_b + b_g_a
        alpha[idx] = a_new
        beta[idx] = b_new
        iters[idx] = it

        err_a = np.linalg.norm(a_new, ord="fro", axis=(1, 2))
        err_b = np.linalg.norm(b_new, ord="fro", axis=(1, 2))
        done = np.maximum(err_a, err_b) < float(tol)
        active[idx[done]] = False

    eye_batch = np.broadcast_to(eye_n[None, :, :], (n_e, n_dim, n_dim))
    z_eye = z_all[:, None, None] * eye_n[None, :, :]

    g_surf = np.linalg.solve(z_eye - eps_s, eye_batch)
    g_surf_bot = np.linalg.solve(z_eye - eps_sb, eye_batch)
    g_bulk = np.linalg.solve(z_eye - eps, eye_batch)

    a_surf = -(1.0 / math.pi) * np.imag(np.trace(g_surf, axis1=1, axis2=2))
    a_surf_bot = -(1.0 / math.pi) * np.imag(np.trace(g_surf_bot, axis1=1, axis2=2))
    a_bulk = -(1.0 / math.pi) * np.imag(np.trace(g_bulk, axis1=1, axis2=2))

    return {
        "energy_eV": energies,
        "G_surf": g_surf,
        "G_surf_bot": g_surf_bot,
        "G_bulk": g_bulk,
        "A_surf": a_surf,
        "A_surf_bot": a_surf_bot,
        "A_bulk": a_bulk,
        "iterations": iters,
        "converged": bool(not np.any(active)),
    }


def _to_operator_matrix(
    op: Union[np.ndarray, sp.spmatrix],
    dim: int,
    *,
    as_sparse: bool = False,
) -> Union[np.ndarray, sp.csr_matrix]:
    """Normalize a 1D diagonal position array or 2D dense/sparse matrix to ``(dim, dim)``."""
    if sp.issparse(op):
        if op.shape != (dim, dim):
            raise ValueError(f"Operator shape {op.shape} != ({dim}, {dim}).")
        return op.tocsr().astype(np.complex128) if as_sparse else op.toarray().astype(np.complex128)

    arr = np.asarray(op, dtype=np.complex128)
    if arr.ndim == 1:
        if arr.shape[0] != dim:
            raise ValueError(f"1D position array length {arr.shape[0]} != H dimension {dim}.")
        return sp.diags(arr, format="csr", dtype=np.complex128) if as_sparse else np.diag(arr)
    if arr.ndim == 2:
        if arr.shape != (dim, dim):
            raise ValueError(f"Operator shape {arr.shape} != ({dim}, {dim}).")
        return sp.csr_matrix(arr, dtype=np.complex128) if as_sparse else arr
    raise ValueError(f"Operator must be 1D or 2D, got ndim={arr.ndim}.")


def compute_spectral_localizer(
    H: Union[np.ndarray, sp.spmatrix],
    X: Union[np.ndarray, sp.spmatrix],
    Y: Union[np.ndarray, sp.spmatrix],
    Z: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    x0: float = 0.0,
    y0: float = 0.0,
    z0: float = 0.0,
    E0: float = 0.0,
    kappa: float = 0.1,
    *,
    chiral_op: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    num_near_zero: int = 12,
    zero_tol: float = 1e-10,
) -> Dict[str, Any]:
    """Compute Terry Loring's Clifford Spectral Localizer gap and real-space topological index.

    - **2D (``Z is None``, Class A / Chern insulators)**:
      Assembles the Hermitian ``(2D x 2D)`` Pauli localizer:

          L_kappa(x0, y0, E0) = kappa (X - x0 I) kron sigma_x
                              + kappa (Y - y0 I) kron sigma_y
                              + (H - E0 I)       kron sigma_z

      returning the localizer gap ``mu_loc = sigma_min(L_kappa)`` and exact
      real-space Chern index ``local_index = (1/2) sig(L_kappa) = (N_+ - N_-) / 2``.

    - **3D (``Z is not None``, Class AII / AIII, matching spectral_localizer conventions)**:
      Assembles the Hermitian ``(4D x 4D)`` Dirac-Clifford localizer:

          L_kappa(r0, E0) = kappa [ (X - x0) kron Gamma_1
                                  + (Y - y0) kron Gamma_2
                                  + (Z - z0) kron Gamma_3 ]
                          + (H - E0) kron Gamma_0

      with ``Gamma_j = sigma_j kron tau_x`` (``j=1,2,3``) and ``Gamma_0 = I_2 kron tau_z``.
      When a Hermitian involutory chiral operator ``chiral_op`` (``S H S = -H, S^2 = I``)
      is supplied in 3D, also evaluates the exact 3D Class AIII chiral winding index
      ``(1/2) sig(L_AIII)`` from the reduced ``(2D x 2D)`` Hermitian chiral localizer.

    Parameters
    ----------
    H : ndarray or scipy.sparse matrix
        Real-space Hermitian Hamiltonian of shape ``(D, D)``.
    X, Y : 1D ndarray or (D, D) matrix
        Position operators along x and y (1D diagonal coordinate vectors or full matrices).
    Z : 1D ndarray or (D, D) matrix, optional
        Position operator along z (triggers 3D Clifford localizer when provided).
    x0, y0, z0 : float, default 0.0
        Real-space probe coordinates.
    E0 : float, default 0.0
        Probe energy in the same units as ``H``.
    kappa : float, default 0.1
        Positive position-energy scaling parameter (energy / length).
    chiral_op : ndarray or sparse matrix, optional
        Optional chiral symmetry operator ``S`` for 3D Class AIII integer winding index.
    num_near_zero : int, default 12
        Number of eigenvalues closest to zero returned in ``"eigenvalues_near_zero"``.
    zero_tol : float, default 1e-10
        Threshold below which eigenvalues are treated as exact zero modes for signature.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``"localizer_gap"``: float ``mu_loc = min |spec(L_kappa)|``
        - ``"local_index"``: float real-space topological index ``(1/2) sig(L)``
        - ``"signature"``: int ``N_+ - N_-``
        - ``"eigenvalues_near_zero"``: 1D float64 array of eigenvalues nearest to 0
        - ``"dimension"``: int (2 or 3)
        - ``"probe"``: tuple ``(x0, y0)`` or ``(x0, y0, z0)``
        - ``"E0"``: float
        - ``"kappa"``: float
        - ``"chiral_index_3d"``: float (included only when ``Z is not None`` and ``chiral_op`` is given)
    """
    kap = float(kappa)
    if not math.isfinite(kap) or kap <= 0.0:
        raise ValueError(f"kappa must be positive and finite, got {kappa}.")

    if sp.issparse(H):
        dim = int(H.shape[0])
        if H.shape[1] != dim or dim == 0:
            raise ValueError(f"H must be a non-empty square matrix, got shape {H.shape}.")
    else:
        h_arr = np.asarray(H, dtype=np.complex128)
        if h_arr.ndim != 2 or h_arr.shape[0] != h_arr.shape[1] or h_arr.shape[0] == 0:
            raise ValueError(f"H must be a non-empty square matrix, got shape {h_arr.shape}.")
        dim = int(h_arr.shape[0])

    is_3d = Z is not None
    cliff_dim = 4 if is_3d else 2
    total_dim = cliff_dim * dim
    use_sparse = sp.issparse(H) and (total_dim > 2400)

    h_op = _to_operator_matrix(H, dim, as_sparse=use_sparse)
    x_op = _to_operator_matrix(X, dim, as_sparse=use_sparse)
    y_op = _to_operator_matrix(Y, dim, as_sparse=use_sparse)

    if use_sparse:
        eye_d = sp.eye(dim, format="csr", dtype=np.complex128)
        dx = x_op - float(x0) * eye_d
        dy = y_op - float(y0) * eye_d
        dh = h_op - float(E0) * eye_d
        if not is_3d:
            l_mat = (
                kap * (sp.kron(dx, _SX, format="csr") + sp.kron(dy, _SY, format="csr"))
                + sp.kron(dh, _SZ, format="csr")
            )
        else:
            z_op = _to_operator_matrix(Z, dim, as_sparse=True)
            dz = z_op - float(z0) * eye_d
            l_mat = (
                kap
                * (
                    sp.kron(dx, _GAMMA1, format="csr")
                    + sp.kron(dy, _GAMMA2, format="csr")
                    + sp.kron(dz, _GAMMA3, format="csr")
                )
                + sp.kron(dh, _GAMMA0, format="csr")
            )
        l_mat = 0.5 * (l_mat + l_mat.conj().T)
        k_req = min(max(int(num_near_zero), 2), total_dim - 2)
        evals_near = eigsh(l_mat, k=k_req, sigma=0.0, which="LM", return_eigenvectors=False)
        evals_near = np.asarray(evals_near, dtype=np.float64)
        order = np.argsort(np.abs(evals_near))
        evals_near = evals_near[order[:num_near_zero]]
        mu_loc = float(np.abs(evals_near[0])) if evals_near.size > 0 else 0.0
        # Exact signature via sparse LU / dense LDL not available for giant sparse without factorization
        sig = 0
        local_idx = float("nan")
    else:
        eye_d = np.eye(dim, dtype=np.complex128)
        dx = x_op - float(x0) * eye_d
        dy = y_op - float(y0) * eye_d
        dh = h_op - float(E0) * eye_d
        if not is_3d:
            l_mat = (
                kap * (np.kron(dx, _SX) + np.kron(dy, _SY))
                + np.kron(dh, _SZ)
            )
        else:
            z_op = _to_operator_matrix(Z, dim, as_sparse=False)
            dz = z_op - float(z0) * eye_d
            l_mat = (
                kap
                * (
                    np.kron(dx, _GAMMA1)
                    + np.kron(dy, _GAMMA2)
                    + np.kron(dz, _GAMMA3)
                )
                + np.kron(dh, _GAMMA0)
            )
        l_mat = 0.5 * (l_mat + l_mat.conj().T)
        evals = linalg.eigvalsh(l_mat, check_finite=False)
        abs_order = np.argsort(np.abs(evals))
        evals_near = evals[abs_order[:num_near_zero]]
        mu_loc = float(np.min(np.abs(evals)))
        n_pos = int(np.sum(evals > float(zero_tol)))
        n_neg = int(np.sum(evals < -float(zero_tol)))
        sig = n_pos - n_neg
        local_idx = 0.5 * float(sig)

    result: Dict[str, Any] = {
        "localizer_gap": mu_loc,
        "local_index": local_idx,
        "signature": int(sig),
        "eigenvalues_near_zero": evals_near,
        "dimension": 3 if is_3d else 2,
        "probe": (float(x0), float(y0), float(z0)) if is_3d else (float(x0), float(y0)),
        "E0": float(E0),
        "kappa": kap,
    }

    # Optional 3D Class AIII chiral winding index via reduced Hermitian chiral localizer
    if is_3d and chiral_op is not None and not use_sparse:
        s_mat = _to_operator_matrix(chiral_op, dim, as_sparse=False)
        z_op = _to_operator_matrix(Z, dim, as_sparse=False)
        eye_d = np.eye(dim, dtype=np.complex128)
        dx = x_op - float(x0) * eye_d
        dy = y_op - float(y0) * eye_d
        dz = z_op - float(z0) * eye_d
        dh = h_op - float(E0) * eye_d
        # Reduced Hermitian 3D chiral localizer:
        # L_AIII = kappa [ (dx S) kron sx + (dy S) kron sy + (dz S) kron sz ] + i (dh S) kron I2
        l_chiral = (
            kap * (np.kron(dx @ s_mat, _SX) + np.kron(dy @ s_mat, _SY) + np.kron(dz @ s_mat, _SZ))
            + np.kron(1j * (dh @ s_mat), _I2)
        )
        l_chiral = 0.5 * (l_chiral + l_chiral.conj().T)
        ev_c = linalg.eigvalsh(l_chiral, check_finite=False)
        c_pos = int(np.sum(ev_c > float(zero_tol)))
        c_neg = int(np.sum(ev_c < -float(zero_tol)))
        result["chiral_index_3d"] = 0.5 * float(c_pos - c_neg)
        result["local_index"] = result["chiral_index_3d"]
        result["signature"] = int(c_pos - c_neg)

    return result


__all__ = [
    "CPGE_PREFACTOR_SI",
    "compute_quantum_geometric_tensor",
    "compute_berry_curvature_dipole",
    "compute_cpge_injection_tensor",
    "sancho_rubio_surface_greens_function",
    "compute_spectral_localizer",
]
