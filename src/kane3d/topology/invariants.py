"""Quantum-geometry invariants, spatial inversion parity, and Loop-2 spectral gates.

All functions operate cleanly on standard NumPy arrays and are decoupled from
specific Hamiltonian or solver implementations.

Includes:
- ``compute_high_k_spurious_weight``: Loop-2 hard ``<2%`` high-k / FD-Nyquist gate
- ``compute_wilson_loop`` & ``compute_wilson_loop_spectrum``: gauge-invariant
  multiband non-Abelian Wilson loop with SVD polar unitarization (works without
  inversion symmetry)
- ``compute_berry_curvature_2d``: Fukui-Hatsugai-Suzuki (FHS) gauge-invariant
  multiband plaquette Berry curvature and quantized Chern number
- ``apply_inversion_operator_kane8`` & ``compute_inversion_parity_kane8``: exact
  8-band Kane spatial inversion operator and Kramers-pair parity eigenvalues
- ``fu_kane_z2_from_trims``: 3D Fu-Kane-Mele Z2 invariants ``(nu0; nu1, nu2, nu3)``
- ``compute_kramers_splitting``: maximum Kramers doublet splitting at TR-invariant k
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# Exact 8-band Novik Kane orbital parities:
#   Gamma6 (s-like, indices 0, 1): +1
#   Gamma8 (p-like, indices 2..5): -1
#   Gamma7 (p-like, indices 6, 7): -1
KANE8_ORBITAL_PARITY: np.ndarray = np.array(
    [+1.0, +1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
    dtype=np.float64,
)

# Canonical 3D cubic TRIM name aliases -> binary (n1, n2, n3) in {0, 1}^3
_TRIM_NAME_TO_BIN: Dict[str, Tuple[int, int, int]] = {
    "g": (0, 0, 0),
    "gamma": (0, 0, 0),
    "Γ": (0, 0, 0),
    "x": (1, 0, 0),
    "y": (0, 1, 0),
    "z": (0, 0, 1),
    "m": (1, 1, 0),
    "mxy": (1, 1, 0),
    "xy": (1, 1, 0),
    "m_xy": (1, 1, 0),
    "mxz": (1, 0, 1),
    "xz": (1, 0, 1),
    "m_xz": (1, 0, 1),
    "myz": (0, 1, 1),
    "yz": (0, 1, 1),
    "m_yz": (0, 1, 1),
    "r": (1, 1, 1),
}


def _normalize_occupied_indices(
    occupied_indices: Union[Sequence[int], np.ndarray],
    n_bands: int,
) -> np.ndarray:
    idx = np.asarray(occupied_indices)
    if idx.dtype == np.bool_:
        if idx.ndim != 1 or idx.shape[0] != n_bands:
            raise ValueError(
                f"Boolean occupied_indices mask must have length {n_bands}, got shape {idx.shape}"
            )
        idx = np.flatnonzero(idx)
    else:
        idx = idx.astype(np.int64, copy=False).reshape(-1)
    if idx.size == 0:
        raise ValueError("occupied_indices must select at least one band.")
    if np.any(idx < 0) or np.any(idx >= n_bands):
        raise ValueError(
            f"occupied_indices contains out-of-range band index for n_bands={n_bands}: {idx}"
        )
    return idx


def _polar_unitary(mat: np.ndarray) -> np.ndarray:
    """SVD polar projection of (..., n, n) matrix onto the nearest unitary matrix."""
    u, _, vh = np.linalg.svd(mat, full_matrices=False)
    return u @ vh


def _reshape_pw(
    eigvecs: np.ndarray,
    n_pw: int,
    n_orb: Optional[int] = None,
    layout: str = "pw_major",
) -> np.ndarray:
    arr = np.asarray(eigvecs)
    if arr.ndim < 2:
        raise ValueError(f"eigvecs must have ndim >= 2, got shape {arr.shape}")
    n_dim = arr.shape[-2]
    if n_orb is None:
        if n_dim % n_pw != 0:
            raise ValueError(f"eigvecs.shape[-2]={n_dim} not divisible by n_pw={n_pw}")
        n_orb = n_dim // n_pw
    elif n_dim != n_orb * n_pw:
        raise ValueError(f"Expected eigvecs.shape[-2] == {n_orb * n_pw}, got {n_dim}")
    batch = arr.shape[:-2]
    n_bands = arr.shape[-1]
    if layout == "band_major":
        return arr.reshape(*batch, n_orb, n_pw, n_bands)
    if layout == "pw_major":
        return np.swapaxes(arr.reshape(*batch, n_pw, n_orb, n_bands), -3, -2)
    raise ValueError(f"Unknown layout '{layout}'. Expected 'band_major' or 'pw_major'.")


def compute_high_k_spurious_weight(
    eigvecs: np.ndarray,
    n_vecs: np.ndarray,
    k_frac: np.ndarray,
    a_nm: Union[float, Sequence[float]],
    fd_ref_N: Union[int, Sequence[int]] = 8,
    *,
    layout: str = "pw_major",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute outer-shell PW weight and equivalent FD-N Nyquist high-k weight.

    Used to enforce the Loop-2 hard ``<2%`` spurious-state gate distinguishing
    genuine envelope states from collocated-FD fermion-doubling modes near the
    Brillouin-zone boundary ``|k_i + G_i| >= 3*pi / (4*h)`` with ``h = a / fd_ref_N``.

    Parameters
    ----------
    eigvecs : np.ndarray
        Plane-wave eigenvectors of shape ``(n_dim, n_bands)`` or
        ``(n_k, n_dim, n_bands)``.
    n_vecs : np.ndarray
        Integer Miller indices of shape ``(n_pw, 3)``.
    k_frac : np.ndarray
        Fractional wavevector(s) in reciprocal lattice units (RLU), shape ``(3,)``
        or ``(n_k, 3)``.
    a_nm : float or sequence of 3 floats
        Supercell lattice constant(s) ``a`` in nm.
    fd_ref_N : int or sequence of 3 ints, default 8
        Reference finite-difference grid points per supercell edge, defining
        ``h = a / fd_ref_N``.
    layout : {"band_major", "pw_major"}, default "band_major"
        Memory layout of the ``n_orb * n_pw`` vector dimension.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(outer_weight, fd_cutoff_weight)``, each of shape ``(..., n_bands)``
        with values in ``[0, 1]``.
    """
    n_arr = np.asarray(n_vecs, dtype=np.int64)
    if n_arr.ndim != 2 or n_arr.shape[1] != 3:
        raise ValueError(f"n_vecs must have shape (n_pw, 3), got {n_arr.shape}")
    n_pw = int(n_arr.shape[0])

    if np.ndim(a_nm) == 0:
        a_vec = np.full(3, float(a_nm), dtype=np.float64)
    else:
        a_vec = np.asarray(a_nm, dtype=np.float64).reshape(3)
    if np.any(a_vec <= 0.0):
        raise ValueError(f"a_nm must be positive, got {a_nm}")

    if np.ndim(fd_ref_N) == 0:
        n_ref = np.full(3, float(fd_ref_N), dtype=np.float64)
    else:
        n_ref = np.asarray(fd_ref_N, dtype=np.float64).reshape(3)
    if np.any(n_ref <= 0.0):
        raise ValueError(f"fd_ref_N must be positive, got {fd_ref_N}")

    h_vec = a_vec / n_ref
    q_cutoff = (3.0 * math.pi) / (4.0 * h_vec)  # shape (3,) in nm^-1

    psi = _reshape_pw(eigvecs, n_pw=n_pw, n_orb=None, layout=layout)
    batch_shape = psi.shape[:-3]
    # Sum probability over orbitals -> shape (..., n_pw, n_bands)
    pw_weights = np.sum(np.abs(psi) ** 2, axis=-3, dtype=np.float64)
    total = np.sum(pw_weights, axis=-2, keepdims=True)
    pw_weights = pw_weights / np.where(total > 0.0, total, 1.0)

    # Outer-shell mask (handles both cubic and spherical PW cutoffs)
    max_inf = int(np.max(np.abs(n_arr))) if n_pw > 0 else 0
    if max_inf == 0:
        outer_mask = np.zeros(n_pw, dtype=bool)
    else:
        norms = np.linalg.norm(n_arr.astype(np.float64), axis=-1)
        is_spherical = (n_pw < (2 * max_inf + 1) ** 3) and (float(np.max(norms)) <= max_inf + 1e-9)
        if is_spherical:
            outer_mask = norms > (max_inf - 0.5)
        else:
            outer_mask = np.max(np.abs(n_arr), axis=-1) == max_inf

    outer_weight = np.sum(pw_weights[..., outer_mask, :], axis=-2)

    # Equivalent FD-N Nyquist cutoff mask: |k_i + G_i| >= 3*pi / (4*h_i) for any i
    kf = np.asarray(k_frac, dtype=np.float64)
    if kf.shape == (3,):
        q_abs = np.abs((2.0 * math.pi / a_vec[None, :]) * (kf[None, :] + n_arr))
        fd_mask = np.any(q_abs >= q_cutoff[None, :] - 1e-12, axis=-1)
        fd_cutoff_weight = np.sum(pw_weights[..., fd_mask, :], axis=-2)
    else:
        if kf.shape != (*batch_shape, 3):
            raise ValueError(
                f"k_frac shape {kf.shape} incompatible with eigvecs batch shape {batch_shape}."
            )
        # Flatten batch dimension cleanly
        kf_flat = kf.reshape(-1, 3)
        pw_flat = pw_weights.reshape(-1, n_pw, psi.shape[-1])
        fd_flat = np.zeros((kf_flat.shape[0], psi.shape[-1]), dtype=np.float64)
        for bi in range(kf_flat.shape[0]):
            q_abs = np.abs((2.0 * math.pi / a_vec[None, :]) * (kf_flat[bi, None, :] + n_arr))
            fd_mask = np.any(q_abs >= q_cutoff[None, :] - 1e-12, axis=-1)
            fd_flat[bi] = np.sum(pw_flat[bi, fd_mask, :], axis=0)
        fd_cutoff_weight = fd_flat.reshape(*batch_shape, psi.shape[-1])

    return outer_weight, fd_cutoff_weight


def compute_wilson_loop(
    eigvecs_loop: np.ndarray,
    occupied_indices: Union[Sequence[int], np.ndarray],
    *,
    return_matrix: bool = False,
    boundary_operator: Optional[np.ndarray] = None,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Compute gauge-invariant multiband non-Abelian Wilson loop and Hybrid
    Wannier Charge Centers (WCCs) ``theta_n in (-pi, pi]``.

    Evaluates
        W = prod_{j=0}^{L-1} P(U_j^dagger U_{j+1})
    with ``U_L = boundary_operator @ U_0`` (default ``U_0``) and SVD polar
    projection ``P(M) = V W^dagger`` onto the unitary group ``U(N_occ)`` so the
    loop operator stays strictly unitary and gauge-invariant even without
    inversion symmetry.

    Parameters
    ----------
    eigvecs_loop : np.ndarray
        Complex eigenvectors along a closed k-loop of shape ``(L, n_dim, n_bands)``.
    occupied_indices : sequence of int or bool mask
        Indices of occupied bands forming the ``N_occ``-dimensional manifold.
    return_matrix : bool, default False
        If True, return ``(theta, W)`` where ``W`` is the ``(N_occ, N_occ)``
        unitary Wilson loop matrix.
    boundary_operator : np.ndarray, optional
        Optional ``(n_dim, n_dim)`` periodic boundary-gluing unitary mapping
        ``U_0`` to ``U_L`` across a reciprocal lattice vector ``G``.

    Returns
    -------
    np.ndarray or tuple[np.ndarray, np.ndarray]
        Sorted Hybrid Wannier Charge Centers ``theta`` in ``(-pi, pi]`` of shape
        ``(N_occ,)``, or ``(theta, W)`` if ``return_matrix=True``.
    """
    vecs = np.asarray(eigvecs_loop, dtype=np.complex128)
    if vecs.ndim != 3:
        raise ValueError(
            f"eigvecs_loop must have shape (L, n_dim, n_bands), got {vecs.shape}"
        )
    n_k, _, n_bands = vecs.shape
    if n_k < 2:
        raise ValueError(f"Wilson loop requires at least 2 k-points, got {n_k}")

    occ = _normalize_occupied_indices(occupied_indices, n_bands)
    u_occ = vecs[:, :, occ]  # (L, n_dim, n_occ)
    n_occ = occ.size

    w_mat = np.eye(n_occ, dtype=np.complex128)
    for j in range(n_k - 1):
        overlap = u_occ[j].conj().T @ u_occ[j + 1]
        w_mat = w_mat @ _polar_unitary(overlap)

    u_end = u_occ[0] if boundary_operator is None else (np.asarray(boundary_operator) @ u_occ[0])
    closing = u_occ[-1].conj().T @ u_end
    w_mat = w_mat @ _polar_unitary(closing)
    # Final polar polish removes tiny floating-point unitarity drift
    w_mat = _polar_unitary(w_mat)

    eigvals = np.linalg.eigvals(w_mat)
    # WCC convention: W = prod <u_j|u_{j+1}> ~ exp(-i * theta) => theta = -arg(eig(W))
    raw_theta = -np.angle(eigvals)
    theta = np.where(np.isclose(raw_theta, -math.pi, atol=1e-14), math.pi, raw_theta)
    theta = np.sort(theta.astype(np.float64))

    if return_matrix:
        return theta, w_mat
    return theta


def compute_wilson_loop_spectrum(
    eigvecs_2d_grid: np.ndarray,
    occupied_indices: Union[Sequence[int], np.ndarray],
    *,
    loop_axis: int = 0,
) -> Tuple[np.ndarray, float]:
    """Sweep ``compute_wilson_loop`` along one axis of a 2D k-grid to obtain
    WCC spectral flow curves and total winding number (Chern number).

    Parameters
    ----------
    eigvecs_2d_grid : np.ndarray
        Complex eigenvectors of shape ``(Nx, Ny, n_dim, n_bands)``.
    occupied_indices : sequence of int or bool mask
        Indices of occupied bands.
    loop_axis : {0, 1}, default 0
        Axis along which each 1D Wilson loop is computed (0 = loop along kx,
        swept as a function of ky).

    Returns
    -------
    tuple[np.ndarray, float]
        ``(wcc_curves, winding)`` where ``wcc_curves`` has shape ``(N_perp, N_occ)``
        and ``winding`` is the total phase winding ``sum_n Delta theta_n / (2*pi)``.
    """
    grid = np.asarray(eigvecs_2d_grid, dtype=np.complex128)
    if grid.ndim != 4:
        raise ValueError(
            f"eigvecs_2d_grid must have shape (Nx, Ny, n_dim, n_bands), got {grid.shape}"
        )
    if loop_axis not in (0, 1):
        raise ValueError(f"loop_axis must be 0 or 1, got {loop_axis}")

    if loop_axis == 1:
        grid = np.swapaxes(grid, 0, 1)

    _, n_perp, _, n_bands = grid.shape
    occ = _normalize_occupied_indices(occupied_indices, n_bands)
    wcc = np.zeros((n_perp, occ.size), dtype=np.float64)
    det_phases = np.zeros(n_perp, dtype=np.float64)

    for j in range(n_perp):
        theta, w_mat = compute_wilson_loop(grid[:, j, :, :], occ, return_matrix=True)
        wcc[j] = theta
        det_phases[j] = -float(np.angle(np.linalg.det(w_mat)))

    # Gauge-invariant total winding via det(W(k_perp))
    dphi = np.angle(np.exp(1j * (np.roll(det_phases, -1) - det_phases)))
    winding = float(np.sum(dphi) / (2.0 * math.pi))
    return wcc, winding


def compute_berry_curvature_2d(
    eigvecs_2d_grid: np.ndarray,
    occupied_indices: Union[Sequence[int], np.ndarray],
    area_element: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Compute gauge-invariant Fukui-Hatsugai-Suzuki (FHS) multiband plaquette
    Berry curvature ``Omega(k)`` and quantized Chern number ``C``.

    Evaluates
        Phi(i, j) = Im log det(U_x(i, j) U_y(i+1, j) U_x(i, j+1)^dagger U_y(i, j)^dagger)
        Omega(i, j) = Phi(i, j) / area_element
        C = (1 / (2*pi)) * sum_{i, j} Phi(i, j)
    with SVD polar unitarization on each link matrix ``U_mu`` to maintain unit
    determinant magnitude even for large occupied subspaces.

    Parameters
    ----------
    eigvecs_2d_grid : np.ndarray
        Complex eigenvectors on a periodic 2D k-mesh of shape ``(Nx, Ny, n_dim, n_bands)``.
    occupied_indices : sequence of int or bool mask
        Occupied band indices.
    area_element : float, default 1.0
        Plaquette area ``dk_x * dk_y`` (positive float).

    Returns
    -------
    tuple[np.ndarray, float]
        ``(omega, chern)`` where ``omega`` has shape ``(Nx, Ny)`` and ``chern`` is
        the quantized Chern number ``C``.
    """
    if area_element <= 0.0:
        raise ValueError(f"area_element must be positive, got {area_element}")

    grid = np.asarray(eigvecs_2d_grid, dtype=np.complex128)
    if grid.ndim != 4:
        raise ValueError(
            f"eigvecs_2d_grid must have shape (Nx, Ny, n_dim, n_bands), got {grid.shape}"
        )
    nx, ny, _, n_bands = grid.shape
    if nx < 2 or ny < 2:
        raise ValueError(f"2D k-grid must be at least 2x2, got {(nx, ny)}")

    occ = _normalize_occupied_indices(occupied_indices, n_bands)
    u = grid[:, :, :, occ]  # (Nx, Ny, n_dim, n_occ)

    # Link overlap matrices M_x(i,j) = U(i,j)^H U(i+1,j), M_y(i,j) = U(i,j)^H U(i,j+1)
    mx = np.einsum("ijab,ijac->ijbc", u.conj(), np.roll(u, -1, axis=0))
    my = np.einsum("ijab,ijac->ijbc", u.conj(), np.roll(u, -1, axis=1))

    # Polar-unitarize links to prevent determinant underflow at large N_occ
    ux_unit = _polar_unitary(mx)
    uy_unit = _polar_unitary(my)

    det_x = np.linalg.det(ux_unit)
    det_y = np.linalg.det(uy_unit)
    det_x = det_x / np.where(np.abs(det_x) > 0.0, np.abs(det_x), 1.0)
    det_y = det_y / np.where(np.abs(det_y) > 0.0, np.abs(det_y), 1.0)

    plaquette = (
        det_x
        * np.roll(det_y, -1, axis=0)
        * np.conj(np.roll(det_x, -1, axis=1))
        * np.conj(det_y)
    )
    flux = np.angle(plaquette)  # in (-pi, pi]
    omega = flux / float(area_element)
    chern = float(np.sum(flux) / (2.0 * math.pi))
    return omega, chern


def _inversion_g_mapping(
    n_vecs: np.ndarray,
    k_frac: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return target index map ``partner_idx[g]`` for ``n_g -> -n_g - 2*k_frac``
    and boolean validity mask ``has_partner[g]``.
    """
    n_arr = np.asarray(n_vecs, dtype=np.int64)
    if n_arr.ndim != 2 or n_arr.shape[1] != 3:
        raise ValueError(f"n_vecs must have shape (n_pw, 3), got {n_arr.shape}")

    if k_frac is None:
        shift = np.zeros(3, dtype=np.int64)
    else:
        kf = np.asarray(k_frac, dtype=np.float64).reshape(3)
        two_k = 2.0 * kf
        shift = np.rint(two_k).astype(np.int64)
        if not np.allclose(two_k, shift, atol=1e-9):
            raise ValueError(
                f"k_frac={kf.tolist()} is not a TRIM point (2*k_frac must be integer)."
            )

    lookup = {
        (int(row[0]), int(row[1]), int(row[2])): idx
        for idx, row in enumerate(n_arr)
    }
    n_pw = n_arr.shape[0]
    partner = np.full(n_pw, -1, dtype=np.int64)
    for idx, row in enumerate(n_arr):
        target = (
            int(-row[0] - shift[0]),
            int(-row[1] - shift[1]),
            int(-row[2] - shift[2]),
        )
        if target in lookup:
            partner[idx] = lookup[target]
    return partner, partner >= 0


def apply_inversion_operator_kane8(
    vecs: np.ndarray,
    n_vecs: np.ndarray,
    *,
    layout: str = "pw_major",
    k_frac: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Apply the exact 8-band Kane spatial inversion operator
    ``I = diag(+1,+1,-1,-1,-1,-1,-1,-1) ⊗ (G -> -G)`` to state vector(s).

    Satisfies ``I^2 = Identity`` and ``I^dagger = I`` whenever ``n_vecs`` is
    closed under ``n -> -n`` (or ``n -> -n - 2*k_frac`` if ``k_frac`` is given).
    """
    n_arr = np.asarray(n_vecs, dtype=np.int64)
    n_pw = int(n_arr.shape[0])
    arr = np.asarray(vecs, dtype=np.complex128)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]

    psi = _reshape_pw(arr, n_pw=n_pw, n_orb=8, layout=layout)  # (..., 8, n_pw, n_bands)
    partner, valid = _inversion_g_mapping(n_arr, k_frac=k_frac)

    out = np.zeros_like(psi)
    valid_src = np.flatnonzero(valid)
    valid_dst = partner[valid_src]
    # (I psi)_{a, G} = P_orb[a] * psi_{a, -G}
    out[..., :, valid_dst, :] = (
        KANE8_ORBITAL_PARITY[:, None, None] * psi[..., :, valid_src, :]
    )

    batch = arr.shape[:-2]
    n_bands = arr.shape[-1]
    if layout == "band_major":
        flat = out.reshape(*batch, 8 * n_pw, n_bands)
    else:
        flat = np.swapaxes(out, -3, -2).reshape(*batch, 8 * n_pw, n_bands)
    return flat[:, 0] if is_1d else flat


def build_inversion_operator_kane8(
    n_vecs: np.ndarray,
    *,
    layout: str = "pw_major",
    k_frac: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Construct the dense ``(8*n_pw, 8*n_pw)`` 8-band Kane spatial inversion matrix."""
    n_arr = np.asarray(n_vecs, dtype=np.int64)
    n_pw = int(n_arr.shape[0])
    partner, valid = _inversion_g_mapping(n_arr, k_frac=k_frac)

    p_g = np.zeros((n_pw, n_pw), dtype=np.float64)
    src = np.flatnonzero(valid)
    p_g[partner[src], src] = 1.0
    p_orb = np.diag(KANE8_ORBITAL_PARITY)

    if layout == "band_major":
        return np.kron(p_orb, p_g)
    if layout == "pw_major":
        return np.kron(p_g, p_orb)
    raise ValueError(f"Unknown layout '{layout}'. Expected 'band_major' or 'pw_major'.")


def compute_inversion_parity_kane8(
    eigvecs_trim: np.ndarray,
    n_vecs: np.ndarray,
    occupied_indices: Union[Sequence[int], np.ndarray],
    *,
    layout: str = "pw_major",
    k_frac: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Compute 8-band Kane spatial inversion parity eigenvalues ``xi_m in {+1, -1}``
    per occupied Kramers pair at a TRIM point and their product ``delta(Lambda)``.

    Projects ``I = diag(+1,+1,-1,-1,-1,-1,-1,-1) ⊗ (G -> -G)`` onto the occupied
    subspace ``U_occ``, ensuring gauge invariance under arbitrary unitary rotations
    within degenerate Kramers doublets or fourfold Γ8 multiplets.

    Parameters
    ----------
    eigvecs_trim : np.ndarray
        Converged eigenvectors at a TRIM point, shape ``(8 * n_pw, n_bands)``.
    n_vecs : np.ndarray
        Integer Miller indices of shape ``(n_pw, 3)``.
    occupied_indices : sequence of int or bool mask
        Occupied band indices (must contain an even number of states = Kramers pairs).
    layout : {"band_major", "pw_major"}, default "band_major"
        Memory layout of the ``8 * n_pw`` dimension.
    k_frac : sequence of 3 floats, optional
        Optional TRIM fractional wavevector in ``{0, 0.5}^3``. Defaults to ``None``
        (pure ``G -> -G`` mapping).

    Returns
    -------
    dict[str, Any]
        - ``"pair_parities"``: 1D int array of ``+1``/``-1`` per Kramers pair
        - ``"state_parities"``: 1D float array of eigenvalues of projected ``I_occ``
        - ``"delta"``: int ``+1`` or ``-1``, product ``prod_m xi_m``
        - ``"inversion_error"``: ``max_i | |lambda_i| - 1 |`` (0 for exact inversion)
        - ``"n_plus_pairs"``: number of even-parity Kramers pairs
        - ``"n_minus_pairs"``: number of odd-parity Kramers pairs
    """
    vecs = np.asarray(eigvecs_trim, dtype=np.complex128)
    if vecs.ndim != 2:
        raise ValueError(
            f"eigvecs_trim must have shape (8*n_pw, n_bands), got {vecs.shape}"
        )
    occ = _normalize_occupied_indices(occupied_indices, vecs.shape[1])
    if occ.size % 2 != 0:
        raise ValueError(
            f"Occupied subspace at a TRIM point must contain Kramers pairs (even count), "
            f"got {occ.size} occupied states."
        )

    u_occ = vecs[:, occ]
    # Re-orthonormalize columns safely in case of slight numerical non-orthogonality
    q_occ, _ = np.linalg.qr(u_occ)
    inv_q = apply_inversion_operator_kane8(q_occ, n_vecs, layout=layout, k_frac=k_frac)
    i_occ = q_occ.conj().T @ inv_q
    i_occ = 0.5 * (i_occ + i_occ.conj().T)

    state_parities = np.linalg.eigvalsh(i_occ)  # sorted ascending
    inv_error = float(np.max(np.abs(np.abs(state_parities) - 1.0)))

    n_pairs = occ.size // 2
    # Check whether the raw input ordering already separates each Kramers pair cleanly
    raw_i_occ = u_occ.conj().T @ apply_inversion_operator_kane8(
        u_occ, n_vecs, layout=layout, k_frac=k_frac
    )
    block_traces = np.array(
        [0.5 * np.real(np.trace(raw_i_occ[2 * m : 2 * m + 2, 2 * m : 2 * m + 2]))
         for m in range(n_pairs)],
        dtype=np.float64,
    )
    if np.all(np.abs(block_traces) > 0.9):
        pair_parities = np.where(block_traces >= 0.0, 1, -1).astype(np.int64)
    else:
        # Degenerate mixing across opposite parities -> group sorted subspace eigenvalues
        pair_means = 0.5 * (state_parities[0::2] + state_parities[1::2])
        pair_parities = np.where(pair_means >= 0.0, 1, -1).astype(np.int64)

    n_minus = int(np.sum(pair_parities < 0))
    n_plus = int(np.sum(pair_parities > 0))
    delta = -1 if (n_minus % 2 == 1) else 1

    return {
        "pair_parities": pair_parities,
        "state_parities": state_parities,
        "delta": int(delta),
        "inversion_error": inv_error,
        "n_plus_pairs": n_plus,
        "n_minus_pairs": n_minus,
    }


def _coerce_parity_sign(val: Any, key: Any) -> int:
    fval = float(val)
    if abs(abs(fval) - 1.0) > 1e-6:
        raise ValueError(f"TRIM parity delta for {key!r} must be +1 or -1, got {val!r}")
    return 1 if fval > 0.0 else -1


def fu_kane_z2_from_trims(
    trim_deltas: Union[Mapping[Any, Union[int, float]], np.ndarray],
) -> Tuple[int, int, int, int]:
    """Compute 3D Fu-Kane-Mele Z2 topological invariants ``(nu0; nu1, nu2, nu3)``
    from the 8 TRIM parity products ``delta(n1, n2, n3) in {+1, -1}``.

    Accepts any of:
    - Mapping keyed by binary tuples ``(n1, n2, n3)`` in ``{0, 1}^3``
    - Mapping keyed by fractional TRIM tuples in ``{0.0, 0.5}^3``
    - Mapping keyed by standard cubic TRIM names (``"G"``/``"Gamma"``, ``"X"``,
      ``"Y"``, ``"Z"``, ``"M"``/``"Mxy"``, ``"Mxz"``, ``"Myz"``, ``"R"``),
      including the 4-key cubic-symmetric shorthand ``{"G", "X", "M", "R"}``
    - A ``(2, 2, 2)`` NumPy array indexed by ``[n1, n2, n3]``.

    Returns
    -------
    tuple[int, int, int, int]
        ``(nu0, nu1, nu2, nu3)`` where each index is ``0`` or ``1``.
    """
    grid: Dict[Tuple[int, int, int], int] = {}

    if isinstance(trim_deltas, np.ndarray):
        if trim_deltas.shape != (2, 2, 2):
            raise ValueError(
                f"NumPy trim_deltas must have shape (2, 2, 2), got {trim_deltas.shape}"
            )
        for n1 in (0, 1):
            for n2 in (0, 1):
                for n3 in (0, 1):
                    grid[(n1, n2, n3)] = _coerce_parity_sign(
                        trim_deltas[n1, n2, n3], (n1, n2, n3)
                    )
    elif isinstance(trim_deltas, Mapping):
        for raw_key, raw_val in trim_deltas.items():
            val = _coerce_parity_sign(raw_val, raw_key)
            if isinstance(raw_key, str):
                norm = raw_key.strip().lower()
                if norm not in _TRIM_NAME_TO_BIN:
                    raise KeyError(f"Unrecognized TRIM label {raw_key!r}.")
                grid[_TRIM_NAME_TO_BIN[norm]] = val
            elif isinstance(raw_key, (tuple, list)) and len(raw_key) == 3:
                coords = tuple(float(c) for c in raw_key)
                if all(c in (0.0, 1.0) for c in coords):
                    bkey = (int(coords[0]), int(coords[1]), int(coords[2]))
                elif all(c in (0.0, 0.5) for c in coords):
                    bkey = (int(round(2 * coords[0])), int(round(2 * coords[1])), int(round(2 * coords[2])))
                else:
                    raise ValueError(
                        f"TRIM coordinate {raw_key!r} must be in {{0, 1}}^3 or {{0.0, 0.5}}^3."
                    )
                grid[bkey] = val
            else:
                raise KeyError(f"Unsupported TRIM key format: {raw_key!r}")

        # Expand cubic-symmetry shorthand {"G", "X", "M", "R"} if Y/Z/Mxz/Myz omitted
        if len(grid) == 4 and all(k in grid for k in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1))):
            grid[(0, 1, 0)] = grid[(1, 0, 0)]
            grid[(0, 0, 1)] = grid[(1, 0, 0)]
            grid[(1, 0, 1)] = grid[(1, 1, 0)]
            grid[(0, 1, 1)] = grid[(1, 1, 0)]
    else:
        raise TypeError(f"trim_deltas must be a mapping or (2,2,2) ndarray, got {type(trim_deltas).__name__}")

    all_trims = [(n1, n2, n3) for n1 in (0, 1) for n2 in (0, 1) for n3 in (0, 1)]
    missing = [k for k in all_trims if k not in grid]
    if missing:
        raise ValueError(f"Missing TRIM parity entries: {missing}")

    def _prod_to_z2(keys: Sequence[Tuple[int, int, int]]) -> int:
        neg_count = sum(1 for k in keys if grid[k] < 0)
        return neg_count % 2

    nu0 = _prod_to_z2(all_trims)
    nu1 = _prod_to_z2([(1, n2, n3) for n2 in (0, 1) for n3 in (0, 1)])
    nu2 = _prod_to_z2([(n1, 1, n3) for n1 in (0, 1) for n3 in (0, 1)])
    nu3 = _prod_to_z2([(n1, n2, 1) for n1 in (0, 1) for n2 in (0, 1)])
    return (nu0, nu1, nu2, nu3)


def compute_kramers_splitting(energies: np.ndarray) -> float:
    """Return the maximum adjacent Kramers doublet splitting ``|E_{2m+1} - E_{2m}|``.

    Works on 1D ``(n_bands,)`` or ND ``(..., n_bands)`` energy arrays at
    time-reversal invariant momenta (or any TR-symmetric + inversion-symmetric k).
    """
    e = np.sort(np.asarray(energies, dtype=np.float64), axis=-1)
    if e.ndim == 0 or e.shape[-1] < 2:
        return 0.0
    n_pairs = e.shape[-1] // 2
    diffs = np.abs(e[..., 1 : 2 * n_pairs : 2] - e[..., 0 : 2 * n_pairs : 2])
    return float(np.max(diffs))
