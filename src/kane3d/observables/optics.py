"""Observables for 3D 8-band Kane k·p and atomistic tight-binding eigenstates.

All routines operate purely on standard NumPy arrays and duck-typed linear
operators/callables so they remain completely decoupled from specific
Hamiltonian or eigensolver backends.

Conventions
-----------
- 8-band Novik basis order (from ``kane3d.materials.database.KANE8_BASIS``):
  0: Γ6(+1/2), 1: Γ6(-1/2),
  2: Γ8(+3/2) [HH], 3: Γ8(+1/2) [LH], 4: Γ8(-1/2) [LH], 5: Γ8(-3/2) [HH],
  6: Γ7(+1/2), 7: Γ7(-1/2).
- Default eigenvector layout for 8-band plane-wave states is ``"pw_major"``:
  index ``g * 8 + a`` (reshaped as ``(n_pw, 8)``), matching
  ``kane3d.hamiltonians.kane8_pw.PlaneWaveKane8``. Passing ``layout="band_major"``
  also supports ``(8, n_pw)`` flattened vectors.
- Velocity operators ``vx, vy, vz`` follow the standard k·p convention
  ``M_alpha = dH / dk_alpha = hbar * v_alpha`` in units of ``eV * nm``.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.ndimage import zoom as _ndimage_zoom

# Fundamental SI constants (CODATA 2018 exact values)
_E_CHARGE: float = 1.602176634e-19       # C
_HBAR_SI: float = 1.0545718176461565e-34 # J * s
_EPS0_SI: float = 8.8541878128e-12       # F / m
_C_LIGHT: float = 299792458.0            # m / s
_KB_EV_PER_K: float = 8.617333262145e-5  # eV / K

# Prefactor for Re[sigma(omega)] in S/m when energies are in eV,
# matrix elements M_nm = <n|dH/dk|m> are in eV*nm, and cell_volume is in nm^3:
#   (pi * e^2 / hbar) * 10^9 m^-1
SIGMA_PREFACTOR_S_M: float = (math.pi * _E_CHARGE**2 / _HBAR_SI) * 1.0e9

# Conversion from Re[sigma] (S/m) to absorption coefficient alpha (cm^-1) at n_r = 1:
#   alpha [m^-1] = Re[sigma] / (n_r * eps0 * c); alpha [cm^-1] = 1e-2 * alpha [m^-1]
ALPHA_FROM_SIGMA_CM1: float = 1.0e-2 / (_EPS0_SI * _C_LIGHT)


def _reshape_multiband_pw(
    eigvecs: np.ndarray,
    n_pw: int,
    n_orb: Optional[int] = None,
    layout: str = "pw_major",
) -> np.ndarray:
    """Reshape plane-wave eigenvectors to ``(..., n_orb, n_pw, n_bands)``."""
    arr = np.asarray(eigvecs)
    if arr.ndim < 2:
        raise ValueError(
            f"eigvecs must have shape (..., n_dim, n_bands) with ndim >= 2, got {arr.shape}"
        )
    if n_pw <= 0:
        raise ValueError(f"n_pw must be positive, got {n_pw}")

    n_dim = arr.shape[-2]
    if n_orb is None:
        if n_dim % n_pw != 0:
            raise ValueError(
                f"eigvecs.shape[-2] ({n_dim}) is not divisible by n_pw ({n_pw})."
            )
        n_orb = n_dim // n_pw
    elif n_dim != n_orb * n_pw:
        raise ValueError(
            f"Expected eigvecs.shape[-2] == {n_orb} * {n_pw} ({n_orb * n_pw}), got {n_dim}."
        )

    batch_shape = arr.shape[:-2]
    n_bands = arr.shape[-1]
    if layout == "band_major":
        return arr.reshape(*batch_shape, n_orb, n_pw, n_bands)
    if layout == "pw_major":
        return np.swapaxes(arr.reshape(*batch_shape, n_pw, n_orb, n_bands), -3, -2)
    raise ValueError(f"Unknown layout '{layout}'. Expected 'band_major' or 'pw_major'.")


def project_band_character(
    eigvecs: np.ndarray,
    n_pw: int,
    layout: str = "pw_major",
) -> Dict[str, np.ndarray]:
    """Project 8-band Kane eigenvectors onto Γ6, Γ8 (HH / LH), and Γ7 subbands.

    Parameters
    ----------
    eigvecs : np.ndarray
        Complex eigenvector array of shape ``(..., 8 * n_pw, n_bands)``.
    n_pw : int
        Number of plane waves (or real-space grid nodes per Kane component).
    layout : {"pw_major", "band_major"}, default "pw_major"
        Memory layout of the ``8 * n_pw`` dimension.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys ``"gamma6"``, ``"gamma8_hh"``, ``"gamma8_lh"``,
        ``"gamma8"``, and ``"gamma7"``, each of shape ``(..., n_bands)``.
        Satisfies ``gamma8 == gamma8_hh + gamma8_lh`` and
        ``gamma6 + gamma8 + gamma7 == 1.0`` identically for non-zero states.
    """
    psi = _reshape_multiband_pw(eigvecs, n_pw=n_pw, n_orb=8, layout=layout)
    # Sum |c_{a, G, b}|^2 over G -> shape (..., 8, n_bands)
    orb_weights = np.sum(np.abs(psi) ** 2, axis=-2, dtype=np.float64)
    total = np.sum(orb_weights, axis=-2, keepdims=True)
    safe_total = np.where(total > 0.0, total, 1.0)
    w = orb_weights / safe_total

    gamma6 = w[..., 0, :] + w[..., 1, :]
    gamma8_hh = w[..., 2, :] + w[..., 5, :]
    gamma8_lh = w[..., 3, :] + w[..., 4, :]
    gamma8 = gamma8_hh + gamma8_lh
    gamma7 = w[..., 6, :] + w[..., 7, :]

    return {
        "gamma6": gamma6,
        "gamma8_hh": gamma8_hh,
        "gamma8_lh": gamma8_lh,
        "gamma8": gamma8,
        "gamma7": gamma7,
    }


def _normalize_grid_shape(
    field_x: np.ndarray,
    n_grid: Optional[Union[int, Tuple[int, int, int]]],
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Validate/resample composition field ``field_x`` onto the requested 3D grid."""
    fx = np.asarray(field_x, dtype=np.float64)
    if fx.ndim != 3:
        raise ValueError(f"field_x must be a 3D array (Nx, Ny, Nz), got shape {fx.shape}")

    if n_grid is None:
        return fx, (int(fx.shape[0]), int(fx.shape[1]), int(fx.shape[2]))

    if isinstance(n_grid, (int, np.integer)):
        target = (int(n_grid), int(n_grid), int(n_grid))
    else:
        if len(n_grid) != 3:
            raise ValueError(f"n_grid must be an int or 3-tuple, got {n_grid}")
        target = tuple(int(s) for s in n_grid)

    if any(s <= 0 for s in target):
        raise ValueError(f"n_grid dimensions must be positive, got {target}")

    if fx.shape == target:
        return fx, target

    zoom_factors = tuple(t / s for t, s in zip(target, fx.shape))
    resampled = _ndimage_zoom(fx, zoom=zoom_factors, order=1, mode="grid-wrap")
    resampled = np.clip(resampled, float(np.min(fx)), float(np.max(fx)))
    return resampled, target


def compute_spatial_localization(
    eigvecs: np.ndarray,
    n_vecs: np.ndarray,
    field_x: np.ndarray,
    n_grid: Optional[Union[int, Tuple[int, int, int]]] = None,
    *,
    layout: str = "pw_major",
    grid_origin: str = "centered",
    core_threshold: float = 0.2,
    wall_threshold: float = 0.8,
    return_density: bool = False,
) -> Dict[str, np.ndarray]:
    """Reconstruct 3D real-space probability density ``|psi(r)|^2`` via 3D IFFT
    and quantify core/interface/wall localization and inverse participation ratio.

    Parameters
    ----------
    eigvecs : np.ndarray
        Plane-wave eigenvectors of shape ``(..., n_orb * n_pw, n_bands)``.
    n_vecs : np.ndarray
        Integer plane-wave Miller indices of shape ``(n_pw, 3)``.
    field_x : np.ndarray
        3D real-space composition field ``x(r) in [0, 1]`` where ``x = 0`` is
        pure core (e.g. HgTe) and ``x = 1`` is pure wall (e.g. CdTe).
    n_grid : int or tuple[int, int, int], optional
        Target 3D FFT grid shape. Defaults to ``field_x.shape``.
    layout : {"band_major", "pw_major"}, default "band_major"
        Memory layout of the ``n_orb * n_pw`` dimension.
    grid_origin : {"centered", "corner"}, default "centered"
        Real-space sampling convention of ``field_x``. ``"centered"`` matches
        ``kane3d.geometry.fields`` cell-centered coordinates
        ``r_j = (j + 0.5 - N/2) * (a/N)`` via the exact Fourier phase shift
        ``exp(+i * pi * sum_d n_d * (1/N_d - 1))``. ``"corner"`` uses standard
        FFT grid coordinates ``r_j = j * (a/N)``.
    core_threshold : float, default 0.2
        Upper composition cutoff for the core region (``x < core_threshold``).
    wall_threshold : float, default 0.8
        Lower composition cutoff for the wall region (``x > wall_threshold``).
    return_density : bool, default False
        If True, also include ``"density"`` of shape ``(..., n_bands, Nx, Ny, Nz)``
        normalized so ``sum_{r} density == 1.0`` for each state.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary containing arrays of shape ``(..., n_bands)``:
        - ``"core_weight"``: probability inside ``x < 0.2``
        - ``"interface_weight"``: probability inside ``0.2 <= x <= 0.8``
        - ``"wall_weight"``: probability inside ``x > 0.8``
        - ``"ipr"``: grid-invariant inverse participation ratio
          ``N_tot * sum_r p(r)^2 >= 1`` (equals 1 for a uniform delocalized state)
        - ``"localization_volume_fraction"``: ``1 / ipr in (0, 1]``, effective
          fraction of unit-cell volume occupied by the state.
    """
    n_vecs_arr = np.asarray(n_vecs, dtype=np.int64)
    if n_vecs_arr.ndim != 2 or n_vecs_arr.shape[1] != 3:
        raise ValueError(f"n_vecs must have shape (n_pw, 3), got {n_vecs_arr.shape}")
    n_pw = int(n_vecs_arr.shape[0])

    fx, grid_shape = _normalize_grid_shape(field_x, n_grid)
    nx, ny, nz = grid_shape
    n_tot = nx * ny * nz

    max_abs_n = np.max(np.abs(n_vecs_arr), axis=0) if n_pw > 0 else np.zeros(3, dtype=np.int64)
    for axis, (size, m_val) in enumerate(zip(grid_shape, max_abs_n)):
        if size < 2 * int(m_val) + 1:
            raise ValueError(
                f"3D FFT grid axis {axis} has size {size}, which is smaller than "
                f"Nyquist minimum 2*max(|n_{axis}|)+1 = {2 * int(m_val) + 1}."
            )

    if grid_origin == "centered":
        phase_shift = np.exp(
            1j
            * math.pi
            * (
                n_vecs_arr[:, 0] * (1.0 / nx - 1.0)
                + n_vecs_arr[:, 1] * (1.0 / ny - 1.0)
                + n_vecs_arr[:, 2] * (1.0 / nz - 1.0)
            )
        )
    elif grid_origin == "corner":
        phase_shift = np.ones(n_pw, dtype=np.complex128)
    else:
        raise ValueError(
            f"Unknown grid_origin '{grid_origin}'. Expected 'centered' or 'corner'."
        )

    psi = _reshape_multiband_pw(eigvecs, n_pw=n_pw, n_orb=None, layout=layout)
    batch_shape = psi.shape[:-3]
    n_orb = psi.shape[-3]
    n_bands = psi.shape[-1]

    # Flatten leading batch dims for clean looping over states
    psi_flat = psi.reshape(-1, n_orb, n_pw, n_bands)
    n_batch = psi_flat.shape[0]

    ix = np.mod(n_vecs_arr[:, 0], nx)
    iy = np.mod(n_vecs_arr[:, 1], ny)
    iz = np.mod(n_vecs_arr[:, 2], nz)

    core_mask = fx < core_threshold
    wall_mask = fx > wall_threshold
    interface_mask = (~core_mask) & (~wall_mask)

    core_w = np.zeros((n_batch, n_bands), dtype=np.float64)
    inter_w = np.zeros((n_batch, n_bands), dtype=np.float64)
    wall_w = np.zeros((n_batch, n_bands), dtype=np.float64)
    ipr = np.zeros((n_batch, n_bands), dtype=np.float64)
    loc_frac = np.zeros((n_batch, n_bands), dtype=np.float64)
    densities = (
        np.zeros((n_batch, n_bands, nx, ny, nz), dtype=np.float64)
        if return_density
        else None
    )

    grid_buf = np.zeros((n_orb, nx, ny, nz), dtype=np.complex128)
    for bi in range(n_batch):
        for band in range(n_bands):
            grid_buf.fill(0.0)
            grid_buf[:, ix, iy, iz] = psi_flat[bi, :, :, band] * phase_shift[None, :]
            real_psi = np.fft.ifftn(grid_buf, axes=(-3, -2, -1))
            rho = np.sum(real_psi.real**2 + real_psi.imag**2, axis=0)
            norm = float(np.sum(rho))
            if norm > 0.0:
                p = rho / norm
                core_w[bi, band] = float(np.sum(p[core_mask]))
                inter_w[bi, band] = float(np.sum(p[interface_mask]))
                wall_w[bi, band] = float(np.sum(p[wall_mask]))
                ipr_val = float(n_tot * np.sum(p * p))
                ipr[bi, band] = ipr_val
                loc_frac[bi, band] = 1.0 / ipr_val if ipr_val > 0.0 else 0.0
                if densities is not None:
                    densities[bi, band] = p

    out_shape = (*batch_shape, n_bands)
    result: Dict[str, np.ndarray] = {
        "core_weight": core_w.reshape(out_shape),
        "interface_weight": inter_w.reshape(out_shape),
        "wall_weight": wall_w.reshape(out_shape),
        "ipr": ipr.reshape(out_shape),
        "localization_volume_fraction": loc_frac.reshape(out_shape),
    }
    if densities is not None:
        result["density"] = densities.reshape(*batch_shape, n_bands, nx, ny, nz)
    return result


def _fermi_dirac(energies: np.ndarray, fermi_eV: float, temperature_K: float) -> np.ndarray:
    """Evaluate Fermi-Dirac occupation f(E) in [0, 1] safely at T >= 0."""
    e = np.asarray(energies, dtype=np.float64)
    if temperature_K <= 0.0:
        occ = np.zeros_like(e, dtype=np.float64)
        occ[e < fermi_eV] = 1.0
        occ[np.isclose(e, fermi_eV, atol=1e-14)] = 0.5
        return occ
    beta = 1.0 / (_KB_EV_PER_K * float(temperature_K))
    x = np.clip((e - fermi_eV) * beta, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(x))


def _minus_df_de(
    energies: np.ndarray,
    fermi_eV: float,
    temperature_K: float,
    broadening_eV: float,
) -> np.ndarray:
    """Evaluate -df/dE for intraband Drude conductivity (Gaussian-broadened at T=0)."""
    e = np.asarray(energies, dtype=np.float64)
    if temperature_K > 0.0:
        f = _fermi_dirac(e, fermi_eV, temperature_K)
        return f * (1.0 - f) / (_KB_EV_PER_K * float(temperature_K))
    sigma = float(broadening_eV)
    return np.exp(-0.5 * ((e - fermi_eV) / sigma) ** 2) / (math.sqrt(2.0 * math.pi) * sigma)


def _apply_velocity_operator(
    op: Any,
    vecs: np.ndarray,
    k_idx: int,
    single_k: bool,
) -> np.ndarray:
    """Apply a velocity operator ``op`` (matrix, batch of matrices, sparse/LinearOperator,
    sequence of operators, or callable) to eigenvector columns ``vecs`` of shape ``(n_dim, n_bands)``.
    """
    if op is None:
        return np.zeros_like(vecs, dtype=np.complex128)

    if isinstance(op, (list, tuple)):
        sub = op[0] if single_k else op[k_idx]
        return _apply_velocity_operator(sub, vecs, k_idx=0, single_k=True)

    if callable(op) and not hasattr(op, "shape"):
        try:
            out = op(vecs)
        except TypeError:
            out = op(k_idx, vecs)
        return np.asarray(out, dtype=np.complex128)

    if isinstance(op, np.ndarray) and op.ndim == 3:
        mat = op[0] if single_k else op[k_idx]
        return np.asarray(mat @ vecs, dtype=np.complex128)

    # Dense 2D ndarray, scipy.sparse matrix, or scipy.sparse.linalg.LinearOperator
    return np.asarray(op @ vecs, dtype=np.complex128)


def _broadened_delta(
    delta_e: np.ndarray,
    broadening_eV: float,
    lineshape: str = "gaussian",
) -> np.ndarray:
    """Normalized lineshape approximating delta(delta_e) in eV^-1."""
    g = float(broadening_eV)
    if lineshape == "gaussian":
        return np.exp(-0.5 * (delta_e / g) ** 2) / (math.sqrt(2.0 * math.pi) * g)
    if lineshape == "lorentzian":
        return (g / math.pi) / (delta_e**2 + g**2)
    raise ValueError(f"Unknown lineshape '{lineshape}'. Expected 'gaussian' or 'lorentzian'.")


def compute_optical_absorption(
    energies: np.ndarray,
    eigvecs: np.ndarray,
    vx: Any,
    vy: Any,
    vz: Any,
    fermi_eV: float = 0.0,
    photon_eV_grid: Optional[np.ndarray] = None,
    broadening_eV: float = 0.015,
    polarization: Sequence[Union[float, complex]] = (1.0, 0.0, 0.0),
    cell_volume_nm3: float = 1.0,
    include_intraband: bool = False,
    *,
    temperature_K: float = 0.0,
    k_weights: Optional[np.ndarray] = None,
    refractive_index: float = 3.5,
    lineshape: str = "gaussian",
    transition_threshold: float = 1e-10,
    degeneracy_tol_eV: float = 1e-7,
) -> Dict[str, Any]:
    """Compute dipole oscillator strengths, Kubo-Greenwood optical conductivity
    ``Re sigma(omega)``, optical absorption ``alpha(omega)``, and dipole-allowed
    transition table.

    Parameters
    ----------
    energies : np.ndarray
        Eigenenergies in eV, shape ``(n_bands,)`` or ``(n_k, n_bands)``.
    eigvecs : np.ndarray
        Corresponding eigenvectors, shape ``(n_dim, n_bands)`` or ``(n_k, n_dim, n_bands)``.
    vx, vy, vz : array, sparse matrix, LinearOperator, sequence, or callable
        Velocity operators ``dH / dk_alpha = hbar * v_alpha`` in ``eV * nm``.
        May be a single operator (for 1 k-point or k-independent operator), a 3D
        array ``(n_k, n_dim, n_dim)``, a sequence of ``n_k`` operators, or a
        callable ``op(vecs)`` / ``op(k_idx, vecs)``.
    fermi_eV : float, default 0.0
        Chemical potential / Fermi level in eV.
    photon_eV_grid : np.ndarray, optional
        1D photon energy grid ``hbar * omega`` in eV. Auto-generated if None.
    broadening_eV : float, default 0.015
        Spectral broadening width (standard deviation for Gaussian, HWHM for Lorentzian) in eV.
    polarization : sequence of 3 real or complex numbers, default (1, 0, 0)
        Optical polarization vector ``e_hat`` (automatically normalized). Supports
        both linear and circular polarizations.
    cell_volume_nm3 : float, default 1.0
        Supercell / unit-cell volume in ``nm^3``.
    include_intraband : bool, default False
        If True, add the intraband Drude (``n == m``) contribution to
        ``sigma_re_S_m`` and ``alpha_cm1``. (Note that intersubband ``n != m``
        transitions for doped systems with ``f_n > f_m`` are automatically
        captured by the Kubo-Greenwood double sum.)
    temperature_K : float, default 0.0
        Electronic temperature in Kelvin for Fermi-Dirac occupations.
    k_weights : np.ndarray, optional
        Normalized k-point weights of shape ``(n_k,)``. Defaults to uniform ``1/n_k``.
    refractive_index : float, default 3.5
        Background refractive index ``n_r`` used in ``alpha = Re(sigma)/(n_r eps0 c)``.
    lineshape : {"gaussian", "lorentzian"}, default "gaussian"
        Broadening kernel for interband transitions.
    transition_threshold : float, default 1e-10
        Minimum oscillator strength ``|<n|e.v|m>|^2`` included in the transition table.

    Returns
    -------
    dict[str, Any]
        Keys:
        - ``"photon_eV"``: 1D photon energy grid (eV)
        - ``"sigma_re_S_m"``: total ``Re sigma(omega)`` in S/m
        - ``"sigma_interband_S_m"``: interband ``Re sigma(omega)`` in S/m
        - ``"sigma_intraband_S_m"``: intraband Drude ``Re sigma(omega)`` in S/m
        - ``"alpha_cm1"``: optical absorption coefficient ``alpha(omega)`` in ``cm^-1``
        - ``"joint_dos_eV_inv"``: occupation-weighted joint DOS in ``eV^-1``
        - ``"oscillator_strength"``: ``|<n|e.v|m>|^2`` in ``(eV*nm)^2``
        - ``"dipole_matrix"``: complex matrix ``<n|e.v|m>`` in ``eV*nm``
        - ``"transitions"``: list of dipole-allowed transition dicts
        - ``"polarization"``: normalized polarization vector
    """
    if broadening_eV <= 0.0:
        raise ValueError(f"broadening_eV must be positive, got {broadening_eV}")
    if cell_volume_nm3 <= 0.0:
        raise ValueError(f"cell_volume_nm3 must be positive, got {cell_volume_nm3}")
    if refractive_index <= 0.0:
        raise ValueError(f"refractive_index must be positive, got {refractive_index}")

    e_hat = np.asarray(polarization, dtype=np.complex128)
    if e_hat.shape != (3,):
        raise ValueError(f"polarization must be a 3-vector, got shape {e_hat.shape}")
    e_norm = float(np.linalg.norm(e_hat))
    if e_norm == 0.0:
        raise ValueError("polarization vector must be non-zero.")
    e_hat = e_hat / e_norm

    e_arr = np.asarray(energies, dtype=np.float64)
    v_arr = np.asarray(eigvecs, dtype=np.complex128)
    single_k = e_arr.ndim == 1
    if single_k:
        if v_arr.ndim != 2:
            raise ValueError(
                f"For 1D energies shape {e_arr.shape}, eigvecs must be 2D, got {v_arr.shape}"
            )
        e_arr = e_arr[None, :]
        v_arr = v_arr[None, :, :]
    elif e_arr.ndim == 2:
        if v_arr.ndim != 3 or v_arr.shape[0] != e_arr.shape[0]:
            raise ValueError(
                f"eigvecs shape {v_arr.shape} incompatible with energies shape {e_arr.shape}"
            )
    else:
        raise ValueError(f"energies must be 1D or 2D, got shape {e_arr.shape}")

    n_k, n_bands = e_arr.shape
    if v_arr.shape[2] != n_bands:
        raise ValueError(
            f"eigvecs n_bands ({v_arr.shape[2]}) does not match energies ({n_bands})."
        )

    if k_weights is None:
        wk = np.full(n_k, 1.0 / n_k, dtype=np.float64)
    else:
        wk = np.asarray(k_weights, dtype=np.float64)
        if wk.shape != (n_k,):
            raise ValueError(f"k_weights must have shape ({n_k},), got {wk.shape}")
        wsum = float(np.sum(wk))
        if wsum <= 0.0:
            raise ValueError("k_weights must have positive sum.")
        wk = wk / wsum

    # Auto-generate photon energy grid if omitted
    if photon_eV_grid is None:
        e_span = float(np.max(e_arr) - np.min(e_arr)) if e_arr.size > 0 else 1.0
        e_max = max(1.0, e_span + 5.0 * broadening_eV)
        omega = np.linspace(0.0, e_max, 401, dtype=np.float64)
    else:
        omega = np.asarray(photon_eV_grid, dtype=np.float64)
        if omega.ndim != 1:
            raise ValueError(f"photon_eV_grid must be 1D, got shape {omega.shape}")

    dipole = np.zeros((n_k, n_bands, n_bands), dtype=np.complex128)
    osc = np.zeros((n_k, n_bands, n_bands), dtype=np.float64)
    sigma_inter = np.zeros_like(omega, dtype=np.float64)
    sigma_intra = np.zeros_like(omega, dtype=np.float64)
    jdos = np.zeros_like(omega, dtype=np.float64)
    transitions: List[Dict[str, Any]] = []

    from kane3d.hamiltonians.layer0_symmetry import group_degenerate_multiplets

    deg_tol = max(0.0, float(degeneracy_tol_eV))
    prefactor = SIGMA_PREFACTOR_S_M / float(cell_volume_nm3)

    for ki in range(n_k):
        vecs_k = v_arr[ki]  # (n_dim, n_bands)
        # Apply polarized velocity operator e_hat . v to all bands at k
        v_psi = np.zeros_like(vecs_k, dtype=np.complex128)
        for comp, op in zip(e_hat, (vx, vy, vz)):
            if comp != 0.0:
                v_psi = v_psi + comp * _apply_velocity_operator(op, vecs_k, ki, single_k)

        m_k = vecs_k.conj().T @ v_psi  # <n | e_hat . v | m>, shape (n_bands, n_bands)
        osc_k = np.abs(m_k) ** 2
        dipole[ki] = m_k
        osc[ki] = osc_k

        ek = e_arr[ki]
        fk = _fermi_dirac(ek, fermi_eV, temperature_K)

        # Pairwise transition energies dE[n, m] = E_m - E_n and occupation diff f_n - f_m
        de_mat = ek[None, :] - ek[:, None]   # (n_bands, n_bands)
        df_mat = fk[:, None] - fk[None, :]   # (n_bands, n_bands)

        if include_intraband:
            groups_k = group_degenerate_multiplets(ek, tol_eV=deg_tol)
            same_multiplet = np.zeros((n_bands, n_bands), dtype=bool)
            for g in groups_k:
                g_idx = list(g)
                same_multiplet[np.ix_(g_idx, g_idx)] = True
            # Active interband transitions exclude intraband degenerate-multiplet pairs to avoid double counting
            active = (~same_multiplet) & (de_mat > 1e-12) & (df_mat > 1e-12)
        else:
            groups_k = []
            active = (de_mat > 1e-12) & (df_mat > 1e-12)
        n_idx, m_idx = np.nonzero(active)
        if n_idx.size > 0:
            de_act = de_mat[n_idx, m_idx]
            df_act = df_mat[n_idx, m_idx]
            osc_act = osc_k[n_idx, m_idx]
            # Weight = (f_n - f_m) * |M_nm|^2 / dE_nm (f-sum conserving, finite at omega->0)
            weights_act = df_act * osc_act / de_act

            # Broadcast over photon energy grid: (n_trans, n_omega)
            kernels = _broadened_delta(
                omega[None, :] - de_act[:, None],
                broadening_eV=broadening_eV,
                lineshape=lineshape,
            )
            sigma_inter += wk[ki] * prefactor * (weights_act @ kernels)
            jdos += wk[ki] * (df_act @ kernels)

            for t_i in range(n_idx.size):
                strength = float(osc_act[t_i])
                if strength >= transition_threshold:
                    ni = int(n_idx[t_i])
                    mi = int(m_idx[t_i])
                    transitions.append(
                        {
                            "k_index": int(ki),
                            "initial_band": ni,
                            "final_band": mi,
                            "e_initial_eV": float(ek[ni]),
                            "e_final_eV": float(ek[mi]),
                            "transition_eV": float(de_act[t_i]),
                            "occupation_diff": float(df_act[t_i]),
                            "oscillator_strength": strength,
                            "f_osc_weight": float(weights_act[t_i]),
                        }
                    )

        if include_intraband:
            # Gauge-invariant Drude intraband Lorentzian response summed over full degenerate multiplets
            # Tr(P_g (e_hat . v) P_g (e_hat . v)) = sum_{a in g, b in g} |<a | e_hat . v | b>|^2
            w_fs = _minus_df_de(ek, fermi_eV, temperature_K, broadening_eV)
            drude_weight = 0.0
            for g in groups_k:
                g_idx = list(g)
                w_g = float(np.mean(w_fs[g_idx]))
                osc_g_trace = float(np.sum(osc_k[np.ix_(g_idx, g_idx)]))
                drude_weight += w_g * osc_g_trace
            if drude_weight > 0.0:
                lorentz = (broadening_eV / math.pi) / (omega**2 + broadening_eV**2)
                sigma_intra += wk[ki] * prefactor * drude_weight * lorentz

    sigma_total = sigma_inter + sigma_intra
    alpha_cm1 = (ALPHA_FROM_SIGMA_CM1 / float(refractive_index)) * sigma_total

    # Sort dipole-allowed transition table by ascending transition energy, then strength desc
    transitions.sort(key=lambda row: (row["transition_eV"], -row["oscillator_strength"]))

    # Gauge-invariant multiplet-summed oscillator strength table across degenerate Kramers/valley groups
    multiplet_transitions: List[Dict[str, Any]] = []
    for ki in range(n_k):
        ek = e_arr[ki]
        fk = _fermi_dirac(ek, fermi_eV, temperature_K)
        osc_k = osc[ki]
        groups = group_degenerate_multiplets(ek, tol_eV=deg_tol)
        g_E = [float(np.mean(ek[list(g)])) for g in groups]
        g_f = [float(np.mean(fk[list(g)])) for g in groups]
        for ia, ga in enumerate(groups):
            for ib, gb in enumerate(groups):
                dE_g = g_E[ib] - g_E[ia]
                df_g = g_f[ia] - g_f[ib]
                if dE_g > max(1e-12, deg_tol) and df_g > 1e-12:
                    s_sum = float(np.sum(osc_k[np.ix_(list(ga), list(gb))]))
                    if s_sum >= transition_threshold:
                        multiplet_transitions.append(
                            {
                                "k_index": int(ki),
                                "initial_multiplet": tuple(int(x) for x in ga),
                                "final_multiplet": tuple(int(x) for x in gb),
                                "e_initial_eV": g_E[ia],
                                "e_final_eV": g_E[ib],
                                "transition_eV": dE_g,
                                "occupation_diff": df_g,
                                "summed_oscillator_strength": s_sum,
                                "f_osc_weight": float(df_g * s_sum / dE_g),
                            }
                        )
    multiplet_transitions.sort(
        key=lambda row: (row["transition_eV"], -row["summed_oscillator_strength"])
    )

    return {
        "photon_eV": omega,
        "sigma_re_S_m": sigma_total,
        "sigma_interband_S_m": sigma_inter,
        "sigma_intraband_S_m": sigma_intra,
        "alpha_cm1": alpha_cm1,
        "joint_dos_eV_inv": jdos,
        "oscillator_strength": osc[0] if single_k else osc,
        "dipole_matrix": dipole[0] if single_k else dipole,
        "transitions": transitions,
        "multiplet_transitions": multiplet_transitions,
        "polarization": e_hat,
    }


def compute_dos(
    energies: np.ndarray,
    energy_grid: np.ndarray,
    broadening_eV: float = 0.01,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute Gaussian-broadened electronic density of states (states / eV / unit cell).

    Parameters
    ----------
    energies : np.ndarray
        Eigenenergies in eV of shape ``(n_bands,)`` or ``(..., n_bands)``.
    energy_grid : np.ndarray
        1D array of energy points in eV.
    broadening_eV : float, default 0.01
        Gaussian standard deviation ``sigma`` in eV.
    weights : np.ndarray, optional
        Optional k-point weights matching ``energies.shape[:-1]`` (automatically
        normalized to sum to 1.0). Defaults to uniform weights.

    Returns
    -------
    np.ndarray
        1D array of DOS values on ``energy_grid`` such that
        ``integral DOS(E) dE == n_bands``.
    """
    if broadening_eV <= 0.0:
        raise ValueError(f"broadening_eV must be positive, got {broadening_eV}")

    e_arr = np.asarray(energies, dtype=np.float64)
    grid = np.asarray(energy_grid, dtype=np.float64)
    if grid.ndim != 1:
        raise ValueError(f"energy_grid must be 1D, got shape {grid.shape}")
    if e_arr.ndim == 0:
        raise ValueError("energies must be at least 1D.")

    if e_arr.ndim == 1:
        e_2d = e_arr[None, :]
        batch_shape: Tuple[int, ...] = ()
    else:
        batch_shape = e_arr.shape[:-1]
        e_2d = e_arr.reshape(-1, e_arr.shape[-1])

    n_k, n_bands = e_2d.shape
    if weights is None:
        w = np.full(n_k, 1.0 / n_k, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if batch_shape and w_arr.shape != batch_shape:
            raise ValueError(
                f"weights shape {w_arr.shape} must match energies batch shape {batch_shape}."
            )
        w = w_arr.reshape(-1)
        if w.size != n_k:
            raise ValueError(f"weights size {w.size} does not match n_k ({n_k}).")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError("weights must have a positive sum.")
        w = w / w_sum

    # Expand per-k weights across bands: total weight sums to n_bands
    flat_e = e_2d.reshape(-1)
    flat_w = np.repeat(w, n_bands)

    inv_sqrt_2pi_sigma = 1.0 / (math.sqrt(2.0 * math.pi) * broadening_eV)
    inv_2sigma2 = 0.5 / (broadening_eV * broadening_eV)

    dos = np.zeros_like(grid, dtype=np.float64)
    # Process in chunks to keep peak memory small even for very dense grids
    chunk = 1024
    for start in range(0, flat_e.size, chunk):
        e_c = flat_e[start : start + chunk, None]
        w_c = flat_w[start : start + chunk]
        diff = grid[None, :] - e_c
        dos += w_c @ np.exp(-(diff * diff) * inv_2sigma2)

    dos *= inv_sqrt_2pi_sigma
    return dos
