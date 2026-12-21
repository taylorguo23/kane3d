"""Exciton Coulomb binding, soft-confinement Auger metrics, thermal gap sweeps, and band unfolding.

Phase-2 physical observables for 3D 8-band Kane plane-wave nanostructures:
- ``compute_exciton_binding_coulomb``: exact 3D reciprocal-space direct Coulomb
  attraction integral with simple-cubic periodic Madelung finite-size correction.
- ``compute_auger_suppression_metrics``: Vaxenburg-Efros-Rodina soft-confinement
  high-k Fourier tail weight, envelope gradient smoothness norm, and relative
  Auger rate proxy ``C_A / C_{A,ref}``.
- ``compute_temperature_sweep_eg``: Hansen-Schmit-Casselman temperature-dependent
  ``Eg(T)`` sweep solving ``PlaneWaveKane8`` to track direct gap, ``Gamma6``
  inversion character, and thermal band-inversion crossover ``T_c``.
- ``compute_band_unfolding``: Popescu-Zunger / Ku-Berlijn-Lee spectral weight
  ``A(k + G, E)`` projected onto unfolded primitive wavevectors for ARPES comparison.

Conventions
-----------
- Lengths in nanometers (nm), energies in electron-volts (eV), wavevectors in ``nm^-1``.
- Default plane-wave eigenvector layout is ``"pw_major"`` (``g * n_orb + a``),
  matching ``kane3d.hamiltonians.kane8_pw.PlaneWaveKane8``; ``"band_major"`` is
  also supported.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import fft as sp_fft
from scipy import linalg

from kane3d.geometry.fields import CompositionField
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
from kane3d.materials.database import Kane8Material, hgte_bandgap_T
from kane3d.mechanics.elasticity import solve_3d_eshelby_strain
from kane3d.observables.optics import _broadened_delta, _reshape_multiband_pw

# Fundamental electrostatic constants (CODATA 2018 exact)
_E_CHARGE: float = 1.602176634e-19         # C
_EPS0_SI: float = 8.8541878128e-12         # F / m
# e^2 / (4 * pi * eps0) in eV * nm  (== 1.439964547842567 eV * nm)
COULOMB_E2_OVER_4PI_EPS0_EV_NM: float = (
    (_E_CHARGE / (4.0 * math.pi * _EPS0_SI)) * 1.0e9
)
# Simple-cubic Wigner / Madelung constant alpha_M (Leslie & Gillan 1985; Makov & Payne 1995)
MADELUNG_SIMPLE_CUBIC: float = 2.83729747948549
# Exact Brus (1984) 1S hard-wall sphere direct Coulomb integral coefficient
BRUS_COULOMB_PREFACTOR: float = 1.786

# Peer-reviewed high-frequency optical dielectric constants eps_inf for QD semiconductors
MATERIAL_EPS_INF: Dict[str, float] = {
    "HgTe": 15.2,    # Landolt-Bornstein; Allan & Delerue, PRB 86, 165437 (2012)
    "CdTe": 7.1,     # Adachi; Landolt-Bornstein (eps_inf = 7.1)
    "CdSe": 6.2,     # Adachi; Landolt-Bornstein (eps_inf = 6.2)
    "InAs": 12.3,    # Adachi; Landolt-Bornstein (eps_inf = 12.25)
    "PbS": 17.2,     # Landolt-Bornstein; Allan & Delerue, PRB 70, 245321 (2004)
    "PbSe": 22.9,    # Landolt-Bornstein; Allan & Delerue, PRB 70, 245321 (2004)
    "PbTe": 33.0,    # Landolt-Bornstein; Ravich; Buczko & Cywinski, PRB 86, 085205 (2012)
    "CsPbBr3": 4.8,  # Yang et al., Nat. Commun. 8, 15548 (2017); Nestoklon et al., Nano Lett. 23, 8218 (2023)
    "CsPbI3": 6.1,   # Yang et al., Nat. Commun. 8, 15548 (2017); Nestoklon et al., Nano Lett. 23, 8218 (2023)
    "CsPbCl3": 4.0,  # Yang et al., Nat. Commun. 8, 15548 (2017); Nestoklon et al., Nano Lett. 23, 8218 (2023)
}
_MATERIAL_EPS_INF_LOWER: Dict[str, float] = {k.lower(): v for k, v in MATERIAL_EPS_INF.items()}
_BRUS_POL_CACHE: Optional[Tuple[np.ndarray, np.ndarray]] = None


def _parse_a_nm_3vec(a_nm: Union[float, Sequence[float]]) -> np.ndarray:
    """Validate supercell lattice constant(s) in nm as a positive 3-vector."""
    if np.ndim(a_nm) == 0:
        val = float(a_nm)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"a_nm must be finite and positive, got {a_nm}.")
        return np.full(3, val, dtype=np.float64)
    arr = np.asarray(a_nm, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"a_nm must be positive finite numbers, got {a_nm}.")
    return arr


def _validate_n_vecs(n_vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(n_vecs, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        raise ValueError(f"n_vecs must have shape (n_pw, 3) with n_pw > 0, got {arr.shape}.")
    return arr


def _pw_state_to_real_density(
    psi: np.ndarray,
    n_vecs: np.ndarray,
    grid_shape: Tuple[int, int, int],
    *,
    layout: str = "pw_major",
) -> np.ndarray:
    """Reconstruct normalized 3D real-space probability density p(r) with sum_r p(r) == 1."""
    vec = np.asarray(psi, dtype=np.complex128)
    if vec.ndim == 1:
        vec = vec[:, None]
    elif vec.ndim == 2 and vec.shape[1] == 1:
        pass
    else:
        raise ValueError(
            f"Single eigenstate must have shape (n_orb * n_pw,) or (n_orb * n_pw, 1), got {vec.shape}."
        )

    n_pw = int(n_vecs.shape[0])
    # Shape: (n_orb, n_pw, 1) -> (n_orb, n_pw)
    coeffs = _reshape_multiband_pw(vec, n_pw=n_pw, n_orb=None, layout=layout)[:, :, 0]
    n_orb = coeffs.shape[0]
    nx, ny, nz = grid_shape

    ix = np.mod(n_vecs[:, 0], nx)
    iy = np.mod(n_vecs[:, 1], ny)
    iz = np.mod(n_vecs[:, 2], nz)

    k_buf = np.zeros((n_orb, nx, ny, nz), dtype=np.complex128)
    k_buf[:, ix, iy, iz] = coeffs
    psi_r = sp_fft.ifftn(k_buf, axes=(1, 2, 3))
    rho = np.sum(psi_r.real**2 + psi_r.imag**2, axis=0, dtype=np.float64)
    total = float(np.sum(rho))
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Wavefunction has zero or non-finite norm.")
    return rho / total


def compute_exciton_binding_coulomb(
    psi_e: np.ndarray,
    psi_h: np.ndarray,
    n_vecs: np.ndarray,
    a_nm: float,
    eps_eff: float = 15.2,
    *,
    layout: str = "pw_major",
    n_grid: Optional[Union[int, Tuple[int, int, int]]] = None,
) -> Dict[str, Any]:
    """Compute exact direct electron-hole Coulomb attraction integral with Madelung correction.

    Evaluates the periodic reciprocal-space direct Coulomb integral
    (omitting the neutralizing ``G = 0`` term):

        J_raw = (e^2 / (4 pi eps0 eps_eff V)) * sum_{G != 0} (4 pi / |G|^2) rho_e*(G) rho_h(G)

    from alias-free 3D FFT real-space densities ``|psi_e(r)|^2`` and ``|psi_h(r)|^2``,
    and adds the exact simple-cubic periodic Madelung finite-size correction:

        Delta_M = (alpha_M * e^2) / (4 pi eps0 eps_eff a),   alpha_M = 2.8372974795...

    so that ``binding_energy_eV = raw_coulomb_eV + madelung_correction_eV`` recovers
    the isolated-nanocrystal direct Coulomb integral to ``O((R/a)^3)``.

    Parameters
    ----------
    psi_e, psi_h : np.ndarray
        Single-particle electron and hole plane-wave eigenvectors of shape
        ``(n_orb * n_pw,)`` (or ``(n_orb * n_pw, 1)``).
    n_vecs : np.ndarray
        Integer plane-wave Miller indices of shape ``(n_pw, 3)``.
    a_nm : float
        Cubic supercell side length ``a`` in nm.
    eps_eff : float, default 15.2
        Effective static dielectric constant (15.2 is standard for HgTe/CdTe).
    layout : {"pw_major", "band_major"}, default "pw_major"
        Memory layout of the plane-wave eigenvectors.
    n_grid : int or tuple[int, int, int], optional
        3D FFT grid shape for real-space density reconstruction. If omitted,
        automatically selects an alias-free grid ``N_d >= 4 * max(|n_d|) + 1``
        (or 1 along inactive 1D axes).

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``"binding_energy_eV"``: total isolated direct Coulomb binding ``J_raw + Delta_M`` (eV)
        - ``"raw_coulomb_eV"``: periodic ``G != 0`` Coulomb integral ``J_raw`` (eV)
        - ``"madelung_correction_eV"``: simple-cubic Madelung correction ``Delta_M`` (eV)
        - ``"eps_eff"``: effective dielectric constant
        - ``"a_nm"``: cubic supercell lattice constant (nm)
        - ``"n_grid"``: 3-tuple of FFT dimensions used
        - ``"density_overlap_dimless"``: ``V * int rho_e(r) rho_h(r) d^3r``
    """
    n_arr = _validate_n_vecs(n_vecs)
    a_val = float(a_nm)
    if not math.isfinite(a_val) or a_val <= 0.0:
        raise ValueError(f"a_nm must be finite and positive, got {a_nm}.")
    eps = float(eps_eff)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps_eff must be finite and positive, got {eps_eff}.")

    max_n = np.max(np.abs(n_arr), axis=0)
    if n_grid is None:
        grid_shape = tuple(
            1 if int(m) == 0 else int(sp_fft.next_fast_len(max(8, 4 * int(m) + 1)))
            for m in max_n
        )
    elif isinstance(n_grid, (int, np.integer)):
        g_int = int(n_grid)
        grid_shape = (g_int, g_int, g_int)
    else:
        if len(n_grid) != 3:
            raise ValueError(f"n_grid must be an int or 3-tuple, got {n_grid}.")
        grid_shape = (int(n_grid[0]), int(n_grid[1]), int(n_grid[2]))

    for axis, (size, m_val) in enumerate(zip(grid_shape, max_n)):
        min_req = 1 if int(m_val) == 0 else (2 * int(m_val) + 1)
        if size < min_req:
            raise ValueError(
                f"FFT grid axis {axis} size {size} is smaller than minimum {min_req} for max|n|={int(m_val)}."
            )

    # Reconstruct alias-free normalized densities p_e(r), p_h(r) (sum_r p = 1)
    p_e = _pw_state_to_real_density(psi_e, n_arr, grid_shape, layout=layout)
    p_h = _pw_state_to_real_density(psi_h, n_arr, grid_shape, layout=layout)

    # Fourier densities rho(G) = sum_r p(r) exp(-i G.r), normalized with rho(0) == 1
    rho_e_G = sp_fft.fftn(p_e)
    rho_h_G = sp_fft.fftn(p_h)

    nx, ny, nz = grid_shape
    gx = (2.0 * math.pi / a_val) * (sp_fft.fftfreq(nx) * nx)
    gy = (2.0 * math.pi / a_val) * (sp_fft.fftfreq(ny) * ny)
    gz = (2.0 * math.pi / a_val) * (sp_fft.fftfreq(nz) * nz)
    g2 = (
        gx[:, None, None] ** 2
        + gy[None, :, None] ** 2
        + gz[None, None, :] ** 2
    )

    kernel = np.zeros_like(g2, dtype=np.float64)
    nonzero = g2 > 0.0
    kernel[nonzero] = (4.0 * math.pi) / g2[nonzero]

    vol_nm3 = a_val**3
    coulomb_pref = COULOMB_E2_OVER_4PI_EPS0_EV_NM / eps
    raw_sum = float(np.real(np.sum(kernel * np.conj(rho_e_G) * rho_h_G)))
    raw_coulomb_eV = (coulomb_pref / vol_nm3) * raw_sum
    madelung_eV = coulomb_pref * MADELUNG_SIMPLE_CUBIC / a_val
    binding_eV = raw_coulomb_eV + madelung_eV

    n_tot = float(nx * ny * nz)
    overlap_dimless = float(n_tot * np.sum(p_e * p_h))

    return {
        "binding_energy_eV": float(binding_eV),
        "raw_coulomb_eV": float(raw_coulomb_eV),
        "madelung_correction_eV": float(madelung_eV),
        "eps_eff": eps,
        "a_nm": a_val,
        "n_grid": grid_shape,
        "density_overlap_dimless": overlap_dimless,
    }


def compute_auger_suppression_metrics(
    eigvecs: np.ndarray,
    n_vecs: np.ndarray,
    a_nm: Union[float, Sequence[float]],
    band_indices: Optional[Sequence[int]] = None,
    k_cutoff_nm_inv: float = 1.5,
    *,
    k_frac: Sequence[float] = (0.0, 0.0, 0.0),
    layout: str = "pw_major",
    ref_tail_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute Vaxenburg-Efros-Rodina soft-confinement Auger suppression metrics.

    For each selected eigenstate ``b`` in ``band_indices``, computes:
    - Momentum-space high-k tail weight:
          ``T_b(k > k_c) = sum_{|k + G| > k_c} |psi_tilde_b(G)|^2``
    - Envelope smoothness gradient norm (exact Parseval kinetic roughness):
          ``||grad psi_b||_2^2 = sum_G |k + G|^2 |psi_tilde_b(G)|^2`` (in ``nm^-2``)
    - Relative Auger rate proxy ``C_A / C_{A,ref}`` referenced either to an
      explicit ``ref_tail_weight`` or to the canonical sharp step-index box
      envelope projected on the identical ``(n_vecs, a_nm)`` plane-wave basis.

    Parameters
    ----------
    eigvecs : np.ndarray
        Plane-wave eigenvectors of shape ``(n_orb * n_pw, n_bands)`` (or 1D single state).
    n_vecs : np.ndarray
        Integer Miller indices of shape ``(n_pw, 3)``.
    a_nm : float or sequence of 3 floats
        Supercell lattice constant(s) in nm.
    band_indices : sequence of int, optional
        Band indices to evaluate. Defaults to all bands in ``eigvecs``.
    k_cutoff_nm_inv : float, default 1.5
        High-momentum threshold ``k_c`` in ``nm^-1``.
    k_frac : sequence of 3 floats, default (0, 0, 0)
        Fractional Bloch wavevector of ``eigvecs``.
    layout : {"pw_major", "band_major"}, default "pw_major"
        Plane-wave eigenvector memory layout.
    ref_tail_weight : float, optional
        Optional reference high-k tail weight ``T_ref`` (e.g. from a sharp-step QD)
        used to compute ``relative_auger_rate = T / T_ref``. If None, uses the
        normalized sharp step-index cubic box envelope on ``(n_vecs, a_nm)``.

    Returns
    -------
    dict[str, Any]
        Dictionary with per-band and mean ``high_k_tail``, ``grad_norm_sq``,
        ``rms_k_nm_inv``, ``relative_auger_rate``, ``relative_auger_rate_per_band``,
        ``suppression_factor``, ``ref_tail_weight``, ``k_cutoff_nm_inv``,
        and ``band_indices``.
    """
    n_arr = _validate_n_vecs(n_vecs)
    a_vec = _parse_a_nm_3vec(a_nm)
    kc = float(k_cutoff_nm_inv)
    if not math.isfinite(kc) or kc < 0.0:
        raise ValueError(f"k_cutoff_nm_inv must be finite and >= 0, got {k_cutoff_nm_inv}.")

    kf = np.asarray(k_frac, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(kf)):
        raise ValueError(f"k_frac must be a finite 3-vector, got {k_frac}.")

    arr = np.asarray(eigvecs, dtype=np.complex128)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"eigvecs must be 1D or 2D (n_dim, n_bands), got shape {arr.shape}.")

    n_pw = int(n_arr.shape[0])
    n_bands = int(arr.shape[1])
    if band_indices is None:
        sel = np.arange(n_bands, dtype=np.int64)
    else:
        sel = np.asarray(band_indices, dtype=np.int64).reshape(-1)
        if sel.size == 0:
            raise ValueError("band_indices must be non-empty.")
        if np.any(sel < 0) or np.any(sel >= n_bands):
            raise ValueError(
                f"band_indices contains out-of-range index for n_bands={n_bands}: {sel.tolist()}"
            )

    psi = _reshape_multiband_pw(arr[:, sel], n_pw=n_pw, n_orb=None, layout=layout)
    # Sum orbital probability over n_orb -> (n_pw, n_sel)
    pw_prob = np.sum(np.abs(psi) ** 2, axis=0, dtype=np.float64)
    norms = np.sum(pw_prob, axis=0, keepdims=True)
    pw_prob = pw_prob / np.where(norms > 0.0, norms, 1.0)

    q_vecs = (2.0 * math.pi / a_vec[None, :]) * (n_arr.astype(np.float64) + kf[None, :])
    q_sq = np.sum(q_vecs**2, axis=1)
    q_norm = np.sqrt(q_sq)

    high_k_mask = q_norm > kc
    high_k_tail = np.sum(pw_prob[high_k_mask, :], axis=0, dtype=np.float64)
    grad_norm_sq = np.sum(q_sq[:, None] * pw_prob, axis=0, dtype=np.float64)
    rms_k = np.sqrt(np.maximum(grad_norm_sq, 0.0))

    # Determine reference tail weight T_ref
    if ref_tail_weight is not None:
        t_ref = float(ref_tail_weight)
        if not math.isfinite(t_ref) or t_ref <= 0.0:
            raise ValueError(f"ref_tail_weight must be finite and positive, got {ref_tail_weight}.")
    else:
        # Canonical sharp step-index box indicator of side a/2 projected onto n_vecs
        c_ref = (
            np.sinc(0.5 * n_arr[:, 0])
            * np.sinc(0.5 * n_arr[:, 1])
            * np.sinc(0.5 * n_arr[:, 2])
        )
        p_ref = c_ref**2
        p_ref_sum = float(np.sum(p_ref))
        p_ref = p_ref / (p_ref_sum if p_ref_sum > 0.0 else 1.0)
        t_ref = float(np.sum(p_ref[high_k_mask]))

    if t_ref > 0.0:
        rel_rate_per_band = high_k_tail / t_ref
    else:
        rel_rate_per_band = np.zeros_like(high_k_tail)

    mean_tail = float(np.mean(high_k_tail))
    mean_grad_sq = float(np.mean(grad_norm_sq))
    mean_rel_rate = float(np.mean(rel_rate_per_band))
    suppression = float(1.0 / mean_rel_rate) if mean_rel_rate > 0.0 else float("inf")

    return {
        "high_k_tail": high_k_tail,
        "high_k_tail_mean": mean_tail,
        "grad_norm_sq": grad_norm_sq,
        "grad_norm_sq_mean": mean_grad_sq,
        "rms_k_nm_inv": rms_k,
        "relative_auger_rate": mean_rel_rate,
        "relative_auger_rate_per_band": rel_rate_per_band,
        "suppression_factor": suppression,
        "ref_tail_weight": t_ref,
        "k_cutoff_nm_inv": kc,
        "band_indices": sel,
    }


def compute_temperature_sweep_eg(
    comp_field: CompositionField,
    core_mat: Kane8Material,
    wall_mat: Kane8Material,
    temperatures_K: Sequence[float],
    M: int = 3,
    ordering: str = "burt_foreman",
    include_strain: bool = True,
    *,
    strain_mode: str = "eshelby_3d",
    include_bia: bool = False,
    x_core: float = 0.0,
    x_wall: float = 1.0,
    window_half_bands: int = 12,
) -> Dict[str, Any]:
    """Sweep temperature using Hansen-Schmit-Casselman ``Eg(T)`` shifts in ``PlaneWaveKane8``.

    Applies the Hansen-Schmit-Casselman (J. Appl. Phys. 53, 7099, 1982) thermal
    bandgap shift relative to each material's reference temperature:

        Delta_Eg(x, T) = Eg_HSC(x, T) - Eg_HSC(x, T0) = 5.35e-4 * (T - T0) * (1 - 2x)  [eV]

    to both ``core_mat`` (default HgTe, ``x_core=0``) and ``wall_mat`` (default CdTe,
    ``x_wall=1``), solves ``PlaneWaveKane8`` at ``Gamma = (0, 0, 0)`` for each
    temperature, and tracks:
    - Direct gap ``Eg(Gamma, T) = E_CBM - E_VBM`` at charge neutrality (exact band
      index ``6 * N_pw`` separating the ``6 * N_pw`` valence manifold from the
      ``2 * N_pw`` conduction manifold).
    - ``Gamma6`` / ``Gamma8`` band-edge character and signed topological gap
      ``E(E1) - E(H1)`` (negative in the inverted regime, positive in the normal regime).
    - Linearly interpolated thermal band-inversion crossover temperature ``T_c`` (K).

    Parameters
    ----------
    comp_field : CompositionField
        3D (or 1D QW) heterostructure composition field.
    core_mat, wall_mat : Kane8Material
        Endpoint 8-band Kane material cards (e.g., ``HGTE_NOVIK_2005``, ``CDTE_NOVIK_2005``).
    temperatures_K : sequence of float
        Temperatures in Kelvin to sweep (e.g. ``np.linspace(4.0, 300.0, 10)``).
    M : int, default 3
        Plane-wave spherical cutoff.
    ordering : {"burt_foreman", "symmetric"}, default "burt_foreman"
        Kane operator ordering.
    include_strain : bool, default True
        Whether to include Pikus-Bir strain coupling (strain field is cached across T).
    strain_mode : str, default "eshelby_3d"
        Strain mode passed to ``solve_3d_eshelby_strain`` when ``include_strain=True``.
    include_bia : bool, default False
        Whether to include zincblende Dresselhaus BIA.
    x_core, x_wall : float, default 0.0, 1.0
        Cd alloy fractions for HSC ``dEg/dT`` applied to ``core_mat`` and ``wall_mat``.
    window_half_bands : int, default 12
        Number of bands extracted on each side of charge neutrality ``6 * N_pw``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing arrays over ``temperatures_K``:
        ``"temperatures_K"``, ``"eg_gamma_eV"``, ``"signed_gap_eV"``,
        ``"cbm_eV"``, ``"vbm_eV"``, ``"cbm_gamma6_weight"``, ``"vbm_gamma6_weight"``,
        ``"cbm_gamma8_weight"``, ``"vbm_gamma8_weight"``, ``"is_inverted"``,
        ``"crossover_T_K"``, ``"core_eg_T_eV"``, and ``"wall_eg_T_eV"``.
    """
    temps = np.asarray(temperatures_K, dtype=np.float64).reshape(-1)
    if temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps < 0.0):
        raise ValueError(f"temperatures_K must be non-empty finite non-negative numbers, got {temperatures_K}.")

    t0_core = 0.0 if core_mat.temperature_K is None else float(core_mat.temperature_K)
    t0_wall = 0.0 if wall_mat.temperature_K is None else float(wall_mat.temperature_K)

    # Precompute T-independent elastic strain field once
    cached_strain = None
    if include_strain and str(strain_mode).strip().lower() != "none":
        cached_strain = solve_3d_eshelby_strain(
            comp_field.field_x,
            comp_field.a_nm,
            core_mat,
            wall_mat,
            mode=strain_mode,
        )

    n_t = temps.size
    eg_gamma = np.zeros(n_t, dtype=np.float64)
    signed_gap = np.zeros(n_t, dtype=np.float64)
    cbm_eV = np.zeros(n_t, dtype=np.float64)
    vbm_eV = np.zeros(n_t, dtype=np.float64)
    cbm_g6 = np.zeros(n_t, dtype=np.float64)
    vbm_g6 = np.zeros(n_t, dtype=np.float64)
    cbm_g8 = np.zeros(n_t, dtype=np.float64)
    vbm_g8 = np.zeros(n_t, dtype=np.float64)
    is_inverted = np.zeros(n_t, dtype=bool)
    core_eg_T = np.zeros(n_t, dtype=np.float64)
    wall_eg_T = np.zeros(n_t, dtype=np.float64)

    for idx_t, T in enumerate(temps):
        d_eg_c = hgte_bandgap_T(float(T), x_core) - hgte_bandgap_T(t0_core, x_core)
        d_eg_w = hgte_bandgap_T(float(T), x_wall) - hgte_bandgap_T(t0_wall, x_wall)
        mat_c = replace(core_mat, eg_eV=float(core_mat.eg_eV + d_eg_c), temperature_K=float(T))
        mat_w = replace(wall_mat, eg_eV=float(wall_mat.eg_eV + d_eg_w), temperature_K=float(T))
        core_eg_T[idx_t] = mat_c.eg_eV
        wall_eg_T[idx_t] = mat_w.eg_eV

        model = PlaneWaveKane8(
            comp_field,
            mat_c,
            mat_w,
            M=M,
            ordering=ordering,
            include_strain=include_strain,
            strain_mode=strain_mode,
            strain_field=cached_strain,
            include_bia=include_bia,
        )
        H = model.build_matrix((0.0, 0.0, 0.0))
        n_occ = 6 * model.n_pw
        lo = max(0, n_occ - int(window_half_bands))
        hi = min(model.dim - 1, n_occ + int(window_half_bands) - 1)
        evals, evecs = linalg.eigh(H, driver="evr", subset_by_index=[lo, hi], check_finite=False)

        vbm_pos = (n_occ - 1) - lo
        cbm_pos = n_occ - lo
        w = model.orbital_weights(evecs)

        vbm_eV[idx_t] = float(evals[vbm_pos])
        cbm_eV[idx_t] = float(evals[cbm_pos])
        eg_gamma[idx_t] = float(evals[cbm_pos] - evals[vbm_pos])

        # Average over Kramers doublet at VBM and CBM
        vbm_pair = slice(max(0, vbm_pos - 1), vbm_pos + 1)
        cbm_pair = slice(cbm_pos, min(len(evals), cbm_pos + 2))
        vg6 = float(np.mean(w["g6"][vbm_pair]))
        cg6 = float(np.mean(w["g6"][cbm_pair]))
        vg8 = float(np.mean(w["g8"][vbm_pair]))
        cg8 = float(np.mean(w["g8"][cbm_pair]))

        vbm_g6[idx_t] = vg6
        cbm_g6[idx_t] = cg6
        vbm_g8[idx_t] = vg8
        cbm_g8[idx_t] = cg8

        # Identify E1 (strongest Gamma6-like state in window) and H1 (top Gamma8-like state)
        g6_arr = w["g6"]
        g8_arr = w["g8"]
        e1_idx = int(np.argmax(g6_arr))
        e_e1 = float(evals[e1_idx])

        # In inverted regime CBM is Gamma8-dominant (H1 sits at CBM); in normal regime VBM is H1
        g8_dom = np.flatnonzero(g8_arr >= 0.5)
        if cg8 > cg6:
            # Inverted: CBM is H1 (Gamma8-like), E1 sits below charge neutrality
            is_inverted[idx_t] = True
            e_h1 = float(evals[cbm_pos])
            # Prefer highest-g6 state at or below VBM if multiple candidates exist
            occ_g6 = g6_arr[: vbm_pos + 1]
            if occ_g6.size > 0 and float(np.max(occ_g6)) > 0.25:
                e_e1 = float(evals[int(np.argmax(occ_g6))])
            signed_gap[idx_t] = e_e1 - e_h1
        else:
            # Normal: CBM is E1 (Gamma6-like), VBM is H1 (Gamma8-like)
            is_inverted[idx_t] = False
            e_h1 = float(evals[g8_dom[g8_dom <= vbm_pos][-1]]) if np.any(g8_dom <= vbm_pos) else float(evals[vbm_pos])
            signed_gap[idx_t] = float(evals[cbm_pos]) - e_h1

    # Linearly interpolate thermal band-inversion crossover temperature T_c
    crossover_T_K: Optional[float] = None
    for i in range(n_t - 1):
        s0, s1 = float(signed_gap[i]), float(signed_gap[i + 1])
        if s0 == 0.0:
            crossover_T_K = float(temps[i])
            break
        if (s0 < 0.0 and s1 > 0.0) or (s0 > 0.0 and s1 < 0.0):
            frac = -s0 / (s1 - s0)
            crossover_T_K = float(temps[i] + frac * (temps[i + 1] - temps[i]))
            break

    return {
        "temperatures_K": temps,
        "eg_gamma_eV": eg_gamma,
        "signed_gap_eV": signed_gap,
        "cbm_eV": cbm_eV,
        "vbm_eV": vbm_eV,
        "cbm_gamma6_weight": cbm_g6,
        "vbm_gamma6_weight": vbm_g6,
        "cbm_gamma8_weight": cbm_g8,
        "vbm_gamma8_weight": vbm_g8,
        "is_inverted": is_inverted,
        "crossover_T_K": crossover_T_K,
        "core_eg_T_eV": core_eg_T,
        "wall_eg_T_eV": wall_eg_T,
    }


def compute_band_unfolding(
    eigvecs: np.ndarray,
    energies: np.ndarray,
    n_vecs: np.ndarray,
    k_frac: Sequence[float] | np.ndarray,
    energy_grid: np.ndarray,
    broadening_eV: float = 0.015,
    *,
    layout: str = "pw_major",
    lineshape: str = "gaussian",
    a_nm: Optional[Union[float, Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Compute Popescu-Zunger / Ku-Berlijn-Lee unfolded Bloch spectral function ``A(k + G, E)``.

    For each supercell eigenstate ``|Psi_{n, K}>`` with plane-wave expansion
    coefficients ``c_{a, G}^{(n)}(K)``, the exact Bloch unfolding weight onto the
    unfolded primitive wavevector ``k = K + G`` is:

        P_n(K + G) = sum_a |c_{a, G}^{(n)}(K)|^2,   sum_G P_n(K + G) = 1

    and the ARPES-comparable unfolded spectral function is:

        A(K + G, E) = sum_n P_n(K + G) * delta_eta(E - E_n(K)).

    Supports both single-k inputs (``eigvecs`` shape ``(n_dim, n_bands)``,
    ``energies`` shape ``(n_bands,)``, ``k_frac`` shape ``(3,)``) and multi-k
    paths/grids (``eigvecs`` shape ``(n_k, n_dim, n_bands)``, ``energies`` shape
    ``(n_k, n_bands)``, ``k_frac`` shape ``(n_k, 3)``).

    Parameters
    ----------
    eigvecs : np.ndarray
        Plane-wave eigenvectors, shape ``(n_orb * n_pw, n_bands)`` or
        ``(n_k, n_orb * n_pw, n_bands)``.
    energies : np.ndarray
        Eigenenergies in eV, shape ``(n_bands,)`` or ``(n_k, n_bands)``.
    n_vecs : np.ndarray
        Integer Miller indices of shape ``(n_pw, 3)``.
    k_frac : array_like
        Supercell fractional wavevector(s), shape ``(3,)`` or ``(n_k, 3)``.
    energy_grid : np.ndarray
        1D energy sampling grid in eV, shape ``(n_E,)``.
    broadening_eV : float, default 0.015
        Spectral broadening width in eV.
    layout : {"pw_major", "band_major"}, default "pw_major"
        Plane-wave eigenvector layout.
    lineshape : {"gaussian", "lorentzian"}, default "gaussian"
        Broadening kernel approximating ``delta(E - E_n)``.
    a_nm : float or sequence of 3 floats, optional
        If provided, also returns ``"unfolded_k_nm_inv"`` in ``nm^-1``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``"unfolded_k_frac"``: ``(n_pw, 3)`` or ``(n_k, n_pw, 3)``
        - ``"weights"``: ``(n_pw, n_bands)`` or ``(n_k, n_pw, n_bands)``
        - ``"spectral_function"``: ``(n_pw, n_E)`` or ``(n_k, n_pw, n_E)`` (in ``eV^-1``)
        - ``"energy_grid"``: ``(n_E,)``
        - ``"unfolded_k_nm_inv"``: present when ``a_nm`` is supplied.
    """
    if broadening_eV <= 0.0 or not math.isfinite(float(broadening_eV)):
        raise ValueError(f"broadening_eV must be positive and finite, got {broadening_eV}.")

    n_arr = _validate_n_vecs(n_vecs)
    n_pw = int(n_arr.shape[0])

    e_grid = np.asarray(energy_grid, dtype=np.float64)
    if e_grid.ndim != 1 or e_grid.size == 0:
        raise ValueError(f"energy_grid must be a non-empty 1D array, got shape {e_grid.shape}.")

    e_arr = np.asarray(energies, dtype=np.float64)
    v_arr = np.asarray(eigvecs, dtype=np.complex128)
    kf_arr = np.asarray(k_frac, dtype=np.float64)

    single_k = e_arr.ndim == 1
    if single_k:
        if v_arr.ndim != 2:
            raise ValueError(f"For 1D energies {e_arr.shape}, eigvecs must be 2D, got {v_arr.shape}.")
        if kf_arr.shape != (3,):
            raise ValueError(f"For single k, k_frac must have shape (3,), got {kf_arr.shape}.")
        e_arr = e_arr[None, :]
        v_arr = v_arr[None, :, :]
        kf_arr = kf_arr[None, :]
    elif e_arr.ndim == 2:
        if v_arr.ndim != 3 or v_arr.shape[0] != e_arr.shape[0]:
            raise ValueError(f"eigvecs shape {v_arr.shape} incompatible with energies {e_arr.shape}.")
        if kf_arr.shape != (e_arr.shape[0], 3):
            raise ValueError(f"k_frac shape {kf_arr.shape} must be ({e_arr.shape[0]}, 3).")
    else:
        raise ValueError(f"energies must be 1D or 2D, got shape {e_arr.shape}.")

    n_k, n_bands = e_arr.shape
    if v_arr.shape[2] != n_bands:
        raise ValueError(f"eigvecs band count {v_arr.shape[2]} != energies band count {n_bands}.")

    # Reshape to (n_k, n_orb, n_pw, n_bands) and sum over orbital channels -> (n_k, n_pw, n_bands)
    psi = _reshape_multiband_pw(v_arr, n_pw=n_pw, n_orb=None, layout=layout)
    weights = np.sum(np.abs(psi) ** 2, axis=1, dtype=np.float64)
    # Normalize each state cleanly to enforce exact sum_G P_n(K+G) == 1
    w_norm = np.sum(weights, axis=1, keepdims=True)
    weights = weights / np.where(w_norm > 0.0, w_norm, 1.0)

    unfolded_k_frac = kf_arr[:, None, :] + n_arr[None, :, :].astype(np.float64)

    n_e = e_grid.size
    spec = np.zeros((n_k, n_pw, n_e), dtype=np.float64)
    for ki in range(n_k):
        # kernels shape: (n_bands, n_E)
        kernels = _broadened_delta(
            e_grid[None, :] - e_arr[ki, :, None],
            broadening_eV=float(broadening_eV),
            lineshape=lineshape,
        )
        # (n_pw, n_bands) @ (n_bands, n_E) -> (n_pw, n_E)
        spec[ki] = weights[ki] @ kernels

    out: Dict[str, Any] = {
        "unfolded_k_frac": unfolded_k_frac[0] if single_k else unfolded_k_frac,
        "weights": weights[0] if single_k else weights,
        "spectral_function": spec[0] if single_k else spec,
        "energy_grid": e_grid,
    }
    if a_nm is not None:
        a_vec = _parse_a_nm_3vec(a_nm)
        k_cart = unfolded_k_frac * (2.0 * math.pi / a_vec[None, None, :])
        out["unfolded_k_nm_inv"] = k_cart[0] if single_k else k_cart
    return out


def _brus_polarization_moments(n_max: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(n_arr, moments)`` for ``overline{u^{2n}} = 2 int_0^1 u^{2n} sin^2(pi u) du``."""
    global _BRUS_POL_CACHE
    if _BRUS_POL_CACHE is not None and _BRUS_POL_CACHE[0].size == n_max:
        return _BRUS_POL_CACHE
    # Map 96-point Gauss-Legendre nodes from [-1, 1] -> [0, 1] for <1e-15 accuracy up to n=200
    gl_x, gl_w = np.polynomial.legendre.leggauss(96)
    u = 0.5 * (gl_x + 1.0)
    w = 0.5 * gl_w * (2.0 * np.sin(math.pi * u) ** 2)
    n_arr = np.arange(1, int(n_max) + 1, dtype=np.float64)
    u2 = u * u
    # u^(2n) matrix of shape (n_max, n_nodes)
    pows = np.power(u2[None, :], n_arr[:, None])
    moments = pows @ w
    _BRUS_POL_CACHE = (n_arr, moments)
    return n_arr, moments


def compute_brus_exciton_correction(
    diameter_nm: float,
    eps_inf: Union[float, str],
    *,
    eps_env: float = 2.0,
    include_dielectric_polarization: bool = False,
) -> Dict[str, Any]:
    """Compute the Brus (1984) spherical quantum-dot exciton Coulomb & dielectric correction.

    Evaluates the standard Brus (J. Chem. Phys. 80, 4403, 1984) direct
    electron-hole Coulomb attraction for spherical hard-wall ``1S_e``/``1S_h``
    envelope functions of radius ``R = diameter_nm / 2``:

    .. math::

        E_{\\text{Coul}} = 1.786 \\, \\frac{e^2}{4 \\pi \\varepsilon_0 \\varepsilon_\\infty R}

    and optionally the Brus (1984) / Franceschetti-Zunger dielectric-mismatch
    multipole polarization self-energy (where the ``n = 0`` monopole self-energies
    cancel the ``n = 0`` e-h image attraction identically for a neutral exciton,
    leaving the ``n >= 1`` multipole sum):

    .. math::

        E_{\\text{pol}} = \\frac{e^2}{4 \\pi \\varepsilon_0 \\varepsilon_\\infty R}
        \\sum_{n=1}^{\\infty} \\frac{(\\varepsilon_r - 1)(n + 1)}{\\varepsilon_r n + n + 1}
        \\, \\overline{(r/R)^{2n}}, \\qquad
        \\varepsilon_r = \\frac{\\varepsilon_\\infty}{\\varepsilon_{\\text{env}}}.

    The resulting net excitonic shift relative to the single-particle gap is
    ``net_shift_eV = polarization_self_energy_eV - coulomb_binding_eV`` so that
    ``E_opt = E_g^{sp} + net_shift_eV``.

    Parameters
    ----------
    diameter_nm : float
        Nanocrystal diameter in nanometers (``> 0``).
    eps_inf : float or str
        High-frequency optical dielectric constant ``eps_inf`` (``> 0``), or a
        material name in ``MATERIAL_EPS_INF`` (e.g. ``"HgTe"``, ``"PbTe"``,
        ``"CdSe"``, ``"CsPbBr3"``).
    eps_env : float, default 2.0
        Dielectric constant of the surrounding ligand/solvent matrix (``> 0``).
    include_dielectric_polarization : bool, default False
        If True, include the Brus (1984) / Franceschetti-Zunger dielectric
        mismatch polarization self-energy ``polarization_self_energy_eV``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``coulomb_binding_eV`` (and alias ``coulomb_eV``),
        ``polarization_self_energy_eV``, ``net_shift_eV``, ``diameter_nm``,
        ``radius_nm``, ``eps_inf``, ``eps_env``, and
        ``include_dielectric_polarization``.
    """
    d_nm = float(diameter_nm)
    if not math.isfinite(d_nm) or d_nm <= 0.0:
        raise ValueError(f"diameter_nm must be finite and > 0, got {diameter_nm!r}.")

    if isinstance(eps_inf, str):
        key = eps_inf.strip().lower()
        if key not in _MATERIAL_EPS_INF_LOWER:
            raise ValueError(
                f"Unknown material {eps_inf!r} for eps_inf lookup. "
                f"Known materials: {sorted(MATERIAL_EPS_INF)}."
            )
        eps_val = float(_MATERIAL_EPS_INF_LOWER[key])
    else:
        eps_val = float(eps_inf)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise ValueError(f"eps_inf must be finite and > 0, got {eps_inf!r}.")

    env_val = float(eps_env)
    if not math.isfinite(env_val) or env_val <= 0.0:
        raise ValueError(f"eps_env must be finite and > 0, got {eps_env!r}.")

    r_nm = 0.5 * d_nm
    e2_over_eps_r = COULOMB_E2_OVER_4PI_EPS0_EV_NM / (eps_val * r_nm)
    coulomb_binding_eV = BRUS_COULOMB_PREFACTOR * e2_over_eps_r

    if include_dielectric_polarization:
        eps_r = eps_val / env_val
        if abs(eps_r - 1.0) <= 1e-15:
            pol_self_energy_eV = 0.0
        else:
            n_arr, moments = _brus_polarization_moments(200)
            alpha_n = (eps_r - 1.0) * (n_arr + 1.0) / (eps_r * n_arr + n_arr + 1.0)
            s_pol = float(np.dot(alpha_n, moments))
            pol_self_energy_eV = e2_over_eps_r * s_pol
    else:
        pol_self_energy_eV = 0.0

    net_shift_eV = pol_self_energy_eV - coulomb_binding_eV
    return {
        "coulomb_binding_eV": float(coulomb_binding_eV),
        "coulomb_eV": float(coulomb_binding_eV),
        "polarization_self_energy_eV": float(pol_self_energy_eV),
        "net_shift_eV": float(net_shift_eV),
        "diameter_nm": float(d_nm),
        "radius_nm": float(r_nm),
        "eps_inf": float(eps_val),
        "eps_env": float(env_val),
        "include_dielectric_polarization": bool(include_dielectric_polarization),
    }


__all__ = [
    "COULOMB_E2_OVER_4PI_EPS0_EV_NM",
    "MADELUNG_SIMPLE_CUBIC",
    "BRUS_COULOMB_PREFACTOR",
    "MATERIAL_EPS_INF",
    "compute_exciton_binding_coulomb",
    "compute_brus_exciton_correction",
    "compute_auger_suppression_metrics",
    "compute_temperature_sweep_eg",
    "compute_band_unfolding",
]
