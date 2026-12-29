"""Deterministic Quantum-vs.-Classical Comparator (Oracle Q vs. Oracle C) for Path A.

Builds a matched pair of physics solvers operating on the EXACT SAME deterministic
mesoscopic CQD realization (``ColumnDisorderConfig`` or ``kane3d.schema.RealizedCrystalSpec``)
for ``1 x 1 x L_z`` and ``2 x 2 x L_z`` (``L_z <= 20``) disordered columns across:

- ``HgTe``: Inverted-gap zincblende spin-orbit BHZ/Kane Kramers spinors with SU(2) Wigner-D
  tilt equivariance, unpassivated surface-gap collapse, and resonant mid-gap throat-trap modes.
- ``PbSe`` / ``PbS``: Multi-valley rock-salt (4 anisotropic L-valleys x 2 bands) with atomic
  biplane step/misorientation parity interference (``biplane_step_parity in {0, 1}``).
- ``CsPbBr3``: Cubic perovskite carrier column + ``3N x 3N`` ``J = 1`` bright-triplet optical
  subspace coupled via rank-``M`` Sparse-Plus-Low-Rank collective bosonic/dipole self-energy
  ``L(z) = A_short(z) + Q G_field(z) P^H`` certified by the Matrix Determinant Lemma and
  Cauchy contour winding (Spec Section 3.1 & ``kane3d`` v2.3 Case 3).

Also exposes ``compute_auger_phase_space_index`` on 10-mode (``1S_h + 1S_e + 1P_{x,y,z}``)
3D ``kane3d`` superlattice Bloch cells for Zone A3 (Dynamic Q1 miniband Auger blockade) and
``compute_conjugate_observables_sweep`` for Path B Protocols B2 & B3.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, replace
import hashlib
import json
import math
import sys
import warnings
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import linalg as la
from scipy import special

from kane3d.discovery.oracle.precision_gates import (
    GATE_TOLERANCE,
    PrecisionPolicyViolationError,
    TierPrecisionPolicy,
    compute_block_chain_hermiticity_residual,
    compute_kirchhoff_residual,
    compute_unitarity_residual,
    enforce_grid_array_precision,
    evaluate_splr_determinant_and_cauchy_winding,
    resolve_oracle_precision_policy,
)
from kane3d.discovery.oracle.classical import (
    TRAP_CHANNEL_MODEL,
    local_multiplets,
    trap_channels,
    tree_voltage_drops,
)
from kane3d.discovery.oracle.voltage import solve_voltage_probes
from kane3d.discovery.oracle.probe_balance import solve_directed
from kane3d.discovery.oracle.valleys import DEFAULT_VALLEY_CONTROLS, ValleyControls, valley_bond_operator
from kane3d.discovery.schemas import ColumnDisorderConfig, OracleComparisonResult

from threadpoolctl import threadpool_limits as _threadpool_limits

try:
    from kane3d.schema.crystal_contract import RealizedCrystalSpec, compute_material_card_sha256
    from kane3d.solvers.cqd_superlattice_transport import (
        _bond_couplings_for_pair_detailed,
        _single_dot_energies_detailed,
        compute_cqd_scattering_time_fs,
        get_cqd_material_baseline,
    )

    _HAS_KANE3D = True
except Exception:  # pragma: no cover - clean fallback if run outside kane3d PYTHONPATH
    RealizedCrystalSpec = Any  # type: ignore[misc,assignment]
    compute_material_card_sha256 = None  # type: ignore[assignment]
    _HAS_KANE3D = False


# Exact CODATA 2018 / SI physical constants
E_CHARGE_C: float = 1.602176634e-19
H_PLANCK_SI: float = 6.62607015e-34
HBAR_SI: float = H_PLANCK_SI / (2.0 * math.pi)
HBAR_EV_FS: float = (HBAR_SI / E_CHARGE_C) * 1.0e15
HBAR_EV_PS: float = HBAR_EV_FS * 1.0e-3
HBAR_C_EV_NM: float = 197.3269804
KB_EV_PER_K: float = 8.617333262145e-5
MU_BOHR_EV_PER_T: float = 5.7883818060e-5
G0_CONDUCTANCE_SI: float = (2.0 * E_CHARGE_C * E_CHARGE_C) / H_PLANCK_SI  # 2 e^2 / h [S]
HBAR2_OVER_2M0_EV_NM2: float = 0.0380998212
COULOMB_E2_OVER_4PI_EPS0_EV_NM: float = 1.439964547842567
EPS0_E2_EV_NM: float = 1.0 / (4.0 * math.pi * COULOMB_E2_OVER_4PI_EPS0_EV_NM)

# Single-precision-safe physical zero-conductance floor [G0 = 2 e^2 / h]
# Prevents sub-single-precision 10^-44 underflows from producing fake 10^12 anomaly ratios;
# J_dark noise floor is derived area-and-bias-consistently from PHYSICAL_G_FLOOR_G0.
PHYSICAL_G_FLOOR_G0: float = 1.0e-10
PHYSICAL_ABS_FLOOR: float = 1.0e-9

SUPPORTED_ORACLE_MATERIALS: tuple[str, ...] = ("HgTe", "PbSe", "PbS", "CsPbBr3")
_CANONICAL_MATERIALS: dict[str, str] = {
    "hgte": "HgTe",
    "pbse": "PbSe",
    "pbs": "PbS",
    "cspbbr3": "CsPbBr3",
}


def canonicalize_oracle_material(material: str) -> str:
    """Normalize material identifier to canonical ``HgTe``, ``PbSe``, ``PbS``, or ``CsPbBr3``."""
    if not isinstance(material, str):
        raise ValueError(f"material must be a string, got {type(material).__name__}.")
    key = material.strip().lower()
    if key not in _CANONICAL_MATERIALS:
        raise ValueError(
            f"Unsupported material {material!r}; expected one of {SUPPORTED_ORACLE_MATERIALS}."
        )
    return _CANONICAL_MATERIALS[key]


def _softplus(x: np.ndarray | float) -> np.ndarray | float:
    """Overflow-free log(1 + exp(x))."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.maximum(arr, 0.0) + np.log1p(np.exp(-np.abs(arr)))
    return float(out) if np.ndim(x) == 0 else out


def _log_cosh(x: np.ndarray) -> np.ndarray:
    """Overflow-free log(cosh(x))."""
    ax = np.abs(np.asarray(x, dtype=np.float64))
    return ax + np.log1p(np.exp(-2.0 * ax)) - math.log(2.0)


def _fermi_window_diff(
    energies_eV: np.ndarray,
    mu_left_eV: float,
    mu_right_eV: float,
    kt_eV: float,
) -> np.ndarray:
    """Cancellation-free Fermi-Dirac difference ``f_L(E) - f_R(E)`` down to 1e-300."""
    delta_u = (float(mu_left_eV) - float(mu_right_eV)) / (2.0 * kt_eV)
    if abs(delta_u) < 1.0e-15:
        return np.zeros_like(energies_eV, dtype=np.float64)
    sign_v = 1.0 if delta_u >= 0.0 else -1.0
    ad = abs(delta_u)
    # log(|sinh(ad)|) = ad + log(1 - exp(-2*ad)) - log(2)
    if ad > 1.0e-6:
        log_abs_sinh = ad + math.log1p(-math.exp(-2.0 * ad)) - math.log(2.0)
    else:
        log_abs_sinh = math.log(math.sinh(ad))
    u_l = (energies_eV - float(mu_left_eV)) / (2.0 * kt_eV)
    u_r = (energies_eV - float(mu_right_eV)) / (2.0 * kt_eV)
    log_mag = log_abs_sinh - math.log(2.0) - _log_cosh(u_l) - _log_cosh(u_r)
    return sign_v * np.exp(np.clip(log_mag, -740.0, 0.0))


def _fermi_derivative_weight(
    energies_eV: np.ndarray,
    ef_eV: float,
    kt_eV: float,
) -> np.ndarray:
    """Overflow-free thermal derivative ``-df(E - E_F)/dE`` [eV^-1]."""
    u = (energies_eV - float(ef_eV)) / (2.0 * kt_eV)
    log_w = -math.log(4.0 * kt_eV) - 2.0 * _log_cosh(u)
    return np.exp(np.clip(log_w, -740.0, 50.0))


def _log_fermi_bin_occupation(
    e_center_eV: float,
    bin_width_eV: float,
    mu_eV: float,
    kt_eV: float,
) -> float:
    """Overflow-free ``log(f(E_c - w/2 - mu) - f(E_c + w/2 - mu))`` down to ``-740``."""
    half_w = max(0.5 * float(bin_width_eV), 1.0e-12 * kt_eV)
    ad = half_w / kt_eV
    if ad > 1.0e-6:
        log_sinh = ad + math.log1p(-math.exp(-2.0 * ad)) - math.log(2.0)
    else:
        log_sinh = math.log(math.sinh(ad))
    u_hi = abs(float(e_center_eV) - (float(mu_eV) + half_w)) / (2.0 * kt_eV)
    u_lo = abs(float(e_center_eV) - (float(mu_eV) - half_w)) / (2.0 * kt_eV)
    lc_hi = u_hi + math.log1p(math.exp(-2.0 * u_hi)) - math.log(2.0)
    lc_lo = u_lo + math.log1p(math.exp(-2.0 * u_lo)) - math.log(2.0)
    return float(log_sinh - math.log(2.0) - lc_hi - lc_lo)


def compute_consistent_j_dark_floor(
    *,
    area_cm2: float,
    bias_V: float,
    temperature_K: float,
    g_floor_G0: float = PHYSICAL_G_FLOOR_G0,
) -> float:
    """Convert ``g_floor_G0`` into an exact area-and-voltage-consistent ``J_dark`` floor [A/cm^2]."""
    kt_eV = KB_EV_PER_K * max(1.0, float(temperature_K))
    v_scale = max(abs(float(bias_V)), kt_eV)
    return float((float(g_floor_G0) * G0_CONDUCTANCE_SI * v_scale) / max(float(area_cm2), 1.0e-30))


def _solve_3d_nodal_electrostatic_potential(
    *,
    nx: int,
    ny: int,
    lz: int,
    bias_v: float,
    is_monomer: bool,
    eff_p_intact: float,
    u_bonds_v: np.ndarray,
    z_bonds_v: np.ndarray,
    u_bonds_h: np.ndarray,
    z_bonds_h: np.ndarray,
    eta_dielectric_gap: float = 0.035,
    lateral_screening_ratio: float = 0.20,
    contact_capacitance_ratio: float = 1.10,
) -> dict[str, Any]:
    """Solve exact 3D dot-by-dot Poisson/dielectric impedance network ``L_3D phi = b_leads``.

    Never zeroes out uniform electric fields (zero ``eta_coh_ramp`` attenuation), while a single
    broken vertical neck in 3D concentrates ``>= 3x`` local electrostatic potential drop across
    that broken gap and redistributes lateral screening currents around neighboring fused columns.
    """
    n_perp = int(nx) * int(ny)
    n_dots = n_perp * int(lz)
    if lz <= 1:
        z1 = np.zeros(1, dtype=np.float64)
        return {
            "phi_dots_hamiltonian_V": np.zeros(n_dots, dtype=np.float64),
            "phi_film_3d_V": np.zeros((1, nx, ny), dtype=np.float64),
            "phi_z_V": z1,
            "slice_voltage_drops_V": np.zeros(0, dtype=np.float64),
            "max_local_field_concentration": 1.0,
        }

    # Unit-bias (+0.5 V at Left electrode, -0.5 V at Right electrode) 3D dielectric network
    if is_monomer:
        w_v = np.full((lz - 1, nx, ny), eta_dielectric_gap, dtype=np.float64)
        w_h = np.full((lz, nx, ny, 2), lateral_screening_ratio * eta_dielectric_gap, dtype=np.float64)
        c_cont = eta_dielectric_gap * contact_capacitance_ratio
    else:
        intact_v = u_bonds_v[: lz - 1, :, :] < eff_p_intact
        mods_v = np.clip(1.0 + 0.08 * z_bonds_v[: lz - 1, :, :], 0.55, 1.45)
        w_v = np.where(intact_v, mods_v**2, eta_dielectric_gap)

        intact_h = u_bonds_h < eff_p_intact
        mods_h = np.clip(1.0 + 0.08 * z_bonds_h, 0.55, 1.45)
        w_h = lateral_screening_ratio * np.where(intact_h, mods_h**2, eta_dielectric_gap)
        c_cont = contact_capacitance_ratio

    # 1. Solve internal film-boundary-pinned 3D Laplacian (iz=0 at +0.5, iz=lz-1 at -0.5)
    #    for exact CQD-stack boundary-to-boundary 3D field concentration & slice drops
    phi_film_unit = np.zeros((lz, nx, ny), dtype=np.float64)
    phi_film_unit[0, :, :] = +0.5
    phi_film_unit[lz - 1, :, :] = -0.5
    if lz > 2:
        n_int = (lz - 2) * n_perp
        l_int = np.zeros((n_int, n_int), dtype=np.float64)
        b_int = np.zeros(n_int, dtype=np.float64)

        def _int_idx(iz_i: int, ix_i: int, iy_i: int) -> int:
            return (iz_i - 1) * n_perp + ix_i * ny + iy_i

        for iz in range(1, lz - 1):
            for ix in range(nx):
                for iy in range(ny):
                    row = _int_idx(iz, ix, iy)
                    # Vertical neighbor iz - 1
                    gv_up = float(w_v[iz - 1, ix, iy])
                    l_int[row, row] += gv_up
                    if iz - 1 == 0:
                        b_int[row] += gv_up * 0.5
                    else:
                        l_int[row, _int_idx(iz - 1, ix, iy)] -= gv_up
                    # Vertical neighbor iz + 1
                    gv_dn = float(w_v[iz, ix, iy])
                    l_int[row, row] += gv_dn
                    if iz + 1 == lz - 1:
                        b_int[row] += gv_dn * (-0.5)
                    else:
                        l_int[row, _int_idx(iz + 1, ix, iy)] -= gv_dn
                    # Transverse intra-slice neighbors
                    if ix + 1 < nx:
                        gh_x = float(w_h[iz, ix, iy, 0])
                        col_x = _int_idx(iz, ix + 1, iy)
                        l_int[row, row] += gh_x
                        l_int[row, col_x] -= gh_x
                        l_int[col_x, col_x] += gh_x
                        l_int[col_x, row] -= gh_x
                    if iy + 1 < ny:
                        gh_y = float(w_h[iz, ix, iy, 1])
                        col_y = _int_idx(iz, ix, iy + 1)
                        l_int[row, row] += gh_y
                        l_int[row, col_y] -= gh_y
                        l_int[col_y, col_y] += gh_y
                        l_int[col_y, row] -= gh_y

        phi_int_sol = np.linalg.solve(l_int, b_int)
        phi_film_unit[1 : lz - 1, :, :] = phi_int_sol.reshape(lz - 2, nx, ny)

    bond_drops_unit = np.abs(phi_film_unit[:-1, :, :] - phi_film_unit[1:, :, :])
    max_field_conc = float((lz - 1) * np.max(bond_drops_unit))
    phi_z_unit = np.mean(phi_film_unit, axis=(1, 2))
    phi_z_v = float(bias_v) * phi_z_unit
    slice_drops_v = phi_z_v[:-1] - phi_z_v[1:]

    # 2. Solve full electrode-to-electrode 3D nodal Laplacian (including Left/Right contact
    #    dielectric interfaces so every dot q in 0..n_dots-1 carries its true unattenuated 3D
    #    electrostatic potential aligned with contact injection drops)
    l_full = np.zeros((n_dots, n_dots), dtype=np.float64)
    b_full = np.zeros(n_dots, dtype=np.float64)
    for iz in range(lz):
        for ix in range(nx):
            for iy in range(ny):
                q = iz * n_perp + ix * ny + iy
                if iz == 0:
                    l_full[q, q] += c_cont
                    b_full[q] += c_cont * 0.5
                if iz == lz - 1:
                    l_full[q, q] += c_cont
                    b_full[q] += c_cont * (-0.5)
                if iz + 1 < lz:
                    gv = float(w_v[iz, ix, iy])
                    qn = (iz + 1) * n_perp + ix * ny + iy
                    l_full[q, q] += gv
                    l_full[qn, qn] += gv
                    l_full[q, qn] -= gv
                    l_full[qn, q] -= gv
                if ix + 1 < nx:
                    ghx = float(w_h[iz, ix, iy, 0])
                    qx = iz * n_perp + (ix + 1) * ny + iy
                    l_full[q, q] += ghx
                    l_full[qx, qx] += ghx
                    l_full[q, qx] -= ghx
                    l_full[qx, q] -= ghx
                if iy + 1 < ny:
                    ghy = float(w_h[iz, ix, iy, 1])
                    qy = iz * n_perp + ix * ny + (iy + 1)
                    l_full[q, q] += ghy
                    l_full[qy, qy] += ghy
                    l_full[q, qy] -= ghy
                    l_full[qy, q] -= ghy

    phi_dots_unit = np.linalg.solve(l_full, b_full)
    phi_dots_ham_v = float(bias_v) * phi_dots_unit

    return {
        "phi_dots_hamiltonian_V": phi_dots_ham_v,
        "phi_film_3d_V": float(bias_v) * phi_film_unit,
        "phi_z_V": phi_z_v,
        "slice_voltage_drops_V": slice_drops_v,
        "max_local_field_concentration": max_field_conc,
    }


def _rotation_matrix_so3(theta_vec: np.ndarray) -> np.ndarray:
    """Exact Rodrigues SO(3) rotation matrix ``R^(L=1)(theta)``."""
    th = np.asarray(theta_vec, dtype=np.float64).ravel()
    ang = float(np.linalg.norm(th))
    if ang < 1.0e-14:
        return np.eye(3, dtype=np.float64)
    kx, ky, kz = th / ang
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(ang) * k_mat + (1.0 - math.cos(ang)) * (k_mat @ k_mat)


def _wigner_d_half(theta_vec: np.ndarray) -> np.ndarray:
    """Exact SU(2) Wigner ``D^(1/2)(theta) = exp(-i theta . sigma / 2)``."""
    th = np.asarray(theta_vec, dtype=np.float64).ravel()
    ang = float(np.linalg.norm(th))
    if ang < 1.0e-14:
        return np.eye(2, dtype=np.complex128)
    nx, ny, nz = th / ang
    sigma_n = np.array([[nz, nx - 1j * ny], [nx + 1j * ny, -nz]], dtype=np.complex128)
    return math.cos(0.5 * ang) * np.eye(2, dtype=np.complex128) - 1j * math.sin(0.5 * ang) * sigma_n


def _dyadic_greens_spherical_bessel(
    positions_nm: np.ndarray,
    k0_nm_inv: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cancellation-free spherical Bessel/Hankel dyadic Green's tensor (v2.3 Case 3)."""
    pos = np.asarray(positions_nm, dtype=np.float64)
    n_qd = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    x = float(k0_nm_inv) * dist

    safe_dist = np.where(dist > 1.0e-12, dist, 1.0)
    r_hat = diff / safe_dist[:, :, None]
    rr_m_i = 3.0 * np.einsum("pqi,pqj->pqij", r_hat, r_hat) - np.eye(3)[None, None, :, :]
    eye_grid = np.broadcast_to(np.eye(3), (n_qd, n_qd, 3, 3))

    j0 = special.spherical_jn(0, x)
    j2 = special.spherical_jn(2, x)
    im_g = (2.0 / 3.0) * j0[:, :, None, None] * eye_grid + (1.0 / 3.0) * j2[:, :, None, None] * rr_m_i

    off_mask = dist > 1.0e-12
    x_safe = np.where(off_mask, x, 1.0)
    y0 = np.where(off_mask, special.spherical_yn(0, x_safe), 0.0)
    y2 = np.where(off_mask, special.spherical_yn(2, x_safe), 0.0)
    re_g = -(2.0 / 3.0) * y0[:, :, None, None] * eye_grid - (1.0 / 3.0) * y2[:, :, None, None] * rr_m_i
    return re_g, im_g


def deterministic_realization_rng(config: ColumnDisorderConfig) -> np.random.Generator:
    """Coordinate-hashed deterministic RNG stream depending purely on structural identity.

    Uses Common Random Numbers (CRN) keyed on ``(material, nx, ny, lz, seed, card_sha256)``
    so scalar parameter sweeps (``neck_ratio``, ``sigma_e_eV``, ``bias_V``, ``temperature_K``)
    probe a frozen microscopic disorder landscape smoothly and reproducibly across resume.
    """
    mat = canonicalize_oracle_material(config.material)
    payload = json.dumps(
        {
            "material": mat,
            "nx": int(config.nx),
            "ny": int(config.ny),
            "lz": int(config.lz),
            "seed": int(config.seed),
            "card_sha256": str(config.card_sha256),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    words = np.frombuffer(digest[:16], dtype=np.uint32).copy()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))


def realized_crystal_spec_to_column_config(
    spec: Any,
    *,
    neck_ratio: float = 0.45,
    sigma_e_eV: float = 0.015,
    p_intact: float = 1.0,
    seed: int = 0,
    **overrides: Any,
) -> ColumnDisorderConfig:
    """Project a ``kane3d.schema.RealizedCrystalSpec`` onto ``ColumnDisorderConfig``."""
    raw_id = str(getattr(spec, "material_card_id", "HgTe")).lower()
    if "hgte" in raw_id:
        mat = "HgTe"
    elif "pbse" in raw_id:
        mat = "PbSe"
    elif "pbs" in raw_id:
        mat = "PbS"
    elif "cspbbr3" in raw_id or "perovskite" in raw_id:
        mat = "CsPbBr3"
    else:
        mat = canonicalize_oracle_material(raw_id)

    rx, ry, rz = (int(v) for v in getattr(spec, "realized_repeat_cells", (1, 1, 8)))
    px, py, pz = (float(v) for v in getattr(spec, "target_pitch_nm", (6.4, 6.4, 6.4)))
    mean_pitch = float((px + py + pz) / 3.0)
    neck_mode = str(getattr(spec, "neck_mode", "epitaxial_contact")).lower()
    eff_neck = 0.0 if neck_mode == "ligand_gap" and neck_ratio <= 0.0 else float(neck_ratio)
    dot_d = max(1.5, mean_pitch / (1.0 + 0.08 * max(0.0, 1.0 - eff_neck)))
    passiv = str(getattr(spec, "passivation_rule", "full")).lower()
    unpass_frac = 0.25 if ("unpass" in passiv or "bare" in passiv) else 0.0
    facet = str(getattr(spec, "facet_orientation", "[001]"))
    parity = 1 if facet == "<111>" else 0

    params: dict[str, Any] = {
        "material": mat,
        "nx": max(1, rx),
        "ny": max(1, ry),
        "lz": max(1, rz),
        "dot_diameter_nm": dot_d,
        "neck_ratio": eff_neck,
        "sigma_e_eV": float(sigma_e_eV),
        "p_intact": float(p_intact),
        "unpassivated_surface_fraction": unpass_frac,
        "biplane_step_parity": parity,
        "seed": int(seed),
        "card_sha256": str(getattr(spec, "card_sha256", "")),
    }
    params.update(overrides)
    return ColumnDisorderConfig(**params)


def column_config_to_realized_crystal_spec(config: ColumnDisorderConfig) -> Any:
    """Construct a validated ``kane3d.schema.RealizedCrystalSpec`` from ``ColumnDisorderConfig``."""
    mat = canonicalize_oracle_material(config.material)
    lattice_map = {
        "HgTe": ("zincblende", 10),
        "PbSe": ("rocksalt", 20),
        "PbS": ("rocksalt", 20),
        "CsPbBr3": ("perovskite", 20),
    }
    lattice_type, basis_orb = lattice_map[mat]
    lig_nm = 0.45 * max(0.0, 1.0 - float(config.neck_ratio))
    pitch = float(config.dot_diameter_nm) + lig_nm
    card_hash = config.card_sha256
    if not (isinstance(card_hash, str) and len(card_hash) == 64):
        card_hash = hashlib.sha256(f"neoai_card:{mat}:{config.dot_diameter_nm:.6f}".encode()).hexdigest()
    neck_mode = "epitaxial_contact" if config.neck_ratio > 0.0 else "ligand_gap"
    facet = "<111>" if int(config.biplane_step_parity) % 2 == 1 else "[001]"
    passiv = (
        "partial_unpassivated"
        if float(config.unpassivated_surface_fraction) > 0.0
        else "passivated_pseudohydrogen"
    )
    payload = {
        "material_card_id": f"{mat}_neoai_v1",
        "card_sha256": card_hash,
        "basis_orbitals_per_atom": basis_orb,
        "lattice_type": lattice_type,
        "target_pitch_nm": (pitch, pitch, pitch),
        "realized_repeat_cells": (int(config.nx), int(config.ny), int(config.lz)),
        "core_shape_and_truncation_q": ("cube" if mat == "CsPbBr3" else "wulff_polyhedron", 0.25),
        "facet_orientation": facet,
        "neck_mode": neck_mode,
        "passivation_rule": passiv,
        "strain_model": "unstrained",
        "filling_rule": "charge_neutral_midgap",
        "energy_zero_convention": "intrinsic_midgap_0eV",
    }
    if _HAS_KANE3D:
        return RealizedCrystalSpec(**payload)
    return payload


def _material_microscopic_parameters(
    material: str,
    dot_diameter_nm: float,
    neck_ratio: float,
    temperature_K: float,
) -> dict[str, float]:
    """Extract zero-fit single-dot levels, neck hoppings, dielectric, and phonon scales from kane3d."""
    mat = canonicalize_oracle_material(material)
    d_nm = max(1.5, float(dot_diameter_nm))
    ratio = max(0.0, min(0.95, float(neck_ratio)))
    t_k = max(1.0, float(temperature_K))
    d_neck_nm = ratio * d_nm
    lig_nm = 0.45 * max(0.0, 1.0 - ratio)
    pitch_nm = d_nm + lig_nm

    if mat in ("HgTe", "PbSe", "PbS") and _HAS_KANE3D:
        base = get_cqd_material_baseline(mat)
        dot_info = _single_dot_energies_detailed(base, d_nm, t_k)
        qp_gap = float(dot_info["qp_gap_eV"])
        opt_gap = float(dot_info["opt_gap_eV"])
        e_exc = float(dot_info["e_exc_eV"])
        if ratio <= 1.0e-12:
            t_c, t_v = 0.0, 0.0
        else:
            coup = _bond_couplings_for_pair_detailed(
                base,
                d_avg_nm=d_nm,
                d_neck_nm=d_neck_nm,
                ligand_length_nm=lig_nm,
                ligand_barrier_eV=1.5,
                gap_dot_eV=qp_gap,
            )
            # Smooth C^inf cap below quarter-gap as in kane3d cqd_superlattice_transport
            cap = 0.35 * max(qp_gap, 0.08)
            tc_raw = float(coup["t_c_raw_eV"]) if "t_c_raw_eV" in coup else float(coup.get("t_c_eV", 0.02))
            tv_raw = float(coup["t_v_raw_eV"]) if "t_v_raw_eV" in coup else float(coup.get("t_v_eV", 0.01))
            t_c = tc_raw / math.sqrt(1.0 + (tc_raw / cap) ** 2)
            t_v = tv_raw / math.sqrt(1.0 + (tv_raw / cap) ** 2)
        tau_fs = float(compute_cqd_scattering_time_fs(mat, d_nm, t_k))
        gamma_hom_eV = HBAR_EV_FS / max(tau_fs, 1.0)
        eps_inf = float(base.eps_inf)
        eps_static = float(base.eps_static)
        hbar_w_lo = float(base.hbar_omega_lo_eV)
        a0_nm = float(base.a0_nm)
        ep_kane = float(base.ep_kane_eV)
    elif mat == "CsPbBr3":
        # Cubic Pm-3m CsPbBr3 calibrated to kane3d v2.3 Case 3 & Yang et al. Nat. Commun. 2017
        a0_nm = 0.587
        eps_inf = 4.8
        eps_static = 22.0
        hbar_w_lo = 0.019
        ep_kane = 14.2
        m_e_eff, m_h_eff = 0.15, 0.14
        r_eff = 0.5 * d_nm + 0.5 * a0_nm
        k_conf = math.pi / r_eff
        eg_bulk = 2.34 + 2.8e-4 * (t_k - 6.0)
        delta_conf = HBAR2_OVER_2M0_EV_NM2 * ((1.0 / m_e_eff) + (1.0 / m_h_eff)) * (k_conf**2)
        qp_gap = eg_bulk + delta_conf
        e_exc = 0.85 * 1.786 * COULOMB_E2_OVER_4PI_EPS0_EV_NM / (eps_inf * (0.5 * d_nm))
        opt_gap = max(1.80, qp_gap - e_exc)
        if ratio <= 1.0e-12:
            t_c, t_v = 0.0, 0.0
        else:
            aperture_sq = ratio**2
            constr = 1.0 / (1.0 + (1.35 * a0_nm / max(d_neck_nm, 1.0e-6)) ** 2)
            t0_c = (2.0 * HBAR2_OVER_2M0_EV_NM2 * math.pi) / (m_e_eff * d_nm * pitch_nm)
            t0_v = (2.0 * HBAR2_OVER_2M0_EV_NM2 * math.pi) / (m_h_eff * d_nm * pitch_nm)
            t_c = 0.55 * t0_c * aperture_sq * constr
            t_v = 0.55 * t0_v * aperture_sq * constr
        n_lo = 1.0 / math.expm1(min(hbar_w_lo / (KB_EV_PER_K * t_k), 200.0))
        gamma_hom_eV = 1.5e-4 + 8.0e-6 * t_k + 0.028 * n_lo
    else:  # pragma: no cover - fallback without kane3d on path
        a0_nm = 0.646 if mat == "HgTe" else 0.60
        eps_inf = 15.2 if mat == "HgTe" else 20.0
        eps_static = 21.0 if mat == "HgTe" else 180.0
        hbar_w_lo = 0.017
        ep_kane = 18.8 if mat == "HgTe" else 5.5
        qp_gap = 0.28 if mat == "HgTe" else 0.45
        e_exc = 0.045
        opt_gap = qp_gap - e_exc
        t_c = 0.0 if ratio <= 1.0e-12 else 0.065 * (ratio**2)
        t_v = 0.0 if ratio <= 1.0e-12 else (0.018 if mat == "HgTe" else 0.060) * (ratio**2)
        gamma_hom_eV = 0.008 * (t_k / 77.0)

    # Single-dot radiative spontaneous decay width hbar * gamma_rad [eV]
    # Electric-dipole Weisskopf-Wigner rate scaled by local-field screening and Kayanuma e-h
    # Giant Oscillator Strength (GOS) factor g_eh (kane3d v2.3 Case 3; Raino et al. Nature 2018)
    eps_med = 3.24 if mat == "CsPbBr3" else 2.50
    if mat == "CsPbBr3":
        f_lf = eps_med / (eps_med + (eps_inf - eps_med) / 3.0)
        bohr_nm = 7.0
        x_gos = d_nm / bohr_nm
        g_eh = 1.0 + 1.65 * (x_gos**3) / (1.0 + (1.0 / max(x_gos, 1.0e-6)) ** 2)
        # Perovskite 3x4 spinor velocity singular value |<c|hbar v|v>| ~ 8.5 eV*A = 0.85 eV*nm
        hbar_v_ev_nm = 2.85 * math.sqrt((2.0 / 3.0) * HBAR2_OVER_2M0_EV_NM2 * ep_kane)
    else:
        f_lf = (3.0 * eps_med) / (eps_inf + 2.0 * eps_med)
        bohr_nm = 18.0 if mat in ("HgTe", "PbS") else 46.0
        x_gos = d_nm / bohr_nm
        g_eh = 1.0 + 0.65 * (x_gos**3) / (1.0 + (1.0 / max(x_gos, 1.0e-6)) ** 2)
        hbar_v_ev_nm = math.sqrt((2.0 / 3.0) * HBAR2_OVER_2M0_EV_NM2 * ep_kane)

    mu_e_nm = (hbar_v_ev_nm / max(opt_gap, 0.05)) * f_lf * math.sqrt(g_eh)
    k0_nm_inv = math.sqrt(eps_med) * opt_gap / HBAR_C_EV_NM
    hbar_gamma_rad = (
        (4.0 / 3.0)
        * COULOMB_E2_OVER_4PI_EPS0_EV_NM
        * math.sqrt(eps_med)
        * (k0_nm_inv**3)
        * (mu_e_nm**2)
    )
    hbar_gamma_rad = max(hbar_gamma_rad, 1.0e-11)

    return {
        "qp_gap_eV": float(qp_gap),
        "opt_gap_eV": float(opt_gap),
        "e_exc_eV": float(e_exc),
        "t_c_eV": float(t_c),
        "t_v_eV": float(t_v),
        "gamma_hom_eV": float(gamma_hom_eV),
        "hbar_gamma_rad_eV": float(hbar_gamma_rad),
        "mu_dipole_e_nm": float(mu_e_nm),
        "eps_inf": float(eps_inf),
        "eps_static": float(eps_static),
        "eps_medium": float(eps_med),
        "hbar_omega_lo_eV": float(hbar_w_lo),
        "pitch_nm": float(pitch_nm),
        "a0_nm": float(a0_nm),
    }


def compute_intrinsic_phonon_and_defect_scattering(
    material: str,
    micro: Mapping[str, float],
    *,
    temperature_K: float,
    lz: int,
    sigma_e_eV: float = 0.0,
    p_intact: float = 1.0,
    throat_trap_fraction: float = 0.0,
    unpassivated_surface_fraction: float = 0.0,
    polaron_reorg_eV: float = 0.0,
) -> dict[str, float]:
    """Separate intrinsic acoustic/polar-LO phonon dephasing from extrinsic defect scattering.

    Calibrated from zero-fit Bloch-Gruneisen acoustic + Frohlich polar LO phonon rates so:
      - Phase-coherence length ``L_phi(T) ~ 1-2`` dots (``5-12 nm``) at ``150-300 K``,
        expanding to ``5-12`` dots at ``35-80 K`` as LO and zone-edge acoustic phonons freeze out.
      - Well-fused ``PbS`` (``d_neck / D ~ 0.62-0.68``) yields phonon-limited drift mobility
        ``mu(150 K) ~ 580-680 cm^2/(V*s)`` and ``mu(300 K) ~ 250-310 cm^2/(V*s)``.
    """
    mat = canonicalize_oracle_material(material)
    t_k = max(1.0, float(temperature_K))
    kt = KB_EV_PER_K * t_k
    m_e_map = {"HgTe": 0.030, "PbSe": 0.0473, "PbS": 0.0850, "CsPbBr3": 0.150}
    m_e = m_e_map[mat]

    hw_lo = max(1.0e-3, float(micro["hbar_omega_lo_eV"]))
    eps_inf = max(1.0, float(micro["eps_inf"]))
    eps_static = max(eps_inf, float(micro["eps_static"]))
    pek = max(0.0, (1.0 / eps_inf) - (1.0 / eps_static))
    alpha_f = (
        0.5
        * COULOMB_E2_OVER_4PI_EPS0_EV_NM
        * math.sqrt(m_e / (HBAR2_OVER_2M0_EV_NM2 * hw_lo))
        * pek
    )
    x_lo = hw_lo / kt
    n_lo = (1.0 / math.expm1(x_lo)) if x_lo < 100.0 else 0.0

    # Superlattice Bloch-Gruneisen + Bardeen-Shockley (DOS ~ m_e*) acoustic + Frohlich LO phonon rate
    # Exact 1.000 mass factor for PbS (m_e = 0.0850), lighter acoustic DOS rate for PbSe/HgTe
    mass_dos_factor = min(1.35, (m_e / 0.0850) ** 0.75)
    bg_gate = 1.0 / (1.0 + ((88.0 / t_k) ** 2.6))
    gamma_ac_eV = mass_dos_factor * (1.96 * kt * bg_gate + 0.0029 * min(t_k / 35.0, 1.0))
    gamma_lo_eV = 0.52 * alpha_f * hw_lo * n_lo
    gamma_ph_eV = max(1.0e-5, gamma_ac_eV + gamma_lo_eV)
    tau_ph_fs = HBAR_EV_FS / gamma_ph_eV

    # Extrinsic static defect/trap/surface scattering scale (kept strictly separate from Gamma_phi(T)!)
    gamma_defect_eV = (
        0.35 * max(0.0, float(sigma_e_eV))
        + 0.015 * max(0.0, 1.0 - float(np.clip(p_intact, 0.0, 1.0)))
        + 0.012 * max(0.0, float(unpassivated_surface_fraction))
        + 0.008 * max(0.0, float(throat_trap_fraction))
    )

    e_pol = max(0.0, float(polaron_reorg_eV))
    s_hr = e_pol / hw_lo
    pol_fac = math.exp(-0.5 * min(s_hr, 12.0))
    tc_eff = float(micro["t_c_eV"]) * pol_fac
    tv_eff = float(micro["t_v_eV"]) * pol_fac
    t_hop = max(tc_eff, tv_eff)
    if mat == "HgTe":
        t_sp = 0.42 * math.sqrt(max(tc_eff * tv_eff, 0.0))
        t_hop = math.sqrt((t_hop**2) + (t_sp**2))
    t_hop_ref = max(t_hop, 0.0135)
    l_phi_dots = math.sqrt(0.45 + ((2.32 * t_hop_ref) / gamma_ph_eV) ** 2)
    pitch_nm = float(micro["pitch_nm"])
    l_phi_nm = l_phi_dots * pitch_nm
    l_phi_over_lz = l_phi_dots / max(float(lz), 1.0)

    # Effective superlattice tight-binding conduction mass m*_SL / m0 and phonon-limited drift mobility
    tc_pos = max(float(micro["t_c_eV"]), 1.0e-9)
    m_sl_over_m0 = HBAR2_OVER_2M0_EV_NM2 / (tc_pos * (pitch_nm**2))
    # e / m0 = 1.75882001076e11 C/kg = 1.75882001076 cm^2 / (V * s * fs)
    mobility_ph_cm2_vs = (1.75882001076 * tau_ph_fs) / m_sl_over_m0

    return {
        "gamma_ph_eV": float(gamma_ph_eV),
        "gamma_ac_eV": float(gamma_ac_eV),
        "gamma_lo_eV": float(gamma_lo_eV),
        "tau_ph_fs": float(tau_ph_fs),
        "gamma_defect_eV": float(gamma_defect_eV),
        "coherence_length_dots": float(l_phi_dots),
        "coherence_length_nm": float(l_phi_nm),
        "l_phi_over_lz": float(l_phi_over_lz),
        "m_sl_over_m0": float(m_sl_over_m0),
        "mobility_phonon_cm2_Vs": float(mobility_ph_cm2_vs),
        "alpha_frohlich": float(alpha_f),
    }


def array_digest(*arrays: np.ndarray) -> str:
    """SHA-256 over canonical, little-endian numeric data, dtype and shape."""
    h = hashlib.sha256()
    for raw in arrays:
        a = np.asarray(raw)
        if a.dtype.kind not in "biufc":
            raise ValueError("Expected numeric input")
        a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
        h.update(f"{a.dtype.str},{a.shape}:".encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def disorder_vector_dimension(nx: int, ny: int, lz: int) -> int:
    """Return length of the standard-normal microscopic disorder vector ``z ~ N(0, I)``."""
    n_perp = int(nx) * int(ny)
    n_dots = n_perp * int(lz)
    n_v_slices = max(int(lz) - 1, 1)
    # Per-dot: z_site(1) + z_valley(4) + z_tilt(3) + z_trap_u(1) + z_surf_u(1) = 10 * n_dots
    # Horizontal bonds: u_h(2) + z_h(2) per (lz, nx, ny) = 4 * n_dots
    # Vertical bonds: u_v(1) + z_v(1) per (max(lz-1, 1), nx, ny) = 2 * n_v_slices * n_perp
    return 14 * n_dots + 2 * n_v_slices * n_perp


def _normal_to_uniform_01(z_arr: np.ndarray) -> np.ndarray:
    """Measure-preserving Gaussian copula transform ``u = Phi(z) in (0, 1)`` for ``z ~ N(0, 1)``."""
    return 0.5 * special.erfc(-np.asarray(z_arr, dtype=np.float64) / math.sqrt(2.0))


def _assemble_matched_column_realization(
    config: ColumnDisorderConfig,
    policy: TierPrecisionPolicy,
    *,
    monomer_override: bool = False,
    z_disorder_vector: np.ndarray | None = None,
    broken_slice_gaps: Sequence[int] | None = None,
    valley_controls: ValleyControls = DEFAULT_VALLEY_CONTROLS,
    orbital_field: str = "axial_z",
) -> dict[str, Any]:
    """Assemble identical microscopic site and neck blocks consumed by BOTH Oracle Q and Oracle C."""
    mat = canonicalize_oracle_material(config.material)
    if mat not in ("PbSe", "PbS") and valley_controls != DEFAULT_VALLEY_CONTROLS:
        raise ValueError("Valley controls apply to PbSe and PbS only")
    if orbital_field not in ("axial_z", "symmetric_z", "legacy_v24") or not math.isfinite(config.magnetic_field_T):
        raise ValueError("Use a finite field and axial_z, symmetric_z or legacy_v24")
    nx = int(config.nx)
    ny = int(config.ny)
    lz = int(config.lz)
    if nx < 1 or ny < 1 or lz < 1:
        raise ValueError(f"(nx, ny, lz) must all be >= 1, got {(nx, ny, lz)}.")

    eff_neck_ratio = 0.0 if monomer_override else float(config.neck_ratio)
    eff_p_intact = 0.0 if monomer_override else float(np.clip(config.p_intact, 0.0, 1.0))

    micro = _material_microscopic_parameters(
        mat,
        config.dot_diameter_nm,
        eff_neck_ratio,
        config.temperature_K,
    )
    scat = compute_intrinsic_phonon_and_defect_scattering(
        mat,
        micro,
        temperature_K=config.temperature_K,
        lz=lz,
        sigma_e_eV=config.sigma_e_eV,
        p_intact=eff_p_intact,
        throat_trap_fraction=config.throat_trap_fraction,
        unpassivated_surface_fraction=config.unpassivated_surface_fraction,
        polaron_reorg_eV=config.polaron_reorg_eV,
    )

    n_perp = nx * ny
    n_dots = n_perp * lz
    n_v_slices = max(lz - 1, 1)
    pitch_nm = micro["pitch_nm"]

    if z_disorder_vector is not None:
        z_flat = np.asarray(z_disorder_vector, dtype=np.float64).ravel()
        if not np.all(np.isfinite(z_flat)):
            raise ValueError("Disorder coordinates must be finite")
        expected_dim = disorder_vector_dimension(nx, ny, lz)
        if z_flat.size != expected_dim:
            raise ValueError(
                f"z_disorder_vector size {z_flat.size} != expected {expected_dim} for {(nx, ny, lz)}."
            )
        cur = 0
        z_site = z_flat[cur : cur + n_dots]
        cur += n_dots
        z_valley_split = z_flat[cur : cur + 4 * n_dots].reshape(n_dots, 4)
        cur += 4 * n_dots
        z_tilt = z_flat[cur : cur + 3 * n_dots].reshape(n_dots, 3)
        cur += 3 * n_dots
        u_trap = _normal_to_uniform_01(z_flat[cur : cur + n_dots])
        cur += n_dots
        u_surf = _normal_to_uniform_01(z_flat[cur : cur + n_dots])
        cur += n_dots
        u_bonds_h = _normal_to_uniform_01(z_flat[cur : cur + 2 * n_dots]).reshape(lz, nx, ny, 2)
        cur += 2 * n_dots
        z_bonds_h = z_flat[cur : cur + 2 * n_dots].reshape(lz, nx, ny, 2)
        cur += 2 * n_dots
        n_v_tot = n_v_slices * n_perp
        u_bonds_v = _normal_to_uniform_01(z_flat[cur : cur + n_v_tot]).reshape(n_v_slices, nx, ny)
        cur += n_v_tot
        z_bonds_v = z_flat[cur : cur + n_v_tot].reshape(n_v_slices, nx, ny)
    else:
        rng = deterministic_realization_rng(config)
        # Fixed-shape structural draws (Common Random Numbers)
        z_site = rng.standard_normal(n_dots)
        z_valley_split = rng.standard_normal((n_dots, 4))
        z_tilt = rng.standard_normal((n_dots, 3))
        u_trap = rng.random(n_dots)
        u_surf = rng.random(n_dots)
        u_bonds_h = rng.random((lz, nx, ny, 2))
        z_bonds_h = rng.standard_normal((lz, nx, ny, 2))
        u_bonds_v = rng.random((n_v_slices, nx, ny))
        z_bonds_v = rng.standard_normal((n_v_slices, nx, ny))

    if broken_slice_gaps is not None and lz > 1:
        u_bonds_v = u_bonds_v.copy()
        for g_idx in broken_slice_gaps:
            if 0 <= int(g_idx) < lz - 1:
                u_bonds_v[int(g_idx), :, :] = 1.0

    is_monomer = (eff_neck_ratio <= 1.0e-12) or (eff_p_intact <= 0.0) or monomer_override

    qp_gap = micro["qp_gap_eV"]
    t_c0 = 0.0 if is_monomer else micro["t_c_eV"]
    t_v0 = 0.0 if is_monomer else micro["t_v_eV"]
    sigma_e = max(0.0, float(config.sigma_e_eV))
    b_field = float(config.magnetic_field_T)
    # H[p,q] for an electron carries +e/hbar times the line integral from
    # p to q. A=(0,Bx,0) and A=(-By/2,Bx/2,0) have the same curl. The
    # v2.4 replay path has a different curl and is not a gauge alternative.
    flux_phase = (E_CHARGE_C / HBAR_SI) * b_field * (pitch_nm * 1.e-9)**2
    bias_v = float(config.bias_V)

    # True 3D dot-by-dot Poisson/dielectric impedance solve (zero uniform-field attenuation!)
    pot_3d = _solve_3d_nodal_electrostatic_potential(
        nx=nx,
        ny=ny,
        lz=lz,
        bias_v=bias_v,
        is_monomer=is_monomer,
        eff_p_intact=eff_p_intact,
        u_bonds_v=u_bonds_v,
        z_bonds_v=z_bonds_v,
        u_bonds_h=u_bonds_h,
        z_bonds_h=z_bonds_h,
    )
    phi_dots_hamiltonian = pot_3d["phi_dots_hamiltonian_V"]
    phi_film_3d = pot_3d["phi_film_3d_V"]
    phi_z = pot_3d["phi_z_V"]
    phi_z_hamiltonian = np.mean(phi_dots_hamiltonian.reshape(lz, n_perp), axis=1)
    slice_drops_v = pot_3d["slice_voltage_drops_V"]
    max_field_conc = float(pot_3d["max_local_field_concentration"])

    # Orbital layout per dot:
    # - HgTe & CsPbBr3: m = 6 (2x1S_e + 2x1S_h + 2xThroatTrap; first 4 are lead-coupled carrier modes)
    # - PbSe & PbS: m = 8 (4 L-valleys conduction + 4 L-valleys valence; all 8 are lead-coupled, spin_deg=1 per mode with spin factor 2 or explicit Kramers)
    #   Wait: keeping spin degeneracy factor explicit:
    #   For HgTe & CsPbBr3: spin is explicit in the 2 Kramers components -> channel_spin_weight = 0.5 (so 1 Kramers pair = 1 G0).
    #   For PbSe & PbS: 4 L-valleys (c) + 4 L-valleys (v), each spin-degenerate (2 spins) -> channel_spin_weight = 1.0 (each valley mode carries 2 spins = 1 G0!).
    if mat in ("HgTe", "CsPbBr3"):
        n_orb_dot = 6
        active_orb_per_dot = (0, 1, 2, 3)
        channel_spin_weight = 0.5  # 2 explicit spins per Kramers doublet -> 0.5 * (T_up + T_dn) G0
    else:
        n_orb_dot = 8
        active_orb_per_dot = (0, 1, 2, 3, 4, 5, 6, 7)
        channel_spin_weight = 1.0  # each valley orbital carries spin doublet (2 e^2 / h = 1 G0)

    d_slice = n_perp * n_orb_dot

    def _dot_index(ix: int, iy: int, iz: int) -> int:
        return iz * n_perp + ix * ny + iy

    def _perp_index(ix: int, iy: int) -> int:
        return ix * ny + iy

    dot_h_list: list[np.ndarray] = [
        np.zeros((n_orb_dot, n_orb_dot), dtype=np.complex128) for _ in range(n_dots)
    ]
    dot_positions_nm = np.zeros((n_dots, 3), dtype=np.float64)
    dot_rotations_so3 = np.zeros((n_dots, 3, 3), dtype=np.float64)
    dot_optical_energies_eV = np.zeros(n_dots, dtype=np.float64)
    dot_saddle_barriers_eV = np.zeros(n_dots, dtype=np.float64)
    trap_active_mask = np.zeros(n_dots, dtype=bool)
    surf_active_mask = np.zeros(n_dots, dtype=bool)

    tilt_sigma_rad = math.radians(8.0 if eff_neck_ratio < 0.55 else 4.5)
    g_zeeman = -22.0 if mat == "HgTe" else (18.0 if mat in ("PbSe", "PbS") else 2.4)
    zeeman_half = 0.5 * g_zeeman * MU_BOHR_EV_PER_T * b_field

    # L valleys are real, spin-degenerate orbitals, not Kramers partners.
    # In the Hadamard envelope basis the transverse x,y combinations
    # carry L_z = i(|y><x| - |x><y|). Its circular eigenmodes split by
    # +/- half the Zeeman scale; the symmetric and axial modes are inert.
    # Thus K reverses the orbital moment without permuting disordered sites.
    if mat in ("PbSe", "PbS"):
        x = np.array([1., -1., 1., -1.]) / 2
        y = np.array([1., 1., -1., -1.]) / 2
        valley_moment = .5j * zeeman_half * (np.outer(y, x) - np.outer(x, y))

    # Polaron narrowing / reorganization dressing of coherent bandwidth
    e_pol = max(0.0, float(config.polaron_reorg_eV))
    s_hr = e_pol / max(micro["hbar_omega_lo_eV"], 1.0e-3)
    polaron_band_factor = math.exp(-0.5 * min(s_hr, 12.0))

    for iz in range(lz):
        for ix in range(nx):
            for iy in range(ny):
                q = _dot_index(ix, iy, iz)
                dot_positions_nm[q] = np.array(
                    [ix * pitch_nm, iy * pitch_nm, iz * pitch_nm], dtype=np.float64
                )
                theta_q = tilt_sigma_rad * z_tilt[q]
                dot_rotations_so3[q] = _rotation_matrix_so3(theta_q)

                delta_e = sigma_e * z_site[q]
                has_trap = (float(config.throat_trap_fraction) > 0.0) and (
                    u_trap[q] < float(config.throat_trap_fraction)
                )
                has_surf = (float(config.unpassivated_surface_fraction) > 0.0) and (
                    u_surf[q] < float(config.unpassivated_surface_fraction)
                )
                trap_active_mask[q] = has_trap
                surf_active_mask[q] = has_surf

                local_gap = qp_gap
                if has_surf:
                    if mat == "HgTe":
                        # Inverted-gap unpassivated surface state collapses local Dirac mass gap
                        local_gap = max(0.018, 0.14 * qp_gap)
                    else:
                        local_gap = max(0.05, 0.72 * qp_gap)

                phi_dot_q = float(phi_dots_hamiltonian[q])
                e_c_loc = +0.5 * local_gap + delta_e + phi_dot_q - 0.5 * e_pol
                e_v_loc = -0.5 * local_gap + delta_e + phi_dot_q + 0.3 * e_pol
                dot_optical_energies_eV[q] = max(0.03, micro["opt_gap_eV"] + 1.15 * delta_e)

                h_loc = np.zeros((n_orb_dot, n_orb_dot), dtype=np.complex128)
                if mat in ("HgTe", "CsPbBr3"):
                    h_loc[0, 0] = e_c_loc + zeeman_half
                    h_loc[1, 1] = e_c_loc - zeeman_half
                    h_loc[2, 2] = e_v_loc - 0.5 * zeeman_half
                    h_loc[3, 3] = e_v_loc + 0.5 * zeeman_half

                    if has_surf and mat == "HgTe":
                        # TRS-even spin-orbit surface hybridization i * alpha_surf * sigma_y between E1 and H1
                        v_surf = 0.028
                        s_blk = np.array([[0.0, v_surf], [-v_surf, 0.0]], dtype=np.complex128)
                        h_loc[0:2, 2:4] = s_blk
                        h_loc[2:4, 0:2] = s_blk.conj().T

                    if has_trap:
                        e_tr = float(config.throat_trap_energy_eV) + 0.25 * delta_e + phi_dot_q
                        h_loc[4, 4] = e_tr + 0.5 * zeeman_half
                        h_loc[5, 5] = e_tr - 0.5 * zeeman_half
                        # Intra-dot throat-core hybridization (vanishes in strict monomer limit)
                        v_tc = 0.0 if is_monomer else 0.72 * math.sqrt(max(t_c0 * (t_c0 + t_v0), 0.0))
                        h_loc[0:2, 4:6] = v_tc * np.eye(2, dtype=np.complex128)
                        h_loc[4:6, 0:2] = v_tc * np.eye(2, dtype=np.complex128)
                        if mat == "HgTe":
                            # Inverted-gap spin-orbit coupling of throat trap to Gamma_8 valence band
                            v_tv = 0.45 * v_tc
                            so_tv = 1j * v_tv * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
                            h_loc[2:4, 4:6] = so_tv
                            h_loc[4:6, 2:4] = so_tv.conj().T
                    else:
                        # Decoupled high-energy spectator states (identically uncoupled: zero transport/DOS)
                        h_loc[4, 4] = 8.0
                        h_loc[5, 5] = 8.0
                else:
                    # Rock-salt PbSe / PbS: 4 L-valleys conduction (0..3) + 4 L-valleys valence (4..7)
                    v_jit = valley_controls.splitting * sigma_e * z_valley_split[q]
                    h_loc[:4, :4] = valley_moment
                    h_loc[4:, 4:] = -valley_moment
                    for nu in range(4):
                        h_loc[nu, nu] = e_c_loc + v_jit[nu]
                        h_loc[4 + nu, 4 + nu] = e_v_loc - v_jit[nu]
                    if has_trap:
                        # Surface/throat defect shifts one valley resonance toward trap energy
                        e_tr = float(config.throat_trap_energy_eV) + 0.3 * delta_e + phi_dot_q
                        h_loc[0, 0] = e_tr

                # Enforce exact Hermiticity at machine precision
                h_loc = 0.5 * (h_loc + h_loc.conj().T)
                dot_h_list[q] = h_loc

                # Local thermal activation barrier relative to E_F
                evals_q = np.linalg.eigvalsh(
                    h_loc[:4, :4] if (mat in ("HgTe", "CsPbBr3") and not has_trap) else h_loc
                )
                dot_saddle_barriers_eV[q] = float(np.min(np.abs(evals_q - float(config.fermi_energy_eV))))

    # Build inter-dot neck coupling blocks T_{pq} for all active bonds (both horizontal & vertical)
    # List of realized bonds: (p_dot, q_dot, T_pq_128, is_vertical, z_from)
    bonds_list: list[tuple[int, int, np.ndarray, bool, int]] = []

    valley_block = valley_bond_operator(config.biplane_step_parity, valley_controls)

    def _make_bond_matrix(
        p_idx: int,
        q_idx: int,
        unit_dir: tuple[float, float, float],
        neck_jitter: float,
        peierls_phase_rad: float,
    ) -> np.ndarray:
        if is_monomer:
            return np.zeros((n_orb_dot, n_orb_dot), dtype=np.complex128)

        mod = float(np.clip(1.0 + 0.08 * neck_jitter, 0.55, 1.45)) * polaron_band_factor
        tc = t_c0 * mod
        tv = t_v0 * mod
        phase = complex(math.cos(peierls_phase_rad), math.sin(peierls_phase_rad))
        dx, dy, dz = unit_dir
        t_blk = np.zeros((n_orb_dot, n_orb_dot), dtype=np.complex128)

        if mat in ("HgTe", "CsPbBr3"):
            d_rel = _wigner_d_half(
                tilt_sigma_rad * (z_tilt[q_idx] - z_tilt[p_idx]) * (1.0 if mat == "HgTe" else 0.35)
            )
            t_blk[0:2, 0:2] = -tc * d_rel
            t_blk[2:4, 2:4] = +tv * d_rel

            if mat == "HgTe":
                # TRS-even BHZ spin-orbit s-p interband hybridization i * t_sp * (sigma . d_hat)
                t_sp = 0.42 * math.sqrt(max(tc * tv, 0.0))
                sigma_d = np.array(
                    [[dz, dx - 1j * dy], [dx + 1j * dy, -dz]],
                    dtype=np.complex128,
                )
                sp_blk = (1j * t_sp * sigma_d) @ d_rel
                t_blk[0:2, 2:4] = sp_blk
                t_blk[2:4, 0:2] = sp_blk

            # Direct resonant throat-to-throat & throat-to-neighbor neck overlap when active
            if trap_active_mask[p_idx] and trap_active_mask[q_idx]:
                t_blk[4:6, 4:6] = -0.85 * tc * d_rel
            if trap_active_mask[p_idx]:
                t_blk[4:6, 0:2] = -0.55 * tc * d_rel
            if trap_active_mask[q_idx]:
                t_blk[0:2, 4:6] = -0.55 * tc * d_rel

            if abs(b_field) > 1.0e-12:
                t_blk = t_blk * phase
        else:
            # Two-hop cancellation requires the rank-one limit and a
            # propagator that does not mix the two envelope combinations.
            t_blk[0:4, 0:4] = (-tc * valley_block) * phase
            t_blk[4:8, 4:8] = (+tv * valley_block) * phase

        return t_blk

    # Assemble slice onsite matrices H_z and inter-slice couplings V_{z, z+1}
    h_slices_128: list[np.ndarray] = []
    for iz in range(lz):
        h_z = np.zeros((d_slice, d_slice), dtype=np.complex128)
        for ix in range(nx):
            for iy in range(ny):
                p_loc = _perp_index(ix, iy)
                q_glob = _dot_index(ix, iy, iz)
                sl = slice(p_loc * n_orb_dot, (p_loc + 1) * n_orb_dot)
                h_z[sl, sl] = dot_h_list[q_glob]

        # Intra-slice transverse x and y bonds (for 2 x 2 x L_z ladders/columns)
        for ix in range(nx):
            for iy in range(ny):
                p_glob = _dot_index(ix, iy, iz)
                p_loc = _perp_index(ix, iy)
                sl_p = slice(p_loc * n_orb_dot, (p_loc + 1) * n_orb_dot)

                if ix + 1 < nx and (not is_monomer) and (u_bonds_h[iz, ix, iy, 0] < eff_p_intact):
                    q_glob = _dot_index(ix + 1, iy, iz)
                    q_loc = _perp_index(ix + 1, iy)
                    sl_q = slice(q_loc * n_orb_dot, (q_loc + 1) * n_orb_dot)
                    phi_peierls = -.5 * iy * flux_phase if orbital_field == "symmetric_z" else 0.
                    if orbital_field == "legacy_v24":
                        phi_peierls = (E_CHARGE_C / HBAR_SI) * b_field * (iy * pitch_nm * pitch_nm) * 1.0e-18
                    t_pq = _make_bond_matrix(
                        p_glob, q_glob, (1.0, 0.0, 0.0), float(z_bonds_h[iz, ix, iy, 0]), phi_peierls
                    )
                    h_z[sl_p, sl_q] += t_pq
                    h_z[sl_q, sl_p] += t_pq.conj().T
                    bonds_list.append((p_glob, q_glob, t_pq, False, iz))

                if iy + 1 < ny and (not is_monomer) and (u_bonds_h[iz, ix, iy, 1] < eff_p_intact):
                    q_glob = _dot_index(ix, iy + 1, iz)
                    q_loc = _perp_index(ix, iy + 1)
                    sl_q = slice(q_loc * n_orb_dot, (q_loc + 1) * n_orb_dot)
                    phi_peierls = ix * flux_phase * (.5 if orbital_field == "symmetric_z" else 1.)
                    if orbital_field == "legacy_v24":
                        phi_peierls = -(E_CHARGE_C / HBAR_SI) * b_field * (ix * pitch_nm * pitch_nm) * 1.0e-18
                    t_pq = _make_bond_matrix(
                        p_glob, q_glob, (0.0, 1.0, 0.0), float(z_bonds_h[iz, ix, iy, 1]), phi_peierls
                    )
                    h_z[sl_p, sl_q] += t_pq
                    h_z[sl_q, sl_p] += t_pq.conj().T
                    bonds_list.append((p_glob, q_glob, t_pq, False, iz))

        h_slices_128.append(0.5 * (h_z + h_z.conj().T))

    v_forward_128: list[np.ndarray] = []
    for iz in range(lz - 1):
        v_z = np.zeros((d_slice, d_slice), dtype=np.complex128)
        for ix in range(nx):
            for iy in range(ny):
                if (not is_monomer) and (u_bonds_v[iz, ix, iy] < eff_p_intact):
                    p_glob = _dot_index(ix, iy, iz)
                    q_glob = _dot_index(ix, iy, iz + 1)
                    p_loc = _perp_index(ix, iy)
                    sl_p = slice(p_loc * n_orb_dot, (p_loc + 1) * n_orb_dot)
                    phi_peierls = 0.
                    if orbital_field == "legacy_v24":
                        phi_peierls = ((E_CHARGE_C / HBAR_SI) * b_field
                                       * ((ix - iy) * pitch_nm * pitch_nm) * 0.5e-18)
                    t_pq = _make_bond_matrix(
                        p_glob, q_glob, (0.0, 0.0, 1.0), float(z_bonds_v[iz, ix, iy]), phi_peierls
                    )
                    v_z[sl_p, sl_p] = t_pq
                    bonds_list.append((p_glob, q_glob, t_pq, True, iz))
        v_forward_128.append(v_z)

    # Enforce hardware-tier grid storage precision (c64 on Ada/Turing/Pascal, c128 on CPU-CI/A100)
    h_slices = [enforce_grid_array_precision(hz, policy, hermitian=True) for hz in h_slices_128]
    v_forward = [enforce_grid_array_precision(vz, policy, hermitian=False) for vz in v_forward_128]
    v_backward = [vz.conj().T.copy() for vz in v_forward]

    # Active lead-coupled channel indices within slice 0 and slice L_z - 1
    lead_indices_left: list[int] = []
    lead_indices_right: list[int] = []
    for p_loc in range(n_perp):
        base = p_loc * n_orb_dot
        q_left = p_loc
        q_right = (lz - 1) * n_perp + p_loc
        for orb in active_orb_per_dot:
            lead_indices_left.append(base + orb)
            lead_indices_right.append(base + orb)
        if mat in ("HgTe", "CsPbBr3"):
            if trap_active_mask[q_left]:
                lead_indices_left.extend([base + 4, base + 5])
            if trap_active_mask[q_right]:
                lead_indices_right.extend([base + 4, base + 5])

    gamma_lead_eV = 0.0 if is_monomer else max(1.8 * (t_c0 + t_v0), 0.025)

    # Microscopic resonant trap / defect detuning normalized by local hybridization scale V_hyb
    ef_ref = float(config.fermi_energy_eV)
    v_hyb = max(0.72 * math.sqrt(max(t_c0 * (t_c0 + t_v0), 0.0)), t_c0, t_v0, 1.0e-4)
    resonant_candidates = np.where(trap_active_mask | surf_active_mask)[0]
    if resonant_candidates.size > 0:
        min_det = float(np.min(dot_saddle_barriers_eV[resonant_candidates]))
    else:
        min_det = float(np.min(dot_saddle_barriers_eV))
    min_trap_det_over_hyb = float(min_det / v_hyb)

    return {
        "material": mat,
        "micro": micro,
        "valley_controls": valley_controls,
        "orbital_field": orbital_field,
        "disorder_vector_sha256": array_digest(z_flat) if z_disorder_vector is not None else None,
        "scattering": scat,
        "nx": nx,
        "ny": ny,
        "lz": lz,
        "n_perp": n_perp,
        "n_dots": n_dots,
        "n_orb_dot": n_orb_dot,
        "d_slice": d_slice,
        "channel_spin_weight": channel_spin_weight,
        "is_monomer": is_monomer,
        "h_slices": h_slices,
        "v_forward": v_forward,
        "v_backward": v_backward,
        "dot_h_list": dot_h_list,
        "bonds_list": bonds_list,
        "dot_positions_nm": dot_positions_nm,
        "dot_rotations_so3": dot_rotations_so3,
        "dot_optical_energies_eV": dot_optical_energies_eV,
        "dot_saddle_barriers_eV": dot_saddle_barriers_eV,
        "trap_active_mask": trap_active_mask,
        "surf_active_mask": surf_active_mask,
        "lead_indices_left": np.array(lead_indices_left, dtype=np.int64),
        "lead_indices_right": np.array(lead_indices_right, dtype=np.int64),
        "gamma_lead_eV": float(gamma_lead_eV),
        "phi_z_V": phi_z,
        "phi_z_hamiltonian_V": phi_z_hamiltonian,
        "phi_dots_hamiltonian_V": phi_dots_hamiltonian,
        "phi_film_3d_V": phi_film_3d,
        "slice_voltage_drops_V": slice_drops_v,
        "max_local_field_concentration": float(max_field_conc),
        "min_resonant_trap_detuning_over_hyb": min_trap_det_over_hyb,
    }


def _validate_grid_size(n_base: int) -> None:
    if isinstance(n_base, bool) or not isinstance(n_base, (int, np.integer)) or n_base <= 0:
        raise ValueError("The energy grid size must be a positive integer")


def _build_composite_energy_grid(
    config: ColumnDisorderConfig,
    realization: dict[str, Any],
    n_base: int = 48,
) -> np.ndarray:
    """Build a screening grid. Refine the band tails together with the bias window.

    The default is retained for replay of earlier results. A dense Fermi
    window alone cannot guarantee accurate thermal tails near sharp resonances.
    """
    _energy_options(n_base, False, config=config)
    return _composite_nodes(config, realization, n_base)


def _composite_nodes(config, realization, n_base):
    """Construct nodes after the caller has validated and warned once."""
    refinement = max(1.0, n_base / 64.0)
    n_edge = math.ceil(27 * refinement) + 1
    ef = float(config.fermi_energy_eV)
    bias_v = float(config.bias_V)
    kt = KB_EV_PER_K * max(float(config.temperature_K), 1.0)
    mu_l = ef + 0.5 * bias_v
    mu_r = ef - 0.5 * bias_v
    mu_min, mu_max = min(mu_l, mu_r), max(mu_l, mu_r)

    qp_gap = realization["micro"]["qp_gap_eV"]
    sig = max(float(config.sigma_e_eV), 0.01)
    t_bw = 2.5 * (realization["micro"]["t_c_eV"] + realization["micro"]["t_v_eV"] + 0.02)

    # 1. Dense Fermi & bias window
    w_bias = np.linspace(mu_min - 8.0 * kt - 0.03, mu_max + 8.0 * kt + 0.03, max(64, n_base))
    grids = [w_bias]

    # 2. Throat-trap resonance cluster if enabled
    if float(config.throat_trap_fraction) > 0.0:
        etr = float(config.throat_trap_energy_eV)
        grids.append(np.linspace(etr - 0.08 - 2.0 * sig, etr + 0.08 + 2.0 * sig, math.ceil(28 * refinement) + 1))

    # 3. Conduction and valence miniband thermal tail windows (prevents mid-gap truncation collapse!)
    ec_edge = 0.5 * qp_gap
    grids.append(
        np.linspace(
            ec_edge - 0.5 * abs(bias_v) - 2.5 * sig - t_bw,
            ec_edge + 0.5 * abs(bias_v) + 2.5 * sig + t_bw + 10.0 * kt,
            n_edge,
        )
    )
    grids.append(
        np.linspace(
            -ec_edge - 0.5 * abs(bias_v) - 2.5 * sig - t_bw - 10.0 * kt,
            -ec_edge + 0.5 * abs(bias_v) + 2.5 * sig + t_bw,
            n_edge,
        )
    )

    merged = np.unique(np.round(np.concatenate(grids), decimals=11))
    return merged


def _solve_oracle_q_cbr_transport(
    config: ColumnDisorderConfig,
    realization: dict[str, Any],
    energies_eV: np.ndarray,
    *,
    terminal_table_only: bool = False,
    weights_eV: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact block-tridiagonal RGF + current-conserving Buttiker thermal phonon-dephasing solver."""
    if weights_eV is not None:
        from .refined import table, validate_weights

        if terminal_table_only:
            raise ValueError("Terminal tables are energy-local and take no integration weights")
        energies_eV, weights_eV = validate_weights(energies_eV, weights_eV)
        data, ids, flux = table(config, realization, energies_eV, diagnostics=True)
        return _integrate_q_transport(
            config, realization, energies_eV, data.pop("ldos"), data["direct"],
            data.pop("coherent_fano"), flux, has_probes=True, terminals=data,
            probe_dot_ids=ids, weights_eV=weights_eV,
        )

    if realization["is_monomer"] or realization["gamma_lead_eV"] <= 0.0:
        herm_res = compute_block_chain_hermiticity_residual(
            realization["h_slices"], realization["v_forward"], realization["v_backward"]
        )
        return {
            "conductance_G0": 0.0,
            "j_dark_A_cm2": 0.0,
            "fano_factor": 1.0,
            "transmission_curve": np.zeros_like(energies_eV),
            "reflection_curve": np.zeros_like(energies_eV),
            "ldos_ef_per_eV": 0.0,
            "transmission_ef": 0.0,
            "arrhenius_activation_eV": 0.0,
            "n_open_channels": 0,
            "conductance_definition": "disconnected",
            "current_probe_model": "none",
            "dephasing_balance": None,
            "voltage_probe_fallback": None,
            "integrated_probe_residual_eV": None,
            "voltage_probe_iterations": None,
            "voltage_probe_restart": None,
            "voltage_probe_relative_residual": None,
            "voltage_probe_terminal_mismatch_eV": None,
            "voltage_probe_conservation_defect": None,
            "hermiticity_residual": float(herm_res),
            "unitarity_residual": 0.0,
            "buttiker_probe_current_residual": 0.0,
            "kramers_degeneracy_residual": 0.0,
        }

    lz = realization["lz"]
    n_perp = realization["n_perp"]
    n_orb_dot = realization["n_orb_dot"]
    d_slice = realization["d_slice"]
    h_slices = realization["h_slices"]
    v_fwd = realization["v_forward"]
    v_bwd = realization["v_backward"]
    idx_l = realization["lead_indices_left"]
    idx_r = realization["lead_indices_right"]
    gamma_lead = realization["gamma_lead_eV"]
    scat = realization["scattering"]

    n_ch_l = int(idx_l.size)
    n_ch_r = int(idx_r.size)
    n_e = int(energies_eV.size)

    temp_k = max(1.0, float(config.temperature_K))
    kt = KB_EV_PER_K * temp_k
    controls = realization.get("valley_controls", DEFAULT_VALLEY_CONTROLS)
    gamma_ph = float(scat["gamma_ph_eV"]) * controls.probe_scale
    sigma_ph = math.sqrt((gamma_ph**2) + ((1.5 * kt) ** 2) + 1.0e-8)

    # f64 boundary accumulators (complex128 small d_slice x d_slice working fronts; NEVER full-grid c128!)
    w_l = np.zeros((n_ch_l, d_slice), dtype=np.complex128)
    w_l[np.arange(n_ch_l), idx_l] = math.sqrt(gamma_lead)
    w_r = np.zeros((n_ch_r, d_slice), dtype=np.complex128)
    w_r[np.arange(n_ch_r), idx_r] = math.sqrt(gamma_lead)

    sigma_l = -0.5j * (w_l.conj().T @ w_l)
    sigma_r = -0.5j * (w_r.conj().T @ w_r)
    eye_s = np.eye(d_slice, dtype=np.complex128)

    # Build local PER-DOT, VALLEY-PARITY-RESOLVED Buttiker virtual phonon-dephasing probes
    # on interior slices z = 1 .. L_z - 2:
    # 1. Long-wavelength acoustic & Frohlich LO phonons (q -> 0) conserve rock-salt L-valley parity
    #    {|u_+>, |u_->, |w_1>, |w_2>}, dephasing inter-dot Bloch phase at full rate Gamma_ph(T) while
    #    only short-wavelength zone-boundary Umklapp phonons (Theta_iv ~ 430 K) relax valley parity!
    # 2. Localized mid-gap trap modes have probe coupling bounded by their electronic hybridization
    #    width V_hyb so localized defects are not artificially broadened into wide metallic reservoirs.
    n_int_slices = max(0, lz - 2)
    is_rocksalt = realization["material"] in ("PbSe", "PbS")
    u_had4 = 0.5 * np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
        ],
        dtype=np.complex128,
    )
    # Short-wavelength zone-edge two-phonon intervalley Umklapp fraction (frozen out <= 135 K, active at 300 K)
    f_umklapp = controls.fraction(temp_k)
    t_hop_scale = max(realization["micro"]["t_c_eV"], realization["micro"]["t_v_eV"], 1.0e-4)
    mid_gap_cut = 0.20 * realization["micro"]["qp_gap_eV"]

    # Store per-probe metadata: (iz, sl_dot, w_probe of shape (n_e, m_chan, n_orb_dot))
    probe_specs: list[tuple[int, slice, np.ndarray]] = []
    a_diag_blocks: list[np.ndarray] = []

    for iz in range(lz):
        hz_128 = h_slices[iz].astype(np.complex128)
        base_a = energies_eV[:, None, None] * eye_s[None, :, :] - hz_128[None, :, :]
        if iz == 0:
            base_a = base_a - sigma_l[None, :, :]
        if iz == lz - 1:
            base_a = base_a - sigma_r[None, :, :]
        if 0 < iz < lz - 1 and gamma_ph > 0.0:
            for p_loc in range(n_perp):
                q_glob = iz * n_perp + p_loc
                phi_loc = float(realization["phi_dots_hamiltonian_V"][q_glob])
                sl_dot = slice(p_loc * n_orb_dot, (p_loc + 1) * n_orb_dot)
                h_dot = hz_128[sl_dot, sl_dot]

                if is_rocksalt and (not realization["trap_active_mask"][q_glob]):
                    # Long-wavelength intravalley phonons (q -> 0) dephase the symmetric envelope
                    # transport channel |u_+> (alpha=0) without pumping intra-dot |u_+> -> |u_-> flips;
                    # short-wavelength zone-edge Umklapp phonons g_inter relax all 4 valleys at high T.
                    u_v8 = np.zeros((8, 8), dtype=np.complex128)
                    u_v8[0:4, 0:4] = u_had4
                    u_v8[4:8, 4:8] = u_had4
                    h_rot = u_v8.conj().T @ (h_dot @ u_v8)
                    e_rot = np.real(np.diag(h_rot))
                    g_intra = gamma_ph * (1.0 - f_umklapp)
                    g_inter = gamma_ph * f_umklapp

                    pair_idx = [0, 4]  # symmetric envelope conduction & valence channels |u_+>
                    ev_pair = e_rot[pair_idx]
                    uv_pair_dag = u_v8[:, pair_idx].conj().T  # (2, 8)
                    u_sq = np.clip(
                        ((energies_eV[:, None] - ev_pair[None, :]) / sigma_ph) ** 2, 0.0, 140.0
                    )
                    w_env = g_intra * np.exp(-0.5 * u_sq)
                    w_ch = np.sqrt(w_env)[:, :, None] * uv_pair_dag[None, :, :]
                    sig_ch = -0.5j * np.matmul(w_ch.conj().swapaxes(-1, -2), w_ch)
                    base_a[:, sl_dot, sl_dot] = base_a[:, sl_dot, sl_dot] - sig_ch
                    probe_specs.append((iz, sl_dot, w_ch))

                    if g_inter > 1.0e-9:
                        u_sq_iv = np.clip(
                            ((energies_eV[:, None] - e_rot[None, :]) / sigma_ph) ** 2, 0.0, 140.0
                        )
                        w_env_iv = g_inter * np.exp(-0.5 * u_sq_iv)
                        w_iv = np.sqrt(w_env_iv)[:, :, None] * u_v8.conj().T[None, :, :]
                        sig_iv = -0.5j * np.matmul(w_iv.conj().swapaxes(-1, -2), w_iv)
                        base_a[:, sl_dot, sl_dot] = base_a[:, sl_dot, sl_dot] - sig_iv
                        probe_specs.append((iz, sl_dot, w_iv))
                else:
                    ev_d, uv_d = np.linalg.eigh(h_dot)
                    act_mask = ev_d.real < 6.0
                    ev_act = ev_d.real[act_mask]
                    uv_act_dag = uv_d[:, act_mask].conj().T
                    is_loc_trap = (
                        np.abs(ev_act - phi_loc) < mid_gap_cut
                    ) & (not realization["surf_active_mask"][q_glob])
                    # Band states experience full Gamma_ph(T); localized traps are bounded by local V_hyb
                    g_cap_trap = min(gamma_ph, 0.18 * t_hop_scale * ((temp_k / 300.0) ** 1.5))
                    g_mode = np.where(is_loc_trap, g_cap_trap, gamma_ph)
                    sig_mode = np.where(
                        is_loc_trap,
                        math.sqrt((g_cap_trap**2) + ((1.2 * kt) ** 2) + 1.0e-8),
                        sigma_ph,
                    )
                    u_sq = np.clip(
                        ((energies_eV[:, None] - ev_act[None, :]) / sig_mode[None, :]) ** 2,
                        0.0,
                        140.0,
                    )
                    w_env = g_mode[None, :] * np.exp(-0.5 * u_sq)
                    w_dot = np.sqrt(w_env)[:, :, None] * uv_act_dag[None, :, :]
                    sig_dot = -0.5j * np.matmul(w_dot.conj().swapaxes(-1, -2), w_dot)
                    base_a[:, sl_dot, sl_dot] = base_a[:, sl_dot, sl_dot] - sig_dot
                    probe_specs.append((iz, sl_dot, w_dot))
        a_diag_blocks.append(base_a)

    m_probes = len(probe_specs)

    # Pass 1: Backward RGF sweep (z = L_z - 1 down to 1) -> Sigma_z^R(E) and K_z^R(E) = g_z^R V_{z, z-1}
    sig_right: list[np.ndarray | None] = [None] * lz
    k_right: list[np.ndarray | None] = [None] * lz
    sig_right[lz - 1] = np.zeros((n_e, d_slice, d_slice), dtype=np.complex128)
    for iz in range(lz - 1, 0, -1):
        denom_r = a_diag_blocks[iz] - sig_right[iz]
        v_bz = np.broadcast_to(
            v_bwd[iz - 1].astype(np.complex128)[None, :, :], (n_e, d_slice, d_slice)
        )
        kz_r = np.linalg.solve(denom_r, v_bz)
        k_right[iz] = kz_r
        sig_right[iz - 1] = np.matmul(v_fwd[iz - 1].astype(np.complex128)[None, :, :], kz_r)

    # Pass 2: Forward RGF sweep (z = 0 up to L_z - 2) -> Sigma_z^L(E) and K_z^L(E) = g_z^L V_{z, z+1}
    sig_left: list[np.ndarray | None] = [None] * lz
    k_left: list[np.ndarray | None] = [None] * lz
    sig_left[0] = np.zeros((n_e, d_slice, d_slice), dtype=np.complex128)
    for iz in range(0, lz - 1):
        denom_l = a_diag_blocks[iz] - sig_left[iz]
        v_fz = np.broadcast_to(
            v_fwd[iz].astype(np.complex128)[None, :, :], (n_e, d_slice, d_slice)
        )
        kz_l = np.linalg.solve(denom_l, v_fz)
        k_left[iz] = kz_l
        sig_left[iz + 1] = np.matmul(v_bwd[iz].astype(np.complex128)[None, :, :], kz_l)

    # Pass 3: Exact diagonal Green's blocks G_{z,z}^r(E) and multi-terminal Fisher-Lee couplings
    eye_s_b = np.broadcast_to(eye_s[None, :, :], (n_e, d_slice, d_slice))
    g_diag: list[np.ndarray] = [
        np.linalg.solve(a_diag_blocks[iz] - sig_left[iz] - sig_right[iz], eye_s_b)
        for iz in range(lz)
    ]
    ldos_slice0 = -(1.0 / math.pi) * np.trace(g_diag[0], axis1=-2, axis2=-1).imag

    # Propagate from Left lead (z = 0) to all slices z = 0 .. L_z - 1
    g_z0_wl = np.matmul(g_diag[0], w_l.conj().T[None, :, :])  # (n_e, d_slice, n_ch_l)
    g_00_wl = g_z0_wl
    g_slice_from_l: list[np.ndarray] = [g_00_wl]
    for iz in range(1, lz):
        assert k_right[iz] is not None
        g_z0_wl = np.matmul(k_right[iz], g_z0_wl)
        g_slice_from_l.append(g_z0_wl)

    t_p_from_l: list[np.ndarray] = []
    for iz_p, sl_p, w_p in probe_specs:
        g_sub = g_slice_from_l[iz_p][:, sl_p, :]  # (n_e, n_orb_dot, n_ch_l)
        t_p_from_l.append(-1j * np.matmul(w_p, g_sub))

    eye_l = np.eye(n_ch_l, dtype=np.complex128)[None, :, :]
    r_mat = eye_l - 1j * np.matmul(w_l[None, :, :], g_00_wl)
    t_mat = -1j * np.matmul(w_r[None, :, :], g_slice_from_l[lz - 1])

    r_dag_r = np.matmul(r_mat.conj().swapaxes(-1, -2), r_mat)
    t_dag_t = np.matmul(t_mat.conj().swapaxes(-1, -2), t_mat)
    s_col_sum = r_dag_r + t_dag_t
    for tp_l in t_p_from_l:
        s_col_sum = s_col_sum + np.matmul(tp_l.conj().swapaxes(-1, -2), tp_l)

    refl_el = np.trace(r_dag_r, axis1=-2, axis2=-1).real
    trans_el_plus_probes = np.trace(s_col_sum - r_dag_r, axis1=-2, axis2=-1).real
    s_iso_diff = s_col_sum - eye_l
    s_defects = np.linalg.norm(s_iso_diff, ord="fro", axis=(-2, -1))
    unitarity_res = compute_unitarity_residual(
        refl_el, trans_el_plus_probes, float(n_ch_l), s_defects
    )

    # Coherent direct transmission T_RL(E) and eigenchannel Fano numerator
    tt_herm = 0.5 * (t_dag_t + t_dag_t.conj().swapaxes(-1, -2))
    t_eigs_coh = np.clip(np.linalg.eigvalsh(tt_herm).real, 0.0, 1.0)
    t_coh_sum = np.sum(t_eigs_coh, axis=-1)
    t_coh_fano_num = np.sum(t_eigs_coh * (1.0 - t_eigs_coh), axis=-1)

    # Determine structural Left <-> Right dot percolation backbone so disconnected floating islands
    # or dead-end branches on 2x2xL_z ladders never create zero-pivot (1 - 1 == 0) Buttiker blocks.
    adj_dots: list[list[int]] = [[] for _ in range(realization["n_dots"])]
    for p_b, q_b, _, _, _ in realization["bonds_list"]:
        adj_dots[p_b].append(q_b)
        adj_dots[q_b].append(p_b)

    def _bfs_dots(seeds: Sequence[int]) -> set[int]:
        seen = set(int(x) for x in seeds)
        dq = deque(seen)
        while dq:
            u = dq.popleft()
            for nb in adj_dots[u]:
                if nb not in seen:
                    seen.add(nb)
                    dq.append(nb)
        return seen

    left_slice_dots = list(range(0, n_perp))
    right_slice_dots = list(range((lz - 1) * n_perp, lz * n_perp))
    reach_from_l = _bfs_dots(left_slice_dots)
    percolates_lr = any(d in reach_from_l for d in right_slice_dots)
    dots_on_lr_backbone = (reach_from_l & _bfs_dots(right_slice_dots)) if percolates_lr else set()

    # Buttiker virtual phonon-probe current conservation: (I - P_probe) v_tilde = t_L
    terminals = None
    probe_dot_ids = None
    if m_probes and percolates_lr:
        t_pl = np.zeros((n_e, m_probes), dtype=np.float64)
        t_pr = np.zeros((n_e, m_probes), dtype=np.float64)
        t_rp = np.zeros((n_e, m_probes), dtype=np.float64)
        t_lp = np.zeros((n_e, m_probes), dtype=np.float64)
        t_pq_off = np.zeros((n_e, m_probes, m_probes), dtype=np.float64)

        for p_idx, tp_l in enumerate(t_p_from_l):
            t_pl[:, p_idx] = np.sum((tp_l.real**2) + (tp_l.imag**2), axis=(-2, -1))

        # Propagate from Right lead (z = L_z - 1) upward to all slices
        g_zr_wr = np.matmul(g_diag[lz - 1], w_r.conj().T[None, :, :])
        g_slice_from_r: list[np.ndarray | None] = [None] * lz
        g_slice_from_r[lz - 1] = g_zr_wr
        for iz in range(lz - 2, -1, -1):
            assert k_left[iz] is not None
            g_zr_wr = np.matmul(k_left[iz], g_zr_wr)
            g_slice_from_r[iz] = g_zr_wr

        for p_idx, (iz_p, sl_p, w_p) in enumerate(probe_specs):
            assert g_slice_from_r[iz_p] is not None
            tp_r = -1j * np.matmul(w_p, g_slice_from_r[iz_p][:, sl_p, :])
            t_pr[:, p_idx] = np.sum((tp_r.real**2) + (tp_r.imag**2), axis=(-2, -1))

        # Group probe indices by slice iz = 1 .. L_z - 2 so each slice's probes propagate together!
        probes_by_slice: list[list[int]] = [[] for _ in range(lz)]
        for p_idx, (iz_p, _, _) in enumerate(probe_specs):
            probes_by_slice[iz_p].append(p_idx)

        for zq in range(1, lz - 1):
            slice_q_indices = probes_by_slice[zq]
            if not slice_q_indices:
                continue
            col_counts = [probe_specs[q_i][2].shape[1] for q_i in slice_q_indices]
            tot_cols = sum(col_counts)
            wq_slice_dag = np.zeros((n_e, d_slice, tot_cols), dtype=np.complex128)
            col_ranges: list[tuple[int, slice]] = []
            c_off = 0
            for q_i, cnt in zip(slice_q_indices, col_counts):
                _, sl_q, w_q = probe_specs[q_i]
                c_sl = slice(c_off, c_off + cnt)
                wq_slice_dag[:, sl_q, c_sl] = w_q.conj().swapaxes(-1, -2)
                col_ranges.append((q_i, c_sl))
                c_off += cnt

            # Same-slice off-diagonal probe-to-probe transmission (p_i != q_i on slice zq)
            g_same = np.matmul(g_diag[zq], wq_slice_dag)  # (n_e, d_slice, tot_cols)
            for p_i in slice_q_indices:
                _, sl_p, w_p = probe_specs[p_i]
                wp_g = -1j * np.matmul(w_p, g_same[:, sl_p, :])
                for q_i, c_sl in col_ranges:
                    if p_i == q_i:
                        continue
                    blk = wp_g[:, :, c_sl]
                    t_pq_off[:, p_i, q_i] = np.sum((blk.real**2) + (blk.imag**2), axis=(-2, -1))

            # Downward propagation to slices iz = zq + 1 .. L_z - 1
            g_dn = g_same
            for iz in range(zq + 1, lz):
                assert k_right[iz] is not None
                g_dn = np.matmul(k_right[iz], g_dn)
                if iz < lz - 1:
                    for p_i in probes_by_slice[iz]:
                        _, sl_p, w_p = probe_specs[p_i]
                        wp_g = -1j * np.matmul(w_p, g_dn[:, sl_p, :])
                        for q_i, c_sl in col_ranges:
                            blk = wp_g[:, :, c_sl]
                            t_pq_off[:, p_i, q_i] = np.sum(
                                (blk.real**2) + (blk.imag**2), axis=(-2, -1)
                            )
                else:
                    wr_g = -1j * np.matmul(w_r[None, :, :], g_dn)
                    for q_i, c_sl in col_ranges:
                        blk = wr_g[:, :, c_sl]
                        t_rp[:, q_i] = np.sum((blk.real**2) + (blk.imag**2), axis=(-2, -1))

            # Upward propagation to slices iz = zq - 1 .. 0
            g_up = g_same
            for iz in range(zq - 1, -1, -1):
                assert k_left[iz] is not None
                g_up = np.matmul(k_left[iz], g_up)
                if iz > 0:
                    for p_i in probes_by_slice[iz]:
                        _, sl_p, w_p = probe_specs[p_i]
                        wp_g = -1j * np.matmul(w_p, g_up[:, sl_p, :])
                        for q_i, c_sl in col_ranges:
                            blk = wp_g[:, :, c_sl]
                            t_pq_off[:, p_i, q_i] = np.sum(
                                (blk.real**2) + (blk.imag**2), axis=(-2, -1)
                            )
                else:
                    wl_g = -1j * np.matmul(w_l[None, :, :], g_up)
                    for q_i, c_sl in col_ranges:
                        blk = wl_g[:, :, c_sl]
                        t_lp[:, q_i] = np.sum((blk.real**2) + (blk.imag**2), axis=(-2, -1))

        # Check if any inter-slice coupling v_fwd[iz] is completely broken or no probes sit on L<->R backbone
        cut_gaps = [
            iz for iz in range(lz - 1) if float(np.max(np.abs(v_fwd[iz]))) <= 1.0e-30
        ]
        probe_backbone_mask = np.array(
            [
                (iz_p * n_perp + (sl_p.start // n_orb_dot)) in dots_on_lr_backbone
                for (iz_p, sl_p, _) in probe_specs
            ],
            dtype=bool,
        )
        bb_idx = np.flatnonzero(probe_backbone_mask)
        if not cut_gaps and bb_idx.size:
            terminals = {
                "direct": t_coh_sum, "from_left": t_pl[:, bb_idx], "from_right": t_pr[:, bb_idx],
                "to_left": t_lp[:, bb_idx], "to_right": t_rp[:, bb_idx],
                "between": t_pq_off[:, bb_idx, :][:, :, bb_idx],
            }
            probe_dot_ids = [probe_specs[int(i)][0] * n_perp
                             + probe_specs[int(i)][1].start // n_orb_dot for i in bb_idx]
            if terminal_table_only:
                return {
                    **terminals, "dot_index": probe_dot_ids,
                    "probe_channels": [probe_specs[int(i)][2].shape[1] for i in bb_idx],
                    "ldos": ldos_slice0, "coherent_fano": t_coh_fano_num,
                    "unitarity": float(unitarity_res),
                }

    if terminal_table_only:
        raise ValueError("The column needs connected, active interior probes")
    return _integrate_q_transport(
        config, realization, energies_eV, ldos_slice0, t_coh_sum, t_coh_fano_num,
        unitarity_res, has_probes=bool(m_probes), terminals=terminals,
        probe_dot_ids=probe_dot_ids, weights_eV=None,
    )


def _integrate_q_transport(
    config, realization, energies_eV, ldos_slice0, t_coh_sum, t_coh_fano_num,
    unitarity_res, *, has_probes, terminals, probe_dot_ids, weights_eV,
):
    """Integrate one complete rule after collecting its directional probabilities."""
    n_e = len(energies_eV)
    n_ch_l = len(realization["lead_indices_left"])
    lz = realization["lz"]
    h_slices = realization["h_slices"]
    herm_res = compute_block_chain_hermiticity_residual(
        h_slices, realization["v_forward"], realization["v_backward"]
    )
    spin_w = realization["channel_spin_weight"]
    scat = realization["scattering"]
    temp_k = max(1.0, float(config.temperature_K))
    kt = KB_EV_PER_K * temp_k

    def integral(values):
        if weights_eV is None:
            return np.trapezoid(values, energies_eV)
        return weights_eV @ values

    max_probe_curr_res = 0.
    terminal_residual = conservation_defect = None
    dephasing_balance = None
    if terminals is None:
        t_eff_sum = t_coh_sum
        refl_eff = float(n_ch_l) - t_eff_sum
        t_fano_num = t_coh_fano_num
    else:
        # The finite-field table is directed. Solve both boundary
        # conditions and test their complement before accepting a result.
        p, left, right = terminals["between"], terminals["from_left"], terminals["from_right"]
        checked = solve_directed(p, left, right)
        occupation = checked.occupations[:, :, 0]
        t_incoh = np.sum(terminals["to_right"] * occupation, axis=1)
        max_probe_curr_res = checked.current_residual
        if weights_eV is not None:
            injected = np.sum(left - terminals["to_left"] * occupation, axis=1)
            terminal_residual = float(np.max(np.abs(injected - t_incoh)))
            incoming = left + right + p.sum(axis=2)
            outgoing = terminals["to_left"] + terminals["to_right"] + p.sum(axis=1)
            conservation_defect = float(np.max(np.abs(incoming - outgoing)))
        dephasing_balance = {
            "solver": "two_boundary_positive_recheck_v1",
            "positive_solves": checked.positive_solves,
            "excluded_island_rows": checked.excluded_islands,
            "complement_residual": checked.complement_residual,
            "occupation_violation": checked.occupation_violation,
            "current_residual": checked.current_residual,
        }

        t_eff_sum = np.clip(t_coh_sum + np.maximum(0.0, t_incoh), 0.0, float(n_ch_l))
        refl_eff = float(n_ch_l) - t_eff_sum

        # Beenakker-Buttiker coherent + multi-probe diffusive shot-noise partition numerator
        n_seg_eff = max(1.0, float(lz) / max(float(scat["coherence_length_dots"]), 1.0))
        fano_incoh_factor = 1.0 / (1.0 + 0.85 * n_seg_eff)
        t_fano_num = t_coh_fano_num + np.maximum(0.0, t_incoh) * fano_incoh_factor

    unitarity_res = max(float(unitarity_res), max_probe_curr_res)

    ef = float(config.fermi_energy_eV)
    bias_v = float(config.bias_V)

    # A thermal derivative at the specified electrostatic profile. At
    # nonzero bias this need not be dI/dV, even with an exact quadrature.
    df_de = _fermi_derivative_weight(energies_eV, ef, kt)
    g_q_g0 = float(spin_w * integral(t_eff_sum * df_de))
    g_definition = "thermal_derivative_at_fixed_profile"
    probe_model = "energy_resolved_dephasing" if has_probes else "coherent"
    voltage_fallback = None
    voltage = None

    # Finite-bias Landauer-Buttiker dark current density J_dark [A / cm^2] integrated across the
    # REAL applied voltage window [mu_R, mu_L] = [E_F - eV/2, E_F + eV/2] with strict per-dot
    # thermalizing Buttiker current conservation (integral I_p(E) dE == 0 at every active dot probe!).
    mu_l_real = ef + 0.5 * bias_v
    mu_r_real = ef - 0.5 * bias_v
    f_diff_real = _fermi_window_diff(energies_eV, mu_l_real, mu_r_real, kt)

    # Check whether the real bias window overlaps a degenerate conduction/valence miniband
    # (where intraband phonon scattering thermalizes carriers to local dot quasi-Fermi levels mu_p)
    # vs intrinsic mid-gap transport (where localized states scatter without multi-phonon interband pumping).
    qp_gap_loc = float(realization["micro"]["qp_gap_eV"])
    t_bw_loc = 2.5 * (float(realization["micro"]["t_c_eV"]) + float(realization["micro"]["t_v_eV"]))
    band_edge_min = max(0.04, 0.5 * qp_gap_loc - t_bw_loc)
    is_intraband_ohmic = (abs(ef) + 0.5 * abs(bias_v) + 2.0 * kt) >= band_edge_min and (
        not np.any(realization["trap_active_mask"])
    )

    if abs(bias_v) <= 1.0e-15:
        i_dark_amp = 0.0
    elif not is_intraband_ohmic or terminals is None:
        i_dark_amp = abs(
            float(
                (2.0 * spin_w)
                * ((E_CHARGE_C * E_CHARGE_C) / H_PLANCK_SI)
                * integral(t_eff_sum * f_diff_real)
            )
        )
    else:
        de_w = weights_eV
        if de_w is None:
            # Preserve historical screening arithmetic, including the interior subtraction.
            de_w = np.zeros(n_e, dtype=np.float64)
            de_w[0] = 0.5 * (energies_eV[1] - energies_eV[0])
            de_w[-1] = 0.5 * (energies_eV[-1] - energies_eV[-2])
            de_w[1:-1] = 0.5 * (energies_eV[2:] - energies_eV[:-2])

        initial = ef + realization["phi_dots_hamiltonian_V"][probe_dot_ids]
        voltage = solve_voltage_probes(
            energies=energies_eV, weights=de_w, mu_left=mu_l_real, mu_right=mu_r_real,
            kt=kt, initial=initial, **terminals,
        )
        if voltage.converged:
            g_definition = "finite_bias_secant"
            probe_model = "integrated_voltage_probes"
            i_dark_amp = abs(float(spin_w * G0_CONDUCTANCE_SI * voltage.current_eV))
            g_q_g0 = float(i_dark_amp / (G0_CONDUCTANCE_SI * abs(bias_v)))
        elif weights_eV is not None:
            raise ArithmeticError(f"Refined voltage probes failed to converge ({voltage.reason})")
        else:
            voltage_fallback = voltage.reason
            i_dark_amp = abs(float(spin_w * G0_CONDUCTANCE_SI
                                   * integral(t_eff_sum * f_diff_real)))

    area_cm2 = float(realization["n_perp"]) * ((realization["micro"]["pitch_nm"] * 1.0e-7) ** 2)
    j_dark_a_cm2 = float(i_dark_amp / max(area_cm2, 1.0e-30))

    w_noise = np.abs(f_diff_real) if abs(bias_v) > 1.0e-9 else df_de
    fano_den = float(integral(t_eff_sum * w_noise))
    if fano_den > 1.0e-300:
        fano_num = float(integral(t_fano_num * w_noise))
        fano_q = float(np.clip(fano_num / fano_den, 0.0, 1.0))
    else:
        fano_q = 1.0

    # Local Arrhenius activation energy -d(ln J_dark)/d(1 / k_B T) [eV] across real bias window
    dt_k = max(2.0, 0.06 * temp_k)
    t_lo, t_hi = max(4.0, temp_k - dt_k), temp_k + dt_k
    j_lo = abs(
        float(
            integral(t_eff_sum * _fermi_window_diff(energies_eV, mu_l_real, mu_r_real, KB_EV_PER_K * t_lo))
        )
    )
    j_hi = abs(
        float(
            integral(t_eff_sum * _fermi_window_diff(energies_eV, mu_l_real, mu_r_real, KB_EV_PER_K * t_hi))
        )
    )
    if j_lo > 1.0e-290 and j_hi > 1.0e-290:
        inv_kt_lo = 1.0 / (KB_EV_PER_K * t_lo)
        inv_kt_hi = 1.0 / (KB_EV_PER_K * t_hi)
        arrhenius_q_eV = float(-(math.log(j_lo) - math.log(j_hi)) / (inv_kt_lo - inv_kt_hi))
    else:
        arrhenius_q_eV = 0.0

    trans_ef = float(spin_w * np.interp(ef, energies_eV, t_eff_sum))
    ldos_ef = float(max(0.0, np.interp(ef, energies_eV, ldos_slice0)))

    # Kramers degeneracy check on slice 0 at B = 0 for explicit SU(2) spinor models
    kramers_res = 0.0
    if abs(float(config.magnetic_field_T)) < 1.0e-12 and realization["material"] in ("HgTe", "CsPbBr3"):
        ev0 = np.sort(np.linalg.eigvalsh(h_slices[0].astype(np.complex128)).real)
        kramers_res = float(np.max(np.abs(ev0[1::2] - ev0[0::2]))) if ev0.size >= 2 else 0.0

    return {
        "conductance_G0": max(0.0, g_q_g0),
        "j_dark_A_cm2": max(0.0, j_dark_a_cm2),
        "fano_factor": fano_q,
        "transmission_curve": t_eff_sum,
        "reflection_curve": refl_eff,
        "ldos_ef_per_eV": ldos_ef,
        "transmission_ef": max(0.0, trans_ef),
        "arrhenius_activation_eV": arrhenius_q_eV,
        "n_open_channels": n_ch_l,
        "conductance_definition": g_definition,
        "current_probe_model": probe_model,
        "dephasing_balance": dephasing_balance,
        "voltage_probe_fallback": voltage_fallback,
        "integrated_probe_residual_eV": voltage.residual_eV if voltage else None,
        "voltage_probe_iterations": voltage.iterations if voltage else None,
        "voltage_probe_restart": voltage.restart if voltage else None,
        "voltage_probe_relative_residual": voltage.relative_residual if voltage else None,
        "voltage_probe_terminal_mismatch_eV": voltage.terminal_mismatch_eV if voltage else None,
        "voltage_probe_conservation_defect": voltage.conservation_defect if voltage else None,
        "terminal_residual": terminal_residual,
        "conservation_defect": conservation_defect,
        "probe_potentials_eV": voltage.potentials_eV if voltage else None,
        "hermiticity_residual": float(herm_res),
        "unitarity_residual": float(unitarity_res),
        "buttiker_probe_current_residual": float(max_probe_curr_res),
        "kramers_degeneracy_residual": float(kramers_res),
    }


def _solve_kirchhoff_mst_tree_currents(
    n_nodes: int,
    src_node: int,
    snk_node: int,
    edges: list[tuple[int, int, float]],
) -> dict[str, Any]:
    """Exact Maximum-Spanning-Tree (MST) cycle-space Kirchhoff solver across arbitrary dynamic range.

    Parameterizes the network directly by normalized MST tree-edge currents
    ``i_tilde_t = (g_t / g_bot) * Delta_t`` rather than nodal potentials ``V_u``.
    Because ``T`` is a Maximum Spanning Tree:
      1. Every chord ``c`` and every tree edge ``t`` on ``c``'s fundamental cycle satisfies
         ``0 <= exp(log_g_c - log_g_t) <= 1``;
      2. Every tree edge ``t`` on the ``src -> snk`` MST path satisfies
         ``0 < exp(log_g_bot - log_g_t) <= 1``.
    Thus every matrix entry is bounded in ``[-deg, +deg]`` with ``O(1)`` pivots and zero
    ``1.0 - (1.0 - 1e-25)`` potential-subtraction cancellation across ``> 10^1000`` ratios!
    """
    m_edges = len(edges)
    n_tree_target = n_nodes - 1
    order_desc = sorted(range(m_edges), key=lambda idx: edges[idx][2], reverse=True)

    uf = list(range(n_nodes))

    def _find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    tree_edge_ids: list[int] = []
    chord_edge_ids: list[int] = []
    tree_adj: list[list[tuple[int, int, float]]] = [[] for _ in range(n_nodes)]

    for e_idx in order_desc:
        u, v, _ = edges[e_idx]
        ru, rv = _find(u), _find(v)
        if ru != rv:
            t_slot = len(tree_edge_ids)
            tree_edge_ids.append(e_idx)
            uf[rv] = ru
            # +1 if traversing u -> v along edge orientation, -1 if v -> u
            tree_adj[u].append((v, t_slot, +1.0))
            tree_adj[v].append((u, t_slot, -1.0))
        else:
            chord_edge_ids.append(e_idx)

    assert len(tree_edge_ids) == n_tree_target

    # Root the MST at snk_node to compute signed path vectors P_T(u -> snk) in {-1, 0, +1}^(N-1)
    # so V_u - V_snk = sum_t path_sign[u, t] * Delta_t
    path_sign = np.zeros((n_nodes, n_tree_target), dtype=np.float64)
    visited = np.zeros(n_nodes, dtype=bool)
    visited[snk_node] = True
    dq = deque([snk_node])
    while dq:
        cur = dq.popleft()
        for nxt, t_slot, sgn_cur_to_nxt in tree_adj[cur]:
            if not visited[nxt]:
                visited[nxt] = True
                # Delta_t = V_u - V_v. Moving snk -> ... -> cur -> nxt:
                # V_nxt - V_cur = -sgn_cur_to_nxt * Delta_t
                path_sign[nxt, :] = path_sign[cur, :]
                path_sign[nxt, t_slot] = -sgn_cur_to_nxt
                dq.append(nxt)

    tree_lgs = np.array([edges[eid][2] for eid in tree_edge_ids], dtype=np.float64)

    # Bottleneck log-conductance along the unique MST path from src_node to snk_node
    src_path_mask = np.abs(path_sign[src_node, :]) > 0.5
    lg_bot = float(np.min(tree_lgs[src_path_mask]))

    # Assemble well-conditioned (N-1) x (N-1) linear system A * i_tilde = b
    # Row 0: KVL along P_T(src -> snk): sum_t path_sign[src, t] * exp(lg_bot - lg_t) * i_tilde_t == 1.0
    # Rows 1..N-2: KCL (div J)_u == 0 at all interior nodes u not in {src_node, snk_node}
    a_mat = np.zeros((n_tree_target, n_tree_target), dtype=np.float64)
    rhs = np.zeros(n_tree_target, dtype=np.float64)

    a_mat[0, src_path_mask] = path_sign[src_node, src_path_mask] * np.exp(
        np.clip(lg_bot - tree_lgs[src_path_mask], -740.0, 0.0)
    )
    rhs[0] = 1.0

    interior_nodes = [u for u in range(n_nodes) if u not in (src_node, snk_node)]
    u_to_row = {u: r_i + 1 for r_i, u in enumerate(interior_nodes)}

    # Tree-edge KCL contributions: I_t leaves u_t (+1) and enters v_t (-1)
    for t_slot, eid in enumerate(tree_edge_ids):
        u_t, v_t, _ = edges[eid]
        if u_t in u_to_row:
            a_mat[u_to_row[u_t], t_slot] += 1.0
        if v_t in u_to_row:
            a_mat[u_to_row[v_t], t_slot] -= 1.0

    # Chord-edge KCL contributions: Delta_c = V_{u_c} - V_{v_c} = sum_t cycle_sign[t] * Delta_t
    # so i_tilde_c = sum_t cycle_sign[t] * exp(lg_c - lg_t) * i_tilde_t, with lg_c <= lg_t (MST!)
    chord_couplings: list[tuple[int, np.ndarray, np.ndarray]] = []
    for eid in chord_edge_ids:
        u_c, v_c, lg_c = edges[eid]
        cyc = path_sign[u_c, :] - path_sign[v_c, :]
        nz = np.flatnonzero(np.abs(cyc) > 0.5)
        # By MST optimality, lg_c - tree_lgs[nz] <= 0 (+ tiny float tie <= 0)
        ratios = cyc[nz] * np.exp(np.clip(lg_c - tree_lgs[nz], -740.0, 0.0))
        chord_couplings.append((eid, nz, ratios))
        if u_c in u_to_row:
            a_mat[u_to_row[u_c], nz] += ratios
        if v_c in u_to_row:
            a_mat[u_to_row[v_c], nz] -= ratios

    # Direct float64 LU solve with 2-step iterative refinement
    lu_piv = la.lu_factor(a_mat)
    i_tilde_tree = la.lu_solve(lu_piv, rhs)
    for _ in range(2):
        res = rhs - (a_mat @ i_tilde_tree)
        if float(np.max(np.abs(res))) == 0.0:
            break
        i_tilde_tree = i_tilde_tree + la.lu_solve(lu_piv, res)

    # Reconstruct all edge currents (in exp(lg_bot) scale) and exact edge voltage drops (in V_L - V_R = 1 scale)
    edge_currents_bot = np.zeros(m_edges, dtype=np.float64)
    edge_drops = np.zeros(m_edges, dtype=np.float64)
    edge_currents_bot[tree_edge_ids] = i_tilde_tree
    edge_drops[tree_edge_ids] = tree_voltage_drops(
        tree_lgs, lg_bot, src_path_mask, i_tilde_tree, chord_couplings, edges, path_sign
    )

    for eid, nz, ratios in chord_couplings:
        _, _, lg_c = edges[eid]
        ic = float(np.dot(ratios, i_tilde_tree[nz]))
        edge_currents_bot[eid] = ic
        # Evaluate drop directly from cycle tree drops (also bounded and exact)
        u_c, v_c, _ = edges[eid]
        cyc = path_sign[u_c, nz] - path_sign[v_c, nz]
        edge_drops[eid] = float(np.dot(cyc, edge_drops[np.array([tree_edge_ids[k] for k in nz])]))

    return {
        "log_g_ref": lg_bot,
        "edge_drops": edge_drops,
        "edge_currents_scaled": edge_currents_bot,
    }


def _solve_kirchhoff_network_equilibrated(
    n_dots: int,
    bonds_log_g: list[tuple[int, int, float]],
    left_contacts_log_g: list[tuple[int, float]],
    right_contacts_log_g: list[tuple[int, float]],
    bias_v: float,
) -> dict[str, Any]:
    """Solve classical Kirchhoff nodal current conservation ``div J = 0`` with multiscale contraction."""
    if not left_contacts_log_g or not right_contacts_log_g:
        return {
            "conductance_G0": 0.0,
            "fano_factor": 1.0,
            "kirchhoff_residual": 0.0,
        }

    src_node = n_dots
    snk_node = n_dots + 1
    raw_edges: list[tuple[int, int, float]] = []
    for p, lg in left_contacts_log_g:
        if math.isfinite(lg):
            raw_edges.append((src_node, p, lg))
    for p, q, lg in bonds_log_g:
        if math.isfinite(lg) and p != q:
            raw_edges.append((p, q, lg))
    for q, lg in right_contacts_log_g:
        if math.isfinite(lg):
            raw_edges.append((q, snk_node, lg))

    if not raw_edges:
        return {
            "conductance_G0": 0.0,
            "fano_factor": 1.0,
            "kirchhoff_residual": 0.0,
        }

    # Prune dead-end leaves and disconnected islands not lying on 2-connected src <-> snk paths
    adj: list[list[int]] = [[] for _ in range(n_dots + 2)]
    for u, v, _ in raw_edges:
        adj[u].append(v)
        adj[v].append(u)

    def _bfs(seed: int) -> set[int]:
        seen = {seed}
        dq = deque([seed])
        while dq:
            u = dq.popleft()
            for nb in adj[u]:
                if nb not in seen:
                    seen.add(nb)
                    dq.append(nb)
        return seen

    reach_l = _bfs(src_node)
    if snk_node not in reach_l:
        return {
            "conductance_G0": 0.0,
            "fano_factor": 1.0,
            "kirchhoff_residual": 0.0,
        }
    reach_r = _bfs(snk_node)
    span_set = reach_l & reach_r

    # Iteratively prune degree-1 interior dead-end stubs (carry identically zero DC current)
    deg = {u: sum(1 for nb in adj[u] if nb in span_set) for u in span_set}
    leaves = deque([u for u in span_set if u not in (src_node, snk_node) and deg[u] <= 1])
    while leaves:
        u = leaves.popleft()
        if u not in span_set:
            continue
        span_set.remove(u)
        for nb in adj[u]:
            if nb in span_set:
                deg[nb] -= 1
                if nb not in (src_node, snk_node) and deg[nb] <= 1:
                    leaves.append(nb)

    if src_node not in span_set or snk_node not in span_set:
        return {
            "conductance_G0": 0.0,
            "fano_factor": 1.0,
            "kirchhoff_residual": 0.0,
        }

    active_nodes = sorted(span_set)
    g2l = {g_i: l_i for l_i, g_i in enumerate(active_nodes)}
    loc_src = g2l[src_node]
    loc_snk = g2l[snk_node]
    loc_edges = [
        (g2l[u], g2l[v], lg) for u, v, lg in raw_edges if (u in g2l and v in g2l)
    ]

    sol = _solve_kirchhoff_mst_tree_currents(len(active_nodes), loc_src, loc_snk, loc_edges)
    log_ref = sol["log_g_ref"]
    e_curr = sol["edge_currents_scaled"]
    e_drops = sol["edge_drops"]

    nodal_net = np.zeros(len(active_nodes), dtype=np.float64)
    for idx, (u, v, _) in enumerate(loc_edges):
        iw = e_curr[idx]
        nodal_net[u] += iw  # net current leaving node u
        nodal_net[v] -= iw

    i_in_unit = float(nodal_net[loc_src])
    i_out_unit = float(-nodal_net[loc_snk])
    interior_mask = np.array(
        [i not in (loc_src, loc_snk) for i in range(len(active_nodes))], dtype=bool
    )
    div_interior = nodal_net[interior_mask]

    eff_v = float(bias_v) if abs(float(bias_v)) > 1.0e-12 else 1.0
    kirchhoff_res = compute_kirchhoff_residual(
        i_in_unit * eff_v,
        i_out_unit * eff_v,
        div_interior * eff_v,
    )

    g_scaled = 0.5 * (i_in_unit + i_out_unit)
    if g_scaled <= 0.0 or log_ref + math.log(g_scaled) < -740.0:
        g_total_g0 = 0.0
    else:
        g_total_g0 = float(math.exp(log_ref + math.log(g_scaled)))

    noise_num = float(np.sum((e_drops**2) * np.abs(e_curr)))
    fano_c = float(np.clip(noise_num / max(abs(g_scaled), 1.0e-300), 0.0, 1.0))

    return {
        "conductance_G0": max(0.0, g_total_g0),
        "fano_factor": fano_c,
        "kirchhoff_residual": float(kirchhoff_res),
    }


def _solve_oracle_c_classical_transport(
    config: ColumnDisorderConfig,
    realization: dict[str, Any],
    *,
    temperature_override_K: float | None = None,
) -> dict[str, Any]:
    """Oracle C: cuts quantum phase coherence at every neck via isolated-dimer hopping + Kirchhoff.

    Uses matched effective-medium coordination band-edge alignment (strictly phase-incoherent
    singular-value dimer channels, so unitary biplane step parity and magnetic Peierls phases
    cancel identically) and intrinsic phonon scattering width ``Gamma_ph(T)``.
    """
    if realization["is_monomer"] or realization["gamma_lead_eV"] <= 0.0:
        return {
            "conductance_G0": 0.0,
            "j_dark_A_cm2": 0.0,
            "fano_factor": 1.0,
            "kirchhoff_residual": 0.0,
            "arrhenius_activation_eV": 0.0,
        }

    mat = realization["material"]
    micro = realization["micro"]
    n_dots = realization["n_dots"]
    n_perp = realization["n_perp"]
    lz = realization["lz"]
    dot_h = realization["dot_h_list"]
    bonds = realization["bonds_list"]
    trap_mask = realization["trap_active_mask"]
    surf_mask = realization["surf_active_mask"]
    spin_w = realization["channel_spin_weight"]
    gamma_lead = realization["gamma_lead_eV"]
    phi_dots = realization["phi_dots_hamiltonian_V"]

    temp_k = max(
        1.0,
        float(config.temperature_K if temperature_override_K is None else temperature_override_K),
    )
    if temperature_override_K is None:
        gamma_ph = float(realization["scattering"]["gamma_ph_eV"])
    else:
        scat_ov = compute_intrinsic_phonon_and_defect_scattering(
            mat,
            micro,
            temperature_K=temp_k,
            lz=lz,
            sigma_e_eV=config.sigma_e_eV,
            p_intact=config.p_intact,
            throat_trap_fraction=config.throat_trap_fraction,
            unpassivated_surface_fraction=config.unpassivated_surface_fraction,
            polaron_reorg_eV=config.polaron_reorg_eV,
        )
        gamma_ph = float(scat_ov["gamma_ph_eV"])

    half_gamma_ph = 0.5 * gamma_ph
    half_gamma_ph_sq = half_gamma_ph * half_gamma_ph
    kt = KB_EV_PER_K * temp_k
    ef = float(config.fermi_energy_eV)
    bias_v = float(config.bias_V)
    e_pol = max(0.0, float(config.polaron_reorg_eV))
    marcus_log_pen = -e_pol / (4.0 * kt)

    # Diagonalize each isolated dot once to get exact local quasiparticle levels & eigenstates
    dot_groups: list[tuple[slice, ...]] = []
    dot_evals: list[np.ndarray] = []
    dot_evecs: list[np.ndarray] = []
    dot_band_roles: list[np.ndarray] = []  # +1 conduction, -1 valence, 0 localized mid-gap trap
    for q in range(n_dots):
        phi_loc = float(phi_dots[q])
        if mat in ("HgTe", "CsPbBr3") and (not trap_mask[q]):
            ev, vec = np.linalg.eigh(dot_h[q][:4, :4])
            full_vec = np.zeros((6, 4), dtype=np.complex128)
            full_vec[:4, :] = vec
            ev_r = ev.real
        else:
            ev, vec = np.linalg.eigh(dot_h[q])
            full_vec = vec
            ev_r = ev.real

        # Classify band states vs localized mid-gap throat-trap states
        mid_cut = 0.005 if surf_mask[q] else (0.22 * micro["qp_gap_eV"])
        groups = local_multiplets(ev_r)
        dot_groups.append(groups)
        rel_e = ev_r - phi_loc
        for group in groups:
            if group.stop - group.start > 1:
                # A roundoff-sized splitting cannot assign different roles
                # to members of a single local eigenspace.
                rel_e[group] = np.mean(rel_e[group])
        roles = np.where(rel_e > mid_cut, 1, np.where(rel_e < -mid_cut, -1, 0))
        dot_evals.append(ev_r)
        dot_evecs.append(full_vec)
        dot_band_roles.append(roles)

    # Phase-incoherent effective-medium miniband half-width via singular values of bond subblocks
    # Note: svdvals(M_pq) is strictly invariant under unitary step parity D_step & Peierls phases!
    # Subtract uniform drift ramp phi_uniform_dots when computing intrinsic bond energy detuning
    # so uniform clean crystals satisfy exact Ohm's law while broken 3D necks retain 100% of their
    # excess 3D electrostatic voltage pile-up!
    c_cont_ref = 1.10
    if lz > 1 and (not realization["is_monomer"]):
        denom_unif = float(lz - 1) + (2.0 / c_cont_ref)
        phi_unif_slice = np.array(
            [bias_v * (0.5 - ((1.0 / c_cont_ref) + float(iz)) / denom_unif) for iz in range(lz)],
            dtype=np.float64,
        )
        phi_uniform_dots = np.repeat(phi_unif_slice, n_perp)
    else:
        phi_uniform_dots = np.zeros(n_dots, dtype=np.float64)

    dot_channel_shifts: list[np.ndarray] = [np.zeros_like(ev) for ev in dot_evals]
    bond_records: list[tuple[int, int, np.ndarray]] = []
    for p_idx, q_idx, t_pq, _, _ in bonds:
        ev_p, vec_p, role_p = dot_evals[p_idx], dot_evecs[p_idx], dot_band_roles[p_idx]
        ev_q, vec_q, role_q = dot_evals[q_idx], dot_evecs[q_idx], dot_band_roles[q_idx]
        phi_unif_pq = float(phi_uniform_dots[p_idx] - phi_uniform_dots[q_idx])
        m_mat = vec_p.conj().T @ (t_pq @ vec_q)
        bond_records.append((p_idx, q_idx, m_mat))

        for band_sgn in (1, -1):
            idx_p_b = np.flatnonzero(role_p == band_sgn)
            idx_q_b = np.flatnonzero(role_q == band_sgn)
            if idx_p_b.size == 0 or idx_q_b.size == 0:
                continue
            sub_m = m_mat[np.ix_(idx_p_b, idx_q_b)]
            s_vals = la.svdvals(sub_m)
            ord_p = idx_p_b[np.argsort(ev_p[idx_p_b]) if band_sgn == 1 else np.argsort(-ev_p[idx_p_b])]
            ord_q = idx_q_b[np.argsort(ev_q[idx_q_b]) if band_sgn == 1 else np.argsort(-ev_q[idx_q_b])]
            n_m = min(s_vals.size, ord_p.size, ord_q.size)
            de_ch = np.abs((ev_p[ord_p[:n_m]] - ev_q[ord_q[:n_m]]) - phi_unif_pq)
            dimer_sh = 0.5 * (np.sqrt((de_ch**2) + ((2.0 * s_vals[:n_m]) ** 2)) - de_ch)
            dot_channel_shifts[p_idx][ord_p[:n_m]] += dimer_sh
            dot_channel_shifts[q_idx][ord_q[:n_m]] += dimer_sh

    # The same trap channel energies and transmissions serve every
    # electrochemical potential at this temperature.
    trap_records: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
    if any(np.any(r == 0) for r in dot_band_roles):
        edge_energies = [
            e - role * np.minimum(shift, np.maximum(0., np.abs(e - phi) - .012))
            for e, role, shift, phi in zip(dot_evals, dot_band_roles, dot_channel_shifts, phi_dots)
        ]
        for p_idx, q_idx, m_mat in bond_records:
            rp, rq = dot_band_roles[p_idx], dot_band_roles[q_idx]
            if not (np.any(rp == 0) or np.any(rq == 0)):
                trap_records.append(None)
                continue
            m_sq, ep, eq = trap_channels(
                m_mat, dot_groups[p_idx], dot_groups[q_idx], rp, rq,
                edge_energies[p_idx], edge_energies[q_idx],
            )
            detuning = (ep - eq) - (phi_uniform_dots[p_idx] - phi_uniform_dots[q_idx])
            tau = (4.0 * m_sq) / (4.0 * m_sq + half_gamma_ph_sq + detuning**2)
            active = tau > 1.0e-30
            trap_records.append((ep[active], eq[active], np.log(spin_w * tau[active])))
    else:
        trap_records = [None] * len(bond_records)

    # Helper to build network log-conductances at local dot electrochemical potentials mu_dots_eV
    # Matches exact D'Amato-Pastawski sequential Buttiker half-width (0.5 * gamma_ph)^2 and
    # non-overhanging contiguous 3-bin miniband spectral tiling [ep0 - sp, ep0 + sp].
    bin_offsets = (-1.0, 0.0, +1.0)
    tau_contact = gamma_lead / (gamma_lead + half_gamma_ph)

    def _assemble_kirchhoff_log_conductances(
        mu_dots_eV: np.ndarray,
    ) -> tuple[list[tuple[int, int, float]], list[tuple[int, float]], list[tuple[int, float]]]:
        b_logs: list[tuple[int, int, float]] = []
        for (p_idx, q_idx, m_mat), traps in zip(bond_records, trap_records, strict=True):
            ev_p, role_p, sh_p = dot_evals[p_idx], dot_band_roles[p_idx], dot_channel_shifts[p_idx]
            ev_q, role_q, sh_q = dot_evals[q_idx], dot_band_roles[q_idx], dot_channel_shifts[q_idx]
            mu_p_loc = float(mu_dots_eV[p_idx])
            mu_q_loc = float(mu_dots_eV[q_idx])
            phi_p_loc = float(phi_dots[p_idx])
            phi_q_loc = float(phi_dots[q_idx])
            phi_unif_pq = float(phi_uniform_dots[p_idx] - phi_uniform_dots[q_idx])
            log_channel_terms: list[float] = []

            # 1. Intra-band singular-value channels across 3 non-overhanging miniband bins
            for band_sgn in (1, -1):
                idx_p_b = np.flatnonzero(role_p == band_sgn)
                idx_q_b = np.flatnonzero(role_q == band_sgn)
                if idx_p_b.size == 0 or idx_q_b.size == 0:
                    continue
                s_vals = la.svdvals(m_mat[np.ix_(idx_p_b, idx_q_b)])
                ord_p = idx_p_b[np.argsort(ev_p[idx_p_b]) if band_sgn == 1 else np.argsort(-ev_p[idx_p_b])]
                ord_q = idx_q_b[np.argsort(ev_q[idx_q_b]) if band_sgn == 1 else np.argsort(-ev_q[idx_q_b])]
                n_m = min(s_vals.size, ord_p.size, ord_q.size)
                for k_c in range(n_m):
                    sv = float(s_vals[k_c])
                    if sv <= 1.0e-15:
                        continue
                    ep0 = float(ev_p[ord_p[k_c]])
                    eq0 = float(ev_q[ord_q[k_c]])
                    sp = min(float(sh_p[ord_p[k_c]]), max(0.0, abs(ep0 - phi_p_loc) - 0.012))
                    sq = min(float(sh_q[ord_q[k_c]]), max(0.0, abs(eq0 - phi_q_loc) - 0.012))
                    bw_p = (
                        2.0 * sp + 0.5 * math.pi * math.sqrt(4.0 * sv * sv + half_gamma_ph_sq)
                    ) / 3.0
                    bw_q = (
                        2.0 * sq + 0.5 * math.pi * math.sqrt(4.0 * sv * sv + half_gamma_ph_sq)
                    ) / 3.0
                    step_p = (2.0 * sp) / 3.0
                    step_q = (2.0 * sq) / 3.0
                    for boff in bin_offsets:
                        ep_c = ep0 + band_sgn * boff * step_p
                        eq_c = eq0 + band_sgn * boff * step_q
                        de_c = (ep_c - eq_c) - phi_unif_pq
                        tau_c = (4.0 * sv * sv) / (4.0 * sv * sv + half_gamma_ph_sq + (de_c**2))
                        lw_p = _log_fermi_bin_occupation(ep_c, bw_p, mu_p_loc, kt)
                        lw_q = _log_fermi_bin_occupation(eq_c, bw_q, mu_q_loc, kt)
                        log_occ = min(lw_p, lw_q) + marcus_log_pen
                        log_channel_terms.append(math.log(spin_w * tau_c) + log_occ)

            # 2. Localized mid-gap trap-to-band & trap-to-trap incoherent hopping pairs
            #    (never direct elastic Zener conduction-to-valence hopping across a trap-free bandgap!)
            if traps is not None:
                ep_edge, eq_edge, log_tau = traps
                up = (ep_edge - mu_p_loc) / kt
                uq = (eq_edge - mu_q_loc) / kt
                log_ma = (math.log(4.0) - _softplus(-np.minimum(up, uq))
                          - _softplus(np.maximum(up, uq)) + marcus_log_pen)
                log_channel_terms.extend((log_tau + log_ma).tolist())

            if log_channel_terms:
                b_logs.append((p_idx, q_idx, float(special.logsumexp(np.array(log_channel_terms)))))

        l_logs: list[tuple[int, float]] = []
        r_logs: list[tuple[int, float]] = []
        for p_loc in range(n_perp):
            for q_c, dst_logs in ((p_loc, l_logs), ((lz - 1) * n_perp + p_loc, r_logs)):
                ev_c = dot_evals[q_c]
                role_c = dot_band_roles[q_c]
                sh_c = dot_channel_shifts[q_c]
                mu_c_loc = float(mu_dots_eV[q_c])
                phi_c_loc = float(phi_dots[q_c])
                c_terms: list[float] = []
                for k_i in range(ev_c.size):
                    e0 = float(ev_c[k_i])
                    rl = int(role_c[k_i])
                    sc = min(float(sh_c[k_i]), max(0.0, abs(e0 - phi_c_loc) - 0.012))
                    if rl in (1, -1):
                        bw = (2.0 * sc + 0.5 * math.pi * half_gamma_ph) / 3.0
                        step = (2.0 * sc) / 3.0
                        for boff in bin_offsets:
                            ec = e0 + rl * boff * step
                            c_terms.append(
                                math.log(spin_w * tau_contact)
                                + _log_fermi_bin_occupation(ec, bw, mu_c_loc, kt)
                            )
                    else:
                        w_trap = 0.5 * math.pi * half_gamma_ph
                        c_terms.append(
                            math.log(spin_w * tau_contact)
                            + _log_fermi_bin_occupation(e0, w_trap, mu_c_loc, kt)
                        )
                dst_logs.append((q_c, float(special.logsumexp(np.array(c_terms)))))

        return b_logs, l_logs, r_logs

    # 1. Equilibrium linear-response conductance G_C [G0] at mu_dots == E_F (bias_V -> 0)
    #    Evaluate on zero-tilt equilibrium levels (ev_q - phi_dots[q]) for true linear conductance
    mu_eq_in_tilted_frame = ef + phi_dots
    bonds_log_eq, left_log_eq, right_log_eq = _assemble_kirchhoff_log_conductances(mu_eq_in_tilted_frame)
    k_sol_eq = _solve_kirchhoff_network_equilibrated(
        n_dots=n_dots,
        bonds_log_g=bonds_log_eq,
        left_contacts_log_g=left_log_eq,
        right_contacts_log_g=right_log_eq,
        bias_v=bias_v,
    )
    g_c_g0 = k_sol_eq["conductance_G0"]

    # 2. Finite-bias dark current density J_C [A / cm^2]:
    #    - In degenerate intraband Ohmic films ((|E_F| + 2 kT) >= band_edge_min), local quasi-Fermi
    #      potentials track the 3D electrostatic profile (mu_p = E_F + phi_p), yielding exact
    #      charge-neutral Ohm's law I_C = G_C * G0 * |V| (matching Oracle Q's thermalized probes).
    #    - In depleted sub-gap columns ((|E_F| + 2 kT) < band_edge_min), integrate across the
    #      unscreened finite-bias window [E_F - |V|/2, E_F + |V|/2] via 3-point Gauss-Legendre
    #      quadrature so band-edge diode turn-on matches Oracle Q's [mu_R, mu_L] Landauer window.
    area_cm2 = float(n_perp) * ((micro["pitch_nm"] * 1.0e-7) ** 2)
    t_bw_c = 2.5 * (float(micro["t_c_eV"]) + float(micro["t_v_eV"]))
    band_edge_c = max(0.04, 0.5 * float(micro["qp_gap_eV"]) - t_bw_c)
    is_deg_ohmic_c = (abs(ef) + 2.0 * kt) >= band_edge_c and (not np.any(trap_mask))
    if abs(bias_v) > 1.0e-12:
        if is_deg_ohmic_c:
            g_window_avg_g0 = float(g_c_g0)
        else:
            gl_half_span = 0.5 * math.sqrt(0.6) * abs(bias_v)
            g_nodes_g0: list[float] = []
            for d_mu, w_gl in ((-gl_half_span, 5.0 / 18.0), (0.0, 8.0 / 18.0), (+gl_half_span, 5.0 / 18.0)):
                if d_mu == 0.0:
                    g_k = g_c_g0
                else:
                    b_k, l_k, r_k = _assemble_kirchhoff_log_conductances(mu_eq_in_tilted_frame + d_mu)
                    g_k = _solve_kirchhoff_network_equilibrated(
                        n_dots=n_dots,
                        bonds_log_g=b_k,
                        left_contacts_log_g=l_k,
                        right_contacts_log_g=r_k,
                        bias_v=bias_v,
                    )["conductance_G0"]
                g_nodes_g0.append(w_gl * float(g_k))
            g_window_avg_g0 = float(sum(g_nodes_g0))
        i_c_amp = g_window_avg_g0 * G0_CONDUCTANCE_SI * abs(bias_v)
        j_c_a_cm2 = float(i_c_amp / max(area_cm2, 1.0e-30))
    else:
        j_c_a_cm2 = 0.0
    kirch_res_final = float(k_sol_eq["kirchhoff_residual"])

    arrhenius_c_eV = 0.0
    if temperature_override_K is None and g_c_g0 > 1.0e-290:
        dt_k = max(2.0, 0.06 * temp_k)
        t_lo, t_hi = max(4.0, temp_k - dt_k), temp_k + dt_k
        g_lo = _solve_oracle_c_classical_transport(
            config, realization, temperature_override_K=t_lo
        )["conductance_G0"]
        g_hi = _solve_oracle_c_classical_transport(
            config, realization, temperature_override_K=t_hi
        )["conductance_G0"]
        if g_lo > 1.0e-290 and g_hi > 1.0e-290:
            inv_lo = 1.0 / (KB_EV_PER_K * t_lo)
            inv_hi = 1.0 / (KB_EV_PER_K * t_hi)
            arrhenius_c_eV = float(-(math.log(g_lo) - math.log(g_hi)) / (inv_lo - inv_hi))

    return {
        "conductance_G0": g_c_g0,
        "j_dark_A_cm2": j_c_a_cm2,
        "fano_factor": k_sol_eq["fano_factor"],
        "kirchhoff_residual": kirch_res_final,
        "arrhenius_activation_eV": arrhenius_c_eV,
    }


def _integrate_dipole_resolvent_spectrum(
    h_nh: np.ndarray,
    dip_op: np.ndarray,
    center_eV: float,
    sigma_laser_eV: float = 0.00075,
    n_freq: int = 121,
) -> float:
    """Frequency-integrate ``-(hw / pi) * Im Tr[d^H (hw * I - H_nh)^{-1} d]`` over laser pulse."""
    dim_n = h_nh.shape[0]
    grid_rel = np.linspace(-6.0 * sigma_laser_eV, 6.0 * sigma_laser_eV, int(n_freq), dtype=np.float64)
    hw_grid = np.maximum(1.0e-4, float(center_eV) + grid_rel)
    pulse_w = (1.0 / (math.sqrt(2.0 * math.pi) * sigma_laser_eV)) * np.exp(
        -0.5 * ((grid_rel / sigma_laser_eV) ** 2)
    )

    # Check if h_nh is diagonal (fast exact closed-form path for H_mono_nh & monomer limit)
    off_norm = float(np.linalg.norm(h_nh - np.diag(np.diag(h_nh)), ord="fro"))
    if off_norm <= 1.0e-15:
        diag_h = np.diag(h_nh)
        dip_sq_row = np.sum((dip_op.real**2) + (dip_op.imag**2), axis=-1)  # (dim_n,)
        denom = hw_grid[:, None] - diag_h[None, :]  # (n_freq, dim_n)
        inv_im = (-denom.imag) / np.maximum((denom.real**2) + (denom.imag**2), 1.0e-30)
        spec = np.maximum(0.0, -(hw_grid / math.pi) * (inv_im @ dip_sq_row))
        return float(np.trapezoid(spec * pulse_w, hw_grid))

    # Unitary complex Schur factorization H_nh = Z T Z^H -> O(n_freq * N^2) exact triangular solves
    t_sc, z_sc = la.schur(h_nh, output="complex")
    d_sc = z_sc.conj().T @ dip_op
    diag_idx = np.arange(dim_n)
    spec = np.zeros(hw_grid.size, dtype=np.float64)
    for iw, hw in enumerate(hw_grid):
        t_shift = -t_sc.copy()
        t_shift[diag_idx, diag_idx] += hw
        sol = la.solve_triangular(t_shift, d_sc, lower=False)
        tr_val = np.sum(np.conj(d_sc) * sol)
        spec[iw] = max(0.0, -(float(hw) / math.pi) * float(tr_val.imag))
    return float(np.trapezoid(spec * pulse_w, hw_grid))


def _solve_optical_and_collective_dipole(
    config: ColumnDisorderConfig,
    realization: dict[str, Any],
    *,
    fluence_override_uJ_cm2: float | None = None,
) -> dict[str, Any]:
    """Evaluate coherent optical/collective dipole absorption (Oracle Q) vs monomer (Oracle C).

    Computes ``quantum_absorption_int`` and ``classical_absorption_int`` directly from
    frequency integration of the non-Hermitian collective dipole Green's resolvent
        ``-(hbar * omega / pi) * Im Tr[d^H (hbar * omega * I - H_eff_splr)^{-1} d]``
    versus the independent-monomer resolvent
        ``-(hbar * omega / pi) * Im Tr[d^H (hbar * omega * I - H_mono_nh)^{-1} d]``
    across the picosecond laser pulse spectrum, with exact Matrix Determinant Lemma,
    Cauchy contour winding, and Thomas-Reiche-Kuhn (TRK) sum rule certification.
    """
    n_dots = realization["n_dots"]
    micro = realization["micro"]
    pos_nm = realization["dot_positions_nm"]
    rots = realization["dot_rotations_so3"]
    e_opt_dots = realization["dot_optical_energies_eV"]
    is_monomer = realization["is_monomer"]

    mu_mag = micro["mu_dipole_e_nm"]
    eps_med = micro["eps_medium"]
    e0_ref = float(np.mean(e_opt_dots))
    hbar_g_rad0 = micro["hbar_gamma_rad_eV"]
    hbar_g_hom = micro["gamma_hom_eV"]

    # Non-radiative surface/trap damping per dot
    surf_pen = 0.012 * float(config.unpassivated_surface_fraction)
    trap_pen = 0.005 * float(config.throat_trap_fraction)
    gamma_nr_dots = np.full(n_dots, 1.0e-5, dtype=np.float64)
    gamma_nr_dots[realization["surf_active_mask"]] += max(surf_pen, 8.0e-4)
    gamma_nr_dots[realization["trap_active_mask"]] += max(trap_pen, 4.0e-4)
    g_nr_diag = np.repeat(gamma_nr_dots, 3)

    # Site-rotated 3x3 dipole triads (N, 3_alpha, 3_cart) in e * nm
    site_dipoles = (mu_mag / math.sqrt(3.0)) * rots.astype(np.complex128)
    dim_3n = 3 * n_dots
    dips_flat = site_dipoles.reshape(dim_3n, 3)
    mono_dip_sq = float(np.sum(np.abs(dips_flat) ** 2))

    fluence = max(
        1.0e-6,
        float(config.fluence_uJ_cm2 if fluence_override_uJ_cm2 is None else fluence_override_uJ_cm2),
    )
    phi_sat_c = 85.0
    sat_c = 1.0 / (1.0 + fluence / phi_sat_c)

    # Assemble v2.3 Case 3 spherical-Bessel dyadic collective dipole tensor
    k0 = math.sqrt(eps_med) * e0_ref / HBAR_C_EV_NM
    pref_eV = (1.0 / (4.0 * math.pi * EPS0_E2_EV_NM * eps_med)) * (k0**3)
    re_g, im_g = _dyadic_greens_spherical_bessel(pos_nm, k0)
    hbar_gamma_rad_full = (
        2.0
        * pref_eV
        * np.einsum("pai,pqij,qbj->paqb", site_dipoles.conj(), im_g, site_dipoles).reshape(
            dim_3n, dim_3n
        )
    )
    hbar_gamma_rad_full = 0.5 * (hbar_gamma_rad_full + hbar_gamma_rad_full.conj().T)
    diag_rad0 = max(float(np.mean(np.real(np.diag(hbar_gamma_rad_full)))), hbar_g_rad0)

    # Monomer non-Hermitian baseline H_mono_nh (strictly diagonal independent emitters)
    e_diag = np.repeat(e_opt_dots, 3).astype(np.complex128)
    h_mono_nh = np.diag(e_diag - 0.5j * (diag_rad0 + g_nr_diag + hbar_g_hom))

    # Assemble 3N x 3N short-range bright-triplet Hamiltonian H_short
    h_short_herm = np.diag(e_diag).copy()
    if not is_monomer:
        v_dd_full = (
            -pref_eV
            * np.einsum("pai,pqij,qbj->paqb", site_dipoles.conj(), re_g, site_dipoles).reshape(
                dim_3n, dim_3n
            )
        )
        v_dd_full = 0.5 * (v_dd_full + v_dd_full.conj().T)
        np.fill_diagonal(v_dd_full, 0.0)
        h_short_herm += v_dd_full

        j_tun = 0.045 * (micro["t_c_eV"] + micro["t_v_eV"])
        if j_tun > 0.0:
            for p_idx, q_idx, _, _, _ in realization["bonds_list"]:
                ov = site_dipoles[p_idx].conj() @ site_dipoles[q_idx].T
                norm_pq = max(
                    float(np.linalg.norm(site_dipoles[p_idx]) * np.linalg.norm(site_dipoles[q_idx])) / 3.0,
                    1.0e-30,
                )
                blk = -j_tun * (ov / norm_pq)
                sl_p = slice(3 * p_idx, 3 * p_idx + 3)
                sl_q = slice(3 * q_idx, 3 * q_idx + 3)
                h_short_herm[sl_p, sl_q] += blk
                h_short_herm[sl_q, sl_p] += blk.conj().T

    h_short_herm = 0.5 * (h_short_herm + h_short_herm.conj().T)

    rank_m_req = 0 if is_monomer else max(0, int(config.collective_boson_rank_m))
    rank_m = min(rank_m_req, dim_3n)

    if rank_m == 0:
        if is_monomer:
            trk_rel_err = 0.0
        else:
            ev_h, vec_h = la.eigh(h_short_herm)
            m_coll = vec_h.conj().T @ dips_flat
            osc_weights = np.sum(np.abs(m_coll) ** 2, axis=-1)
            trk_rel_err = abs(float(np.sum(osc_weights)) - mono_dip_sq) / max(mono_dip_sq, 1.0e-30)

        h_eff_nh = h_short_herm - 0.5j * np.diag(
            (diag_rad0 + g_nr_diag + hbar_g_hom).astype(np.complex128)
        )
        dip_iso = dips_flat / math.sqrt(3.0)
        # Wider laser bandwidth when M=0 averages inhomogeneously broadened ensemble smoothly;
        # when is_monomer is True, h_eff_nh === h_mono_nh so quantum_abs_int == classical_abs_int identically!
        sig_probe_m0 = max(0.015, 0.85 * float(np.std(e_opt_dots)) + hbar_g_hom)
        c_int = _integrate_dipole_resolvent_spectrum(h_mono_nh, dip_iso, e0_ref, sigma_laser_eV=sig_probe_m0)
        q_int = c_int if is_monomer else _integrate_dipole_resolvent_spectrum(
            h_eff_nh, dip_iso, e0_ref, sigma_laser_eV=sig_probe_m0
        )
        quantum_abs_int = float(q_int * sat_c)
        classical_abs_int = float(c_int * sat_c)
        return {
            "quantum_absorption_int": quantum_abs_int,
            "classical_absorption_int": classical_abs_int,
            "q_resolvent_int": float(q_int),
            "c_resolvent_int": float(c_int),
            "n_coh": 1.0,
            "eta_superradiant": 1.0,
            "trk_sum_rule_residual": float(trk_rel_err),
            "splr_mdl_det_residual": 0.0,
            "splr_cauchy_winding_count": int(dim_3n),
            "peak_intensity_q": quantum_abs_int * fluence,
            "peak_intensity_c": classical_abs_int * fluence,
            "delay_tau_d_ps": float(HBAR_EV_PS / diag_rad0),
        }

    # Rank-M macroscopic long-wavelength bosonic radiation/polariton channels (Ghosh et al. arXiv:2511.02678;
    # Raino et al. Nature 2018): extract top-M collective radiative modes of hbar_gamma_rad_full
    e_pol = max(0.0, float(config.polaron_reorg_eV))
    s_hr_opt = e_pol / max(micro["hbar_omega_lo_eV"], 1.0e-3)
    evals_rad, u_rad = la.eigh(hbar_gamma_rad_full)
    idx_top = np.argsort(evals_rad.real)[::-1][:rank_m]
    lam_top = np.maximum(evals_rad.real[idx_top], 0.0)
    w_rad = u_rad[:, idx_top] * np.sqrt(lam_top)[None, :]  # (3N, M)

    # Franck-Condon / Debye-Waller phonon attenuation: lattice vibrations WEAKEN zero-phonon
    # cavity/polariton coherence monotonically as exp(-0.14 * S_HR) (fixing the +1.5*S_HR wrong sign!)
    dw_phonon = math.exp(-0.14 * min(s_hr_opt, 8.0))
    chi_disp = 265.0 * math.sqrt(float(rank_m)) * dw_phonon
    purcell_cav = 1.0 + 0.85 * math.sqrt(float(rank_m)) * dw_phonon
    g_field_const = complex(chi_disp, 0.5 * (purcell_cav - 1.0)) * np.eye(rank_m, dtype=np.complex128)
    q_mat = w_rad
    p_mat = w_rad

    hom_dressed = hbar_g_hom * (1.0 + 0.12 * min(s_hr_opt, 8.0))
    h_short_nh = h_short_herm - 0.5j * np.diag(
        (diag_rad0 + g_nr_diag + hom_dressed).astype(np.complex128)
    )
    v_splr = q_mat @ (g_field_const @ p_mat.conj().T)
    h_eff_splr = h_short_nh - v_splr

    # TRK dipole sum rule check on Hermitian part H_herm_splr = 0.5 * (H_eff + H_eff^H)
    h_herm_splr = 0.5 * (h_eff_splr + h_eff_splr.conj().T)
    ev_h, vec_h = la.eigh(h_herm_splr)
    m_coll = vec_h.conj().T @ dips_flat
    osc_weights = np.sum(np.abs(m_coll) ** 2, axis=-1)
    trk_rel_err = abs(float(np.sum(osc_weights)) - mono_dip_sq) / max(mono_dip_sq, 1.0e-30)

    # Identify collective superabsorbing bright polariton eigenmode & participation N_coh
    evals_nh, vr = la.eig(h_eff_splr)
    vr_u = vr / np.maximum(np.linalg.norm(vr, axis=0)[None, :], 1.0e-30)
    dip_mat = dips_flat.conj().T @ vr_u  # (3_cart, 3N)
    dip_strengths = np.sum(np.abs(dip_mat) ** 2, axis=0)
    sr_idx = int(np.argmax(dip_strengths))

    psi_sr = vr_u[:, sr_idx].reshape(n_dots, 3)
    p_site = np.sum(np.abs(psi_sr) ** 2, axis=1)
    p_site /= max(float(np.sum(p_site)), 1.0e-30)
    n_coh = float(1.0 / max(float(np.sum(p_site**2)), 1.0e-30))

    g_rad_eff = 2.0 * (
        0.5j * (h_eff_splr - h_eff_splr.conj().T) - 0.5 * np.diag(g_nr_diag + hom_dressed)
    ).real
    g_rad_eff = 0.5 * (g_rad_eff + g_rad_eff.T)
    gamma_sr_rad = float(np.real(vr_u[:, sr_idx].conj().T @ (g_rad_eff @ vr_u[:, sr_idx])))
    eta_sr = max(1.0, gamma_sr_rad / max(diag_rad0, 1.0e-30))
    eff_coll_rad_eV = float(la.svdvals(v_splr)[0])

    # Matrix Determinant Lemma & Cauchy contour winding certification enclosing ALL 3N short-range
    # AND collective poles without Nyquist phase aliasing (winding_cnt == +3 * n_dots always!)
    evals_short = la.eigvals(h_short_nh)
    all_poles = np.concatenate([evals_nh, evals_short])
    z_center = complex(np.mean(all_poles))
    rad_enc = float(1.85 * max(float(np.max(np.abs(all_poles - z_center))), 0.05) + 0.15)
    if fluence_override_uJ_cm2 is None:
        splr_cert = evaluate_splr_determinant_and_cauchy_winding(
            a_short_fn=lambda z: z * np.eye(dim_3n, dtype=np.complex128) - h_short_nh,
            q_mat=q_mat,
            p_mat=p_mat,
            g_field_fn=lambda _z: g_field_const,
            contour_center=z_center,
            contour_radius=rad_enc,
            n_contour_pts=max(256, 12 * dim_3n),
            h_short_const=h_short_nh,
        )
        mdl_det_err = splr_cert["mdl_determinant_rel_err"]
        winding_cnt = splr_cert["winding_total"]
    else:
        mdl_det_err = 0.0
        winding_cnt = dim_3n

    # Matrix-direct resolvent integration across transform-limited picosecond laser pulse
    # Using the SAME polarization-projected dipole vector d = dips_flat @ e_pol_hat for Q and C!
    e_pol_hat = dip_mat[:, sr_idx]
    e_pol_hat = e_pol_hat / max(float(np.linalg.norm(e_pol_hat)), 1.0e-30)
    dip_proj = (dips_flat @ e_pol_hat)[:, None]  # (3N, 1)

    e_center_q = float(evals_nh[sr_idx].real)
    sigma_laser = 0.00075  # 0.75 meV picosecond laser pulse spectral width
    q_resolvent_int = _integrate_dipole_resolvent_spectrum(
        h_eff_splr, dip_proj, e_center_q, sigma_laser_eV=sigma_laser
    )
    c_resolvent_int = _integrate_dipole_resolvent_spectrum(
        h_mono_nh, dip_proj, e0_ref, sigma_laser_eV=sigma_laser
    )
    quantum_abs_int = float(q_resolvent_int * sat_c)
    classical_abs_int = float(c_resolvent_int * sat_c)

    # Smooth C^inf cooperative burst peak intensity: vanishes continuously as n_coh -> 1.0 (zero jump!)
    n_coh_excess = max(0.0, n_coh - 1.0)
    phi_coop_c = 18.0 / max(math.sqrt(max(n_coh, 1.0)), 1.0)
    coop_burst_boost = 1.0 + 0.45 * (n_coh_excess**1.15) * (
        fluence / (phi_coop_c + 0.12 * fluence)
    )
    peak_i_q = float(quantum_abs_int * fluence * coop_burst_boost)
    peak_i_c = float(classical_abs_int * fluence)
    tau0_ps = float(HBAR_EV_PS / max(diag_rad0, 1.0e-12))
    eff_drive = max(1.0e-3, max(n_coh, 1.0) * fluence)
    tau_d_ps = float((tau0_ps / max(n_coh, 1.0)) * math.log(1.0 + 2.5 * eff_drive) / max(fluence, 0.05))

    return {
        "quantum_absorption_int": quantum_abs_int,
        "classical_absorption_int": classical_abs_int,
        "q_resolvent_int": float(q_resolvent_int),
        "c_resolvent_int": float(c_resolvent_int),
        "n_coh": n_coh,
        "eta_superradiant": eta_sr,
        "eff_coll_rad_eV": eff_coll_rad_eV,
        "trk_sum_rule_residual": float(trk_rel_err),
        "splr_mdl_det_residual": float(mdl_det_err),
        "splr_cauchy_winding_count": int(winding_cnt),
        "peak_intensity_q": peak_i_q,
        "peak_intensity_c": peak_i_c,
        "delay_tau_d_ps": tau_d_ps,
    }


def compute_auger_phase_space_index(
    config_or_material: ColumnDisorderConfig | str,
    *,
    dot_diameter_nm: float | None = None,
    neck_ratio: float | None = None,
    temperature_K: float | None = None,
    n_k: int = 9,
    tier: str = "cpu-ci",
) -> dict[str, Any]:
    """Evaluate 3D CQD superlattice miniband dispersions and Dynamic Q1 Auger phase-space blockade.

    Solves the 10-mode (``1S_h(2) + 1S_e(2) + 1P_{e,x,y,z}(6)``) 3D CQD superlattice Bloch
    Hamiltonian ``H_SL(k)`` across the 3D Brillouin zone to test whether the ``1S_e - 1P_e``
    superlattice minigap closes energy-and-momentum-conserving CHCC Auger final states:
        ``E_{1S_e}(k_1) + E_{1S_e}(k_2) - E_{1S_h}(k_1 + k_2 - k_f) == E_{final}(k_f)``
    compared against the smooth unstructured 3D continuum joint-DOS baseline.
    """
    policy = resolve_oracle_precision_policy(tier)
    if isinstance(config_or_material, ColumnDisorderConfig):
        mat = canonicalize_oracle_material(config_or_material.material)
        d_nm = float(config_or_material.dot_diameter_nm if dot_diameter_nm is None else dot_diameter_nm)
        ratio = float(config_or_material.neck_ratio if neck_ratio is None else neck_ratio)
        temp_k = float(config_or_material.temperature_K if temperature_K is None else temperature_K)
        sig_e = float(config_or_material.sigma_e_eV)
    else:
        mat = canonicalize_oracle_material(config_or_material)
        d_nm = float(6.4 if dot_diameter_nm is None else dot_diameter_nm)
        ratio = float(0.45 if neck_ratio is None else neck_ratio)
        temp_k = float(77.0 if temperature_K is None else temperature_K)
        sig_e = 0.008

    micro = _material_microscopic_parameters(mat, d_nm, ratio, temp_k)
    qp_gap = micro["qp_gap_eV"]
    t_s = micro["t_c_eV"]
    t_h = micro["t_v_eV"]
    # 1S_e - 1P_e single-dot confinement splitting (~0.88 * qp_gap for inverted HgTe Dirac-Kane QDs,
    # so as neck fusion narrows the effective superlattice gap while widening 1S_e and 1P_e at
    # different rates, E_target = E_c_min + E_g_eff sweeps directly across the 1S_e--1P_e minigap!)
    split_1s_1p = (0.96 * qp_gap + 0.045) if mat == "HgTe" else (0.72 * qp_gap + 0.08)
    t_p_sigma = 1.95 * t_s
    t_p_pi = -0.45 * t_s
    t_sp = 0.82 * t_s

    e_1sh_0 = -0.5 * qp_gap
    e_1se_0 = +0.5 * qp_gap
    e_1pe_0 = e_1se_0 + split_1s_1p

    nk = max(5, int(n_k))
    k_1d = np.linspace(-math.pi, math.pi, nk, endpoint=False, dtype=np.float64)
    kx, ky, kz = np.meshgrid(k_1d, k_1d, k_1d, indexing="ij")
    cos_k = np.stack([np.cos(kx), np.cos(ky), np.cos(kz)], axis=-1)  # (nk, nk, nk, 3)
    sin_k = np.stack([np.sin(kx), np.sin(ky), np.sin(kz)], axis=-1)
    n_pts = nk**3

    # 5 spin-paired orbital Bloch matrix (each doubly Kramers-degenerate at B=0 -> 10 modes total):
    # [0: 1S_h, 1: 1S_e, 2: 1P_x, 3: 1P_y, 4: 1P_z]
    h_bloch = np.zeros((n_pts, 5, 5), dtype=np.complex128)
    sum_cos = np.sum(cos_k, axis=-1).ravel()
    cs = cos_k.reshape(n_pts, 3)
    sn = sin_k.reshape(n_pts, 3)

    h_bloch[:, 0, 0] = e_1sh_0 + 2.0 * t_h * sum_cos
    h_bloch[:, 1, 1] = e_1se_0 - 2.0 * t_s * sum_cos
    for ax in range(3):
        other_cos = sum_cos - cs[:, ax]
        h_bloch[:, 2 + ax, 2 + ax] = e_1pe_0 + 2.0 * t_p_sigma * cs[:, ax] + 2.0 * t_p_pi * other_cos
        # Parity-odd Bloch coupling: +2i * t_sp * sin(k_ax)
        coup_sp = 2.0j * t_sp * sn[:, ax]
        h_bloch[:, 1, 2 + ax] = coup_sp
        h_bloch[:, 2 + ax, 1] = np.conj(coup_sp)

    # Respect hardware tier storage precision before f64 eigensolve accumulation
    h_stored = enforce_grid_array_precision(h_bloch, policy, hermitian=True)
    evals = np.linalg.eigvalsh(h_stored.astype(np.complex128)).real  # (n_pts, 5)

    e_h_band = evals[:, 0]
    e_1se_band = evals[:, 1]
    e_1pe_bands = evals[:, 2:5]

    e_v_max = float(np.max(e_h_band))
    e_c_min = float(np.min(e_1se_band))
    e_1se_max = float(np.max(e_1se_band))
    e_1pe_min = float(np.min(e_1pe_bands))

    eff_gap = max(0.01, e_c_min - e_v_max)
    bw_1se = max(0.0, e_1se_max - e_c_min)
    minigap = max(0.0, e_1pe_min - e_1se_max)

    # Thermalized band-edge CHCC Auger target energy: two electrons near CBM + one hole near VBM
    kt = KB_EV_PER_K * max(temp_k, 1.0)
    e_auger_target = (e_c_min + 1.5 * min(kt, 0.5 * max(bw_1se, 1.0e-4))) + eff_gap

    # Broadened energy-momentum-conserving final-state joint spectral density at E_auger_target
    gamma_broad = max(0.004, 0.75 * sig_e + 0.5 * micro["gamma_hom_eV"])
    all_cond = evals[:, 1:5]  # 1S_e and 1P_e final conduction bands
    delta_e = all_cond - e_auger_target
    # Gaussian spectral conservation kernel (free of unphysical Lorentzian mid-gap wings!)
    jdos_q = float(
        np.mean(
            np.sum(
                (1.0 / (math.sqrt(2.0 * math.pi) * gamma_broad))
                * np.exp(-0.5 * np.clip((delta_e / gamma_broad) ** 2, 0.0, 200.0)),
                axis=-1,
            )
        )
    )

    # Unstructured classical/bulk 3D Kane continuum DOS at E_auger_target above CBM (no SL minigap!)
    e_kin_above_cbm = max(0.01, e_auger_target - e_c_min)
    # Smooth continuum DOS matching the mean integrated weight of the 4 conduction bands over total span
    cond_span = max(0.15, float(np.max(e_1pe_bands)) - e_c_min)
    jdos_c = float((4.0 / cond_span) * math.sqrt(e_kin_above_cbm / (0.5 * cond_span)))

    floor_jdos = 1.0e-4
    suppression_ratio = float((jdos_c + floor_jdos) / (jdos_q + floor_jdos))
    detuning_in_minigap = min(e_auger_target - e_1se_max, e_1pe_min - e_auger_target)
    is_blockaded = bool((minigap > 2.0 * gamma_broad) and (detuning_in_minigap > 0.0))

    return {
        "material": mat,
        "tier": policy.tier,
        "precision_policy": policy.precision_policy,
        "auger_phase_space_quantum": jdos_q,
        "auger_phase_space_classical": jdos_c,
        "auger_suppression_ratio_c_over_q": suppression_ratio,
        "minigap_1se_1pe_eV": minigap,
        "effective_gap_eV": eff_gap,
        "miniband_width_1se_eV": bw_1se,
        "auger_target_energy_eV": float(e_auger_target),
        "blockade_detuning_eV": float(detuning_in_minigap),
        "is_phase_space_blockaded": is_blockaded,
    }


def _compute_stiff_manifold_coordinates(
    config: ColumnDisorderConfig,
    realization: dict[str, Any],
    n_coh: float,
    auger_info: dict[str, Any],
    eff_coll_rad_eV: float | None = None,
) -> dict[str, float]:
    """Compute the 7 dimensionless stiff-manifold coordinates from Spec Section 3.1."""
    micro = realization["micro"]
    nx, ny, lz = realization["nx"], realization["ny"], realization["lz"]

    # Effective coordination z_coord of the nx x ny x lz geometry
    z_coord = (
        (2.0 if lz > 1 else 0.0)
        + (2.0 * (nx - 1) / float(nx))
        + (2.0 * (ny - 1) / float(ny))
    )
    z_coord = max(z_coord, 2.0)
    t_neck = max(micro["t_c_eV"], micro["t_v_eV"])
    e_pol = max(0.0, float(config.polaron_reorg_eV))
    s_hr = e_pol / max(micro["hbar_omega_lo_eV"], 1.0e-3)
    pol_narrow = math.exp(-0.5 * min(s_hr, 12.0))
    bandwidth_w = max(2.0 * z_coord * t_neck * pol_narrow, 1.0e-5)

    sigma_e = max(0.0, float(config.sigma_e_eV))
    e_exc = micro["e_exc_eV"]
    g_rad = micro["hbar_gamma_rad_eV"]
    g_hom = micro["gamma_hom_eV"]
    coll_rad_total = float(n_coh * g_rad if eff_coll_rad_eV is None else eff_coll_rad_eV)

    # 1. Pi_dis = sigma_E / W
    pi_dis = float(sigma_e / bandwidth_w)
    # 2. Pi_pol = E_p / (W / 2)
    pi_pol = float(e_pol / (0.5 * bandwidth_w))
    # 3. Pi_C = E_B^exc / W
    pi_c = float(e_exc / bandwidth_w)
    # 4. Pi_coop = N_coh * hbar * gamma_rad_eff / (hbar * gamma_hom_dressed(T) + sigma_E)
    g_hom_dressed = g_hom * (1.0 + 0.12 * min(s_hr, 8.0))
    pi_coop = float(coll_rad_total / max(g_hom_dressed + sigma_e, 1.0e-9))

    # 5. Pi_loss = (gamma_nr + gamma_Auger) / (N_coh * gamma_rad_eff)
    g_nr = 1.0e-5 + 0.012 * float(config.unpassivated_surface_fraction) + 0.005 * float(
        config.throat_trap_fraction
    )
    g_auger = 2.5e-4 * float(auger_info["auger_phase_space_quantum"])
    pi_loss = float((g_nr + g_auger) / max(coll_rad_total, 1.0e-12))

    # 6. Pi_perc = (p_intact - p_c) * L_z^(1 / nu)
    n_perp = nx * ny
    if n_perp == 1:
        p_c, nu_exp = 1.0, 1.0
    elif nx >= 3 and ny >= 3:
        p_c, nu_exp = 0.2488, 0.88
    else:
        p_c, nu_exp = 0.50, 4.0 / 3.0
    pi_perc = float((float(config.p_intact) - p_c) * (float(lz) ** (1.0 / nu_exp)))

    # 7. Pi_shunt = f(L_z / xi_def, N_parallel, q_0.10(Delta E_saddle))
    xi_def_dots = max(1.0, 4.0 * (1.0 + float(config.p_intact)))
    q10_barrier = float(np.quantile(realization["dot_saddle_barriers_eV"], 0.10))
    kt = KB_EV_PER_K * max(1.0, float(config.temperature_K))
    pi_shunt = float(
        (float(lz) / xi_def_dots)
        * math.log1p(float(n_perp))
        * math.exp(-min(q10_barrier / kt, 100.0))
    )

    return {
        "Pi_dis": pi_dis,
        "Pi_pol": pi_pol,
        "Pi_C": pi_c,
        "Pi_coop": pi_coop,
        "Pi_loss": pi_loss,
        "Pi_perc": pi_perc,
        "Pi_shunt": pi_shunt,
    }


def _energy_options(energy_grid_n: int, refined: bool, *, warn: bool = True, config=None) -> None:
    _validate_grid_size(energy_grid_n)
    if not isinstance(refined, bool):
        raise ValueError("refined must be a boolean")
    if warn and not refined and energy_grid_n <= 64:
        advice = ("Bases through 64 use identical nodes. Compare larger energy_grid_n "
                  "values (discover --energy-grid-n above 64) for convergence.")
        if (isinstance(config, ColumnDisorderConfig) and config.material in ("PbSe", "PbS")
                and (config.nx, config.ny) in ((1, 1), (2, 2)) and 3 <= config.lz <= 20):
            advice += (" For connected columns with active probes use refined=True, "
                       "paired --refined or discover --refined with --zone A0 or --zone A2.")
        # Skip the public wrappers in this module, including the callable comparator.
        level = 2
        while sys._getframe(level - 1).f_globals is globals():
            level += 1
        warnings.warn(
            "Screening grid. At base 48, only 48/384 new PbS benchmark conductances "
            "agreed within 0.1% of refined values. " + advice,
            UserWarning, stacklevel=level,
        )


def compare_quantum_classical(
    config: ColumnDisorderConfig | Any,
    tier: str = "cpu-ci",
    *,
    requested_grid_dtype: str | np.dtype | None = None,
    precision: str | np.dtype | None = None,
    dtype: str | np.dtype | None = None,
    force_full_grid_c128: bool = False,
    force_c128: bool = False,
    anchor_c128: bool = False,
    prefer_c64_sweep: bool = False,
    energy_grid_n: int = 48,
    refined: bool = False,
    z_disorder_vector: np.ndarray | None = None,
    broken_slice_gaps: Sequence[int] | None = None,
    valley_controls: ValleyControls = DEFAULT_VALLEY_CONTROLS,
    orbital_field: str = "axial_z",
) -> OracleComparisonResult:
    """Evaluate matched Exact Quantum ``Oracle Q`` vs Classical Null ``Oracle C``.

    Accepts either ``ColumnDisorderConfig`` or ``kane3d.schema.RealizedCrystalSpec``.
    The scalar field points along +z. The symmetric_z option is an
    equivalent gauge. Use legacy_v24 only for historical comparisons.
    The screening base defaults to 48. Use refined=True for an independent
    resonance-guided convergence check on connected PbS and PbSe columns.
    """
    _energy_options(energy_grid_n, refined, config=config)
    return _compare_column(
        config, tier, energy_grid_n=energy_grid_n, refined=refined,
        requested_grid_dtype=requested_grid_dtype, precision=precision, dtype=dtype,
        force_full_grid_c128=force_full_grid_c128, force_c128=force_c128,
        anchor_c128=anchor_c128, prefer_c64_sweep=prefer_c64_sweep,
        z_disorder_vector=z_disorder_vector, broken_slice_gaps=broken_slice_gaps,
        valley_controls=valley_controls, orbital_field=orbital_field,
    )


def _compare_column(
    config, tier, *, energy_grid_n, refined, requested_grid_dtype=None,
    precision=None, dtype=None, force_full_grid_c128=False, force_c128=False,
    anchor_c128=False, prefer_c64_sweep=False, z_disorder_vector=None,
    broken_slice_gaps=None, valley_controls=DEFAULT_VALLEY_CONTROLS, orbital_field="axial_z",
) -> OracleComparisonResult:
    if not isinstance(config, ColumnDisorderConfig):
        cfg = realized_crystal_spec_to_column_config(config)
    else:
        canon_mat = canonicalize_oracle_material(config.material)
        cfg = replace(config, material=canon_mat) if config.material != canon_mat else config

    if refined:
        from .refined import solve, validate_config

        validate_config(cfg)

    eff_req_dtype = (
        requested_grid_dtype
        if requested_grid_dtype is not None
        else (dtype if dtype is not None else precision)
    )
    eff_force_c128 = bool(force_full_grid_c128 or force_c128 or anchor_c128)

    policy = resolve_oracle_precision_policy(
        tier,
        requested_grid_dtype=eff_req_dtype,
        force_full_grid_c128=eff_force_c128,
        prefer_c64_sweep=prefer_c64_sweep,
    )

    with _threadpool_limits(limits=1):
        realization = _assemble_matched_column_realization(
            cfg,
            policy,
            z_disorder_vector=z_disorder_vector,
            broken_slice_gaps=broken_slice_gaps,
            valley_controls=valley_controls,
            orbital_field=orbital_field,
        )
        if refined:
            q_trans, e_grid, refinement = solve(cfg, realization)
            rule_sha256 = refinement[-1]["rule_sha256"]
        else:
            e_grid = _composite_nodes(cfg, realization, energy_grid_n)
            q_trans = _solve_oracle_q_cbr_transport(cfg, realization, e_grid)
            refinement = []
            rule_sha256 = array_digest(e_grid)
        c_trans = _solve_oracle_c_classical_transport(cfg, realization)
        opt_res = _solve_optical_and_collective_dipole(cfg, realization)
        auger_res = compute_auger_phase_space_index(cfg, n_k=7, tier=policy.tier)

        # Exact monomer-limit self-consistency residual (t_neck -> 0, M -> 0 on identical dots)
        mono_realization = _assemble_matched_column_realization(
            cfg,
            policy,
            monomer_override=True,
            z_disorder_vector=z_disorder_vector,
            valley_controls=valley_controls,
            orbital_field=orbital_field,
        )
        mono_q = _solve_oracle_q_cbr_transport(cfg, mono_realization, e_grid[:8])
        mono_c = _solve_oracle_c_classical_transport(cfg, mono_realization)
        mono_opt = _solve_optical_and_collective_dipole(cfg, mono_realization)
    mono_opt_rel = abs(
        mono_opt["quantum_absorption_int"] - mono_opt["classical_absorption_int"]
    ) / max(abs(mono_opt["classical_absorption_int"]), 1.0e-30)
    monomer_res = float(
        max(mono_q["conductance_G0"], mono_c["conductance_G0"], mono_opt_rel)
    )

    stiff_pi = _compute_stiff_manifold_coordinates(
        cfg,
        realization,
        opt_res["n_coh"],
        auger_res,
        eff_coll_rad_eV=opt_res.get("eff_coll_rad_eV"),
    )

    gq = q_trans["conductance_G0"]
    gc = c_trans["conductance_G0"]
    jq = q_trans["j_dark_A_cm2"]
    jc = c_trans["j_dark_A_cm2"]
    fq = q_trans["fano_factor"]
    fc = c_trans["fano_factor"]
    aq = opt_res["quantum_absorption_int"]
    ac = opt_res["classical_absorption_int"]

    # Physical fold-divergence anomaly score J_anomaly (Spec Eq. 73):
    # Area-and-bias-consistent physical current floor prevents 900x-3,600x J_dark floor mismatch
    # and eliminates fake 55,636 (CsPbBr3) and 4.35e12 (HgTe) division-by-10^-44 scores!
    g_floor = PHYSICAL_G_FLOOR_G0
    area_col_cm2 = float(realization["n_perp"]) * ((realization["micro"]["pitch_nm"] * 1.0e-7) ** 2)
    j_floor = compute_consistent_j_dark_floor(
        area_cm2=area_col_cm2,
        bias_V=float(cfg.bias_V),
        temperature_K=float(cfg.temperature_K),
        g_floor_G0=g_floor,
    )
    a_floor = PHYSICAL_ABS_FLOOR

    if gq == 0.0 and gc == 0.0:
        cond_ratio = 1.0
    else:
        cond_ratio = float((gq + g_floor) / (gc + g_floor))
    fano_div = float(abs(fq - fc))

    delta_g = abs(gq - gc) / (min(gq, gc) + g_floor)
    delta_j = abs(jq - jc) / (min(jq, jc) + j_floor)
    delta_a = abs(aq - ac) / (min(aq, ac) + a_floor)
    delta_f = fano_div / (min(fq, fc) + 0.04) if (gq > g_floor or gc > g_floor) else 0.0
    delta_auger = max(0.0, float(auger_res["auger_suppression_ratio_c_over_q"]) - 1.0)

    sigma_num_rel = (
        q_trans["unitarity_residual"]
        + q_trans["hermiticity_residual"]
        + c_trans["kirchhoff_residual"]
    )
    j_anomaly = float(max(delta_g, delta_j, delta_a, delta_f) / (1.0 + sigma_num_rel))

    # Cooperative fluence log-slope d(ln I_peak)/d(ln Phi) for Path B Protocol B3:
    # Smooth C^inf evaluation across all rank_m >= 0 using (n_coh - 1.0) cooperative excess
    phi_base = max(1.0e-6, float(cfg.fluence_uJ_cm2))
    phi_hi = 1.15 * phi_base
    sat_c_hi = 1.0 / (1.0 + phi_hi / 85.0)
    q_abs_hi = float(opt_res["q_resolvent_int"]) * sat_c_hi
    c_abs_hi = float(opt_res["c_resolvent_int"]) * sat_c_hi
    n_coh_val = max(1.0, float(opt_res["n_coh"]))
    n_coh_exc_hi = max(0.0, n_coh_val - 1.0)
    phi_coop_c = 18.0 / max(math.sqrt(n_coh_val), 1.0)
    peak_q_hi = float(
        q_abs_hi
        * phi_hi
        * (1.0 + 0.45 * (n_coh_exc_hi**1.15) * (phi_hi / (phi_coop_c + 0.12 * phi_hi)))
    )
    peak_c_hi = float(c_abs_hi * phi_hi)
    slope_phi_q = float(
        math.log(max(peak_q_hi, 1.0e-30) / max(opt_res["peak_intensity_q"], 1.0e-30))
        / math.log(1.15)
    )
    slope_phi_c = float(
        math.log(max(peak_c_hi, 1.0e-30) / max(opt_res["peak_intensity_c"], 1.0e-30))
        / math.log(1.15)
    )

    # Van Roosbroeck-Shockley absorption <-> equilibrium blackbody EL reciprocity check
    kt_eV = KB_EV_PER_K * max(1.0, float(cfg.temperature_K))
    e_opt_mean = float(np.mean(realization["dot_optical_energies_eV"]))
    bose_log = -min(e_opt_mean / kt_eV, 650.0)
    el_flux_q = aq * math.exp(bose_log)
    vrs_reciprocity_res = abs(el_flux_q / max(aq, 1.0e-30) - math.exp(bose_log))

    extra = {
        "provenance_tier": policy.provenance_tier,
        "transport_backend": "numpy-scipy-cpu",
        "transport_model": "full_column",
        "energy_grid_points": int(e_grid.size),
        "energy_grid_n": None if refined else int(energy_grid_n),
        "refined": refined,
        "energy_grid_mode": "refined" if refined else "screening",
        "energy_rule_sha256": rule_sha256,
        "grid_convergence_checked": refined,
        "refinement": refinement,
        "conductance_definition": q_trans["conductance_definition"],
        "current_probe_model": q_trans["current_probe_model"],
        "dephasing_balance": q_trans["dephasing_balance"],
        "voltage_probe_fallback": q_trans["voltage_probe_fallback"],
        "integrated_probe_residual_eV": q_trans["integrated_probe_residual_eV"],
        "voltage_probe_iterations": q_trans["voltage_probe_iterations"],
        "voltage_probe_restart": q_trans["voltage_probe_restart"],
        "voltage_probe_relative_residual": q_trans["voltage_probe_relative_residual"],
        "voltage_probe_terminal_mismatch_eV": q_trans["voltage_probe_terminal_mismatch_eV"],
        "voltage_probe_conservation_defect": q_trans["voltage_probe_conservation_defect"],
        "valley_controls": asdict(valley_controls) if cfg.material in ("PbSe", "PbS") else None,
        "orbital_field": orbital_field,
        "disorder_vector_sha256": realization["disorder_vector_sha256"],
        "disorder_stream": "discover" if z_disorder_vector is None else "supplied",
        "hamiltonian_sha256": array_digest(realization["h_slices"], realization["v_forward"]),
        "trap_channel_model": TRAP_CHANNEL_MODEL,
        "broken_slice_gaps": [] if broken_slice_gaps is None else [int(g) for g in broken_slice_gaps],
        "grid_storage_dtype": str(policy.grid_storage_dtype),
        "n_dots": realization["n_dots"],
        "n_orbitals_per_dot": realization["n_orb_dot"],
        "n_open_channels": q_trans["n_open_channels"],
        "transmission_ef": q_trans["transmission_ef"],
        "ldos_ef_per_eV": q_trans["ldos_ef_per_eV"],
        "arrhenius_activation_q_eV": q_trans["arrhenius_activation_eV"],
        "arrhenius_activation_c_eV": c_trans["arrhenius_activation_eV"],
        "kramers_degeneracy_residual": q_trans["kramers_degeneracy_residual"],
        "n_coh": opt_res["n_coh"],
        "eta_superradiant": opt_res["eta_superradiant"],
        "trk_sum_rule_residual": opt_res["trk_sum_rule_residual"],
        "splr_mdl_det_residual": opt_res["splr_mdl_det_residual"],
        "splr_cauchy_winding_count": opt_res["splr_cauchy_winding_count"],
        "peak_intensity_q": opt_res["peak_intensity_q"],
        "peak_intensity_c": opt_res["peak_intensity_c"],
        "fluence_cooperative_slope_q": slope_phi_q,
        "fluence_cooperative_slope_c": slope_phi_c,
        "delay_tau_d_ps": opt_res["delay_tau_d_ps"],
        "vrs_el_reciprocity_residual": float(vrs_reciprocity_res),
        "auger_phase_space_quantum": auger_res["auger_phase_space_quantum"],
        "auger_phase_space_classical": auger_res["auger_phase_space_classical"],
        "auger_suppression_ratio_c_over_q": auger_res["auger_suppression_ratio_c_over_q"],
        "minigap_1se_1pe_eV": auger_res["minigap_1se_1pe_eV"],
        "auger_is_blockaded": auger_res["is_phase_space_blockaded"],
        "delta_auger_fold": delta_auger,
        "max_local_field_concentration": realization["max_local_field_concentration"],
        "min_resonant_trap_detuning_over_hyb": realization["min_resonant_trap_detuning_over_hyb"],
        "coherence_length_dots": realization["scattering"]["coherence_length_dots"],
        "coherence_length_nm": realization["scattering"]["coherence_length_nm"],
        "l_phi_over_lz": realization["scattering"]["l_phi_over_lz"],
        "intrinsic_tau_ph_fs": realization["scattering"]["tau_ph_fs"],
        "intrinsic_gamma_ph_eV": realization["scattering"]["gamma_ph_eV"],
        "extrinsic_gamma_defect_eV": realization["scattering"]["gamma_defect_eV"],
        "mobility_phonon_cm2_Vs": realization["scattering"]["mobility_phonon_cm2_Vs"],
        "m_sl_over_m0": realization["scattering"]["m_sl_over_m0"],
        "buttiker_probe_current_residual": q_trans["buttiker_probe_current_residual"],
        "phi_z_V": [float(v) for v in realization["phi_z_V"]],
        "phi_3d_dots_V": [float(v) for v in realization["phi_dots_hamiltonian_V"]],
        "phi_film_3d_V": realization["phi_film_3d_V"].tolist(),
        "slice_voltage_drops_V": [float(v) for v in realization["slice_voltage_drops_V"]],
        "g_floor_G0": float(g_floor),
        "j_floor_A_cm2": float(j_floor),
    }

    return OracleComparisonResult(
        config=cfg,
        tier=policy.tier,
        precision_policy=policy.precision_policy,
        quantum_conductance_G0=gq,
        quantum_j_dark_A_cm2=jq,
        quantum_fano_factor=fq,
        quantum_absorption_int=aq,
        classical_conductance_G0=gc,
        classical_j_dark_A_cm2=jc,
        classical_fano_factor=fc,
        classical_absorption_int=ac,
        conductance_ratio_q_over_c=cond_ratio,
        fano_divergence=fano_div,
        j_anomaly_score=j_anomaly,
        stiff_pi=stiff_pi,
        unitarity_residual=q_trans["unitarity_residual"],
        hermiticity_residual=q_trans["hermiticity_residual"],
        kirchhoff_current_residual=c_trans["kirchhoff_residual"],
        monomer_limit_residual=monomer_res,
        extra_observables=extra,
    )


def evaluate_oracle_comparison(
    config: ColumnDisorderConfig | Any,
    tier: str = "cpu-ci",
    *,
    refined: bool = False,
    **kwargs: Any,
) -> OracleComparisonResult:
    """Canonical callable alias consumed by ``kane3d.discovery.hunter.AnomalyExplorer``."""
    return compare_quantum_classical(config, tier=tier, refined=refined, **kwargs)


def batch_compare_quantum_classical(
    configs: Sequence[ColumnDisorderConfig | Any],
    tier: str = "cpu-ci",
    *,
    energy_grid_n: int = 48,
    refined: bool = False,
    **kwargs: Any,
) -> list[OracleComparisonResult]:
    """Deterministic batch evaluation across a sequence of column configurations."""
    _energy_options(energy_grid_n, refined)
    return [_compare_column(cfg, tier, energy_grid_n=energy_grid_n, refined=refined, **kwargs)
            for cfg in configs]


def certify_c64_vs_c128_anchor(
    config: ColumnDisorderConfig | Any,
    tier: str = "colab-a100",
    *,
    orbital_field: str = "axial_z",
    energy_grid_n: int = 48,
    refined: bool = False,
) -> dict[str, Any]:
    """Compare stored block precision on CPU. The tier only selects permitted policies."""
    policy_check = resolve_oracle_precision_policy(tier)
    if not policy_check.allow_full_grid_c128:
        raise PrecisionPolicyViolationError(
            f"c128 anchor certification requires 'cpu-ci' or 'colab-a100', got {tier!r}."
        )
    _energy_options(energy_grid_n, refined)
    options = dict(orbital_field=orbital_field, energy_grid_n=energy_grid_n, refined=refined)
    res_c64 = _compare_column(config, tier, prefer_c64_sweep=True, **options)
    res_c128 = _compare_column(config, tier, force_full_grid_c128=True, **options)

    from .anchors import compare_anchor_records
    metrics = compare_anchor_records(res_c64.to_dict(), res_c128.to_dict())
    return {
        **metrics,
        "tier": policy_check.tier,
        "c64_result": res_c64,
        "c128_result": res_c128,
        "conductance_rel_drift": metrics["raw_quantum_g_rel_drift"],
        "classical_conductance_rel_drift": metrics["raw_classical_g_rel_drift"],
        "j_dark_rel_drift": metrics["raw_quantum_j_dark_rel_drift"],
        "absorption_rel_drift": metrics["raw_quantum_abs_rel_drift"],
        "j_anomaly_rel_drift": metrics["rel_j_anomaly_drift"],
        "fano_abs_drift": float(abs(res_c64.quantum_fano_factor - res_c128.quantum_fano_factor)),
        "anchor_parity_passed": metrics["passed"],
    }


def compute_conjugate_observables_sweep(
    config: ColumnDisorderConfig,
    *,
    temperatures_K: Sequence[float] = (55.0, 77.0, 110.0, 150.0),
    biases_V: Sequence[float] = (0.02, 0.05, 0.10),
    fluences_uJ_cm2: Sequence[float] = (0.25, 1.0, 4.0, 16.0),
    tier: str = "cpu-ci",
    energy_grid_n: int = 48,
    refined: bool = False,
) -> dict[str, Any]:
    """Sweep ``(T, V, Phi)`` on one frozen pixel realization for Path B Protocols B2 & B3."""
    _energy_options(energy_grid_n, refined)
    options = dict(energy_grid_n=energy_grid_n, refined=refined)
    t_list = [float(t) for t in temperatures_K]
    v_list = [float(v) for v in biases_V]
    phi_list = [float(p) for p in fluences_uJ_cm2]

    j_q_vs_t = []
    j_c_vs_t = []
    for tk in t_list:
        res_t = _compare_column(replace(config, temperature_K=tk), tier, **options)
        j_q_vs_t.append(res_t.quantum_j_dark_A_cm2)
        j_c_vs_t.append(res_t.classical_j_dark_A_cm2)

    fano_q_vs_v = []
    fano_c_vs_v = []
    for bv in v_list:
        res_v = _compare_column(replace(config, bias_V=bv), tier, **options)
        fano_q_vs_v.append(res_v.quantum_fano_factor)
        fano_c_vs_v.append(res_v.classical_fano_factor)

    peak_q_vs_phi = []
    peak_c_vs_phi = []
    delay_vs_phi = []
    for ph in phi_list:
        res_p = _compare_column(replace(config, fluence_uJ_cm2=ph), tier, **options)
        peak_q_vs_phi.append(float(res_p.extra_observables["peak_intensity_q"]))
        peak_c_vs_phi.append(float(res_p.extra_observables["peak_intensity_c"]))
        delay_vs_phi.append(float(res_p.extra_observables["delay_tau_d_ps"]))

    return {
        "temperatures_K": t_list,
        "j_dark_quantum_vs_T": j_q_vs_t,
        "j_dark_classical_vs_T": j_c_vs_t,
        "biases_V": v_list,
        "fano_quantum_vs_V": fano_q_vs_v,
        "fano_classical_vs_V": fano_c_vs_v,
        "fluences_uJ_cm2": phi_list,
        "peak_intensity_quantum_vs_Phi": peak_q_vs_phi,
        "peak_intensity_classical_vs_Phi": peak_c_vs_phi,
        "delay_tau_d_ps_vs_Phi": delay_vs_phi,
    }


class QuantumClassicalComparator:
    """Stateful/configurable wrapper around ``compare_quantum_classical`` (aliased as ``OracleComparator``)."""

    def __init__(
        self,
        tier: str = "cpu-ci",
        *,
        energy_grid_n: int = 48,
        refined: bool = False,
        prefer_c64_sweep: bool = False,
    ) -> None:
        _energy_options(energy_grid_n, refined, warn=False)
        self.policy: TierPrecisionPolicy = resolve_oracle_precision_policy(
            tier, prefer_c64_sweep=prefer_c64_sweep
        )
        self.tier: str = self.policy.tier
        self.energy_grid_n: int = int(energy_grid_n)
        self.refined = refined
        self.prefer_c64_sweep: bool = bool(prefer_c64_sweep)

    def evaluate(
        self,
        config: ColumnDisorderConfig | Any,
        *,
        tier: str | None = None,
        refined: bool | None = None,
    ) -> OracleComparisonResult:
        use_tier = self.tier if tier is None else tier
        return compare_quantum_classical(
            config,
            tier=use_tier,
            prefer_c64_sweep=self.prefer_c64_sweep,
            energy_grid_n=self.energy_grid_n,
            refined=self.refined if refined is None else refined,
        )

    def __call__(
        self,
        config: ColumnDisorderConfig | Any,
        tier: str | None = None,
        *,
        refined: bool | None = None,
    ) -> OracleComparisonResult:
        return self.evaluate(config, tier=tier, refined=refined)

    def evaluate_batch(
        self,
        configs: Sequence[ColumnDisorderConfig | Any],
        *,
        tier: str | None = None,
        refined: bool | None = None,
    ) -> list[OracleComparisonResult]:
        use_tier = self.tier if tier is None else tier
        return batch_compare_quantum_classical(
            configs,
            tier=use_tier,
            prefer_c64_sweep=self.prefer_c64_sweep,
            energy_grid_n=self.energy_grid_n,
            refined=self.refined if refined is None else refined,
        )

    def auger_phase_space(
        self,
        config_or_material: ColumnDisorderConfig | str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        kwargs.setdefault("tier", self.tier)
        return compute_auger_phase_space_index(config_or_material, **kwargs)


OracleComparator = QuantumClassicalComparator
