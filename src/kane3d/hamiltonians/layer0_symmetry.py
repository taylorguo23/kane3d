"""Shared operator, rotational covariance, degenerate-subspace, and hopping-table utilities.

Provides:
1. Exact spatial-orbital plus spin Wigner-D transformations ``D^(l)(R) kron D^(1/2)(R)``
   aligned to arbitrary 3D crystal frames or cylindrical ``SO(2)`` bond frames,
   commuting identically with atomic spin-orbit coupling ``H_SOC = sum_l lambda_l L_l . S``
   and anti-unitary time-reversal ``T = (I_orb kron (-i sigma_y)) K``.
2. Gauge-invariant degenerate-subspace projectors ``P_sub = sum_a |psi_a><psi_a|``,
   multiplet-summed optical oscillator strengths ``Tr(P_A V_e P_B V_e^dagger)``,
   and overlap-tracked band connectivity ``|U_k^H U_{k+dk}|`` across crossings.
3. Canonical directed tight-binding hopping tables unifying sparse CSR ``H(k)``
   and analytic Peierls velocity ``dH(k)/dk = i [H, r]`` with matrix-free CPU
   stencils for both zincblende and rocksalt lattices.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment
from scipy import sparse as sp

from kane3d.hamiltonians.atomistic_sk import (
    FCC_SUBLATTICE_HALF_INT,
    PAULI_MATRICES,
    SP3_ORBITALS,
    SP3D5S_STAR_ORBITALS,
    SP3S_STAR_ORBITALS,
    AtomisticSKModel,
    atomic_onsite_soc_block,
    orbital_angular_momentum,
)

_SIGMA_X, _SIGMA_Y, _SIGMA_Z = PAULI_MATRICES
_I2: np.ndarray = np.eye(2, dtype=np.complex128)


# ---------------------------------------------------------------------------
# 1. Exact SO(3) / SO(2) Bond-Frame Wigner-D^(l) kron D^(1/2) Representations
# ---------------------------------------------------------------------------


def axis_angle_to_so3(theta_vec: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert a 3D axis-angle vector ``theta_vec`` (rad) into ``R in SO(3)``."""
    th = np.asarray(theta_vec, dtype=np.float64).ravel()
    if th.size == 1:
        th = np.array([0.0, 0.0, float(th[0])], dtype=np.float64)
    elif th.size != 3:
        raise ValueError(f"theta_vec must have length 1 or 3, got shape {th.shape}.")
    ang = float(np.linalg.norm(th))
    if ang < 1e-14:
        # First-order skew-symmetric correction keeps smoothness near zero
        kx, ky, kz = float(th[0]), float(th[1]), float(th[2])
        K = np.array(
            [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
            dtype=np.float64,
        )
        return np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    nx, ny, nz = (float(v) / ang for v in th)
    K = np.array(
        [[0.0, -nz, ny], [nz, 0.0, -nx], [-ny, nx, 0.0]],
        dtype=np.float64,
    )
    s = math.sin(ang)
    c1 = 1.0 - math.cos(ang)
    return np.eye(3, dtype=np.float64) + s * K + c1 * (K @ K)


def so3_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Extract canonical axis-angle vector ``theta in R^3`` from ``R in SO(3)``."""
    mat = np.asarray(R, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got {mat.shape}.")
    err_orth = float(np.max(np.abs(mat.T @ mat - np.eye(3))))
    det = float(np.linalg.det(mat))
    if err_orth > 1e-9 or abs(det - 1.0) > 1e-9:
        raise ValueError(
            f"Matrix is not in SO(3) (orthogonality error={err_orth:.3e}, det={det:.6f})."
        )
    # Use matrix logarithm via scipy for branch-stable extraction including near pi
    skew = np.real(linalg.logm(mat))
    skew = 0.5 * (skew - skew.T)
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)


def _resolve_theta_vec(R_or_theta: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(R_or_theta, dtype=np.float64)
    if arr.shape == (3, 3):
        return so3_to_axis_angle(arr)
    flat = arr.ravel()
    if flat.size == 1:
        return np.array([0.0, 0.0, float(flat[0])], dtype=np.float64)
    if flat.size == 3:
        return flat.astype(np.float64, copy=False)
    raise ValueError(
        f"Expected axis-angle vector of length 1 or 3 or (3, 3) SO(3) matrix, got shape {arr.shape}."
    )


def bond_frame_so3(
    bond_direction: Sequence[float] | np.ndarray,
    *,
    reference_axis: Sequence[float] | np.ndarray = (1.0, 0.0, 0.0),
) -> np.ndarray:
    """Construct right-handed ``R_bond in SO(3)`` mapping ``reference_axis`` onto ``bond_direction``."""
    b = np.asarray(bond_direction, dtype=np.float64).ravel()
    ref = np.asarray(reference_axis, dtype=np.float64).ravel()
    if b.size != 3 or ref.size != 3:
        raise ValueError("bond_direction and reference_axis must be 3-vectors.")
    nb = float(np.linalg.norm(b))
    nr = float(np.linalg.norm(ref))
    if nb <= 1e-14 or nr <= 1e-14:
        raise ValueError("bond_direction and reference_axis must be nonzero.")
    b_hat = b / nb
    r_hat = ref / nr
    cross = np.cross(r_hat, b_hat)
    s = float(np.linalg.norm(cross))
    c = float(np.clip(np.dot(r_hat, b_hat), -1.0, 1.0))
    if s < 1e-13:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        # 180-degree rotation around deterministic orthogonal axis
        trial = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(r_hat, trial))) > 0.9:
            trial = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(r_hat, trial)
        axis /= float(np.linalg.norm(axis))
        return axis_angle_to_so3(math.pi * axis)
    ang = math.atan2(s, c)
    return axis_angle_to_so3((ang / s) * cross)


def cylindrical_bond_twist_so3(
    bond_direction: Sequence[float] | np.ndarray,
    twist_angle_rad: float,
) -> np.ndarray:
    """Construct ``SO(2)`` cylindrical rotation by ``twist_angle_rad`` around ``bond_direction``."""
    b = np.asarray(bond_direction, dtype=np.float64).ravel()
    if b.size != 3:
        raise ValueError(f"bond_direction must be a 3-vector, got shape {b.shape}.")
    nb = float(np.linalg.norm(b))
    if nb <= 1e-14:
        raise ValueError("bond_direction must be nonzero.")
    return axis_angle_to_so3(float(twist_angle_rad) * (b / nb))


def _shell_orbitals(ell: int) -> Tuple[str, ...]:
    if ell == 0:
        return ("s",)
    if ell == 1:
        return ("px", "py", "pz")
    if ell == 2:
        return ("dxy", "dyz", "dxz", "dx2-y2", "dz2")
    raise ValueError(f"Unsupported orbital angular momentum quantum number ell={ell}; expected 0, 1, or 2.")


def default_orbital_shells_for_modes(n_modes: int) -> Tuple[int, ...]:
    """Return canonical spatial angular-momentum shell tuple ``(l_1, l_2, ...)`` for ``n_modes`` spin-orbitals.

    Each shell ``l`` contributes ``(2*l + 1)`` spatial orbitals and ``2*(2*l + 1)`` spin-orbitals:
    - ``n_modes == 2``: ``(0,)`` (single ``s`` Kramers pair)
    - ``n_modes == 6``: ``(1,)`` (``p`` shell: ``D^(1) kron D^(1/2)``)
    - ``n_modes == 8``: ``(0, 1)`` (``sp3`` shell: ``(D^(0) (+) D^(1)) kron D^(1/2)``)
    - ``n_modes == 10``: ``(0, 0, 1)`` (``sp3s*`` shell)
    - ``n_modes == 16``: ``(0, 1, 0, 1)`` (two ``sp3`` shells)
    - ``n_modes == 20``: ``(0, 0, 1, 2)`` (``sp3d5s*`` shell)
    """
    m = int(n_modes)
    if m <= 0 or (m % 2) != 0:
        raise ValueError(f"n_modes must be a positive even integer, got {n_modes}.")
    r = m // 2
    table: Dict[int, Tuple[int, ...]] = {
        1: (0,),
        3: (1,),
        4: (0, 1),
        5: (0, 0, 1),
        6: (1, 1),
        8: (0, 1, 0, 1),
        9: (0, 1, 2),
        10: (0, 0, 1, 2),
    }
    if r in table:
        return table[r]
    # Decompose remaining r into sp3 (4), p (3), and s (1) shells
    shells: List[int] = []
    rem = r
    while rem >= 4:
        shells.extend((0, 1))
        rem -= 4
    if rem == 3:
        shells.append(1)
    elif rem > 0:
        shells.extend([0] * rem)
    return tuple(shells)


def wigner_d_spin_half(R_or_theta: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return ``2x2`` ``SU(2)`` spinor rotation ``D^(1/2)(theta) = exp(-i theta . sigma / 2)``."""
    th = _resolve_theta_vec(R_or_theta)
    ang = float(np.linalg.norm(th))
    if ang < 1e-14:
        return (
            _I2
            - 0.5j * (th[0] * _SIGMA_X + th[1] * _SIGMA_Y + th[2] * _SIGMA_Z)
        ).astype(np.complex128)
    nx, ny, nz = th / ang
    c = math.cos(0.5 * ang)
    s = math.sin(0.5 * ang)
    return (c * _I2 - 1j * s * (nx * _SIGMA_X + ny * _SIGMA_Y + nz * _SIGMA_Z)).astype(np.complex128)


def wigner_d_orbital(
    R_or_theta: Sequence[float] | np.ndarray,
    orbitals: Sequence[str] = ("px", "py", "pz"),
) -> np.ndarray:
    """Return real orthogonal spatial Wigner-D matrix ``exp(-i theta . L)`` on ``orbitals``.

    Supports arbitrary complete-shell combinations of ``s``, ``s*`` (``D^(0)``),
    ``(px, py, pz)`` (``D^(1)``), and ``(dxy, dyz, dxz, dx2-y2, dz2)`` (``D^(2)``)
    in the exact real cubic-harmonic basis of ``atomistic_sk.py``.
    """
    orb_tuple = tuple(str(o) for o in orbitals)
    th = _resolve_theta_vec(R_or_theta)
    Lx, Ly, Lz = orbital_angular_momentum(orb_tuple)
    # Note: -i * L_a is strictly real skew-symmetric because L_a is purely imaginary Hermitian!
    gen_real = np.real(-1j * (th[0] * Lx + th[1] * Ly + th[2] * Lz))
    return linalg.expm(gen_real).astype(np.float64)


def wigner_d_orbital_from_shells(
    R_or_theta: Sequence[float] | np.ndarray,
    orbital_shells: Sequence[int],
) -> np.ndarray:
    """Return block-diagonal real orthogonal ``oplus_k D^(l_k)(R)`` for ``orbital_shells``."""
    th = _resolve_theta_vec(R_or_theta)
    blocks: List[np.ndarray] = []
    cache: Dict[int, np.ndarray] = {}
    for ell in orbital_shells:
        ell_i = int(ell)
        if ell_i not in cache:
            if ell_i == 0:
                cache[0] = np.ones((1, 1), dtype=np.float64)
            else:
                cache[ell_i] = wigner_d_orbital(th, _shell_orbitals(ell_i))
        blocks.append(cache[ell_i])
    if not blocks:
        raise ValueError("orbital_shells must be non-empty.")
    return linalg.block_diag(*blocks).astype(np.float64)


def wigner_d_spin_orbital(
    R_or_theta: Sequence[float] | np.ndarray,
    orbitals: Sequence[str] = SP3S_STAR_ORBITALS,
    *,
    bond_direction: Optional[Sequence[float] | np.ndarray] = None,
) -> np.ndarray:
    """Return full spin-orbital unitary ``D_orb(R) kron D^(1/2)(R)`` in ``(orbital, spin)`` order.

    If ``bond_direction`` is supplied and ``R_or_theta`` is a scalar twist angle ``phi``,
    computes the exact cylindrical ``SO(2)`` rotation around ``bond_direction``.
    Commutes identically with ``H_SOC`` (``||[H_SOC, U_rot]||_max < 1e-15 eV``) and
    anti-unitary time-reversal ``T = (I_orb kron (-i sigma_y)) K``.
    """
    arr = np.asarray(R_or_theta, dtype=np.float64)
    if bond_direction is not None and arr.ndim <= 1 and arr.size == 1:
        b = np.asarray(bond_direction, dtype=np.float64).ravel()
        nb = float(np.linalg.norm(b))
        if nb <= 1e-14:
            raise ValueError("bond_direction must be nonzero.")
        th = float(arr.ravel()[0]) * (b / nb)
    else:
        th = _resolve_theta_vec(arr)
    d_orb = wigner_d_orbital(th, orbitals)
    d_spin = wigner_d_spin_half(th)
    return np.kron(d_orb.astype(np.complex128), d_spin)


def build_atomic_soc_for_orbitals(
    orbitals: Sequence[str] = SP3S_STAR_ORBITALS,
    *,
    lambda_p_eV: float = 0.666,
    lambda_d_eV: float = 0.0,
) -> np.ndarray:
    """Build single-atom ``H_SOC = lambda_p L_p.S + lambda_d L_d.S`` in ``(orbital, spin)`` order."""
    orb_tuple = tuple(str(o) for o in orbitals)
    zero_onsite = {o: 0.0 for o in orb_tuple}
    return atomic_onsite_soc_block(
        zero_onsite,
        {"p": float(lambda_p_eV), "d": float(lambda_d_eV)},
        orb_tuple,
        spin=True,
        atomic_soc=True,
    )


def build_spin_orbital_angular_momentum(
    orbitals: Sequence[str] = SP3S_STAR_ORBITALS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return total angular momentum generators ``(Jx, Jy, Jz) = L kron I_2 + I_orb kron S``."""
    orb_tuple = tuple(str(o) for o in orbitals)
    Lx, Ly, Lz = orbital_angular_momentum(orb_tuple)
    n_orb = len(orb_tuple)
    I_orb = np.eye(n_orb, dtype=np.complex128)
    Jx = np.kron(Lx, _I2) + 0.5 * np.kron(I_orb, _SIGMA_X)
    Jy = np.kron(Ly, _I2) + 0.5 * np.kron(I_orb, _SIGMA_Y)
    Jz = np.kron(Lz, _I2) + 0.5 * np.kron(I_orb, _SIGMA_Z)
    return Jx, Jy, Jz


def _batched_so3_from_theta(th3: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues formula ``(B, 3) -> (B, 3, 3)`` for ``D^(1)(theta)``."""
    B = th3.shape[0]
    ang = np.linalg.norm(th3, axis=1)
    sinc = np.where(
        ang > 1e-8,
        np.sin(ang) / np.where(ang > 1e-8, ang, 1.0),
        1.0 - (ang * ang) / 6.0,
    )
    cos1 = np.where(
        ang > 1e-8,
        (1.0 - np.cos(ang)) / np.where(ang > 1e-8, ang * ang, 1.0),
        0.5 - (ang * ang) / 24.0,
    )
    K = np.zeros((B, 3, 3), dtype=np.float64)
    K[:, 0, 1] = -th3[:, 2]
    K[:, 0, 2] = th3[:, 1]
    K[:, 1, 0] = th3[:, 2]
    K[:, 1, 2] = -th3[:, 0]
    K[:, 2, 0] = -th3[:, 1]
    K[:, 2, 1] = th3[:, 0]
    K2 = np.matmul(K, K)
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (B, 3, 3)).copy()
    return eye + sinc[:, None, None] * K + cos1[:, None, None] * K2


def _batched_su2_from_theta(th3: np.ndarray) -> np.ndarray:
    """Vectorized ``SU(2)`` ``D^(1/2)(theta)`` of shape ``(B, 2, 2)``."""
    B = th3.shape[0]
    ang = np.linalg.norm(th3, axis=1)
    half_ang = 0.5 * ang
    c = np.cos(half_ang)
    sinc_half = np.where(
        ang > 1e-8,
        np.sin(half_ang) / np.where(ang > 1e-8, ang, 1.0),
        0.5 - (ang * ang) / 48.0,
    )
    sx = sinc_half * th3[:, 0]
    sy = sinc_half * th3[:, 1]
    sz = sinc_half * th3[:, 2]
    out = np.empty((B, 2, 2), dtype=np.complex128)
    out[:, 0, 0] = c - 1j * sz
    out[:, 0, 1] = -sy - 1j * sx
    out[:, 1, 0] = sy - 1j * sx
    out[:, 1, 1] = c + 1j * sz
    return out


def _quantize_kramers_spin2_axial_generator(
    J_axial: np.ndarray,
    *,
    spin2_tol: float = 1e-8,
) -> np.ndarray:
    """Quantize an even-dimensional Hermitian axial generator onto a closed ``Spin(2)`` representation.

    Downfolded ``m = 2r`` Wannier-patch projections ``Phi^H (b_hat . J) Phi`` hybridize excluded
    multiplet partners and slightly shift axial eigenvalues away from exact half-integers
    (e.g. ``(+-0.4991, +-1.4271)`` instead of ``(+-0.5, +-1.5)``), breaking global ``Spin(2)``
    double-group periodicity ``U(4*pi) = exp(-4*pi*i J_axial) = I`` (and ``U(2*pi) = -I`` on
    fermionic spinors). This helper constructs a Kramers-paired orthonormal eigenbasis under
    ``T |v> = (I_r kron (-i sigma_y)) v*`` and snaps eigenvalues onto exact half-integers
    ``Z + 1/2`` (preserving already-quantized ``(1/2) Z`` spectra when ``||U(4*pi) - I|| <= spin2_tol``),
    guaranteeing Hermiticity, exact TRS-oddness ``T J T^{-1} = -J``, ``||U(2*pi) + I|| < 1e-13``
    (for spinor spectra), and ``||U(4*pi) - I|| < 1e-13``.
    """
    m = int(J_axial.shape[0])
    r = m // 2
    J_h = 0.5 * (J_axial + J_axial.conj().T)
    u_4pi = linalg.expm(-1j * 4.0 * np.pi * J_h)
    raw_4pi_err = float(np.max(np.abs(u_4pi - np.eye(m, dtype=np.complex128))))

    def _apply_trs_vec(vec: np.ndarray) -> np.ndarray:
        # T |v> = (I_r kron [[0, 1], [-1, 0]]) conj(v); note <v | T v> == 0 identically.
        vp = vec.reshape(r, 2).conj()
        out_p = np.empty_like(vp)
        out_p[:, 0] = vp[:, 1]
        out_p[:, 1] = -vp[:, 0]
        return out_p.reshape(m)

    # Enforce TRS-odd symmetry under quaternion Kramers structure if raw J_h is approximately TRS-odd
    U_T = np.kron(np.eye(r, dtype=np.float64), np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64))
    J_trs_odd = 0.5 * (J_h - U_T @ J_h.conj() @ U_T.T)
    trs_odd_err = float(np.max(np.abs(J_h - J_trs_odd)))
    use_kramers_pairing = trs_odd_err <= 1e-6

    if not use_kramers_pairing:
        evals_g, evecs_g = linalg.eigh(J_h)
        q_g = (
            np.round(2.0 * evals_g) / 2.0
            if raw_4pi_err <= float(spin2_tol)
            else (np.round(evals_g - 0.5) + 0.5)
        )
        J_q = (evecs_g * q_g[None, :]) @ evecs_g.conj().T
        return 0.5 * (J_q + J_q.conj().T)

    evals, evecs = linalg.eigh(J_trs_odd)
    # Build exact Kramers-paired orthonormal basis {(v_k, T v_k)}_{k=1..r} from largest |lambda| downward
    accepted: List[np.ndarray] = []
    pos_vecs: List[np.ndarray] = []
    pos_vals: List[float] = []
    cand_order = list(range(m - 1, -1, -1))
    for idx in cand_order:
        if len(pos_vecs) >= r:
            break
        v = evecs[:, idx].astype(np.complex128, copy=True)
        for _ in range(2):
            for u in accepted:
                v = v - np.vdot(u, v) * u
        nrm = float(np.linalg.norm(v))
        if nrm <= 1e-10:
            continue
        v = v / nrm
        tv = _apply_trs_vec(v)
        lam_v = float(np.real(np.vdot(v, J_trs_odd @ v)))
        if lam_v < 0.0:
            v, tv = tv, -v
            lam_v = -lam_v
        accepted.append(v)
        accepted.append(tv)
        pos_vecs.append(v)
        pos_vals.append(lam_v)

    if len(pos_vecs) != r:
        raise RuntimeError(f"Failed to construct Kramers-paired axial basis of rank {r} (got {len(pos_vecs)}).")

    pos_arr = np.asarray(pos_vals, dtype=np.float64)
    if raw_4pi_err <= float(spin2_tol):
        q_pos = np.round(2.0 * pos_arr) / 2.0
    else:
        # Fermionic spinor double-group quantization: q_k in Z_{>=0} + 1/2
        q_pos = np.floor(np.maximum(pos_arr, 0.0)) + 0.5

    J_quant = np.zeros((m, m), dtype=np.complex128)
    for v_pos, q_val in zip(pos_vecs, q_pos.tolist()):
        tv_neg = _apply_trs_vec(v_pos)
        J_quant += float(q_val) * (np.outer(v_pos, v_pos.conj()) - np.outer(tv_neg, tv_neg.conj()))
    return 0.5 * (J_quant + J_quant.conj().T)


def check_patch_j_representation_closure(
    patch_j_generators: np.ndarray,
    *,
    bond_direction: Sequence[float] | np.ndarray = (1.0, 0.0, 0.0),
    so3_tol: float = 1e-6,
    hermitian_tol: float = 1e-12,
) -> Tuple[bool, float, np.ndarray]:
    """Check ``su(2)/so(3)`` and double-group ``Spin(2)`` closure of projected ``J = (Jx, Jy, Jz)``.

    On truncated subspace projections ``J_patch = Phi^H (L + S) Phi`` (such as ``m = 4``-mode
    Wannier patches retaining one ``s_{1/2}`` conduction doublet and one ``|m_j| = 3/2`` heavy-hole
    doublet without the ``|m_j| = 1/2`` light-hole partners), ``[Jy, Jz] != i Jx`` AND the raw
    projected axial eigenvalues shift slightly off ``Z + 1/2`` (breaking ``exp(-4*pi*i J_axial) = I``).
    This function measures BOTH the 3D ``su(2)`` commutator defect and the ``4*pi`` spinor periodicity
    defect ``||exp(-4*pi*i J_axial) - I||_max``, and returns a Kramers-paired half-integer quantized
    cylindrical ``Spin(2)`` axial generator ``b_hat[:, None, None] * J_axial_quant`` satisfying exact
    Abelian group composition, ``U(2*pi) = -I``, ``U(4*pi) = +I``, and TRS-oddness.
    """
    J = np.asarray(patch_j_generators, dtype=np.complex128)
    if J.ndim != 3 or J.shape[0] != 3 or J.shape[1] != J.shape[2] or J.shape[1] <= 0 or (J.shape[1] % 2) != 0:
        raise ValueError(f"patch_j_generators must have shape (3, m, m) with positive even m, got {J.shape}.")
    m = int(J.shape[1])
    for ax in range(3):
        herr = float(np.max(np.abs(J[ax] - J[ax].conj().T)))
        if herr > float(hermitian_tol):
            raise ValueError(
                f"patch_j_generators[{ax}] is non-Hermitian: max |J - J^H| = {herr:.3e} > {hermitian_tol:.1e}."
            )

    b_vec = np.asarray(bond_direction, dtype=np.float64).ravel()
    nb = float(np.linalg.norm(b_vec))
    if b_vec.size != 3 or nb <= 1e-14:
        raise ValueError(f"bond_direction must be a nonzero 3-vector, got {bond_direction!r}.")
    b_hat = b_vec / nb

    Jx, Jy, Jz = J[0], J[1], J[2]
    err_xy = float(np.linalg.norm((Jx @ Jy - Jy @ Jx) - 1j * Jz, ord="fro"))
    err_yz = float(np.linalg.norm((Jy @ Jz - Jz @ Jy) - 1j * Jx, ord="fro"))
    err_zx = float(np.linalg.norm((Jz @ Jx - Jx @ Jz) - 1j * Jy, ord="fro"))
    comm_defect = max(err_xy, err_yz, err_zx)

    J_axial_raw = b_hat[0] * Jx + b_hat[1] * Jy + b_hat[2] * Jz
    J_axial_raw = 0.5 * (J_axial_raw + J_axial_raw.conj().T)
    u4pi_raw = linalg.expm(-1j * 4.0 * np.pi * J_axial_raw)
    spin2_4pi_defect = float(np.max(np.abs(u4pi_raw - np.eye(m, dtype=np.complex128))))

    max_defect = max(comm_defect, spin2_4pi_defect)
    is_closed = bool(max_defect <= float(so3_tol))

    J_axial_quant = _quantize_kramers_spin2_axial_generator(J_axial_raw, spin2_tol=max(float(so3_tol), 1e-8))
    axial_gens = b_hat[:, None, None].astype(np.complex128) * J_axial_quant[None, :, :]
    return is_closed, max_defect, axial_gens


def wigner_d_bond_frame_batched(
    theta_vecs: np.ndarray,
    *,
    n_modes: int,
    orbital_shells: Optional[Sequence[int]] = None,
    bond_direction: Sequence[float] | np.ndarray = (1.0, 0.0, 0.0),
    patch_j_generators: Optional[np.ndarray] = None,
    enforce_representation_closure: bool = True,
    require_so3_closure: bool = False,
    so3_closure_tol: float = 1e-6,
) -> np.ndarray:
    """Vectorized ``(B, m, m)`` spatial-orbital plus spin Wigner-D matrices aligned to ``bond_direction``.

    - When ``patch_j_generators`` of shape ``(3, m, m)`` is provided (e.g. downfolded Wannier
      projected generators ``Phi^H J_atom Phi``), checks ``su(2)/so(3)`` Lie-algebra closure
      ``[J_a, J_b] = i eps_{abc} J_c``:
      * If closed within ``so3_closure_tol``, evaluates full 3D ``expm(-i theta . J_patch)``.
      * If NOT closed under full ``SO(3)`` (the generic truncated ``m = 4``-mode case): raises
        ``ValueError`` when ``require_so3_closure=True``, or restricts to the exact closed
        cylindrical ``SO(2)`` axial generator ``J_axial = b_hat . J_patch`` around ``bond_direction``
        when ``enforce_representation_closure=True``.
    - When ``n_modes == 4`` (``r = 2`` Kramers pairs) and no explicit ``orbital_shells`` are
      passed, applies the exact cylindrical ``SO(2)`` spatial doublet rotation around
      ``bond_direction`` tensored with ``D^(1/2)(theta)`` (real orthogonal ``SO(2) kron SU(2)``).
    - For ``n_modes >= 6`` (e.g. ``m = 6, 8, 10, 16, 20``), constructs the exact bond-frame-aligned
      ``(oplus_k D^(l_k)(R_bond^T R(theta) R_bond)) kron D^(1/2)(theta)`` unitary, which includes
      ``D^(1)`` on ``p`` triplets (and ``D^(2)`` on ``d`` quintuplets when present) and commutes
      identically with both ``H_SOC`` and anti-unitary time-reversal ``T``.
    """
    m = int(n_modes)
    if m <= 0 or (m % 2) != 0:
        raise ValueError(f"n_modes must be a positive even integer, got {n_modes}.")
    r = m // 2

    b_vec = np.asarray(bond_direction, dtype=np.float64).ravel()
    nb = float(np.linalg.norm(b_vec))
    if nb <= 1e-14:
        raise ValueError("bond_direction must be nonzero.")
    b_hat = b_vec / nb

    th = np.asarray(theta_vecs, dtype=np.float64)
    if th.ndim == 1:
        # Scalar angles represent cylindrical SO(2) twists around bond_direction
        th3 = th[:, None] * b_hat[None, :]
    elif th.ndim == 2 and th.shape[1] == 1:
        th3 = th * b_hat[None, :]
    elif th.ndim == 2 and th.shape[1] == 3:
        th3 = th
    else:
        raise ValueError(f"Expected theta_vecs of shape (B,), (B, 1), or (B, 3), got {th.shape}.")

    B = th3.shape[0]
    if patch_j_generators is not None:
        J = np.asarray(patch_j_generators, dtype=np.complex128)
        if J.shape != (3, m, m):
            raise ValueError(f"patch_j_generators must have shape (3, {m}, {m}), got {J.shape}.")
        if enforce_representation_closure or require_so3_closure:
            is_closed, defect, J_axial_3 = check_patch_j_representation_closure(
                J,
                bond_direction=b_hat,
                so3_tol=so3_closure_tol,
            )
            if not is_closed:
                if require_so3_closure:
                    raise ValueError(
                        f"Projected patch_j_generators (m={m}) violates full SO(3)/SU(2) Lie-algebra "
                        f"closure: max ||[J_a, J_b] - i eps_abc J_c||_F = {defect:.4e} > {so3_closure_tol:.1e}. "
                        "Truncated 4-mode subspaces only close under cylindrical SO(2) twists around bond_direction."
                    )
                if enforce_representation_closure:
                    J = J_axial_3
        out = np.empty((B, m, m), dtype=np.complex128)
        for idx in range(B):
            tx, ty, tz = float(th3[idx, 0]), float(th3[idx, 1]), float(th3[idx, 2])
            if tx * tx + ty * ty + tz * tz < 1e-28:
                out[idx] = np.eye(m, dtype=np.complex128)
            else:
                out[idx] = linalg.expm(-1j * (tx * J[0] + ty * J[1] + tz * J[2]))
        return out

    u_spin = _batched_su2_from_theta(th3)  # (B, 2, 2)

    if r == 2 and orbital_shells is None:
        # Exact cylindrical SO(2) transverse-orbital doublet around bond_direction kron D^(1/2)
        phi = th3 @ b_hat
        cp = np.cos(phi)
        sp_ang = np.sin(phi)
        d_orb = np.zeros((B, 2, 2), dtype=np.float64)
        d_orb[:, 0, 0] = cp
        d_orb[:, 0, 1] = -sp_ang
        d_orb[:, 1, 0] = sp_ang
        d_orb[:, 1, 1] = cp
    else:
        shells = (
            tuple(int(s) for s in orbital_shells)
            if orbital_shells is not None
            else default_orbital_shells_for_modes(m)
        )
        if sum(2 * s + 1 for s in shells) != r:
            raise ValueError(
                f"orbital_shells={shells} has spatial dimension {sum(2*s+1 for s in shells)}, expected {r}."
            )
        # Rotate spatial orbitals and spin in the identical coordinate frame so [H_SOC, U_rot] == 0!
        d_orb = np.zeros((B, r, r), dtype=np.float64)
        d1_batch = _batched_so3_from_theta(th3) if (1 in shells) else None
        has_d2 = 2 in shells
        Ld_tuple = orbital_angular_momentum(_shell_orbitals(2)) if has_d2 else None

        offset = 0
        for ell in shells:
            dim_l = 2 * ell + 1
            if ell == 0:
                d_orb[:, offset, offset] = 1.0
            elif ell == 1:
                assert d1_batch is not None
                d_orb[:, offset : offset + 3, offset : offset + 3] = d1_batch
            elif ell == 2:
                assert Ld_tuple is not None
                Lx2, Ly2, Lz2 = Ld_tuple
                for idx in range(B):
                    tx, ty, tz = float(th3[idx, 0]), float(th3[idx, 1]), float(th3[idx, 2])
                    gen2 = np.real(-1j * (tx * Lx2 + ty * Ly2 + tz * Lz2))
                    d_orb[idx, offset : offset + 5, offset : offset + 5] = linalg.expm(gen2)
            else:
                raise ValueError(f"Unsupported shell ell={ell}.")
            offset += dim_l

    # Batched Kronecker product (B, r, r) kron (B, 2, 2) -> (B, 2*r, 2*r)
    return (
        d_orb[:, :, None, :, None].astype(np.complex128) * u_spin[:, None, :, None, :]
    ).reshape(B, m, m)


# ---------------------------------------------------------------------------
# 2. Degenerate-Subspace Gauge-Invariant Projectors, Multiplets & Band Tracking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultipletTransition:
    """Gauge-invariant optical transition summed across initial and final degenerate multiplets."""

    initial_multiplet: Tuple[int, ...]
    final_multiplet: Tuple[int, ...]
    initial_energy_eV: float
    final_energy_eV: float
    transition_energy_eV: float
    occupation_diff: float
    summed_oscillator_strength_eV2_nm2: float
    weighted_dipole_strength_eV_nm2: float


@dataclass(frozen=True)
class OverlapTrackedBands:
    """Overlap-tracked eigenvalues and parallel-transported eigenvectors along a k-path."""

    eigenvalues_eV: np.ndarray       # (n_k, n_bands)
    eigenvectors: np.ndarray         # (n_k, dim, n_bands)
    permutations: np.ndarray         # (n_k, n_bands) indices into raw input ordering at each k
    step_fidelities: np.ndarray      # (n_k - 1, n_bands) per-branch overlap |<u_b(k)|u_b(k+dk)>|


def group_degenerate_multiplets(
    eigenvalues_eV: Sequence[float] | np.ndarray,
    *,
    tol_eV: float = 1e-7,
) -> List[Tuple[int, ...]]:
    """Partition band indices into degenerate multiplets within ``tol_eV``."""
    ev = np.asarray(eigenvalues_eV, dtype=np.float64).ravel()
    tol = float(tol_eV)
    if tol < 0.0 or not math.isfinite(tol):
        raise ValueError(f"tol_eV must be nonnegative finite, got {tol_eV!r}.")
    if ev.size == 0:
        return []
    order = np.argsort(ev, kind="mergesort")
    groups: List[List[int]] = [[int(order[0])]]
    anchor = float(ev[order[0]])
    for idx in order[1:]:
        val = float(ev[idx])
        if abs(val - anchor) <= tol:
            groups[-1].append(int(idx))
        else:
            groups.append([int(idx)])
            anchor = val
    return [tuple(g) for g in groups]


def subspace_projector(
    eigenvectors: np.ndarray,
    indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Construct gauge-invariant subspace projector ``P_sub = sum_a |psi_a><psi_a|``.

    Invariant to ``< 1e-15`` under any unitary transformation ``V_sub -> V_sub @ U``
    within the degenerate multiplet.
    """
    V = np.asarray(eigenvectors, dtype=np.complex128)
    if V.ndim == 1:
        V = V[:, None]
    if V.ndim != 2:
        raise ValueError(f"eigenvectors must have shape (dim, n_states), got {V.shape}.")
    V_sub = V if indices is None else V[:, list(indices)]
    return V_sub @ V_sub.conj().T


def _apply_linear_op(op: Any, mat: np.ndarray) -> np.ndarray:
    if isinstance(op, np.ndarray) or sp.issparse(op):
        return np.asarray(op @ mat, dtype=np.complex128)
    if hasattr(op, "matmat"):
        return np.asarray(op.matmat(mat), dtype=np.complex128)
    if hasattr(op, "matvec"):
        return np.column_stack([np.asarray(op.matvec(mat[:, j]), dtype=np.complex128) for j in range(mat.shape[1])])
    if callable(op):
        out = op(mat)
        arr = np.asarray(out, dtype=np.complex128)
        if arr.shape == mat.shape:
            return arr
        return np.column_stack([np.asarray(op(mat[:, j]), dtype=np.complex128) for j in range(mat.shape[1])])
    raise TypeError(f"Unsupported velocity operator type {type(op)!r}.")


def multiplet_oscillator_strengths(
    eigenvalues_eV: Sequence[float] | np.ndarray,
    eigenvectors: np.ndarray,
    velocity_ops: Union[Any, Sequence[Any]],
    *,
    polarization: Sequence[complex] = (1.0, 0.0, 0.0),
    occupations: Optional[Sequence[float] | np.ndarray] = None,
    fermi_level_eV: Optional[float] = None,
    degeneracy_tol_eV: float = 1e-7,
) -> Tuple[np.ndarray, List[Tuple[int, ...]], List[MultipletTransition]]:
    """Compute gauge-invariant multiplet-summed oscillator strength matrix ``S_{AB} = Tr(P_A V_e P_B V_e^H)``.

    Evaluates ``S_{AB} = ||V_A^H (V_e V_B)||_F^2`` without materializing dense ``N x N``
    projectors, guaranteeing exact invariance under arbitrary ``U(d)`` unitary rotations
    inside Kramers or valley-degenerate multiplets.
    """
    ev = np.asarray(eigenvalues_eV, dtype=np.float64).ravel()
    V = np.asarray(eigenvectors, dtype=np.complex128)
    if V.ndim != 2 or V.shape[1] != ev.size:
        raise ValueError(f"eigenvectors shape {V.shape} incompatible with {ev.size} eigenvalues.")

    if isinstance(velocity_ops, (list, tuple)):
        if len(velocity_ops) != 3:
            raise ValueError(f"Expected 3 Cartesian velocity operators, got {len(velocity_ops)}.")
        pol = np.asarray(polarization, dtype=np.complex128).ravel()
        if pol.size != 3:
            raise ValueError(f"polarization must have length 3, got {pol.shape}.")
        nrm = float(np.linalg.norm(pol))
        if nrm <= 1e-15:
            raise ValueError("polarization vector must be nonzero.")
        ehat = pol / nrm
        Ve_V = np.zeros_like(V)
        for ax in range(3):
            if abs(ehat[ax]) > 0.0:
                Ve_V += ehat[ax] * _apply_linear_op(velocity_ops[ax], V)
    else:
        Ve_V = _apply_linear_op(velocity_ops, V)

    M_full = V.conj().T @ Ve_V  # (n_bands, n_bands)
    multiplets = group_degenerate_multiplets(ev, tol_eV=degeneracy_tol_eV)
    n_mult = len(multiplets)

    if occupations is not None:
        occ = np.asarray(occupations, dtype=np.float64).ravel()
        if occ.size != ev.size:
            raise ValueError(f"occupations size {occ.size} != {ev.size}.")
    elif fermi_level_eV is not None:
        occ = (ev <= float(fermi_level_eV)).astype(np.float64)
    else:
        occ = np.zeros_like(ev)
        occ[: ev.size // 2] = 1.0

    S_mat = np.zeros((n_mult, n_mult), dtype=np.float64)
    transitions: List[MultipletTransition] = []
    mult_E = [float(np.mean(ev[list(g)])) for g in multiplets]
    mult_f = [float(np.mean(occ[list(g)])) for g in multiplets]

    for a_idx, g_a in enumerate(multiplets):
        ia = list(g_a)
        for b_idx, g_b in enumerate(multiplets):
            ib = list(g_b)
            blk = M_full[np.ix_(ia, ib)]
            s_val = float(np.real(np.vdot(blk, blk)))
            S_mat[a_idx, b_idx] = s_val
            dE = mult_E[b_idx] - mult_E[a_idx]
            df = mult_f[a_idx] - mult_f[b_idx]
            if dE > max(1e-12, float(degeneracy_tol_eV)):
                weight = (df * s_val / dE) if abs(df) > 1e-12 else 0.0
                transitions.append(
                    MultipletTransition(
                        initial_multiplet=g_a,
                        final_multiplet=g_b,
                        initial_energy_eV=mult_E[a_idx],
                        final_energy_eV=mult_E[b_idx],
                        transition_energy_eV=dE,
                        occupation_diff=df,
                        summed_oscillator_strength_eV2_nm2=s_val,
                        weighted_dipole_strength_eV_nm2=weight,
                    )
                )
    return S_mat, multiplets, transitions


def track_bands_by_overlap(
    eigenvalues_path: Sequence[np.ndarray] | np.ndarray,
    eigenvectors_path: Sequence[np.ndarray] | np.ndarray,
    *,
    degeneracy_tol_eV: float = 1e-7,
    align_gauge: bool = True,
) -> OverlapTrackedBands:
    """Track band branches along a k-path via eigenvector/subspace overlap ``|U_k^H U_{k+dk}|``.

    Preserves physical branch connectivity across true and weakly avoided band crossings
    (including Kramers-degenerate doublet crossings where arbitrary ``U(d)`` mixing occurs
    at each k-point) instead of energy-only sorting.
    """
    ev_arr = np.asarray(eigenvalues_path, dtype=np.float64)
    vec_arr = np.asarray(eigenvectors_path, dtype=np.complex128)
    if ev_arr.ndim != 2:
        raise ValueError(f"eigenvalues_path must have shape (n_k, n_bands), got {ev_arr.shape}.")
    n_k, n_bands = ev_arr.shape
    if vec_arr.shape != (n_k, vec_arr.shape[1], n_bands):
        raise ValueError(
            f"eigenvectors_path must have shape ({n_k}, dim, {n_bands}), got {vec_arr.shape}."
        )

    tracked_E = np.empty_like(ev_arr)
    tracked_U = np.empty_like(vec_arr)
    perms = np.empty((n_k, n_bands), dtype=np.int64)
    fidelities = np.empty((max(0, n_k - 1), n_bands), dtype=np.float64)
    if n_k == 0:
        return OverlapTrackedBands(
            eigenvalues_eV=tracked_E,
            eigenvectors=tracked_U,
            permutations=perms,
            step_fidelities=fidelities,
        )

    init_order = np.argsort(ev_arr[0], kind="mergesort")
    tracked_E[0] = ev_arr[0, init_order]
    tracked_U[0] = vec_arr[0][:, init_order]
    perms[0] = init_order
    exact_rot_tol = min(float(degeneracy_tol_eV), 1e-11)

    for ik in range(1, n_k):
        U_prev = tracked_U[ik - 1]
        E_curr_raw = ev_arr[ik]
        U_curr_raw = vec_arr[ik]

        # Group current k-point into degenerate multiplets so arbitrary U(d) gauge mixing
        # inside a Kramers/valley multiplet never corrupts assignment weights!
        curr_groups = group_degenerate_multiplets(E_curr_raw, tol_eV=degeneracy_tol_eV)
        O_raw = U_prev.conj().T @ U_curr_raw  # (n_bands, n_bands)

        cost = np.zeros((n_bands, n_bands), dtype=np.float64)
        col_to_group: Dict[int, Tuple[int, ...]] = {}
        for grp in curr_groups:
            g_list = list(grp)
            e_span = float(np.max(E_curr_raw[g_list]) - np.min(E_curr_raw[g_list]))
            if len(g_list) > 1 and e_span <= exact_rot_tol:
                col_weights = np.sum(np.abs(O_raw[:, g_list]) ** 2, axis=1, keepdims=True) / float(len(g_list))
                cost[:, g_list] = -col_weights
                for c_idx in g_list:
                    col_to_group[c_idx] = grp
            else:
                # Near-degenerate but genuinely split levels (> exact_rot_tol): preserve exact
                # raw eigenpairs without cross-energy mixing so ||H u - E u|| stays at machine zero!
                for c_idx in g_list:
                    cost[:, c_idx] = -(np.abs(O_raw[:, c_idx]) ** 2)
                    col_to_group[c_idx] = (c_idx,)

        row_ind, col_ind = linear_sum_assignment(cost)
        order_rows = np.argsort(row_ind)
        perm = col_ind[order_rows]

        E_step = E_curr_raw[perm].copy()
        U_step = U_curr_raw[:, perm].copy()

        if align_gauge:
            visited = np.zeros(n_bands, dtype=bool)
            for b in range(n_bands):
                if visited[b]:
                    continue
                raw_col = int(perm[b])
                grp = col_to_group[raw_col]
                slots = [s for s in range(n_bands) if int(perm[s]) in grp]
                for s in slots:
                    visited[s] = True
                if len(slots) == 1:
                    s0 = slots[0]
                    ov0 = complex(np.vdot(U_prev[:, s0], U_step[:, s0]))
                    mag0 = abs(ov0)
                    if mag0 > 1e-15:
                        U_step[:, s0] *= np.conj(ov0 / mag0)
                    fidelities[ik - 1, s0] = float(min(1.0, mag0))
                else:
                    sub_ov = U_prev[:, slots].conj().T @ U_step[:, slots]
                    u_svd, s_vals, vh_svd = linalg.svd(sub_ov, full_matrices=False)
                    W_align = vh_svd.conj().T @ u_svd.conj().T
                    U_step[:, slots] = U_step[:, slots] @ W_align
                    for k_loc, s in enumerate(slots):
                        fidelities[ik - 1, s] = float(min(1.0, s_vals[k_loc]))
        else:
            diag_ov = np.abs(np.sum(U_prev.conj() * U_step, axis=0))
            fidelities[ik - 1] = diag_ov

        tracked_E[ik] = E_step
        tracked_U[ik] = U_step
        perms[ik] = perm

    return OverlapTrackedBands(
        eigenvalues_eV=tracked_E,
        eigenvectors=tracked_U,
        permutations=perms,
        step_fidelities=fidelities,
    )


# ---------------------------------------------------------------------------
# 3. Unified Canonical Directed Hopping & Analytic Peierls Derivative Table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanonicalHoppingTable:
    """Single canonical table of onsite blocks and directed half-bonds ``(i -> j)``.

    Guarantees exact Hermiticity and exact ``< 1e-14`` matvec parity between sparse CSR
    assembly (both ``H(k)`` and analytic Peierls velocity ``dH(k)/dk_alpha = i [H, r_alpha]``)
    and matrix-free CPU stencils for zincblende and rocksalt superlattices.
    """

    lattice: str
    local_dim: int
    n_active_atoms: int
    dimension: int
    onsite_blocks: np.ndarray         # (n_active_atoms, local_dim, local_dim) complex128 Hermitian
    src_atoms: np.ndarray             # (n_half_bonds,) int32 active atom index i
    dst_atoms: np.ndarray             # (n_half_bonds,) int32 active atom index j
    hopping_blocks: np.ndarray        # (n_half_bonds, local_dim, local_dim) complex128 T_{i<-j} at k=0
    phase_frac_vectors: np.ndarray    # (n_half_bonds, 3) float64 vector v_b s.t. phase = exp(+2*pi*i k_frac . v_b)
    bond_vectors_A: np.ndarray        # (n_half_bonds, 3) float64 Cartesian displacement r_j - r_i (A)
    cell_shifts: np.ndarray           # (n_half_bonds, 3) int32 periodic supercell wrapping shift t_ij

    def assemble_csr(
        self,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        gauge: str = "primitive",
    ) -> sp.csr_matrix:
        """Assemble exact Hermitian sparse CSR ``H(k)`` from the canonical directed table.

        Parameters
        ----------
        k_frac : Sequence[float]
            3-component fractional superlattice Bloch wavevector ``(kx, ky, kz)``.
        gauge : {"primitive", "contact"}, default "primitive"
            - ``"primitive"``: primitive-cell site-position Bloch gauge using ``phase_frac_vectors``
              (exact matvec parity with ``MatrixFreeZincblendeStencil`` / ``MatrixFreeRocksaltStencil``).
            - ``"contact"``: cell-shift / contact Bloch gauge using integer ``cell_shifts``
              ``exp(+2*pi*i k_frac . cell_shifts[b])``. Related to ``"primitive"`` by the diagonal
              unitary site-phase transformation ``U_ii(k) = exp(+2*pi*i k_frac . u_prim_i)``,
              guaranteeing identical spectrum and ``H_contact(k)[I, :] == H_contact(0)[I, :]``
              identically for all interior orbitals ``I`` with zero boundary-crossing bonds.
        """
        kf = np.asarray(k_frac, dtype=np.float64).ravel()
        if kf.size != 3:
            raise ValueError(f"k_frac must have length 3, got {kf.shape}.")
        gauge_norm = str(gauge).strip().lower()
        if gauge_norm == "primitive":
            phase_vecs = self.phase_frac_vectors
        elif gauge_norm == "contact":
            phase_vecs = self.cell_shifts.astype(np.float64, copy=False)
        else:
            raise ValueError(f"gauge must be 'primitive' or 'contact', got {gauge!r}.")
        ldim = self.local_dim
        N = self.dimension

        rows_list: List[np.ndarray] = []
        cols_list: List[np.ndarray] = []
        vals_list: List[np.ndarray] = []

        # Onsite blocks (symmetrized identically)
        for ia in range(self.n_active_atoms):
            blk = 0.5 * (self.onsite_blocks[ia] + self.onsite_blocks[ia].conj().T)
            rr, cc = np.nonzero(blk)
            if rr.size > 0:
                rows_list.append(ia * ldim + rr)
                cols_list.append(ia * ldim + cc)
                vals_list.append(blk[rr, cc])

        # Directed half-bonds + exact Hermitian conjugates
        if self.src_atoms.size > 0:
            phases = np.exp(2j * np.pi * (phase_vecs @ kf))
            for b_idx in range(self.src_atoms.size):
                ia = int(self.src_atoms[b_idx])
                ja = int(self.dst_atoms[b_idx])
                h_ij = self.hopping_blocks[b_idx] * phases[b_idx]
                rr, cc = np.nonzero(h_ij)
                if rr.size > 0:
                    v = h_ij[rr, cc]
                    rows_list.append(ia * ldim + rr)
                    cols_list.append(ja * ldim + cc)
                    vals_list.append(v)
                    rows_list.append(ja * ldim + cc)
                    cols_list.append(ia * ldim + rr)
                    vals_list.append(v.conj())

        if not rows_list:
            return sp.csr_matrix((N, N), dtype=np.complex128)
        H = sp.coo_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(N, N),
            dtype=np.complex128,
        ).tocsr()
        H.sum_duplicates()
        H.sort_indices()
        return H

    def assemble_contact_gauge_csr(
        self,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> sp.csr_matrix:
        """Assemble ``H_contact(k)`` in the cell-shift contact gauge where ``H_c(k)[I, :] == H_c(0)[I, :]``."""
        return self.assemble_csr(k_frac, gauge="contact")

    def extract_contact_partition_blocks(
        self,
        contact_orbital_indices_B: Sequence[int],
        interior_orbital_indices_I: Sequence[int],
    ) -> Tuple[sp.csr_matrix, sp.csr_matrix, Any]:
        """Return ``(D_csr, R_csr, assemble_H_BB_fn)`` in contact gauge for Contact Block Reduction.

        - ``D_csr = H_contact(0)[I, I]`` (``|I| x |I|`` Hermitian CSR, strictly ``k``-independent)
        - ``R_csr = H_contact(0)[I, B]`` (``|I| x |B|`` CSR, strictly ``k``-independent)
        - ``assemble_H_BB_fn(k_frac) -> np.ndarray`` (``|B| x |B|`` dense ``complex128`` Hermitian
          boundary block ``H_contact(k)[B, B]``, evaluated in ``O(|B|)`` time without touching ``I``)
        """
        N = self.dimension
        ldim = self.local_dim
        B_idx = np.asarray(contact_orbital_indices_B, dtype=np.int64).ravel()
        I_idx = np.asarray(interior_orbital_indices_I, dtype=np.int64).ravel()
        if B_idx.size + I_idx.size != N:
            raise ValueError(
                f"Partition (|B|={B_idx.size}, |I|={I_idx.size}) does not sum to dimension={N}."
            )
        seen = np.zeros(N, dtype=np.int8)
        if B_idx.size > 0:
            if np.any(B_idx < 0) or np.any(B_idx >= N):
                raise ValueError("contact_orbital_indices_B out of bounds.")
            seen[B_idx] += 1
        if I_idx.size > 0:
            if np.any(I_idx < 0) or np.any(I_idx >= N):
                raise ValueError("interior_orbital_indices_I out of bounds.")
            seen[I_idx] += 1
        if not np.all(seen == 1):
            raise ValueError("contact_orbital_indices_B and interior_orbital_indices_I must partition [0, N).")

        # Verify no boundary-crossing bond touches any orbital in I
        if self.src_atoms.size > 0:
            crossing_mask = np.any(self.cell_shifts != 0, axis=1)
            if np.any(crossing_mask):
                is_I_orb = np.zeros(N, dtype=bool)
                is_I_orb[I_idx] = True
                is_I_atom = np.any(is_I_orb.reshape(self.n_active_atoms, ldim), axis=1)
                if np.any(is_I_atom[self.src_atoms[crossing_mask]]) or np.any(
                    is_I_atom[self.dst_atoms[crossing_mask]]
                ):
                    raise ValueError(
                        "Invalid (B, I) partition: an interior orbital in I participates in a nonzero cell_shift bond."
                    )

        H0 = self.assemble_contact_gauge_csr((0.0, 0.0, 0.0))
        D_csr = H0[I_idx, :][:, I_idx].tocsr()
        R_csr = H0[I_idx, :][:, B_idx].tocsr()

        nB = int(B_idx.size)
        if nB == 0:
            def _empty_hbb(k_frac: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
                kf = np.asarray(k_frac, dtype=np.float64).ravel()
                if kf.size != 3:
                    raise ValueError(f"k_frac must have length 3, got {kf.shape}.")
                return np.empty((0, 0), dtype=np.complex128)

            return D_csr, R_csr, _empty_hbb

        # Precompute static (cell_shift == 0) H_BB_0 and dynamic (cell_shift != 0) boundary half-bonds
        orb_to_b = np.full(N, -1, dtype=np.int64)
        orb_to_b[B_idx] = np.arange(nB, dtype=np.int64)
        H_BB_static = H0[B_idx, :][:, B_idx].toarray()

        # Subtract zero-k contribution of crossing bonds from H_BB_static so H_BB(k) = H_BB_noncross + sum_cross
        cross_records: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if self.src_atoms.size > 0:
            crossing_indices = np.flatnonzero(np.any(self.cell_shifts != 0, axis=1))
            for b_idx in crossing_indices.tolist():
                ia = int(self.src_atoms[b_idx])
                ja = int(self.dst_atoms[b_idx])
                bi = orb_to_b[ia * ldim : (ia + 1) * ldim]
                bj = orb_to_b[ja * ldim : (ja + 1) * ldim]
                keep_i = bi >= 0
                keep_j = bj >= 0
                if np.any(keep_i) and np.any(keep_j):
                    sub_blk = self.hopping_blocks[b_idx][np.ix_(keep_i, keep_j)].copy()
                    bi_sub = bi[keep_i]
                    bj_sub = bj[keep_j]
                    sh_vec = self.cell_shifts[b_idx].astype(np.float64).copy()
                    H_BB_static[np.ix_(bi_sub, bj_sub)] -= sub_blk
                    H_BB_static[np.ix_(bj_sub, bi_sub)] -= sub_blk.conj().T
                    cross_records.append((bi_sub, bj_sub, sub_blk, sh_vec))

        H_BB_static = 0.5 * (H_BB_static + H_BB_static.conj().T)
        cross_shifts = (
            np.stack([rec[3] for rec in cross_records], axis=0)
            if cross_records
            else np.empty((0, 3), dtype=np.float64)
        )

        def _assemble_hbb(k_frac: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
            kf = np.asarray(k_frac, dtype=np.float64).ravel()
            if kf.size != 3:
                raise ValueError(f"k_frac must have length 3, got {kf.shape}.")
            out = H_BB_static.copy()
            if cross_records:
                ph = np.exp(2j * np.pi * (cross_shifts @ kf))
                for idx_c, (bi_sub, bj_sub, sub_blk, _) in enumerate(cross_records):
                    term = sub_blk * ph[idx_c]
                    out[np.ix_(bi_sub, bj_sub)] += term
                    out[np.ix_(bj_sub, bi_sub)] += term.conj().T
                out = 0.5 * (out + out.conj().T)
            return out

        return D_csr, R_csr, _assemble_hbb

    def assemble_velocity_csr(
        self,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        unit: str = "eV_A",
    ) -> Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        """Assemble gauge-covariant physical Peierls velocity ``(Vx, Vy, Vz) = i [H(k), r]``.

        Equals the exact Cartesian ``k``-derivative ``dH_atomic(k_cart)/dk_cart`` transformed
        into the table's primitive Bloch gauge, matching ``MatrixFreeZincblendeStencil`` and
        ``MatrixFreeRocksaltStencil`` ``velocity_matvec_cpu`` in ``unit='eV_A'`` (default);
        ``unit='eV_nm'`` scales by ``0.1`` for ``kane3d.observables.optics``.
        For the raw fractional ``k_frac`` derivative ``d(assemble_csr(k_frac))/dk_frac_alpha``
        in the table's periodic/primitive gauge, use ``assemble_bloch_derivative_csr``.
        """
        if unit == "eV_A":
            scale = 1.0
        elif unit == "eV_nm":
            scale = 0.1
        else:
            raise ValueError(f"unit must be 'eV_A' or 'eV_nm', got {unit!r}.")

        kf = np.asarray(k_frac, dtype=np.float64).ravel()
        if kf.size != 3:
            raise ValueError(f"k_frac must have length 3, got {kf.shape}.")
        ldim = self.local_dim
        N = self.dimension
        if self.src_atoms.size == 0:
            empty = sp.csr_matrix((N, N), dtype=np.complex128)
            return empty, empty.copy(), empty.copy()

        phases = np.exp(2j * np.pi * (self.phase_frac_vectors @ kf))
        out_axes: List[sp.csr_matrix] = []
        for ax in range(3):
            rows_list: List[np.ndarray] = []
            cols_list: List[np.ndarray] = []
            vals_list: List[np.ndarray] = []
            for b_idx in range(self.src_atoms.size):
                dr_ax = float(self.bond_vectors_A[b_idx, ax]) * scale
                if abs(dr_ax) <= 1e-16:
                    continue
                ia = int(self.src_atoms[b_idx])
                ja = int(self.dst_atoms[b_idx])
                # V_{ij} = i (H r - r H)_{ij} = +i * (r_j - r_i) * H_{ij}
                v_ij = (1j * dr_ax * phases[b_idx]) * self.hopping_blocks[b_idx]
                rr, cc = np.nonzero(v_ij)
                if rr.size > 0:
                    val = v_ij[rr, cc]
                    rows_list.append(ia * ldim + rr)
                    cols_list.append(ja * ldim + cc)
                    vals_list.append(val)
                    rows_list.append(ja * ldim + cc)
                    cols_list.append(ia * ldim + rr)
                    vals_list.append(val.conj())
            if not rows_list:
                out_axes.append(sp.csr_matrix((N, N), dtype=np.complex128))
            else:
                V_csr = sp.coo_matrix(
                    (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
                    shape=(N, N),
                    dtype=np.complex128,
                ).tocsr()
                V_csr.sum_duplicates()
                V_csr.sort_indices()
                out_axes.append(V_csr)
        return out_axes[0], out_axes[1], out_axes[2]

    def assemble_bloch_derivative_csr(
        self,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        """Assemble exact analytic ``d(assemble_csr(k_frac)) / dk_frac_alpha`` in the table gauge."""
        kf = np.asarray(k_frac, dtype=np.float64).ravel()
        if kf.size != 3:
            raise ValueError(f"k_frac must have length 3, got {kf.shape}.")
        ldim = self.local_dim
        N = self.dimension
        if self.src_atoms.size == 0:
            empty = sp.csr_matrix((N, N), dtype=np.complex128)
            return empty, empty.copy(), empty.copy()

        phases = np.exp(2j * np.pi * (self.phase_frac_vectors @ kf))
        out_axes: List[sp.csr_matrix] = []
        for ax in range(3):
            rows_list: List[np.ndarray] = []
            cols_list: List[np.ndarray] = []
            vals_list: List[np.ndarray] = []
            for b_idx in range(self.src_atoms.size):
                p_ax = float(self.phase_frac_vectors[b_idx, ax])
                if abs(p_ax) <= 1e-16:
                    continue
                ia = int(self.src_atoms[b_idx])
                ja = int(self.dst_atoms[b_idx])
                dh_ij = (2j * math.pi * p_ax * phases[b_idx]) * self.hopping_blocks[b_idx]
                rr, cc = np.nonzero(dh_ij)
                if rr.size > 0:
                    val = dh_ij[rr, cc]
                    rows_list.append(ia * ldim + rr)
                    cols_list.append(ja * ldim + cc)
                    vals_list.append(val)
                    rows_list.append(ja * ldim + cc)
                    cols_list.append(ia * ldim + rr)
                    vals_list.append(val.conj())
            if not rows_list:
                out_axes.append(sp.csr_matrix((N, N), dtype=np.complex128))
            else:
                dH_csr = sp.coo_matrix(
                    (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
                    shape=(N, N),
                    dtype=np.complex128,
                ).tocsr()
                dH_csr.sum_duplicates()
                dH_csr.sort_indices()
                out_axes.append(dH_csr)
        return out_axes[0], out_axes[1], out_axes[2]


def build_canonical_hopping_table_from_mask(
    mask: Any,
    material_card: Any,
    *,
    include_nnn: bool = False,
    passivation_anion_shift_eV: float = 0.0,
    passivation_cation_shift_eV: float = 0.0,
    surface_material: Optional[str] = None,
) -> Tuple[CanonicalHoppingTable, Any, np.ndarray]:
    """Build ``(CanonicalHoppingTable, cpu_stencil, active_dof_mask)`` sharing exact hopping tables.

    Works for both ``zincblende`` (10-band ``sp3s*`` and 20-band ``sp3d5s*``) and
    ``rocksalt`` (20-band ``sp3d5s*``, with optional 12-NNN hoppings), achieving
    ``< 1e-14`` matvec and analytic Peierls velocity parity against matrix-free CPU stencils.
    """
    from scipy.spatial import cKDTree
    from kane3d.gpu_tb.qd_geometries import atom_positions_A
    from kane3d.gpu_tb.stencil_cuda import (
        MatrixFreeZincblendeStencil,
        PRIMITIVE_BOND_DIRS,
        PRIMITIVE_BOND_DU,
        unpack_2bit,
    )
    from kane3d.gpu_tb.stencil_rocksalt_cuda import (
        MatrixFreeRocksaltStencil,
        RS_NN_DIRS,
        RS_NN_DU,
        RS_NNN_DU,
    )
    from kane3d.hamiltonians.materials_library import get_material_card

    card: Any = get_material_card(material_card) if isinstance(material_card, str) else material_card
    surf_mat = mask.surface_material if surface_material is None else str(surface_material)
    lat = str(mask.lattice).strip().lower()
    repeat = tuple(int(v) for v in mask.repeat)
    rep_arr = np.asarray(repeat, dtype=np.float64)
    a_ref = float(mask.a_ref_A)
    box = rep_arr * a_ref

    codes = np.stack(
        [unpack_2bit(mask.anion_codes, mask.n_prim), unpack_2bit(mask.cation_codes, mask.n_prim)],
        axis=-1,
    ).reshape(-1)
    active_ids = np.flatnonzero(codes > 0)
    xyz = atom_positions_A(repeat, a_ref, lat).reshape(-1, 3)[active_ids] % box
    xyz[np.isclose(xyz, box, atol=1e-9, rtol=0.0)] = 0.0

    if lat == "rocksalt":
        to_st_fn = getattr(card, "to_gpu_stencil_params", None)
        st_params = to_st_fn() if callable(to_st_fn) else card
        stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
            repeat=repeat,
            anion_codes=mask.anion_codes,
            cation_codes=mask.cation_codes,
            params=st_params,
            a_ref_A=a_ref,
            include_nnn=bool(include_nnn),
            surface_material=surf_mat,
            passivation_anion_shift_eV=float(passivation_anion_shift_eV),
            passivation_cation_shift_eV=float(passivation_cation_shift_eV),
        )
        ldim = int(stencil.local_dim)
        active_dofs = np.repeat(codes > 0, ldim)

        onsite = np.empty((active_ids.size, ldim, ldim), dtype=np.complex128)
        nn_spacing = 0.5 * a_ref
        tree = cKDTree(xyz, boxsize=box)
        nn_pairs = tree.query_pairs(nn_spacing * 1.00001, output_type="ndarray")

        dirs_nn = {tuple(int(t) for t in np.rint(row)): j for j, row in enumerate(RS_NN_DIRS)}
        missing_nn_per_atom: List[List[int]] = [list(range(6)) for _ in range(active_ids.size)]
        src_list: List[int] = []
        dst_list: List[int] = []
        hop_list: List[np.ndarray] = []
        pvec_list: List[np.ndarray] = []
        dr_list: List[np.ndarray] = []
        sh_list: List[np.ndarray] = []

        if nn_pairs.size > 0:
            u_arr, v_arr = nn_pairs[:, 0], nn_pairs[:, 1]
            shifts_nn = -np.rint((xyz[v_arr] - xyz[u_arr]) / box).astype(np.int32)
            for (ia, ja), w_sh in zip(nn_pairs, shifts_nn):
                i_act, j_act = int(ia), int(ja)
                sh_ij = w_sh.copy()
                # Orient anion (even flat_u) -> cation (odd flat_u) matching RS_NN_DIRS & RS_NN_DU
                if active_ids[i_act] % 2 == 1:
                    i_act, j_act = j_act, i_act
                    sh_ij = -sh_ij
                dr_cart = xyz[j_act] - xyz[i_act] + sh_ij * box
                d_int = tuple(int(v) for v in np.rint(dr_cart * (2.0 / a_ref)))
                b_dir = dirs_nn[d_int]
                if b_dir in missing_nn_per_atom[i_act]:
                    missing_nn_per_atom[i_act].remove(b_dir)
                if b_dir in missing_nn_per_atom[j_act]:
                    missing_nn_per_atom[j_act].remove(b_dir)
                cat_code = int(codes[active_ids[j_act]])
                T_ij = stencil._hop_nn_spin[cat_code - 1][b_dir].astype(np.complex128, copy=True)
                du_vec = np.asarray(RS_NN_DU[b_dir], dtype=np.float64)
                p_frac = du_vec / (2.0 * rep_arr)
                src_list.append(i_act)
                dst_list.append(j_act)
                hop_list.append(T_ij)
                pvec_list.append(p_frac)
                dr_list.append(dr_cart.astype(np.float64))
                sh_list.append(sh_ij)

        octa_an = stencil._octa_proj_an_unit
        octa_cat = stencil._octa_proj_cat_unit
        p_an_eV = float(stencil.passivation_anion_shift_eV)
        p_cat_eV = float(stencil.passivation_cation_shift_eV)
        for idx_a, flat_u in enumerate(active_ids):
            code_val = int(codes[flat_u])
            is_cat = bool(flat_u % 2 == 1)
            base_blk = (stencil._onsite_cat_tbl if is_cat else stencil._onsite_an_tbl)[code_val - 1].copy()
            miss_dirs = missing_nn_per_atom[idx_a]
            if miss_dirs:
                if is_cat and octa_cat is not None and abs(p_cat_eV) > 0.0:
                    for b_m in miss_dirs:
                        base_blk = base_blk + p_cat_eV * octa_cat[b_m]
                elif (not is_cat) and octa_an is not None and abs(p_an_eV) > 0.0:
                    for b_m in miss_dirs:
                        base_blk = base_blk + p_an_eV * octa_an[b_m]
            onsite[idx_a] = base_blk

        if include_nnn and stencil.has_nnn:
            nnn_spacing = a_ref / math.sqrt(2.0)
            all_pairs_nnn = tree.query_pairs(nnn_spacing * 1.00001, output_type="ndarray")
            dirs_nnn = {tuple(int(t) for t in row): j for j, row in enumerate(RS_NNN_DU)}
            nnn_an_T = stencil._hop_nnn_an_spin_T
            nnn_cat_T = stencil._hop_nnn_cat_spin_T
            code_is_wall = (0, 1, 1 if stencil._surface_is_shell else 0)
            for ia, ja in all_pairs_nnn:
                i_act, j_act = int(ia), int(ja)
                if (active_ids[i_act] % 2) != (active_ids[j_act] % 2):
                    continue
                sh_ij = -np.rint((xyz[j_act] - xyz[i_act]) / box).astype(np.int32)
                dr_cart = xyz[j_act] - xyz[i_act] + sh_ij * box
                if abs(float(np.linalg.norm(dr_cart)) - nnn_spacing) > 1e-5:
                    continue
                d_int = tuple(int(v) for v in np.rint(dr_cart * (2.0 / a_ref)))
                if d_int not in dirs_nnn:
                    i_act, j_act = j_act, i_act
                    sh_ij = -sh_ij
                    dr_cart = -dr_cart
                    d_int = tuple(int(v) for v in np.rint(dr_cart * (2.0 / a_ref)))
                b_nnn = dirs_nnn[d_int]
                is_cat = bool(active_ids[i_act] % 2 == 1)
                if is_cat:
                    assert nnn_cat_T is not None
                    wi = code_is_wall[int(codes[active_ids[i_act]]) - 1]
                    wj = code_is_wall[int(codes[active_ids[j_act]]) - 1]
                    pi = 2 if (wi != wj) else wi
                    T_ij = nnn_cat_T[pi][b_nnn].T.copy()
                else:
                    assert nnn_an_T is not None
                    T_ij = nnn_an_T[b_nnn].T.copy()
                du_vec = np.asarray(RS_NNN_DU[b_nnn], dtype=np.float64)
                p_frac = du_vec / (2.0 * rep_arr)
                src_list.append(i_act)
                dst_list.append(j_act)
                hop_list.append(np.asarray(T_ij, dtype=np.complex128))
                pvec_list.append(p_frac)
                dr_list.append(dr_cart.astype(np.float64))
                sh_list.append(sh_ij)

    elif lat == "zincblende":
        stencil = MatrixFreeZincblendeStencil.from_2bit_masks(
            repeat=repeat,
            anion_codes=mask.anion_codes,
            cation_codes=mask.cation_codes,
            params=card,
            a_ref_A=a_ref,
            surface_material=surf_mat,
            passivation_anion_shift_eV=float(passivation_anion_shift_eV),
            passivation_cation_shift_eV=float(passivation_cation_shift_eV),
        )
        ldim = int(stencil.local_dim)
        active_dofs = np.repeat(codes > 0, ldim)

        nn_spacing = a_ref * math.sqrt(3.0) / 4.0
        tree = cKDTree(xyz, boxsize=box)
        nn_pairs = tree.query_pairs(nn_spacing * 1.00001, output_type="ndarray")

        zb_signs = np.rint(PRIMITIVE_BOND_DIRS * math.sqrt(3.0)).astype(np.int32)
        dirs_zb = {tuple(int(t) for t in row): j for j, row in enumerate(zb_signs)}
        src_list = []
        dst_list = []
        hop_list = []
        pvec_list = []
        dr_list = []
        sh_list = []

        onsite = np.empty((active_ids.size, ldim, ldim), dtype=np.complex128)
        missing_bonds_per_atom: List[List[int]] = [list(range(4)) for _ in range(active_ids.size)]
        if nn_pairs.size > 0:
            u_arr, v_arr = nn_pairs[:, 0], nn_pairs[:, 1]
            shifts_zb = -np.rint((xyz[v_arr] - xyz[u_arr]) / box).astype(np.int32)
            for (ia, ja), w_sh in zip(nn_pairs, shifts_zb):
                i_act, j_act = int(ia), int(ja)
                sh_ij = w_sh.copy()
                # Orient anion (even flat_u) -> cation (odd flat_u) matching PRIMITIVE_BOND_DIRS
                if active_ids[i_act] % 2 == 1:
                    i_act, j_act = j_act, i_act
                    sh_ij = -sh_ij
                dr_cart = xyz[j_act] - xyz[i_act] + sh_ij * box
                s_int = tuple(int(v) for v in np.rint(dr_cart * (4.0 / a_ref)))
                b_dir = dirs_zb[s_int]
                if b_dir in missing_bonds_per_atom[i_act]:
                    missing_bonds_per_atom[i_act].remove(b_dir)
                if b_dir in missing_bonds_per_atom[j_act]:
                    missing_bonds_per_atom[j_act].remove(b_dir)
                an_code = int(codes[active_ids[i_act]])
                cat_code = int(codes[active_ids[j_act]])
                T_ij = stencil._hop_tbl_spin[an_code - 1][cat_code - 1][b_dir].astype(
                    np.complex128, copy=True
                )
                du_vec = np.asarray(PRIMITIVE_BOND_DU[b_dir], dtype=np.float64)
                p_frac = du_vec / (2.0 * rep_arr)
                src_list.append(i_act)
                dst_list.append(j_act)
                hop_list.append(T_ij)
                pvec_list.append(p_frac)
                dr_list.append(dr_cart.astype(np.float64))
                sh_list.append(sh_ij)

        sp3_an = stencil._sp3_proj_an_unit
        sp3_cat = stencil._sp3_proj_cat_unit
        p_an_zb = float(stencil.passivation_anion_shift_eV)
        p_cat_zb = float(stencil.passivation_cation_shift_eV)
        for idx_a, flat_u in enumerate(active_ids):
            code_val = int(codes[flat_u])
            is_cat = bool(flat_u % 2 == 1)
            blk = (stencil._onsite_cat_tbl if is_cat else stencil._onsite_an_tbl)[code_val - 1].astype(
                np.complex128, copy=True
            )
            miss_list = missing_bonds_per_atom[idx_a]
            if miss_list:
                if is_cat and sp3_cat is not None and abs(p_cat_zb) > 0.0:
                    for b_m in miss_list:
                        blk = blk + p_cat_zb * sp3_cat[b_m]
                elif (not is_cat) and sp3_an is not None and abs(p_an_zb) > 0.0:
                    for b_m in miss_list:
                        blk = blk + p_an_zb * sp3_an[b_m]
            onsite[idx_a] = blk
    else:
        raise ValueError(f"Unsupported lattice {lat!r}; expected 'zincblende' or 'rocksalt'.")

    n_act = int(active_ids.size)
    n_hb = len(src_list)
    table = CanonicalHoppingTable(
        lattice=lat,
        local_dim=ldim,
        n_active_atoms=n_act,
        dimension=n_act * ldim,
        onsite_blocks=onsite,
        src_atoms=np.asarray(src_list, dtype=np.int32),
        dst_atoms=np.asarray(dst_list, dtype=np.int32),
        hopping_blocks=(
            np.stack(hop_list, axis=0)
            if n_hb > 0
            else np.empty((0, ldim, ldim), dtype=np.complex128)
        ),
        phase_frac_vectors=(
            np.stack(pvec_list, axis=0)
            if n_hb > 0
            else np.empty((0, 3), dtype=np.float64)
        ),
        bond_vectors_A=(
            np.stack(dr_list, axis=0)
            if n_hb > 0
            else np.empty((0, 3), dtype=np.float64)
        ),
        cell_shifts=(
            np.stack(sh_list, axis=0)
            if n_hb > 0
            else np.empty((0, 3), dtype=np.int32)
        ),
    )
    return table, stencil, active_dofs


def rocksalt_csr_to_stencil_map(
    supercell: Any,
    repeat: Sequence[int],
    local_dim: int,
    k_frac: Sequence[float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(dof_perm_csr_to_stencil, site_gauge_phase_per_csr_dof)`` for ``RocksaltSKModel``.

    Transforms a periodic-gauge ``RocksaltSKModel`` vector ``x_csr`` into the primitive-grid
    gauge of ``MatrixFreeRocksaltStencil`` via ``x_st[dof_perm] = phase * x_csr``, satisfying
    ``H_st @ x_st == (UP) @ (H_csr @ x_csr)`` to ``< 1e-14``.
    """
    nx, ny, nz = (int(v) for v in repeat)
    kf = np.asarray(k_frac, dtype=np.float64).ravel()
    s = np.asarray(supercell.basis_index, dtype=np.int64) % 4
    alpha = np.asarray(supercell.basis_index, dtype=np.int64) // 4  # 0 anion, 1 cation
    cell_idx = np.asarray(supercell.cell_index, dtype=np.int64)
    fcc_half = np.asarray(FCC_SUBLATTICE_HALF_INT, dtype=np.int64)

    u = 2 * cell_idx + fcc_half[s]
    cat_mask = alpha == 1
    u[cat_mask, 0] += 2 * (1 - fcc_half[s[cat_mask], 0])

    p1 = np.mod(u[:, 0], 2 * nx)
    p2 = np.mod(u[:, 1], 2 * ny)
    p0 = np.mod((u[:, 0] + u[:, 1] + u[:, 2]) // 2, nz)
    st_atom_idx = (((p1 * (2 * ny) + p2) * nz + p0) * 2) + alpha

    atom_phases = np.exp(
        -2j
        * np.pi
        * (
            kf[0] * u[:, 0] / (2.0 * nx)
            + kf[1] * u[:, 1] / (2.0 * ny)
            + kf[2] * u[:, 2] / (2.0 * nz)
        )
    )
    ldim = int(local_dim)
    n_atoms = int(st_atom_idx.size)
    dof_perm = (
        st_atom_idx[:, None] * ldim + np.arange(ldim, dtype=np.int64)[None, :]
    ).reshape(n_atoms * ldim)
    dof_phases = np.repeat(atom_phases, ldim)
    return dof_perm, dof_phases


__all__ = [
    "axis_angle_to_so3",
    "so3_to_axis_angle",
    "bond_frame_so3",
    "cylindrical_bond_twist_so3",
    "default_orbital_shells_for_modes",
    "wigner_d_spin_half",
    "wigner_d_orbital",
    "wigner_d_orbital_from_shells",
    "wigner_d_spin_orbital",
    "check_patch_j_representation_closure",
    "wigner_d_bond_frame_batched",
    "build_atomic_soc_for_orbitals",
    "build_spin_orbital_angular_momentum",
    "MultipletTransition",
    "OverlapTrackedBands",
    "group_degenerate_multiplets",
    "subspace_projector",
    "multiplet_oscillator_strengths",
    "track_bands_by_overlap",
    "CanonicalHoppingTable",
    "build_canonical_hopping_table_from_mask",
    "rocksalt_csr_to_stencil_map",
]
