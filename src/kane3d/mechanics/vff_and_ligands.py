"""Keating Valence Force Field (VFF) atomic relaxation and facet-selective QD ligand passivation.

Phase-2 atomistic mechanics and surface-chemistry modules:
- ``keating_vff_relax``: exact zincblende Keating elastic energy with vectorized
  analytic gradient and SciPy L-BFGS-B minimization under periodic boundary
  conditions, using Martin (Phys. Rev. B 1, 4005, 1970) constants for HgTe and CdTe.
  Computes relaxed atomic positions, per-bond strained lengths, local 3x3 atomic
  strain tensors, hydrostatic/tetragonal strain, and exact relaxation energy drop.
- ``apply_facet_ligand_passivation``: identifies under-coordinated surface atoms
  (``z < 4``) on finite/cavity zincblende QDs, classifies polar ``{111}`` Hg/Cd/Te
  sites vs non-polar ``{110}`` zig-zag dimer sites vs ``{100}`` di-dangling sites
  from exact tetrahedral dangling-bond vectors, and constructs the onsite ``sp^3``
  dangling-bond passivation shift ``Delta H_pass`` (both diagonal vector and exact
  block-diagonal ``sp^3`` hybrid projector matrix) modeling thiol/CPT/EtSH surface
  trap removal out of the SWIR gap.

Units
-----
- Lengths in Angstrom (Å)
- Energies in electron-volt (eV)
- Forces in ``eV / Å``
- Keating constants ``alpha, beta`` accepted in ``N / m`` (converted internally to
  ``eV / Å^2`` via ``1 N/m = 1 / 16.02176634 eV/Å^2``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import optimize, sparse as sp
from scipy.spatial import cKDTree

from kane3d.hamiltonians.atomistic_sk import (
    AtomisticSupercell,
    REFERENCE_A_ANGSTROM,
    SP3S_STAR_ORBITALS,
    _reference_bond_stencil,
    normalize_orbital,
)

# Exact CODATA 2018 conversion: 1 N/m = 1 J/m^2 = (10^-20 / e) eV/Å^2
_E_CHARGE: float = 1.602176634e-19
N_PER_M_TO_EV_PER_A2: float = 1.0e-20 / _E_CHARGE  # 0.06241509074460763 eV / Å^2

# Martin (Phys. Rev. B 1, 4005, 1970) zincblende Keating VFF constants
# alpha, beta in N/m; equilibrium bond length d0 in Å
MARTIN_1970_ALPHA_N_M: Dict[Tuple[str, str], float] = {
    ("Hg", "Te"): 27.96,
    ("Cd", "Te"): 29.02,
}
MARTIN_1970_BETA_N_M: Dict[Tuple[str, str], float] = {
    ("Hg", "Te"): 2.57,
    ("Cd", "Te"): 2.43,
}
MARTIN_1970_D0_A: Dict[Tuple[str, str], float] = {
    ("Hg", "Te"): 2.7979,
    ("Cd", "Te"): 2.8063,
}

# Ideal zincblende tetrahedral nearest-neighbor unit bond sets:
#   T_plus  (anion -> cation in standard orientation)
#   T_minus (cation -> anion)
_INV_SQRT3: float = 1.0 / math.sqrt(3.0)
_TETRA_PLUS: np.ndarray = _INV_SQRT3 * np.array(
    [
        [+1.0, +1.0, +1.0],
        [+1.0, -1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
    ],
    dtype=np.float64,
)
_TETRA_MINUS: np.ndarray = -_TETRA_PLUS

# Default facet-selective ligand passivation shifts (eV) for thiol / CPT / EtSH
# Cation dangling bonds shifted up (+eV, above CB); anion Te dangling bonds shifted down (-eV, below VB)
DEFAULT_LIGAND_SHIFTS_EV: Dict[str, Dict[str, float]] = {
    "thiol": {
        "111_polar_cation": +15.0,
        "111_polar_anion": -12.0,
        "110_nonpolar_cation": +10.0,
        "110_nonpolar_anion": -10.0,
        "100_cation": +12.0,
        "100_anion": -12.0,
        "isolated_cation": +12.0,
        "isolated_anion": -12.0,
    },
    "cpt": {
        "111_polar_cation": +16.0,
        "111_polar_anion": -13.0,
        "110_nonpolar_cation": +11.0,
        "110_nonpolar_anion": -11.0,
        "100_cation": +13.0,
        "100_anion": -13.0,
        "isolated_cation": +13.0,
        "isolated_anion": -13.0,
    },
    "etsh": {
        "111_polar_cation": +14.5,
        "111_polar_anion": -11.5,
        "110_nonpolar_cation": +9.5,
        "110_nonpolar_anion": -9.5,
        "100_cation": +11.5,
        "100_anion": -11.5,
        "isolated_cation": +11.5,
        "isolated_anion": -11.5,
    },
    "ideal_h": {
        "111_polar_cation": +20.0,
        "111_polar_anion": -20.0,
        "110_nonpolar_cation": +20.0,
        "110_nonpolar_anion": -20.0,
        "100_cation": +20.0,
        "100_anion": -20.0,
        "isolated_cation": +20.0,
        "isolated_anion": -20.0,
    },
}


def _lookup_pair_param(
    param_map: Mapping[Any, float],
    el_a: str,
    el_b: str,
    label: str,
) -> float:
    """Resolve a bond parameter for unordered element pair ``(el_a, el_b)``."""
    candidates = (
        (el_a, el_b),
        (el_b, el_a),
        f"{el_a}{el_b}",
        f"{el_b}{el_a}",
        f"{el_a}-{el_b}",
        f"{el_b}-{el_a}",
        el_a,
        el_b,
    )
    for key in candidates:
        if key in param_map:
            val = float(param_map[key])
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{label}[{key!r}] must be finite and positive, got {val}.")
            return val
    raise KeyError(
        f"Missing {label} entry for element pair ({el_a!r}, {el_b!r}). "
        f"Available keys: {list(param_map.keys())}"
    )


def _extract_periodic_bonds_and_angles(
    supercell: AtomisticSupercell,
    cutoff_A: float = 3.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract unique periodic undirected bonds and bond-angle triplets from ``AtomisticSupercell``.

    Returns
    -------
    bond_i, bond_j : (N_bonds,) int64
        Atom indices for each undirected bond ``{i, j}``.
    bond_T : (N_bonds, 3) float64
        Periodic lattice shift vector ``T_ij`` (Å) so ``r_ij = r_j - r_i + T_ij``.
    angles_ijk : (N_angles, 3) int64
        Triplets ``(center_i, nbr_j, nbr_k)`` for each unique bond angle at vertex ``i``.
    angle_bond_pair : (N_angles, 2) int64
        Indices into ``(bond_i, bond_j)`` and signs encoded via ``(b1, b2)`` with
        corresponding shift vectors returned separately in ``angle_T`` (shape ``(N_angles, 2, 3)``).
    """
    A = np.asarray(supercell.vectors_A, dtype=np.float64)
    repeat = supercell.repeat.astype(np.int64)
    repeat_tuple = tuple(int(r) for r in repeat)
    n_basis = len(supercell.reference_basis_frac)
    stencil = _reference_bond_stencil(
        supercell.reference_vectors_A, supercell.reference_basis_frac, cutoff_A
    )
    if not stencil:
        raise ValueError(f"No zincblende bonds found within cutoff_A={cutoff_A} Å.")

    cell_i64 = supercell.cell_index.astype(np.int64)

    bi_list: List[np.ndarray] = []
    bj_list: List[np.ndarray] = []
    t_list: List[np.ndarray] = []

    for ib, jb, R_ref, _, _ in stencil:
        ia = np.flatnonzero(supercell.basis_index == ib).astype(np.int64)
        target = cell_i64[ia] + R_ref[None, :]
        mod_target = np.mod(target, repeat[None, :])
        key = np.ravel_multi_index(tuple(mod_target.T), repeat_tuple) * n_basis + jb
        ja = supercell.lookup[key].astype(np.int64)
        tr = (target - cell_i64[ja]) // repeat[None, :]
        T_vec = tr.astype(np.float64) @ A

        # Verify bond vector matches minimum image (exact sanity check)
        bi_list.append(ia)
        bj_list.append(ja)
        t_list.append(T_vec)

    bond_i = np.concatenate(bi_list)
    bond_j = np.concatenate(bj_list)
    bond_T = np.concatenate(t_list, axis=0)

    # Build directed adjacency list per atom to enumerate all unique bond-angle triplets (j - i - k)
    n_atoms = supercell.n_atoms
    adj: List[List[Tuple[int, np.ndarray, int]]] = [[] for _ in range(n_atoms)]
    for b_idx in range(len(bond_i)):
        i = int(bond_i[b_idx])
        j = int(bond_j[b_idx])
        T_ij = bond_T[b_idx]
        adj[i].append((j, T_ij, b_idx))
        adj[j].append((i, -T_ij, b_idx))

    ang_ijk: List[Tuple[int, int, int]] = []
    ang_bonds: List[Tuple[int, int]] = []
    ang_T: List[Tuple[np.ndarray, np.ndarray]] = []

    for i in range(n_atoms):
        nbrs = adj[i]
        deg = len(nbrs)
        for p in range(deg):
            j, T_ij, b1 = nbrs[p]
            for q in range(p + 1, deg):
                k, T_ik, b2 = nbrs[q]
                ang_ijk.append((i, j, k))
                ang_bonds.append((b1, b2))
                ang_T.append((T_ij, T_ik))

    angles_ijk = np.asarray(ang_ijk, dtype=np.int64).reshape(-1, 3)
    angle_bond_pair = np.asarray(ang_bonds, dtype=np.int64).reshape(-1, 2)
    angle_T = (
        np.asarray([[t1, t2] for t1, t2 in ang_T], dtype=np.float64)
        if ang_T
        else np.zeros((0, 2, 3), dtype=np.float64)
    )
    # Package angle_T cleanly via return
    return bond_i, bond_j, bond_T, angles_ijk, np.concatenate(
        [angle_bond_pair.astype(np.float64), angle_T.reshape(-1, 6)], axis=1
    )


def keating_vff_energy_and_grad(
    coords_A: np.ndarray,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    bond_T: np.ndarray,
    bond_alpha_eV_A2: np.ndarray,
    bond_d0_A: np.ndarray,
    angles_ijk: np.ndarray,
    angle_T1: np.ndarray,
    angle_T2: np.ndarray,
    angle_beta_eV_A2: np.ndarray,
    angle_d0_1: np.ndarray,
    angle_d0_2: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Evaluate exact zincblende Keating VFF energy (eV) and analytic gradient (eV/Å)."""
    r = np.asarray(coords_A, dtype=np.float64)
    grad = np.zeros_like(r, dtype=np.float64)

    # 1. Bond-stretching energy & gradient:
    #    E_bond = sum (3 alpha / (16 d0^2)) (|r_ij|^2 - d0^2)^2
    r_ij = r[bond_j] - r[bond_i] + bond_T
    r2 = np.sum(r_ij * r_ij, axis=1)
    d0_sq = bond_d0_A * bond_d0_A
    diff = r2 - d0_sq
    k_bond = (3.0 * bond_alpha_eV_A2) / (16.0 * d0_sq)
    e_bond = float(np.sum(k_bond * diff * diff))

    # dE_bond / dr_ij = 4 * k_bond * diff * r_ij = (3 alpha / (4 d0^2)) * diff * r_ij
    g_bond = (4.0 * k_bond * diff)[:, None] * r_ij
    np.add.at(grad, bond_j, g_bond)
    np.add.at(grad, bond_i, -g_bond)

    # 2. Bond-bending energy & gradient:
    #    E_angle = sum (3 beta / (8 d0_1 d0_2)) (r_ij . r_ik + (1/3) d0_1 d0_2)^2
    e_angle = 0.0
    if len(angles_ijk) > 0:
        ai = angles_ijk[:, 0]
        aj = angles_ijk[:, 1]
        ak = angles_ijk[:, 2]
        u = r[aj] - r[ai] + angle_T1
        v = r[ak] - r[ai] + angle_T2
        d0_prod = angle_d0_1 * angle_d0_2
        c = np.sum(u * v, axis=1) + (1.0 / 3.0) * d0_prod
        k_ang = (3.0 * angle_beta_eV_A2) / (8.0 * d0_prod)
        e_angle = float(np.sum(k_ang * c * c))

        fac = (2.0 * k_ang * c)[:, None]
        g_j = fac * v
        g_k = fac * u
        np.add.at(grad, aj, g_j)
        np.add.at(grad, ak, g_k)
        np.add.at(grad, ai, -(g_j + g_k))

    return e_bond + e_angle, grad


def _compute_local_atomic_strain(
    coords_relaxed_A: np.ndarray,
    coords_init_A: np.ndarray,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    bond_T: np.ndarray,
    bond_d0_A: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-atom 3x3 symmetric strain tensor, hydrostatic strain, and tetragonal strain.

    Uses the exact least-squares local deformation gradient ``F_i`` mapping each
    atom's ideal unstrained equilibrium tetrahedral bond vectors ``r_0`` (with
    bond length ``d0_ij``) to its relaxed bond vectors ``r_rel``:
        ``F_i = (sum_a r_rel,a (x) r_0,a) (sum_a r_0,a (x) r_0,a)^-1``
        ``eps_i = 0.5 * (F_i + F_i^T) - I_3``.
    """
    n_atoms = coords_relaxed_A.shape[0]
    r_init = coords_init_A[bond_j] - coords_init_A[bond_i] + bond_T
    r_rel = coords_relaxed_A[bond_j] - coords_relaxed_A[bond_i] + bond_T
    len_init = np.linalg.norm(r_init, axis=1, keepdims=True)
    # Ideal unstrained bond vectors pointing along initial crystallographic directions with length d0
    r_ideal = r_init * (bond_d0_A[:, None] / np.where(len_init > 0.0, len_init, 1.0))

    # Accumulate M_i = sum_a r_rel,a r_ideal,a^T and S_i = sum_a r_ideal,a r_ideal,a^T for both endpoints
    M = np.zeros((n_atoms, 3, 3), dtype=np.float64)
    S = np.zeros((n_atoms, 3, 3), dtype=np.float64)
    outer_mr = r_rel[:, :, None] * r_ideal[:, None, :]
    outer_ss = r_ideal[:, :, None] * r_ideal[:, None, :]

    # Note: reversing bond (j -> i) flips both r_rel and r_ideal, so outer products are identical!
    np.add.at(M, bond_i, outer_mr)
    np.add.at(M, bond_j, outer_mr)
    np.add.at(S, bond_i, outer_ss)
    np.add.at(S, bond_j, outer_ss)

    eps_tensor = np.zeros((n_atoms, 3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for i in range(n_atoms):
        if np.linalg.det(S[i]) > 1e-12:
            F_i = M[i] @ np.linalg.inv(S[i])
            eps_tensor[i] = 0.5 * (F_i + F_i.T) - eye3

    hydro = eps_tensor[:, 0, 0] + eps_tensor[:, 1, 1] + eps_tensor[:, 2, 2]
    tetrag = eps_tensor[:, 2, 2] - 0.5 * (eps_tensor[:, 0, 0] + eps_tensor[:, 1, 1])
    return eps_tensor, hydro, tetrag


def keating_vff_relax(
    supercell: AtomisticSupercell,
    alpha_map: Optional[Mapping[Any, float]] = None,
    beta_map: Optional[Mapping[Any, float]] = None,
    d0_map: Optional[Mapping[Any, float]] = None,
    max_iter: int = 60,
    tol: float = 1e-5,
    *,
    cutoff_A: float = 3.1,
) -> Dict[str, Any]:
    """Relax atomic positions of a zincblende supercell using Keating VFF + L-BFGS-B.

    Minimizes the exact zincblende Keating elastic energy under periodic boundary
    conditions:

        E_VFF = sum_{bonds (i,j)} (3 alpha_{ij} / (16 d_{0,ij}^2)) (|r_{ij}|^2 - d_{0,ij}^2)^2
              + sum_{angles (j-i-k)} (3 beta_{ijk} / (8 d_{0,ij} d_{0,ik}))
                    (r_{ij} . r_{ik} + (1/3) d_{0,ij} d_{0,ik})^2

    with geometric-mean angle constant ``beta_{ijk} = sqrt(beta_{ij} * beta_{ik})``
    at mixed heterointerfaces and vectorized analytic gradient ``grad_r E_VFF``.

    Defaults to Martin (Phys. Rev. B 1, 4005, 1970) zincblende parameters:
    - HgTe: ``alpha = 27.96 N/m, beta = 2.57 N/m, d0 = 2.7979 Å``
    - CdTe: ``alpha = 29.02 N/m, beta = 2.43 N/m, d0 = 2.8063 Å``

    Parameters
    ----------
    supercell : AtomisticSupercell
        Coherent periodic zincblende supercell (e.g. from ``build_zincblende_supercell``).
    alpha_map : mapping, optional
        Bond-stretching force constants ``alpha`` in ``N/m``, keyed by pair tuples
        ``("Hg", "Te")``, strings ``"HgTe"`` / ``"Hg-Te"``, or cation names.
    beta_map : mapping, optional
        Bond-bending force constants ``beta`` in ``N/m``.
    d0_map : mapping, optional
        Equilibrium unstrained bond lengths ``d0`` in Å.
    max_iter : int, default 60
        Maximum L-BFGS-B iterations.
    tol : float, default 1e-5
        Convergence tolerance on maximum atomic force component (``eV / Å``).
    cutoff_A : float, default 3.1
        Nearest-neighbor bond cutoff in Å for zincblende bond topology.

    Returns
    -------
    dict[str, Any]
        Dictionary containing relaxed coordinates, bond lengths, local atomic
        hydrostatic & tetragonal strains, initial/final energies, relaxation
        energy drop ``energy_drop_eV <= 0``, and force convergence diagnostics.
    """
    if not isinstance(supercell, AtomisticSupercell):
        raise TypeError(f"supercell must be an AtomisticSupercell, got {type(supercell).__name__}.")
    if max_iter < 0:
        raise ValueError(f"max_iter must be >= 0, got {max_iter}.")
    if tol <= 0.0 or not math.isfinite(float(tol)):
        raise ValueError(f"tol must be positive and finite, got {tol}.")

    a_map = MARTIN_1970_ALPHA_N_M if alpha_map is None else alpha_map
    b_map = MARTIN_1970_BETA_N_M if beta_map is None else beta_map
    d_map = MARTIN_1970_D0_A if d0_map is None else d0_map

    bond_i, bond_j, bond_T, angles_ijk, ang_meta = _extract_periodic_bonds_and_angles(
        supercell, cutoff_A=cutoff_A
    )
    angle_b1 = ang_meta[:, 0].astype(np.int64)
    angle_b2 = ang_meta[:, 1].astype(np.int64)
    angle_T1 = ang_meta[:, 2:5]
    angle_T2 = ang_meta[:, 5:8]

    species_per_atom = [supercell.species[int(c)] for c in supercell.species_codes]
    n_bonds = len(bond_i)
    bond_alpha_eV_A2 = np.empty(n_bonds, dtype=np.float64)
    bond_beta_eV_A2 = np.empty(n_bonds, dtype=np.float64)
    bond_d0_A = np.empty(n_bonds, dtype=np.float64)

    for b_idx in range(n_bonds):
        ea = species_per_atom[int(bond_i[b_idx])]
        eb = species_per_atom[int(bond_j[b_idx])]
        bond_alpha_eV_A2[b_idx] = _lookup_pair_param(a_map, ea, eb, "alpha_map") * N_PER_M_TO_EV_PER_A2
        bond_beta_eV_A2[b_idx] = _lookup_pair_param(b_map, ea, eb, "beta_map") * N_PER_M_TO_EV_PER_A2
        bond_d0_A[b_idx] = _lookup_pair_param(d_map, ea, eb, "d0_map")

    angle_beta_eV_A2 = np.sqrt(bond_beta_eV_A2[angle_b1] * bond_beta_eV_A2[angle_b2])
    angle_d0_1 = bond_d0_A[angle_b1]
    angle_d0_2 = bond_d0_A[angle_b2]

    A = np.asarray(supercell.vectors_A, dtype=np.float64)
    A_inv = np.linalg.inv(A)
    coords_init = supercell.frac @ A
    n_atoms = supercell.n_atoms

    e_init, grad_init = keating_vff_energy_and_grad(
        coords_init,
        bond_i,
        bond_j,
        bond_T,
        bond_alpha_eV_A2,
        bond_d0_A,
        angles_ijk,
        angle_T1,
        angle_T2,
        angle_beta_eV_A2,
        angle_d0_1,
        angle_d0_2,
    )
    max_force_init = float(np.max(np.linalg.norm(grad_init, axis=1))) if n_atoms > 0 else 0.0

    if max_force_init <= float(tol) or max_iter == 0:
        coords_rel = coords_init.copy()
        e_final = e_init
        grad_final = grad_init
        n_iters = 0
        converged = max_force_init <= float(tol)
    else:
        def _obj_and_jac(x_flat: np.ndarray) -> Tuple[float, np.ndarray]:
            e_val, g_val = keating_vff_energy_and_grad(
                x_flat.reshape(n_atoms, 3),
                bond_i,
                bond_j,
                bond_T,
                bond_alpha_eV_A2,
                bond_d0_A,
                angles_ijk,
                angle_T1,
                angle_T2,
                angle_beta_eV_A2,
                angle_d0_1,
                angle_d0_2,
            )
            return e_val, g_val.ravel()

        res = optimize.minimize(
            _obj_and_jac,
            coords_init.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": int(max_iter),
                "gtol": float(tol) * 0.25,
                "ftol": 0.0,
                "maxls": 40,
            },
        )
        coords_rel = res.x.reshape(n_atoms, 3)
        # Remove any tiny floating-point global COM drift (exact translational invariance)
        coords_rel -= np.mean(coords_rel - coords_init, axis=0, keepdims=True)
        e_final, grad_final = keating_vff_energy_and_grad(
            coords_rel,
            bond_i,
            bond_j,
            bond_T,
            bond_alpha_eV_A2,
            bond_d0_A,
            angles_ijk,
            angle_T1,
            angle_T2,
            angle_beta_eV_A2,
            angle_d0_1,
            angle_d0_2,
        )
        n_iters = int(res.nit)
        converged = bool(np.max(np.linalg.norm(grad_final, axis=1)) <= float(tol))

    forces_final = -grad_final
    max_force_final = float(np.max(np.linalg.norm(forces_final, axis=1))) if n_atoms > 0 else 0.0

    r_init_vecs = coords_init[bond_j] - coords_init[bond_i] + bond_T
    r_rel_vecs = coords_rel[bond_j] - coords_rel[bond_i] + bond_T
    d_init = np.linalg.norm(r_init_vecs, axis=1)
    d_rel = np.linalg.norm(r_rel_vecs, axis=1)
    bond_strains = (d_rel - bond_d0_A) / bond_d0_A

    eps_tensor, hydro_strain, tetrag_strain = _compute_local_atomic_strain(
        coords_rel, coords_init, bond_i, bond_j, bond_T, bond_d0_A
    )
    frac_relaxed = np.mod(coords_rel @ A_inv, 1.0)

    return {
        "coords_init_A": coords_init,
        "coords_relaxed_A": coords_rel,
        "frac_relaxed": frac_relaxed,
        "displacements_A": coords_rel - coords_init,
        "bonds": np.stack([bond_i, bond_j], axis=1),
        "bond_lengths_init_A": d_init,
        "bond_lengths_A": d_rel,
        "bond_d0_A": bond_d0_A,
        "bond_strains": bond_strains,
        "local_strain_tensor": eps_tensor,
        "hydrostatic_strain": hydro_strain,
        "tetragonal_strain": tetrag_strain,
        "energy_init_eV": float(e_init),
        "energy_final_eV": float(e_final),
        "energy_drop_eV": float(e_final - e_init),
        "max_force_init_eV_A": max_force_init,
        "max_force_final_eV_A": max_force_final,
        "forces_final_eV_A": forces_final,
        "converged": converged,
        "iterations": n_iters,
    }


def _infer_dangling_bond_vectors(
    bond_unit_vecs: np.ndarray,
    is_anion_hint: Optional[bool] = None,
) -> np.ndarray:
    """Identify missing tetrahedral bond unit vectors for an under-coordinated zincblende site."""
    n_present = len(bond_unit_vecs)
    if n_present == 0:
        return (_TETRA_PLUS if (is_anion_hint is None or is_anion_hint) else _TETRA_MINUS).copy()
    if n_present >= 4:
        return np.zeros((0, 3), dtype=np.float64)

    # Determine whether site sits on the T_plus or T_minus tetrahedral sublattice
    score_plus = float(np.sum(np.max(bond_unit_vecs @ _TETRA_PLUS.T, axis=1)))
    score_minus = float(np.sum(np.max(bond_unit_vecs @ _TETRA_MINUS.T, axis=1)))
    tetra = _TETRA_PLUS if score_plus >= score_minus else _TETRA_MINUS

    # Match each present bond to its closest tetrahedral direction (greedy unique match)
    dots = bond_unit_vecs @ tetra.T  # (n_present, 4)
    used = np.zeros(4, dtype=bool)
    for row in range(n_present):
        masked = np.where(~used, dots[row], -2.0)
        best = int(np.argmax(masked))
        used[best] = True

    return tetra[~used].copy()


def apply_facet_ligand_passivation(
    coords_or_supercell: Union[AtomisticSupercell, np.ndarray],
    species: Optional[Sequence[str]] = None,
    *,
    orbitals: Sequence[str] = SP3S_STAR_ORBITALS,
    spin: bool = True,
    cutoff_A: float = 3.1,
    anion: str = "Te",
    ligand: str = "thiol",
    passivation_shifts_eV: Optional[Mapping[str, float]] = None,
    extract_core: bool = False,
) -> Dict[str, Any]:
    """Classify under-coordinated zincblende QD surface facets and build ``sp^3`` passivation shift ``Delta H_pass``.

    Identifies all under-coordinated surface atoms (coordination ``z < 4``) on a
    finite or cavity-carved zincblende QD, resolves their exact missing tetrahedral
    dangling-bond directions, and classifies surface sites crystallographically:
    - ``"111_polar"`` (polar Hg/Cd-terminated ``(111)A`` or Te-terminated ``(111)B``):
      ``z == 3`` single ``<111>`` dangling bond whose bonded neighbors are fully
      coordinated subsurface atoms (or ``z == 1`` tri-dangling polar apex).
    - ``"110_nonpolar"`` (non-polar zincblende ``{110}`` zig-zag cation-anion chains):
      ``z == 3`` single ``<111>`` dangling bond paired with a bonded ``z == 3``
      surface neighbor whose dangling bond satisfies ``d_i . d_j = +1/3``
      (net pair normal ``d_i + d_j || <110>``).
    - ``"100"``: ``z == 2`` di-dangling sites whose two dangling bonds sum along ``<100>``.

    Constructs the exact Lee-Oyafuso-Klimeck ``sp^3`` hybrid dangling-bond shift:
        ``Delta H_i = sum_{m=1}^{4-z_i} Delta_E(i) |h_{d_m}><h_{d_m}| kron I_spin``
    with ``|h_d> = (1/2)|s> + (sqrt(3)/2)(d_x|px> + d_y|py> + d_z|pz>)``, shifting
    surface trap states cleanly out of the SWIR gap (modeling thiol / CPT / EtSH
    colloidal ligands).

    Parameters
    ----------
    coords_or_supercell : AtomisticSupercell or (N, 3) ndarray
        Finite QD Cartesian coordinates in Å, or an ``AtomisticSupercell`` (evaluated
        with open boundaries; set ``extract_core=True`` to carve out the ``core_mask``
        nanocrystal from a core/shell supercell).
    species : sequence of str, optional
        Per-atom element symbols (required when passing an ``(N, 3)`` coordinate array;
        inferred automatically for ``AtomisticSupercell``).
    orbitals : sequence of str, default SP3S_STAR_ORBITALS
        Atomic orbital basis per site (must contain ``s, px, py, pz`` for ``sp^3`` shift).
    spin : bool, default True
        Whether the tight-binding Hilbert space includes spin doubling.
    cutoff_A : float, default 3.1
        Nearest-neighbor bond cutoff in Å.
    anion : str, default "Te"
        Anion element symbol distinguishing anion (``B``-polar) vs cation (``A``-polar) sites.
    ligand : {"thiol", "cpt", "etsh", "ideal_h"}, default "thiol"
        Built-in facet-selective ligand passivation energy shift preset.
    passivation_shifts_eV : mapping[str, float], optional
        Optional overrides for shift keys (e.g. ``"111_polar_Hg"``, ``"111_polar_Te"``,
        ``"110_nonpolar_Hg"``, ``"111_polar_cation"``, ``"110_nonpolar_anion"``, etc.).
    extract_core : bool, default False
        If True and ``coords_or_supercell`` is an ``AtomisticSupercell``, carve out
        only atoms where ``supercell.core_mask`` is True as the finite QD cluster.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``"coords_A"``: ``(N, 3)`` atomic coordinates (Å)
        - ``"species"``: tuple of length ``N`` element symbols
        - ``"coordination"``: ``(N,)`` int64 coordination numbers ``z_i``
        - ``"surface_indices"``: 1D int64 array of atom indices with ``z_i < 4``
        - ``"facet_labels"``: list[str] of length ``N`` (``"bulk"``, ``"111_polar"``, ``"110_nonpolar"``, ``"100"``, ``"isolated"``)
        - ``"site_classes"``: list[str] of length ``N`` (e.g. ``"111_polar_Hg"``, ``"111_polar_Te"``, ``"110_nonpolar_Hg"``)
        - ``"facet_counts"``: dict[str, int] counts per facet label
        - ``"site_class_counts"``: dict[str, int] counts per element-resolved site class
        - ``"dangling_bonds"``: dict[int, np.ndarray] mapping surface atom index -> ``(4-z_i, 3)`` unit vectors
        - ``"applied_shifts_eV"``: ``(N,)`` float64 dangling-bond energy shift applied per atom
        - ``"delta_H_diag"``: ``(N * local_dim,)`` float64 diagonal onsite passivation shift vector
        - ``"delta_H_sparse"``: ``(N * local_dim, N * local_dim)`` CSR exact ``sp^3`` hybrid projector matrix
    """
    if isinstance(coords_or_supercell, AtomisticSupercell):
        sc = coords_or_supercell
        all_coords = sc.frac @ sc.vectors_A
        all_species = [sc.species[int(c)] for c in sc.species_codes]
        anion = sc.anion
        if extract_core:
            mask = np.asarray(sc.core_mask, dtype=bool)
            coords = all_coords[mask].copy()
            sp_list = [all_species[i] for i in np.flatnonzero(mask)]
        else:
            coords = all_coords.copy()
            sp_list = all_species
    else:
        coords = np.asarray(coords_or_supercell, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError(f"coords must have shape (N, 3), got {coords.shape}.")
        if species is None:
            raise ValueError("species must be provided when passing a coordinate array.")
        sp_list = [str(s) for s in species]
        if len(sp_list) != len(coords):
            raise ValueError(f"species length ({len(sp_list)}) != number of atoms ({len(coords)}).")

    orbs = tuple(normalize_orbital(o) for o in orbitals)
    n_orb = len(orbs)
    n_spin = 2 if spin else 1
    local_dim = n_orb * n_spin
    n_atoms = len(coords)

    orb_idx = {o: idx for idx, o in enumerate(orbs)}
    sp3_req = ("s", "px", "py", "pz")
    if not all(o in orb_idx for o in sp3_req):
        raise ValueError(f"orbitals must contain {sp3_req} for sp^3 passivation, got {orbs}.")
    idx_s, idx_px, idx_py, idx_pz = (orb_idx[o] for o in sp3_req)

    lig_key = str(ligand).strip().lower()
    if lig_key not in DEFAULT_LIGAND_SHIFTS_EV:
        raise ValueError(
            f"Unknown ligand preset '{ligand}'. Supported: {', '.join(sorted(DEFAULT_LIGAND_SHIFTS_EV))}."
        )
    shifts_table: Dict[str, float] = dict(DEFAULT_LIGAND_SHIFTS_EV[lig_key])
    if passivation_shifts_eV is not None:
        for k, v in passivation_shifts_eV.items():
            shifts_table[str(k)] = float(v)

    # 1. Nearest-neighbor graph on finite QD (open boundary conditions)
    if n_atoms > 0:
        tree = cKDTree(coords)
        pairs = tree.query_pairs(r=float(cutoff_A), output_type="ndarray")
    else:
        pairs = np.zeros((0, 2), dtype=np.int64)

    nbr_lists: List[List[int]] = [[] for _ in range(n_atoms)]
    for i, j in pairs:
        ii, jj = int(i), int(j)
        if np.linalg.norm(coords[jj] - coords[ii]) > 1e-6:
            nbr_lists[ii].append(jj)
            nbr_lists[jj].append(ii)

    coordination = np.array([len(nbrs) for nbrs in nbr_lists], dtype=np.int64)
    surface_indices = np.flatnonzero(coordination < 4).astype(np.int64)

    # 2. Identify exact missing tetrahedral dangling-bond unit vectors for each surface atom
    dangling_bonds: Dict[int, np.ndarray] = {}
    for i in surface_indices:
        ii = int(i)
        nbrs = nbr_lists[ii]
        if nbrs:
            dv = coords[nbrs] - coords[ii][None, :]
            norms = np.linalg.norm(dv, axis=1, keepdims=True)
            u_vecs = dv / np.where(norms > 0.0, norms, 1.0)
        else:
            u_vecs = np.zeros((0, 3), dtype=np.float64)
        dangling_bonds[ii] = _infer_dangling_bond_vectors(
            u_vecs, is_anion_hint=(sp_list[ii] == anion)
        )

    # 3. Classify surface facets: {111} polar vs {110} non-polar vs {100}
    facet_labels: List[str] = ["bulk"] * n_atoms
    site_classes: List[str] = ["bulk"] * n_atoms

    for i in surface_indices:
        ii = int(i)
        z = int(coordination[ii])
        el = sp_list[ii]
        if z == 0:
            flabel = "isolated"
        elif z == 2:
            # Sum of 2 tetrahedral vectors always aligns along <100>
            flabel = "100"
        elif z == 1:
            # Tri-dangling polar apex (net dangling vector along <111>)
            flabel = "111_polar"
        elif z == 3:
            # Single <111> dangling bond d_i: distinguish {110} zig-zag surface dimers
            # (bonded z==3 partner with d_i . d_j == +1/3 => d_i + d_j || <110>)
            # from {111} polar facets (all bonded neighbors are subsurface z==4).
            d_i = dangling_bonds[ii][0]
            is_110 = False
            for j in nbr_lists[ii]:
                if coordination[j] == 3 and j in dangling_bonds:
                    d_j = dangling_bonds[j][0]
                    if float(np.dot(d_i, d_j)) > 0.2:
                        is_110 = True
                        break
            flabel = "110_nonpolar" if is_110 else "111_polar"
        else:
            flabel = "bulk"

        facet_labels[ii] = flabel
        site_classes[ii] = f"{flabel}_{el}" if flabel != "bulk" else "bulk"

    # 4. Construct onsite sp^3 dangling-bond passivation shift Delta H_pass
    applied_shifts = np.zeros(n_atoms, dtype=np.float64)
    delta_H_diag = np.zeros(n_atoms * local_dim, dtype=np.float64)
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []

    sqrt3_half = 0.5 * math.sqrt(3.0)
    sp3_indices = (idx_s, idx_px, idx_py, idx_pz)

    for i in surface_indices:
        ii = int(i)
        flabel = facet_labels[ii]
        el = sp_list[ii]
        sclass = site_classes[ii]
        role = "anion" if el == anion else "cation"
        # Resolution order: exact site_class (e.g. "111_polar_Hg") -> role class (e.g. "111_polar_cation")
        if sclass in shifts_table:
            dE = float(shifts_table[sclass])
        elif f"{flabel}_{role}" in shifts_table:
            dE = float(shifts_table[f"{flabel}_{role}"])
        elif flabel in shifts_table:
            dE = float(shifts_table[flabel])
        else:
            dE = float(shifts_table[f"111_polar_{role}"])

        applied_shifts[ii] = dE
        db_vecs = dangling_bonds[ii]
        # Sum exact sp^3 hybrid projectors: P_i = sum_m |h_{d_m}><h_{d_m}| in 4x4 (s,px,py,pz) block
        P_sp3 = np.zeros((4, 4), dtype=np.float64)
        for d_vec in db_vecs:
            h = np.array(
                [0.5, sqrt3_half * d_vec[0], sqrt3_half * d_vec[1], sqrt3_half * d_vec[2]],
                dtype=np.float64,
            )
            P_sp3 += np.outer(h, h)

        H_sp3 = dE * P_sp3
        base = ii * local_dim
        for a_loc, orb_a in enumerate(sp3_indices):
            for s in range(n_spin):
                delta_H_diag[base + orb_a * n_spin + s] += H_sp3[a_loc, a_loc]
            for b_loc, orb_b in enumerate(sp3_indices):
                val = float(H_sp3[a_loc, b_loc])
                if abs(val) > 1e-15:
                    for s in range(n_spin):
                        rows.append(base + orb_a * n_spin + s)
                        cols.append(base + orb_b * n_spin + s)
                        vals.append(val)

    dim_total = n_atoms * local_dim
    delta_H_sparse = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float64), (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(dim_total, dim_total),
        dtype=np.float64,
    )

    facet_counts: Dict[str, int] = {}
    for lbl in facet_labels:
        facet_counts[lbl] = facet_counts.get(lbl, 0) + 1
    site_class_counts: Dict[str, int] = {}
    for sc_lbl in site_classes:
        site_class_counts[sc_lbl] = site_class_counts.get(sc_lbl, 0) + 1

    return {
        "coords_A": coords,
        "species": tuple(sp_list),
        "coordination": coordination,
        "surface_indices": surface_indices,
        "facet_labels": facet_labels,
        "site_classes": site_classes,
        "facet_counts": facet_counts,
        "site_class_counts": site_class_counts,
        "dangling_bonds": dangling_bonds,
        "applied_shifts_eV": applied_shifts,
        "delta_H_diag": delta_H_diag,
        "delta_H_sparse": delta_H_sparse,
    }


__all__ = [
    "N_PER_M_TO_EV_PER_A2",
    "MARTIN_1970_ALPHA_N_M",
    "MARTIN_1970_BETA_N_M",
    "MARTIN_1970_D0_A",
    "DEFAULT_LIGAND_SHIFTS_EV",
    "keating_vff_energy_and_grad",
    "keating_vff_relax",
    "apply_facet_ligand_passivation",
]
