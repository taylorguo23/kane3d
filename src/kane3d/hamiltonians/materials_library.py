"""Primary-source peer-reviewed bulk Slater-Koster material library (Zincblende, Rocksalt & Cubic Perovskite).

Every built-in parameter card in this module is transcribed verbatim from a
primary peer-reviewed tight-binding publication (verified against exact bulk
Hamiltonian diagonalization at Gamma, X, L, M, and R for Hermiticity, Kramers
degeneracy, band-edge location, valence/conduction ordering, ``Eg``, and
``Delta_SO``).

Built-in Zincblende cards (8 core materials + verified ``sp3d5s*`` / ``sp3d5`` variants):
- ``HgTe``: Halász & Balents, PRB 85, 035103 (2012) [``sp3s*+SOC``];
  ``HgTe_sp3d5s_star``: Allan & Delerue, PRB 86, 165437 (2012) [``sp3d5s*+SOC``].
- ``CdTe``: Halász & Balents, PRB 85, 035103 (2012) [``sp3s*+SOC``];
  ``CdTe_sp3d5s_star``: Kalesaki et al., PRB 88, 115431 (2013) [``sp3d5s*+SOC``].
- ``HgSe``: Sapra, Shanthi & Sarma, PRB 66, 205202 (2002) [``sp3d5``, scalar-relativistic ``has_soc=False``].
- ``CdSe``: Malkoç & Ünlü, Materials 18, 283 (2025) [``sp3s*+SOC``];
  ``CdSe_sp3d5s_star``: Benchamekh et al., PRB 89, 035307 (2014) [``sp3d5s*+SOC``];
  ``CdSe_sapra2002``: Sapra, Shanthi & Sarma, PRB 66, 205202 (2002) [``sp3d5``, scalar-relativistic ``has_soc=False``].
- ``ZnSe``: Bertho, Jancu & Jouanin, PRB 48, 2452 (1993) via Nestoklon et al.,
  PRB 70, 235332 (2004) [``sp3s*+SOC``].
- ``ZnS``: Malkoç & Ünlü, Materials 18, 283 (2025) [``sp3s*+SOC``, 1NN core].
- ``InAs``: Klimeck et al., Superlatt. Microstruct. 27, 519 (2000) via
  Nestoklon et al., PRB 70, 235332 (2004) [``sp3s*+SOC``].
- ``GaAs``: Usman, Broderick, Lindsay & O'Reilly, PRB 84, 245202 (2011) [``sp3s*+SOC``];
  ``GaAs_sp3d5s_star``: Tan et al., J. Comput. Electron. 12, 56 (2013) /
  arXiv:1210.8215 [``sp3d5s*+SOC``].

Built-in Rocksalt cards (3 lead chalcogenides with direct narrow gap at L):
- ``PbS``: Poddubny, Nestoklon & Goupalov, PRB 86, 035324 (2012) [``sp3d5s*+SOC``, 6 NN].
- ``PbSe``: Poddubny, Nestoklon & Goupalov, PRB 86, 035324 (2012) [``sp3d5s*+SOC``, 6 NN].
- ``PbTe``: Buczko & Cywiński, PRB 86, 085205 (2012) [``sp3+SOC``, 6 NN + 12 NNN].

Built-in Cubic $Pm\\bar{3}m$ Halide Perovskite cards (3 inorganic CsPbX3 with direct gap at R):
- ``CsPbBr3``: Nestoklon et al., Nano Lett. 23, 8218 (2023) [``sp3d5s*+SOC``, 4-site BX3].
- ``CsPbI3``: Nestoklon et al., Nano Lett. 23, 8218 (2023) [``sp3d5s*+SOC``, 4-site BX3].
- ``CsPbCl3``: Nestoklon et al., Nano Lett. 23, 8218 (2023) [``sp3d5s*+SOC``, 4-site BX3].

All Zincblende, Rocksalt, and Perovskite cards expose ``has_soc: bool`` so
scalar-relativistic cards without atomic spin-orbit coupling (``HgSe`` and
``CdSe_sapra2002``) explicitly report ``has_soc=False``.

Also provides:
- ``RocksaltSKParams``, ``RocksaltSupercell``, ``build_rocksalt_supercell``,
  ``bulk_rocksalt_hamiltonian``, and ``RocksaltSKModel`` (explicit CSR supercell
  builder supporting 6 octahedral NN + optional 12 FCC 2nd-NN).
- ``PerovskiteSKParams`` and ``bulk_perovskite_hamiltonian`` (4-site BX3 80x80 Bloch matrix).
- ``make_zb_heterostructure(core, shell, vbo_eV=...)`` for ``HgTe/CdTe``,
  ``HgSe/CdSe``, ``CdSe/ZnS``, ``InAs/GaAs``, ``CdSe/ZnSe``, ``ZnSe/ZnS``, etc.
- ``verify_bulk_bands(card)`` exact bulk verifier at Gamma, X, L, M, and R.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator

from kane3d.hamiltonians.atomistic_sk import (
    D_SHELL,
    FCC_SUBLATTICE_FRAC,
    HALASZ_BALENTS_2012_SP3S_STAR,
    P_SHELL,
    PAULI_MATRICES,
    SP3_ORBITALS,
    SP3D5_ORBITALS,
    SP3D5S_STAR_ORBITALS,
    SP3S_STAR_ORBITALS,
    ZincblendeSKParams,
    _decode_pair_map,
    _encode_pair_map,
    _normalize_periodic,
    _normalize_repeat,
    _require_finite,
    _required_sk_channels_for_orbitals,
    atomic_onsite_soc_block,
    bulk_gamma_diagnostics,
    bulk_primitive_hamiltonian,
    normalize_orbital,
    orbital_family,
    sk_angular_coefficients,
)


# ---------------------------------------------------------------------------
# Explicit has_soc property on ZincblendeSKParams (flags scalar-relativistic cards)
# ---------------------------------------------------------------------------

_HBAR2_OVER_2M0_EVA2: float = 3.8099821161548606  # hbar^2 / (2 m_0) in eV * A^2


def _zb_has_soc(self: ZincblendeSKParams) -> bool:
    """Return True iff at least one element carries a non-zero atomic SOC parameter.

    Scalar-relativistic cards without spin-orbit coupling (e.g. ``HgSe`` and
    ``CdSe_sapra2002`` from Sapra et al. 2002) explicitly report ``has_soc=False``.
    """
    for shell_map in self.soc.values():
        for val in shell_map.values():
            if abs(float(val)) > 0.0:
                return True
    if self.anion_soc_by_cation is not None:
        for shell_map in self.anion_soc_by_cation.values():
            for val in shell_map.values():
                if abs(float(val)) > 0.0:
                    return True
    return False


if not hasattr(ZincblendeSKParams, "has_soc"):
    ZincblendeSKParams.has_soc = property(_zb_has_soc)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Internal helpers for constructing verbatim literature cards
# ---------------------------------------------------------------------------

def _vogl_to_sk(
    v_ss: float,
    v_xx: float,
    v_xy: float,
    v_sa_pc: float,
    v_sc_pa: float,
    v_sstar_a_pc: float,
    v_sstar_c_pa: float,
) -> Dict[str, float]:
    """Exact algebraic conversion from Vogl-Hjalmarson-Dow (1983) parameters to kane3d SK.

    kane3d uses directed ``anion -> cation`` two-center Slater-Koster integrals
    with ``sk_angular_coefficients`` supplying the odd-parity sign ``-u`` for
    ``p -> s`` and ``s* <- p``.
    """
    s34 = math.sqrt(3.0) * 0.25
    return {
        "s_s_sigma": 0.25 * float(v_ss),
        "s_s*_sigma": 0.0,
        "s*_s_sigma": 0.0,
        "s*_s*_sigma": 0.0,
        "s_p_sigma": s34 * float(v_sa_pc),
        "p_s_sigma": s34 * float(v_sc_pa),
        "s*_p_sigma": s34 * float(v_sstar_a_pc),
        "p_s*_sigma": s34 * float(v_sstar_c_pa),
        "p_p_sigma": 0.25 * (float(v_xx) + 2.0 * float(v_xy)),
        "p_p_pi": 0.25 * (float(v_xx) - float(v_xy)),
    }


def _sp3s_star_onsite(es: float, ep: float, es_star: float) -> Dict[str, float]:
    return {"s": float(es), "s*": float(es_star), "px": float(ep), "py": float(ep), "pz": float(ep)}


def _sp3d5s_star_onsite(
    es: float,
    ep: float,
    es_star: float,
    ed_t2: float,
    ed_e: Optional[float] = None,
) -> Dict[str, float]:
    de = float(ed_t2 if ed_e is None else ed_e)
    dt2 = float(ed_t2)
    return {
        "s": float(es),
        "s*": float(es_star),
        "px": float(ep),
        "py": float(ep),
        "pz": float(ep),
        "dxy": dt2,
        "dyz": dt2,
        "dxz": dt2,
        "dx2-y2": de,
        "dz2": de,
    }


def _sp3d5_onsite(es: float, ep: float, ed_t2: float, ed_e: float) -> Dict[str, float]:
    return {
        "s": float(es),
        "px": float(ep),
        "py": float(ep),
        "pz": float(ep),
        "dxy": float(ed_t2),
        "dyz": float(ed_t2),
        "dxz": float(ed_t2),
        "dx2-y2": float(ed_e),
        "dz2": float(ed_e),
    }


def _sp3_onsite(es: float, ep: float) -> Dict[str, float]:
    return {"s": float(es), "px": float(ep), "py": float(ep), "pz": float(ep)}


# ---------------------------------------------------------------------------
# Verified Primary-Source Zincblende Material Cards (8 core + 5 variants)
# ---------------------------------------------------------------------------

HGTE_HALASZ_2012_SP3S_STAR = ZincblendeSKParams(
    name="HgTe_halasz2012_sp3s_star",
    basis="sp3s*",
    orbitals=SP3S_STAR_ORBITALS,
    anion="Te",
    cations=("Hg",),
    a0_A={"Hg": 6.4615},
    onsite={
        "Te": deepcopy(HALASZ_BALENTS_2012_SP3S_STAR.onsite["Te"]),
        "Hg": deepcopy(HALASZ_BALENTS_2012_SP3S_STAR.onsite["Hg"]),
    },
    soc={
        "Te": deepcopy(HALASZ_BALENTS_2012_SP3S_STAR.soc["Te"]),
        "Hg": deepcopy(HALASZ_BALENTS_2012_SP3S_STAR.soc["Hg"]),
    },
    sk={"Hg": deepcopy(HALASZ_BALENTS_2012_SP3S_STAR.sk["Hg"])},
    cutoff_A=3.1,
    source="Halász & Balents, Phys. Rev. B 85, 035103 (2012), Table I (standard Chadi SOC: lambda_p = 2*lambda_table)",
    doi="10.1103/PhysRevB.85.035103",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=-0.2723,
    reference_delta_so_eV=0.9866,
    notes=(
        "Inverted zincblende semimetal (E(Gamma_6) < E(Gamma_8)).",
        "Exact diagonalization at Gamma: Eg = -0.2723 eV, Delta_SO = 0.9866 eV.",
    ),
)

CDTE_HALASZ_2012_SP3S_STAR = ZincblendeSKParams(
    name="CdTe_halasz2012_sp3s_star",
    basis="sp3s*",
    orbitals=SP3S_STAR_ORBITALS,
    anion="Te",
    cations=("Cd",),
    a0_A={"Cd": 6.4810},
    onsite={
        "Te": deepcopy(HALASZ_BALENTS_2012_SP3S_STAR.onsite["Te"]),
        "Cd": deepcopy(HALASZ_BALENTS_2012_SP3S_STAR.onsite["Cd"]),
    },
    soc={
        "Te": deepcopy(HALASZ_BALENTS_2012_SP3S_STAR.soc["Te"]),
        "Cd": deepcopy(HALASZ_BALENTS_2012_SP3S_STAR.soc["Cd"]),
    },
    sk={"Cd": deepcopy(HALASZ_BALENTS_2012_SP3S_STAR.sk["Cd"])},
    cutoff_A=3.1,
    source="Halász & Balents, Phys. Rev. B 85, 035103 (2012), Table I (standard Chadi SOC: lambda_p = 2*lambda_table)",
    doi="10.1103/PhysRevB.85.035103",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=1.5858,
    reference_delta_so_eV=0.8057,
    notes=(
        "Direct-gap zincblende semiconductor.",
        "Exact diagonalization at Gamma: Eg = +1.5858 eV, Delta_SO = 0.8057 eV.",
    ),
)

HGTE_ALLAN_DELERUE_2012_SP3D5S_STAR = ZincblendeSKParams(
    name="HgTe_allan_delerue2012_sp3d5s_star",
    basis="sp3d5s*",
    orbitals=SP3D5S_STAR_ORBITALS,
    anion="Te",
    cations=("Hg",),
    a0_A={"Hg": 6.4530},
    onsite={
        "Te": _sp3d5s_star_onsite(-10.040161, 1.580003, 12.611213, 10.139959, 13.145395),
        "Hg": _sp3d5s_star_onsite(-1.502103, 5.929255, 14.801158, 15.108978, 15.431086),
    },
    soc={
        "Te": {"p": 2.0 * 0.375000, "d": 0.0},
        "Hg": {"p": 2.0 * 0.465000, "d": 0.0},
    },
    sk={
        "Hg": {
            "s_s_sigma": -0.904384,
            "s*_s*_sigma": -1.570513,
            "s_s*_sigma": 0.357261,
            "s*_s_sigma": -0.242580,
            "s_p_sigma": 1.085069,
            "p_s_sigma": 2.014492,
            "s*_p_sigma": 1.175059,
            "p_s*_sigma": 1.405375,
            "s_d_sigma": -0.525896,
            "d_s_sigma": -1.067102,
            "s*_d_sigma": 0.485896,
            "d_s*_sigma": 0.696627,
            "p_p_sigma": 3.166827,
            "p_p_pi": -0.945694,
            "p_d_sigma": -1.789915,
            "d_p_sigma": -0.653612,
            "p_d_pi": 1.406422,
            "d_p_pi": 1.657517,
            "d_d_sigma": -0.529629,
            "d_d_pi": 2.424709,
            "d_d_delta": -1.064207,
        },
    },
    cutoff_A=3.1,
    source="Allan & Delerue, Phys. Rev. B 86, 165437 (2012), Table I (T = 0 K; HAL hal-00787874)",
    doi="10.1103/PhysRevB.86.165437",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=-0.3118,
    reference_delta_so_eV=1.0568,
    notes=(
        "Verbatim 20-orbital sp3d5s*+SOC HgTe card at T = 0 K (set Hg Es = -1.302103 eV for 300 K).",
        "Exact diagonalization at Gamma: E(G8) = 0.00000 eV, Eg = -0.31177 eV, Delta_SO = 1.05675 eV.",
    ),
)

CDTE_KALESAKI_2013_SP3D5S_STAR = ZincblendeSKParams(
    name="CdTe_kalesaki2013_sp3d5s_star",
    basis="sp3d5s*",
    orbitals=SP3D5S_STAR_ORBITALS,
    anion="Te",
    cations=("Cd",),
    a0_A={"Cd": 6.4810},
    onsite={
        "Te": _sp3d5s_star_onsite(-8.716293, 2.362764, 13.802893, 11.204600, 13.061473),
        "Cd": _sp3d5s_star_onsite(-1.269161, 5.739082, 17.908140, 15.107061, 17.014361),
    },
    soc={
        "Te": {"p": 2.0 * 0.385000, "d": 0.0},
        "Cd": {"p": 2.0 * 0.065000, "d": 0.0},
    },
    sk={
        "Cd": {
            "s_s_sigma": -1.372451,
            "s*_s*_sigma": -1.768994,
            "s_s*_sigma": 0.177593,
            "s*_s_sigma": 0.171087,
            "s_p_sigma": 2.464283,
            "p_s_sigma": 2.010538,
            "s*_p_sigma": 0.299617,
            "p_s*_sigma": 0.299793,
            "s_d_sigma": -0.999978,
            "d_s_sigma": -0.947854,
            "s*_d_sigma": -0.231393,
            "d_s*_sigma": -0.047237,
            "p_p_sigma": 3.633352,
            "p_p_pi": -0.770868,
            "p_d_sigma": -0.994358,
            "d_p_sigma": -0.166481,
            "p_d_pi": 1.364603,
            "d_p_pi": 2.200983,
            "d_d_sigma": -2.100122,
            "d_d_pi": 1.714043,
            "d_d_delta": -0.727556,
        },
    },
    cutoff_A=3.1,
    source="Kalesaki, Delerue, Morais Smith, Beugeling, Allan & Vanmaekelbergh, Phys. Rev. B 88, 115431 (2013), Table II (HAL hal-00871971)",
    doi="10.1103/PhysRevB.88.115431",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=1.6108,
    reference_delta_so_eV=0.8221,
    notes=(
        "Verbatim 20-orbital sp3d5s*+SOC CdTe card (Delerue/Allan convention).",
        "Exact diagonalization at Gamma: E(G8) = 0.00000 eV, Eg = +1.61075 eV, Delta_SO = 0.82205 eV.",
    ),
)

HGSE_SAPRA_2002_SP3D5 = ZincblendeSKParams(
    name="HgSe_sapra2002_sp3d5",
    basis="sp3d5",
    orbitals=SP3D5_ORBITALS,
    anion="Se",
    cations=("Hg",),
    a0_A={"Hg": 4.0 * 2.63 / math.sqrt(3.0)},
    onsite={
        "Se": _sp3d5_onsite(-11.57, 0.66, 15.68, 13.54),
        "Hg": _sp3d5_onsite(-2.05, 7.68, -6.15, -6.53),
    },
    soc={
        "Se": {"p": 0.0, "d": 0.0},
        "Hg": {"p": 0.0, "d": 0.0},
    },
    sk={
        "Hg": {
            "s_s_sigma": -0.93,
            "s_p_sigma": 1.87,
            "p_s_sigma": 1.85,
            "p_p_sigma": 3.75,
            "p_p_pi": -0.71,
            "s_d_sigma": -0.54,
            "d_s_sigma": -1.40,
            "p_d_sigma": -1.42,
            "d_p_sigma": -1.45,
            "p_d_pi": 0.50,
            "d_p_pi": 2.21,
            "d_d_sigma": 0.0,
            "d_d_pi": 0.0,
            "d_d_delta": 0.0,
        },
    },
    cutoff_A=3.0,
    d0_A={"Hg": 2.63},
    source="Sapra, Shanthi & Sarma, Phys. Rev. B 66, 205202 (2002), Table I (arXiv:cond-mat/0308048)",
    doi="10.1103/PhysRevB.66.205202",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=-0.8801,
    reference_delta_so_eV=0.0,
    notes=(
        "Verbatim 1NN sp3d5 LMTO-fitted HgSe card (18 occupied spin-orbitals/cell including Hg 5d).",
        "Inverted zincblende ordering: E(Gamma_1, s) = -0.7688 eV < E(Gamma_15, p) = +0.1113 eV (Eg = -0.8801 eV).",
        "Sapra et al. (2002) Table I is scalar-relativistic without atomic SOC (Delta_SO = 0.0 eV).",
    ),
)

CDSE_SAPRA_2002_SP3D5 = ZincblendeSKParams(
    name="CdSe_sapra2002_sp3d5",
    basis="sp3d5",
    orbitals=SP3D5_ORBITALS,
    anion="Se",
    cations=("Cd",),
    a0_A={"Cd": 4.0 * 2.62 / math.sqrt(3.0)},
    onsite={
        "Se": _sp3d5_onsite(-11.45, 0.93, 15.26, 14.10),
        "Cd": _sp3d5_onsite(0.30, 7.91, -7.31, -7.81),
    },
    soc={
        "Se": {"p": 0.0, "d": 0.0},
        "Cd": {"p": 0.0, "d": 0.0},
    },
    sk={
        "Cd": {
            "s_s_sigma": -0.74,
            "s_p_sigma": 1.66,
            "p_s_sigma": 2.06,
            "p_p_sigma": 3.70,
            "p_p_pi": -0.67,
            "s_d_sigma": -0.01,
            "d_s_sigma": -1.22,
            "p_d_sigma": -1.52,
            "d_p_sigma": -1.09,
            "p_d_pi": 0.32,
            "d_p_pi": 2.38,
            "d_d_sigma": 0.0,
            "d_d_pi": 0.0,
            "d_d_delta": 0.0,
        },
    },
    cutoff_A=3.0,
    d0_A={"Cd": 2.62},
    source="Sapra, Shanthi & Sarma, Phys. Rev. B 66, 205202 (2002), Table I (arXiv:cond-mat/0308048)",
    doi="10.1103/PhysRevB.66.205202",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=0.8620,
    reference_delta_so_eV=0.0,
    notes=(
        "Verbatim 1NN sp3d5 LMTO-fitted CdSe card paired with HgSe_sapra2002_sp3d5 for HgSe/CdSe heterostructures.",
        "Direct gap at Gamma: Eg = +0.8620 eV (LDA-LMTO gap without SOC).",
    ),
)

CDSE_MALKOC_2025_SP3S_STAR = ZincblendeSKParams(
    name="CdSe_malkoc2025_sp3s_star",
    basis="sp3s*",
    orbitals=SP3S_STAR_ORBITALS,
    anion="Se",
    cations=("Cd",),
    a0_A={"Cd": 6.0700},
    onsite={
        "Se": _sp3s_star_onsite(-9.6269, 1.4732, 7.5313),
        "Cd": _sp3s_star_onsite(0.0308, 4.7309, 5.7214),
    },
    soc={
        "Se": {"p": 2.0 * 0.14},
        "Cd": {"p": 2.0 * 0.06},
    },
    sk={
        "Cd": _vogl_to_sk(
            v_ss=-4.6402,
            v_xx=2.6399,
            v_xy=5.3597,
            v_sa_pc=4.5705,
            v_sc_pa=5.5392,
            v_sstar_a_pc=3.0500,
            v_sstar_c_pa=2.4897,
        ),
    },
    cutoff_A=3.0,
    source="Malkoç & Ünlü, Materials 18, 283 (2025), Table 1 & Table 3 (Europe PMC PMC11767087; eps_sx = eps_xy = 0.0 exact 1NN)",
    doi="10.3390/ma18020283",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=1.7780,
    reference_delta_so_eV=0.3636,
    notes=(
        "Exact 1NN sp3s*+SOC zincblende CdSe (Table 3 has eps_sx = 0.0, eps_xy = 0.0).",
        "Exact diagonalization at Gamma: Eg = +1.7780 eV, Delta_SO = 0.3636 eV; direct gap at Gamma.",
    ),
)

CDSE_BENCHAMEKH_2014_SP3D5S_STAR = ZincblendeSKParams(
    name="CdSe_benchamekh2014_sp3d5s_star",
    basis="sp3d5s*",
    orbitals=SP3D5S_STAR_ORBITALS,
    anion="Se",
    cations=("Cd",),
    a0_A={"Cd": 6.0520},
    onsite={
        "Se": _sp3d5s_star_onsite(-9.0819, 2.1891, 17.0529, 13.9804),
        "Cd": _sp3d5s_star_onsite(4.3707, 7.7150, 17.0896, 14.0348),
    },
    soc={
        "Se": {"p": 2.0 * 0.1656, "d": 0.0},
        "Cd": {"p": 2.0 * 0.0809, "d": 0.0},
    },
    sk={
        "Cd": {
            "s_s_sigma": -1.3225,
            "s*_s*_sigma": -2.5343,
            "s*_s_sigma": -2.0814,
            "s_s*_sigma": -1.4142,
            "s_p_sigma": 2.1639,
            "p_s_sigma": 2.7620,
            "s*_p_sigma": 2.4498,
            "p_s*_sigma": 2.0491,
            "s_d_sigma": -2.5519,
            "d_s_sigma": -1.7505,
            "s*_d_sigma": -0.9572,
            "d_s*_sigma": -0.9549,
            "p_p_sigma": 3.7728,
            "p_p_pi": -0.8875,
            "p_d_sigma": -1.4494,
            "d_p_sigma": -0.9185,
            "p_d_pi": 1.3840,
            "d_p_pi": 1.2855,
            "d_d_sigma": -0.9523,
            "d_d_pi": 1.9375,
            "d_d_delta": -1.6454,
        },
    },
    cutoff_A=3.0,
    source="Benchamekh, Raouafi, Even, Ben Cheikh Larbi, Voisin & Jancu, Phys. Rev. B 89, 035307 (2014), Table I (arXiv:1311.5404)",
    doi="10.1103/PhysRevB.89.035307",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=1.7600,
    reference_delta_so_eV=0.4200,
    notes=(
        "Verbatim 20-orbital sp3d5s*+SOC zincblende CdSe card.",
        "Exact diagonalization at Gamma: E(G8) = 0.00003 eV, Eg = 1.76049 eV (Table II: 1.76), Delta_SO = 0.41992 eV (Table II: 0.42).",
    ),
)

ZNSE_BERTHO_NESTOKLON_2004_SP3S_STAR = ZincblendeSKParams(
    name="ZnSe_bertho_nestoklon2004_sp3s_star",
    basis="sp3s*",
    orbitals=SP3S_STAR_ORBITALS,
    anion="Se",
    cations=("Zn",),
    a0_A={"Zn": 5.6680},
    onsite={
        "Se": _sp3s_star_onsite(-10.19, 0.06, 10.00),
        "Zn": _sp3s_star_onsite(0.76, 7.22, 12.00),
    },
    soc={
        "Se": {"p": (2.0 / 3.0) * 0.43},
        "Zn": {"p": (2.0 / 3.0) * 0.038},
    },
    sk={
        "Zn": _vogl_to_sk(
            v_ss=-5.17,
            v_xx=1.22,
            v_xy=5.48,
            v_sa_pc=5.41,
            v_sc_pa=6.62,
            v_sstar_a_pc=5.63,
            v_sstar_c_pa=5.75,
        ),
    },
    cutoff_A=2.9,
    source="Bertho, Jancu & Jouanin, Phys. Rev. B 48, 2452 (1993) via Nestoklon, Ivchenko, Jancu & Voisin, Phys. Rev. B 70, 235332 (2004), Table I",
    doi="10.1103/PhysRevB.70.235332",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=2.8176,
    reference_delta_so_eV=0.4197,
    notes=(
        "Verbatim 1NN sp3s*+SOC zincblende ZnSe card (Chadi atomic SOC convention: lambda_p = (2/3)*Delta).",
        "Exact diagonalization at Gamma: E(G8) = -0.00239 eV, Eg = 2.81763 eV (exp 0 K: 2.82 eV), Delta_SO = 0.41969 eV (exp: 0.42 eV).",
    ),
)

ZNS_MALKOC_2025_SP3S_STAR = ZincblendeSKParams(
    name="ZnS_malkoc2025_sp3s_star",
    basis="sp3s*",
    orbitals=SP3S_STAR_ORBITALS,
    anion="S",
    cations=("Zn",),
    a0_A={"Zn": 5.4100},
    onsite={
        "S": _sp3s_star_onsite(-11.6051, 1.4850, 8.0799),
        "Zn": _sp3s_star_onsite(1.1078, 6.5178, 8.0199),
    },
    soc={
        "S": {"p": 2.0 * 0.03},
        "Zn": {"p": 2.0 * 0.03},
    },
    sk={
        "Zn": _vogl_to_sk(
            v_ss=-6.3016,
            v_xx=3.1111,
            v_xy=5.0002,
            v_sa_pc=5.1633,
            v_sc_pa=5.1685,
            v_sstar_a_pc=2.8902,
            v_sstar_c_pa=1.7495,
        ),
    },
    cutoff_A=2.8,
    source="Malkoç & Ünlü, Materials 18, 283 (2025), Table 1 & Table 3 (Europe PMC PMC11767087; 1NN core)",
    doi="10.3390/ma18020283",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=3.6720,
    reference_delta_so_eV=0.0900,
    notes=(
        "Verbatim Table 3 1NN sp3s*+SOC parameters for zincblende ZnS (omitting small 2NN eps_sx=0.20, eps_xy=-0.15).",
        "Exact diagonalization at Gamma: Eg = +3.6720 eV (matches 300 K ZB ZnS 3.68 eV), Delta_SO = 0.0900 eV (Table 4: 0.092 eV).",
    ),
)

# Exact Table 3 cross-interface SK tables from Malkoç & Ünlü (2025) for no-common-atom CdSe/ZnS
_MALKOC_2025_CROSS_SK: Dict[Tuple[str, str], Dict[str, float]] = {
    ("Se", "Zn"): _vogl_to_sk(
        v_ss=-6.3791,
        v_xx=3.1425,
        v_xy=6.0971,
        v_sa_pc=3.8406,
        v_sc_pa=6.3983,
        v_sstar_a_pc=2.5995,
        v_sstar_c_pa=3.9394,
    ),
    ("S", "Cd"): _vogl_to_sk(
        v_ss=-3.0700,
        v_xx=1.7602,
        v_xy=4.2308,
        v_sa_pc=2.1695,
        v_sc_pa=5.4814,
        v_sstar_a_pc=1.9900,
        v_sstar_c_pa=3.0605,
    ),
}
_MALKOC_2025_CROSS_A0_A: Dict[Tuple[str, str], float] = {
    ("Se", "Zn"): 5.6680,
    ("S", "Cd"): 5.8100,
}

INAS_KLIMECK_NESTOKLON_2004_SP3S_STAR = ZincblendeSKParams(
    name="InAs_klimeck_nestoklon2004_sp3s_star",
    basis="sp3s*",
    orbitals=SP3S_STAR_ORBITALS,
    anion="As",
    cations=("In",),
    a0_A={"In": 6.0583},
    onsite={
        "As": _sp3s_star_onsite(-9.57566, 0.02402, 7.44461),
        "In": _sp3s_star_onsite(-2.21525, 4.64241, 4.12648),
    },
    soc={
        "As": {"p": (2.0 / 3.0) * 0.38159},
        "In": {"p": (2.0 / 3.0) * 0.37518},
    },
    sk={
        "In": _vogl_to_sk(
            v_ss=-5.06858,
            v_xx=0.84908,
            v_xy=4.68538,
            v_sa_pc=2.51793,
            v_sc_pa=6.18038,
            v_sstar_a_pc=3.79662,
            v_sstar_c_pa=2.45537,
        ),
    },
    cutoff_A=3.0,
    source="Klimeck et al., Superlatt. Microstruct. 27, 519 (2000) via Nestoklon, Ivchenko, Jancu & Voisin, Phys. Rev. B 70, 235332 (2004), Table I",
    doi="10.1103/PhysRevB.70.235332",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=0.3683,
    reference_delta_so_eV=0.3814,
    notes=(
        "Verbatim 1NN sp3s*+SOC zincblende InAs card (Chadi atomic SOC convention: lambda_p = (2/3)*Delta).",
        "Exact diagonalization at Gamma: E(G8) = 0.00000 eV, Eg = 0.36829 eV (300 K ref: 0.37 eV), Delta_SO = 0.38139 eV.",
    ),
)

GAAS_USMAN_2011_SP3S_STAR = ZincblendeSKParams(
    name="GaAs_usman2011_sp3s_star",
    basis="sp3s*",
    orbitals=SP3S_STAR_ORBITALS,
    anion="As",
    cations=("Ga",),
    a0_A={"Ga": 5.6532},
    onsite={
        "As": _sp3s_star_onsite(-8.6336, 0.9252, 7.0914),
        "Ga": _sp3s_star_onsite(-2.9474, 3.5532, 6.2000),
    },
    soc={
        "As": {"p": (2.0 / 3.0) * 0.405},
        "Ga": {"p": (2.0 / 3.0) * 0.165},
    },
    sk={
        "Ga": {
            "s_s_sigma": -1.6835,
            "s_s*_sigma": 0.0,
            "s*_s_sigma": 0.0,
            "s*_s*_sigma": 0.0,
            "s_p_sigma": 2.3920,
            "p_s_sigma": 2.4200,
            "s*_p_sigma": 2.0400,
            "p_s*_sigma": 1.7700,
            "p_p_sigma": 2.9500,
            "p_p_pi": -0.7420,
        },
    },
    cutoff_A=2.9,
    harrison_eta={
        "Ga": {
            "s_s_sigma": 3.5120,
            "s_s*_sigma": 2.0,
            "s*_s_sigma": 2.0,
            "s*_s*_sigma": 2.0,
            "s_p_sigma": 4.3000,
            "p_s_sigma": 4.3000,
            "s*_p_sigma": 5.5000,
            "p_s*_sigma": 5.5000,
            "p_p_sigma": 3.2042,
            "p_p_pi": 4.2357,
        },
    },
    source="Usman, Broderick, Lindsay & O'Reilly, Phys. Rev. B 84, 245202 (2011), Table I & Table II (arXiv:1111.4394)",
    doi="10.1103/PhysRevB.84.245202",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=1.5182,
    reference_delta_so_eV=0.3526,
    notes=(
        "Verbatim 1NN sp3s*+SOC GaAs card with published Harrison bond-length scaling exponents (Table II).",
        "Exact diagonalization at Gamma: E(G8) = 0.00101 eV, Eg = 1.51808 eV (Table IV: 1.5182 eV), Delta_SO = 0.35263 eV (Table IV: 0.3526 eV).",
    ),
)

GAAS_TAN_2012_SP3D5S_STAR = ZincblendeSKParams(
    name="GaAs_tan2012_sp3d5s_star",
    basis="sp3d5s*",
    orbitals=SP3D5S_STAR_ORBITALS,
    anion="As",
    cations=("Ga",),
    a0_A={"Ga": 5.6532},
    onsite={
        "As": _sp3d5s_star_onsite(-4.5863, 1.4694, 10.0480, 11.2878),
        "Ga": _sp3d5s_star_onsite(-1.3323, 9.5885, 25.6752, 35.2863),
    },
    soc={
        "As": {"p": 2.0 * 0.1259, "d": 0.0},
        "Ga": {"p": 2.0 * 0.1235, "d": 0.0},
    },
    sk={
        "Ga": {
            "s_s_sigma": -1.7615,
            "s*_s*_sigma": -0.8374,
            "s*_s_sigma": -1.1173,
            "s_s*_sigma": -2.9313,
            "s_p_sigma": 2.1768,
            "p_s_sigma": 3.6705,
            "s*_p_sigma": 2.6877,
            "p_s*_sigma": 1.8335,
            "s_d_sigma": -2.1172,
            "d_s_sigma": -2.9128,
            "s*_d_sigma": -0.4974,
            "d_s*_sigma": -2.9971,
            "p_p_sigma": 3.8065,
            "p_p_pi": -1.5010,
            "p_d_sigma": -1.2077,
            "d_p_sigma": -1.9855,
            "p_d_pi": 3.1547,
            "d_p_pi": 2.3234,
            "d_d_sigma": -1.9986,
            "d_d_pi": 3.1681,
            "d_d_delta": -2.3137,
        },
    },
    cutoff_A=2.9,
    source="Tan, Povolotskyi, Kubis, Boykin & Klimeck, J. Comput. Electron. 12, 56 (2013) / arXiv:1210.8215, Table 2",
    doi="10.1007/s10825-013-0436-0",
    provenance_status="primary_published_verbatim",
    reference_eg_eV=1.4490,
    reference_delta_so_eV=0.3501,
    notes=(
        "Verbatim 20-orbital sp3d5s*+SOC GaAs card mapped from hybrid-functional DFT.",
        "Exact diagonalization at Gamma: Eg = 1.44800 eV (Table 1: 1.449 eV), Delta_SO = 0.35007 eV.",
    ),
)


# ---------------------------------------------------------------------------
# Rocksalt (NaCl) Parameter Card, Geometry Builder & Explicit CSR Model
# ---------------------------------------------------------------------------

# Primitive rocksalt 6 octahedral 1st-NN anion -> cation bonds (anion at 0, cation at (0.5, 0, 0)*a0)
# Each entry: (fcc_shift_conv_frac, unit_direction_vector)
_ROCKSALT_PRIM_NN_BONDS: Tuple[Tuple[Tuple[float, float, float], np.ndarray], ...] = (
    ((0.0, 0.0, 0.0), np.array([+1.0, 0.0, 0.0], dtype=np.float64)),
    ((-1.0, 0.0, 0.0), np.array([-1.0, 0.0, 0.0], dtype=np.float64)),
    ((-0.5, +0.5, 0.0), np.array([0.0, +1.0, 0.0], dtype=np.float64)),
    ((-0.5, -0.5, 0.0), np.array([0.0, -1.0, 0.0], dtype=np.float64)),
    ((-0.5, 0.0, +0.5), np.array([0.0, 0.0, +1.0], dtype=np.float64)),
    ((-0.5, 0.0, -0.5), np.array([0.0, 0.0, -1.0], dtype=np.float64)),
)

# 12 FCC 2nd-NN same-sublattice bonds (distance a0 / sqrt(2))
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_ROCKSALT_PRIM_NNN_BONDS: Tuple[Tuple[Tuple[float, float, float], np.ndarray], ...] = tuple(
    (
        (0.5 * dx, 0.5 * dy, 0.5 * dz),
        np.array([dx * _INV_SQRT2, dy * _INV_SQRT2, dz * _INV_SQRT2], dtype=np.float64),
    )
    for dx, dy, dz in (
        (+1, +1, 0), (+1, -1, 0), (-1, +1, 0), (-1, -1, 0),
        (+1, 0, +1), (+1, 0, -1), (-1, 0, +1), (-1, 0, -1),
        (0, +1, +1), (0, +1, -1), (0, -1, +1), (0, -1, -1),
    )
)

# Conventional 8-atom rocksalt basis: 0..3 anion (FCC), 4..7 cation (FCC + (0.5, 0, 0))
ROCKSALT_CONV_BASIS_FRAC: np.ndarray = np.vstack(
    [
        FCC_SUBLATTICE_FRAC,
        np.mod(FCC_SUBLATTICE_FRAC + np.array([0.5, 0.0, 0.0], dtype=np.float64), 1.0),
    ]
)


@dataclass(frozen=True)
class RocksaltSKParams:
    """Strict provenance-tracked Slater-Koster + SOC parameter card for rocksalt (NaCl) crystals.

    Conventions:
    - ``a0_A``: conventional cubic lattice constant in Angstrom (1st-NN bond length ``a0 / 2``,
      2nd-NN same-sublattice distance ``a0 / sqrt(2)``).
    - ``onsite[element][orbital]`` in eV.
    - ``soc[element]`` in eV: atomic p-shell spin-orbit constant ``lambda_p`` for
      ``H_SOC = lambda_p L_p·S = (lambda_p / 2) L_p·sigma`` (``hbar = 1``).
      (Optional ``d_soc[element]`` defaults to ``0.0`` when d-orbitals are active.)
    - ``nn_sk[(anion, cation)][channel]`` in eV for 6 octahedral 1st-NN bonds in
      directed order ``anion -> cation``.
    - Optional ``nnn_sk[(element, element)][channel]`` in eV for 12 FCC 2nd-NN
      same-sublattice bonds (enforcing homonuclear symmetry ``fa_fb_kind == fb_fa_kind``
      so ``T(-d) = T(d)^T`` guarantees exact Hermiticity).
    """

    name: str
    lattice_type: str
    basis: str
    orbitals: Tuple[str, ...]
    a0_A: float
    anion: str
    cations: Tuple[str, ...]
    onsite: Dict[str, Dict[str, float]]
    soc: Dict[str, float]
    nn_sk: Dict[Tuple[str, str], Dict[str, float]]
    nnn_sk: Optional[Dict[Tuple[str, str], Dict[str, float]]] = None
    provenance_doi: str = ""
    reference_eg_eV: float = 0.0
    reference_delta_so_eV: float = 0.0
    d_soc: Optional[Dict[str, float]] = None
    reference_delta_so_c_eV: Optional[float] = None
    source: str = ""
    provenance_status: str = ""
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.lattice_type != "rocksalt":
            raise ValueError(f"RocksaltSKParams requires lattice_type='rocksalt', got {self.lattice_type!r}.")
        if self.basis not in ("sp3", "sp3s*", "sp3d5s*", "custom"):
            raise ValueError(f"Unsupported rocksalt basis '{self.basis}'. Use 'sp3', 'sp3s*', 'sp3d5s*', or 'custom'.")
        orbs = tuple(normalize_orbital(o) for o in self.orbitals)
        if not orbs or len(set(orbs)) != len(orbs):
            raise ValueError("orbitals must be a non-empty tuple of distinct canonical orbitals.")
        object.__setattr__(self, "orbitals", orbs)
        _require_finite(self.a0_A, "a0_A", positive=True)
        _require_finite(self.reference_eg_eV, "reference_eg_eV")
        _require_finite(self.reference_delta_so_eV, "reference_delta_so_eV", non_negative=True)
        if self.reference_delta_so_c_eV is not None:
            _require_finite(self.reference_delta_so_c_eV, "reference_delta_so_c_eV", non_negative=True)

        all_elements = (self.anion, *self.cations)
        has_p = any(o in P_SHELL for o in orbs)
        has_d = any(o in D_SHELL for o in orbs)
        req_channels = _required_sk_channels_for_orbitals(orbs)

        for el in all_elements:
            if el not in self.onsite:
                raise ValueError(f"Missing onsite parameter table for element '{el}'.")
            for o in orbs:
                _require_finite(self.onsite[el].get(o), f"onsite[{el}][{o}]")
            if has_p:
                if el not in self.soc:
                    raise ValueError(f"Missing p-shell SOC parameter soc[{el}].")
                _require_finite(self.soc[el], f"soc[{el}]")
            if has_d and self.d_soc is not None and el in self.d_soc:
                _require_finite(self.d_soc[el], f"d_soc[{el}]")

        for cat in self.cations:
            pair = (self.anion, cat)
            if pair not in self.nn_sk:
                raise ValueError(f"Missing 1st-NN SK table nn_sk[{pair}].")
            for ch in req_channels:
                _require_finite(self.nn_sk[pair].get(ch), f"nn_sk[{pair}][{ch}]")

        if self.nnn_sk is not None:
            for el in all_elements:
                pair = (el, el)
                if pair not in self.nnn_sk:
                    raise ValueError(f"Missing 2nd-NN SK table nnn_sk[{pair}].")
                for ch in req_channels:
                    _require_finite(self.nnn_sk[pair].get(ch), f"nnn_sk[{pair}][{ch}]")
                for ch in req_channels:
                    fa, fb, kind = ch.split("_")
                    rev = f"{fb}_{fa}_{kind}"
                    v1 = float(self.nnn_sk[pair][ch])
                    v2 = float(self.nnn_sk[pair][rev])
                    if abs(v1 - v2) > 1e-12:
                        raise ValueError(
                            f"2nd-NN homonuclear SK integral nnn_sk[{pair}][{ch}]={v1} != "
                            f"nnn_sk[{pair}][{rev}]={v2}; must be symmetric for exact Hermiticity."
                        )

    @property
    def doi(self) -> str:
        """Alias for ``provenance_doi`` matching ``ZincblendeSKParams.doi``."""
        return self.provenance_doi

    @property
    def has_soc(self) -> bool:
        """Return True iff at least one element carries a non-zero atomic SOC parameter."""
        if any(abs(float(v)) > 0.0 for v in self.soc.values()):
            return True
        if self.d_soc is not None and any(abs(float(v)) > 0.0 for v in self.d_soc.values()):
            return True
        return False

    def soc_shell_map(self, element: str) -> Dict[str, float]:
        """Return ``{'p': lambda_p, 'd': lambda_d}`` dict for :func:`atomic_onsite_soc_block`."""
        out: Dict[str, float] = {}
        if any(o in P_SHELL for o in self.orbitals):
            out["p"] = float(self.soc[element])
        if any(o in D_SHELL for o in self.orbitals):
            out["d"] = float(self.d_soc[element]) if (self.d_soc is not None and element in self.d_soc) else 0.0
        return out

    def evaluate_nn_sk(self, el_i: str, el_j: str, channel: str) -> float:
        """Evaluate directed 1st-NN radial SK integral V(el_i -> el_j, channel) in eV."""
        fa, fb, kind = channel.split("_")
        if (el_i, el_j) in self.nn_sk:
            return float(self.nn_sk[(el_i, el_j)][channel])
        if (el_j, el_i) in self.nn_sk:
            return float(self.nn_sk[(el_j, el_i)][f"{fb}_{fa}_{kind}"])
        raise ValueError(f"No 1st-NN SK interaction defined for pair ({el_i!r}, {el_j!r}) in '{self.name}'.")

    def evaluate_nnn_sk(self, el_i: str, el_j: str, channel: str) -> float:
        """Evaluate 2nd-NN same-sublattice radial SK integral V(el_i -> el_j, channel) in eV."""
        if self.nnn_sk is None:
            return 0.0
        fa, fb, kind = channel.split("_")
        if (el_i, el_j) in self.nnn_sk:
            return float(self.nnn_sk[(el_i, el_j)][channel])
        if (el_j, el_i) in self.nnn_sk:
            return float(self.nnn_sk[(el_j, el_i)][f"{fb}_{fa}_{kind}"])
        if (el_i, el_i) in self.nnn_sk and (el_j, el_j) in self.nnn_sk:
            return 0.5 * (float(self.nnn_sk[(el_i, el_i)][channel]) + float(self.nnn_sk[(el_j, el_j)][channel]))
        raise ValueError(f"No 2nd-NN SK interaction defined for pair ({el_i!r}, {el_j!r}) in '{self.name}'.")

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "lattice_type": self.lattice_type,
            "basis": self.basis,
            "orbitals": list(self.orbitals),
            "a0_A": float(self.a0_A),
            "anion": self.anion,
            "cations": list(self.cations),
            "onsite": deepcopy(self.onsite),
            "soc": {k: float(v) for k, v in self.soc.items()},
            "nn_sk": _encode_pair_map(self.nn_sk),
            "nnn_sk": _encode_pair_map(self.nnn_sk),
            "provenance_doi": self.provenance_doi,
            "reference_eg_eV": float(self.reference_eg_eV),
            "reference_delta_so_eV": float(self.reference_delta_so_eV),
            "source": self.source,
            "provenance_status": self.provenance_status,
            "notes": list(self.notes),
        }
        if self.d_soc is not None:
            out["d_soc"] = {k: float(v) for k, v in self.d_soc.items()}
        if self.reference_delta_so_c_eV is not None:
            out["reference_delta_so_c_eV"] = float(self.reference_delta_so_c_eV)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RocksaltSKParams":
        nn_sk = _decode_pair_map(raw["nn_sk"])
        assert nn_sk is not None
        nnn_sk = _decode_pair_map(raw.get("nnn_sk"))
        return cls(
            name=str(raw["name"]),
            lattice_type=str(raw.get("lattice_type", "rocksalt")),
            basis=str(raw["basis"]),
            orbitals=tuple(raw["orbitals"]),
            a0_A=float(raw["a0_A"]),
            anion=str(raw["anion"]),
            cations=tuple(raw["cations"]),
            onsite=deepcopy(dict(raw["onsite"])),
            soc={str(k): float(v) for k, v in raw["soc"].items()},
            nn_sk=nn_sk,
            nnn_sk=nnn_sk,
            provenance_doi=str(raw.get("provenance_doi", raw.get("doi", ""))),
            reference_eg_eV=float(raw.get("reference_eg_eV", 0.0)),
            reference_delta_so_eV=float(raw.get("reference_delta_so_eV", 0.0)),
            d_soc={str(k): float(v) for k, v in raw["d_soc"].items()} if raw.get("d_soc") is not None else None,
            reference_delta_so_c_eV=(
                float(raw["reference_delta_so_c_eV"])
                if raw.get("reference_delta_so_c_eV") is not None
                else None
            ),
            source=str(raw.get("source", "")),
            provenance_status=str(raw.get("provenance_status", "")),
            notes=tuple(raw.get("notes", ())),
        )

    def to_json(self, path: Optional[Union[str, Path]] = None, *, indent: int = 2) -> str:
        """Serialize rocksalt parameter card to JSON string (and optionally write to ``path``)."""
        payload = json.dumps(self.to_dict(), indent=indent, sort_keys=False)
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload

    @classmethod
    def from_json(cls, source: Union[str, Path]) -> "RocksaltSKParams":
        """Load a ``RocksaltSKParams`` card from a JSON file path or raw JSON string."""
        if isinstance(source, Path):
            raw = json.loads(source.read_text(encoding="utf-8"))
        elif isinstance(source, str):
            stripped = source.lstrip()
            if stripped.startswith("{"):
                raw = json.loads(source)
            else:
                raw = json.loads(Path(source).read_text(encoding="utf-8"))
        else:
            raise TypeError(f"from_json expects str or Path, got {type(source).__name__}.")
        if not isinstance(raw, Mapping):
            raise ValueError("JSON payload must decode to a JSON object mapping.")
        return cls.from_dict(raw)

    def to_gpu_stencil_params(self) -> Any:
        """Convert to ``kane3d.gpu_tb.stencil_rocksalt_cuda.RocksaltSKParams`` for GPU stencil execution."""
        from kane3d.gpu_tb.stencil_rocksalt_cuda import RocksaltSKParams as _GpuRocksaltParams

        all_els = (self.anion, *self.cations)
        return _GpuRocksaltParams(
            name=self.name,
            basis=self.basis,
            orbitals=self.orbitals,
            anion=self.anion,
            cations=self.cations,
            a0_A={cat: float(self.a0_A) for cat in self.cations},
            onsite=deepcopy(self.onsite),
            soc={el: self.soc_shell_map(el) for el in all_els},
            sk={cat: deepcopy(self.nn_sk[(self.anion, cat)]) for cat in self.cations},
            nnn_sk=(
                {el: deepcopy(self.nnn_sk[(el, el)]) for el in all_els}
                if self.nnn_sk is not None
                else None
            ),
            source=self.source,
            doi=self.provenance_doi,
            provenance_status=self.provenance_status,
            notes=self.notes,
        )


# ---------------------------------------------------------------------------
# Verified Primary-Source Rocksalt Material Cards (PbS, PbSe, PbTe)
# ---------------------------------------------------------------------------

PBS_PODDUBNY_2012_SP3D5S_STAR = RocksaltSKParams(
    name="PbS_poddubny2012_sp3d5s_star",
    lattice_type="rocksalt",
    basis="sp3d5s*",
    orbitals=SP3D5S_STAR_ORBITALS,
    a0_A=5.9000,
    anion="S",
    cations=("Pb",),
    onsite={
        "S": _sp3d5s_star_onsite(-10.596, -1.797, 17.878, 7.468),
        "Pb": _sp3d5s_star_onsite(-5.444, 4.819, 25.807, 20.900),
    },
    soc={
        "S": (2.0 / 3.0) * 0.096,
        "Pb": (2.0 / 3.0) * 2.380,
    },
    nn_sk={
        ("S", "Pb"): {
            "s_s_sigma": -0.567,
            "s*_s*_sigma": -2.478,
            "s*_s_sigma": -1.535,
            "s_s*_sigma": -0.693,
            "s_p_sigma": 1.623,
            "p_s_sigma": 1.371,
            "s*_p_sigma": 2.606,
            "p_s*_sigma": 2.177,
            "s_d_sigma": -1.852,
            "d_s_sigma": -1.399,
            "s*_d_sigma": 0.040,
            "d_s*_sigma": -0.792,
            "p_p_sigma": 2.223,
            "p_p_pi": -0.468,
            "p_d_sigma": -1.200,
            "d_p_sigma": -1.219,
            "p_d_pi": 0.442,
            "d_p_pi": 0.983,
            "d_d_sigma": 0.778,
            "d_d_pi": 1.202,
            "d_d_delta": -1.305,
        },
    },
    nnn_sk=None,
    provenance_doi="10.1103/PhysRevB.86.035324",
    reference_eg_eV=0.2940,
    reference_delta_so_eV=0.3609,
    reference_delta_so_c_eV=2.1151,
    source="Poddubny, Nestoklon & Goupalov, Phys. Rev. B 86, 035324 (2012), Table I (arXiv:1112.0056; Allan & Delerue PRB 70, 245321 framework)",
    provenance_status="primary_published_verbatim",
    notes=(
        "Verbatim 6-NN sp3d5s*+SOC rocksalt PbS card (Chadi SOC convention: lambda_p = (2/3)*Delta).",
        "Direct narrow gap at L=(0.5,0.5,0.5): Eg(L) = 0.2940 eV (exp 4.2 K: 0.286 eV); Eg(G) = 6.881 eV, Eg(X) = 8.031 eV.",
        "Gamma spin-orbit splittings: Delta_SO_v(G) = 0.3609 eV (S 3p valence), Delta_SO_c(G) = 2.1151 eV (Pb 6p conduction).",
    ),
)

PBSE_PODDUBNY_2012_SP3D5S_STAR = RocksaltSKParams(
    name="PbSe_poddubny2012_sp3d5s_star",
    lattice_type="rocksalt",
    basis="sp3d5s*",
    orbitals=SP3D5S_STAR_ORBITALS,
    a0_A=6.1000,
    anion="Se",
    cations=("Pb",),
    onsite={
        "Se": _sp3d5s_star_onsite(-10.722, -1.463, 15.117, 7.984),
        "Pb": _sp3d5s_star_onsite(-6.196, 4.279, 28.244, 26.114),
    },
    soc={
        "Se": (2.0 / 3.0) * 0.420,
        "Pb": (2.0 / 3.0) * 2.380,
    },
    nn_sk={
        ("Se", "Pb"): {
            "s_s_sigma": -0.292,
            "s*_s*_sigma": -1.346,
            "s*_s_sigma": -0.654,
            "s_s*_sigma": -1.743,
            "s_p_sigma": 1.611,
            "p_s_sigma": 1.291,
            "s*_p_sigma": 2.258,
            "p_s*_sigma": 1.731,
            "s_d_sigma": -1.917,
            "d_s_sigma": -1.256,
            "s*_d_sigma": 0.146,
            "d_s*_sigma": -0.271,
            "p_p_sigma": 2.159,
            "p_p_pi": -0.463,
            "p_d_sigma": -1.272,
            "d_p_sigma": -1.332,
            "p_d_pi": 0.912,
            "d_p_pi": 0.966,
            "d_d_sigma": 0.244,
            "d_d_pi": 1.826,
            "d_d_delta": -1.235,
        },
    },
    nnn_sk=None,
    provenance_doi="10.1103/PhysRevB.86.035324",
    reference_eg_eV=0.2135,
    reference_delta_so_eV=0.6784,
    reference_delta_so_c_eV=2.1216,
    source="Poddubny, Nestoklon & Goupalov, Phys. Rev. B 86, 035324 (2012), Table I (arXiv:1112.0056; Allan & Delerue PRB 70, 245321 framework)",
    provenance_status="primary_published_verbatim",
    notes=(
        "Verbatim 6-NN sp3d5s*+SOC rocksalt PbSe card (Chadi SOC convention: lambda_p = (2/3)*Delta).",
        "Direct narrow gap at L=(0.5,0.5,0.5): Eg(L) = 0.2135 eV; effective masses m_c,l=0.068, m_h,l=0.069, m_c,t=0.041, m_h,t=0.039.",
        "Gamma spin-orbit splittings: Delta_SO_v(G) = 0.6784 eV (Se 4p valence), Delta_SO_c(G) = 2.1216 eV (Pb 6p conduction).",
    ),
)

PBTE_BUCZKO_2012_SP3 = RocksaltSKParams(
    name="PbTe_buczko2012_sp3",
    lattice_type="rocksalt",
    basis="sp3",
    orbitals=SP3_ORBITALS,
    a0_A=6.4600,
    anion="Te",
    cations=("Pb",),
    onsite={
        "Te": _sp3_onsite(-9.4379, -0.8324),
        "Pb": _sp3_onsite(-8.6528, 1.2711),
    },
    soc={
        "Te": 2.0 * 0.3109,
        "Pb": 2.0 * 0.4692,
    },
    nn_sk={
        ("Te", "Pb"): {
            "s_s_sigma": 0.3265,
            "s_p_sigma": -0.2148,
            "p_s_sigma": 0.0838,
            "p_p_sigma": 1.6702,
            "p_p_pi": -0.1149,
        },
    },
    nnn_sk={
        ("Te", "Te"): {
            "s_s_sigma": 0.3153,
            "s_p_sigma": 0.3874,
            "p_s_sigma": 0.3874,
            "p_p_sigma": 0.2121,
            "p_p_pi": -0.0467,
        },
        ("Pb", "Pb"): {
            "s_s_sigma": -0.2444,
            "s_p_sigma": 0.4909,
            "p_s_sigma": 0.4909,
            "p_p_sigma": -0.0160,
            "p_p_pi": -0.1869,
        },
    },
    provenance_doi="10.1103/PhysRevB.86.085205",
    reference_eg_eV=0.1894,
    reference_delta_so_eV=1.1706,
    reference_delta_so_c_eV=1.1698,
    source="Buczko & Cywiński, Phys. Rev. B 86, 085205 (2012), Table I (arXiv:1203.4763; Lent et al. 1986 2NN rocksalt framework)",
    provenance_status="primary_published_verbatim",
    notes=(
        "Verbatim 6-NN + 12-NNN sp3+SOC rocksalt PbTe card (Buczko Table I: lambda_p = 2*Delta_table).",
        "Direct narrow gap at L=(0.5,0.5,0.5): Eg(L) = 0.1894 eV (paper target: 0.19 eV at 4.2 K), secondary Sigma VBM at -0.180 eV.",
        "Gamma spin-orbit splittings: Delta_SO_v(G) = 1.1706 eV (Te 5p valence), Delta_SO_c(G) = 1.1698 eV (Pb 6p conduction).",
    ),
)


# ---------------------------------------------------------------------------
# Bulk Rocksalt Hamiltonian, RocksaltSupercell & Explicit CSR RocksaltSKModel
# ---------------------------------------------------------------------------

def _rs_orbital_block_from_channels(
    orbs: Tuple[str, ...],
    ch_map: Mapping[str, float],
    direction: np.ndarray,
    *,
    reverse: bool = False,
) -> np.ndarray:
    """Build (n_orb x n_orb) real Slater-Koster hopping block along unit vector ``direction``."""
    n_orb = len(orbs)
    B = np.zeros((n_orb, n_orb), dtype=np.float64)
    for ia, oa in enumerate(orbs):
        fa = orbital_family(oa)
        for ib, ob in enumerate(orbs):
            fb = orbital_family(ob)
            for kind, coeff in sk_angular_coefficients(oa, ob, direction).items():
                if coeff != 0.0:
                    ch = f"{fb}_{fa}_{kind}" if reverse else f"{fa}_{fb}_{kind}"
                    B[ia, ib] += coeff * float(ch_map[ch])
    return B


def _clean_bloch_phase(q: np.ndarray, dr_fcc: Sequence[float]) -> complex:
    phase = complex(np.exp(2j * np.pi * float(np.dot(q, dr_fcc))))
    if abs(phase.imag) < 1e-15:
        re = round(phase.real) if abs(abs(phase.real) - 1.0) < 1e-15 else phase.real
        return complex(float(re), 0.0)
    return phase


def bulk_rocksalt_hamiltonian(
    params: RocksaltSKParams,
    q_conv: Sequence[float] = (0.5, 0.5, 0.5),
    *,
    cation: Optional[str] = None,
    spin: bool = True,
    atomic_soc: bool = True,
) -> np.ndarray:
    """Build exact 2-atom primitive rocksalt bulk ``H(q_conv)`` in eV.

    ``q_conv`` is in conventional-cubic reciprocal units (``k_cart = (2*pi/a0)*q_conv``),
    so ``Gamma = (0, 0, 0)``, ``X = (1, 0, 0)``, ``L = (0.5, 0.5, 0.5)``.
    Basis ordering: ``[anion (0..d_atom-1), cation (d_atom..2*d_atom-1)]``.
    Includes all 6 octahedral 1st-NN bonds and optional 12 FCC 2nd-NN bonds.
    """
    if not isinstance(params, RocksaltSKParams):
        raise TypeError("params must be a RocksaltSKParams instance.")
    cat = params.cations[0] if cation is None else str(cation)
    if cat not in params.cations:
        raise ValueError(f"Unknown cation '{cat}' for rocksalt card '{params.name}'.")
    q = np.asarray(q_conv, dtype=np.float64)
    if q.shape != (3,) or not np.isfinite(q).all():
        raise ValueError("q_conv must be a finite 3-vector.")

    orbs = params.orbitals
    n_orb = len(orbs)
    n_spin = 2 if spin else 1
    d_atom = n_orb * n_spin
    spin_eye = np.eye(n_spin, dtype=np.complex128)

    H = np.zeros((2 * d_atom, 2 * d_atom), dtype=np.complex128)
    H[:d_atom, :d_atom] = atomic_onsite_soc_block(
        params.onsite[params.anion],
        params.soc_shell_map(params.anion),
        orbs,
        spin=spin,
        atomic_soc=atomic_soc,
        element_label=params.anion,
    )
    H[d_atom:, d_atom:] = atomic_onsite_soc_block(
        params.onsite[cat],
        params.soc_shell_map(cat),
        orbs,
        spin=spin,
        atomic_soc=atomic_soc,
        element_label=cat,
    )

    # 6 octahedral 1st-NN bonds (anion -> cation)
    nn_map = params.nn_sk[(params.anion, cat)]
    T_nn = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for dr_fcc, u in _ROCKSALT_PRIM_NN_BONDS:
        phase = _clean_bloch_phase(q, dr_fcc)
        T_nn += phase * _rs_orbital_block_from_channels(orbs, nn_map, u, reverse=False)
    T_nn_spin = np.kron(T_nn, spin_eye)
    H[:d_atom, d_atom:] = T_nn_spin
    H[d_atom:, :d_atom] = T_nn_spin.conj().T

    # Optional 12 FCC 2nd-NN same-sublattice bonds
    if params.nnn_sk is not None:
        an_map = params.nnn_sk[(params.anion, params.anion)]
        cat_map = params.nnn_sk[(cat, cat)]
        T_an = np.zeros((n_orb, n_orb), dtype=np.complex128)
        T_cat = np.zeros((n_orb, n_orb), dtype=np.complex128)
        for dr_fcc, u in _ROCKSALT_PRIM_NNN_BONDS:
            phase = _clean_bloch_phase(q, dr_fcc)
            T_an += phase * _rs_orbital_block_from_channels(orbs, an_map, u, reverse=False)
            T_cat += phase * _rs_orbital_block_from_channels(orbs, cat_map, u, reverse=False)
        H[:d_atom, :d_atom] += np.kron(T_an, spin_eye)
        H[d_atom:, d_atom:] += np.kron(T_cat, spin_eye)

    return H


@dataclass
class RocksaltSupercell:
    """Coherent rocksalt (NaCl) conventional supercell geometry (8 atoms per conventional cell)."""

    repeat: np.ndarray                 # (3,) int64 conventional repeats (nx, ny, nz)
    vectors_A: np.ndarray              # (3, 3) float64 supercell lattice vectors (rows, Å)
    reference_vectors_A: np.ndarray    # (3, 3) float64 conventional cell C = a0 * I_3 (Å)
    reference_basis_frac: np.ndarray   # (8, 3) float64 rocksalt basis (0..3 anion, 4..7 cation)
    frac: np.ndarray                   # (n_atoms, 3) float64 supercell fractional coordinates
    cell_index: np.ndarray             # (n_atoms, 3) int32 conventional cell index
    basis_index: np.ndarray            # (n_atoms,) int16 basis index 0..7
    species: Tuple[str, ...]           # Sorted unique element symbols
    species_codes: np.ndarray          # (n_atoms,) uint8 index into species
    lookup: np.ndarray                 # (nx*ny*nz*8,) int32 inverse map
    anion: str
    cation: str
    a0_A: float

    @property
    def n_atoms(self) -> int:
        return int(len(self.frac))


def build_rocksalt_supercell(
    n: int | Sequence[int] = 2,
    *,
    a0_A: float = 5.900,
    anion: str = "S",
    cation: str = "Pb",
) -> RocksaltSupercell:
    """Generate a coherent rocksalt (NaCl) conventional supercell of shape ``n = (nx, ny, nz)``."""
    repeat = _normalize_repeat(n)
    a0 = _require_finite(a0_A, "a0_A", positive=True)
    nx, ny, nz = (int(r) for r in repeat)
    C = np.eye(3, dtype=np.float64) * a0
    A = np.diag(repeat.astype(np.float64)) * a0
    basis_frac = ROCKSALT_CONV_BASIS_FRAC.copy()

    grid = np.stack(
        np.meshgrid(
            np.arange(nx, dtype=np.int32),
            np.arange(ny, dtype=np.int32),
            np.arange(nz, dtype=np.int32),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    cells = np.repeat(grid, 8, axis=0)
    ib = np.tile(np.arange(8, dtype=np.int16), len(grid))
    frac = (cells.astype(np.float64) + basis_frac[ib]) / repeat[None, :].astype(np.float64)

    elements = np.where(ib < 4, anion, cation)
    species = tuple(sorted(set(elements.tolist())))
    codes = np.searchsorted(species, elements).astype(np.uint8)

    expected = 8 * nx * ny * nz
    key = np.ravel_multi_index(tuple(cells.astype(np.int64).T), (nx, ny, nz)) * 8 + ib.astype(np.int64)
    lookup = np.empty(expected, dtype=np.int32)
    lookup[key] = np.arange(expected, dtype=np.int32)

    return RocksaltSupercell(
        repeat=repeat,
        vectors_A=A,
        reference_vectors_A=C,
        reference_basis_frac=basis_frac,
        frac=np.ascontiguousarray(frac, dtype=np.float64),
        cell_index=np.ascontiguousarray(cells, dtype=np.int32),
        basis_index=np.ascontiguousarray(ib, dtype=np.int16),
        species=species,
        species_codes=codes,
        lookup=lookup,
        anion=anion,
        cation=cation,
        a0_A=a0,
    )


def _rocksalt_reference_stencils(
    C: np.ndarray,
    basis_frac: np.ndarray,
    a0_A: float,
    *,
    include_nnn: bool,
) -> Tuple[
    List[Tuple[int, int, np.ndarray, np.ndarray, float]],
    List[Tuple[int, int, np.ndarray, np.ndarray, float]],
]:
    """Build exact unique half-bond stencils for 6 octahedral 1st-NN and 12 FCC 2nd-NN bonds."""
    d_nn = 0.5 * a0_A
    d_nnn = a0_A / math.sqrt(2.0)
    tol = 1e-4 * a0_A
    nn_list: List[Tuple[int, int, np.ndarray, np.ndarray, float]] = []
    nnn_list: List[Tuple[int, int, np.ndarray, np.ndarray, float]] = []
    n_basis = len(basis_frac)
    for ib in range(n_basis):
        for jb in range(ib, n_basis):
            for rx in (-1, 0, 1):
                for ry in (-1, 0, 1):
                    for rz in (-1, 0, 1):
                        if ib == jb and (rx, ry, rz) <= (0, 0, 0):
                            continue
                        R_arr = np.array([rx, ry, rz], dtype=np.int64)
                        dv = (basis_frac[jb] + R_arr - basis_frac[ib]) @ C
                        dist = float(np.linalg.norm(dv))
                        if abs(dist - d_nn) <= tol:
                            nn_list.append((ib, jb, R_arr, dv, dist))
                        elif include_nnn and abs(dist - d_nnn) <= tol:
                            nnn_list.append((ib, jb, R_arr, dv, dist))
    return nn_list, nnn_list


class RocksaltSKModel:
    """Explicit CSR real-space Slater-Koster + SOC supercell Hamiltonian for rocksalt crystals.

    Supports 6 octahedral 1st-NN bonds plus optional 12 FCC 2nd-NN same-sublattice
    bonds (e.g. Poddubny 2012 ``PbS``/``PbSe`` and Buczko 2012 ``PbTe``), with
    pre-separated CSR translation blocks ``H_R`` for rapid Bloch evaluation at
    arbitrary ``k_frac`` and exact band-folding parity with bulk ``L``-point spectra.
    """

    def __init__(
        self,
        geometry: RocksaltSupercell,
        params: RocksaltSKParams,
        *,
        spin: bool = True,
        atomic_soc: bool = True,
        periodic: Tuple[bool, bool, bool] = (True, True, True),
    ) -> None:
        if not isinstance(geometry, RocksaltSupercell):
            raise TypeError("geometry must be a RocksaltSupercell instance.")
        if not isinstance(params, RocksaltSKParams):
            raise TypeError("params must be a RocksaltSKParams instance.")
        if type(spin) is not bool or type(atomic_soc) is not bool:
            raise ValueError("spin and atomic_soc must be booleans.")
        if atomic_soc and not spin:
            raise ValueError("atomic_soc=True requires spin=True.")

        self.geometry = geometry
        self.params = params
        self.orbitals: Tuple[str, ...] = params.orbitals
        self.spin: int = 2 if spin else 1
        self.atomic_soc: bool = atomic_soc
        self.periodic: Tuple[bool, bool, bool] = _normalize_periodic(periodic)
        self.local_dim: int = len(self.orbitals) * self.spin
        self.n_atoms: int = geometry.n_atoms
        self.dimension: int = self.n_atoms * self.local_dim
        self.lattice: np.ndarray = geometry.vectors_A.copy()

        self._onsite_blocks: Dict[str, np.ndarray] = {}
        for el in geometry.species:
            if el not in params.onsite:
                raise ValueError(f"Element '{el}' missing from rocksalt card '{params.name}'.")
            self._onsite_blocks[el] = atomic_onsite_soc_block(
                params.onsite[el],
                params.soc_shell_map(el),
                self.orbitals,
                spin=spin,
                atomic_soc=atomic_soc,
                element_label=el,
            )

        self._nn_stencil, self._nnn_stencil = _rocksalt_reference_stencils(
            geometry.reference_vectors_A,
            geometry.reference_basis_frac,
            geometry.a0_A,
            include_nnn=(params.nnn_sk is not None),
        )
        self._blocks: Dict[Tuple[int, int, int], sp.csr_matrix] = self._assemble_real_space_blocks()

    @classmethod
    def from_bulk(
        cls,
        params: Union[RocksaltSKParams, str],
        n: int | Sequence[int] = 2,
        *,
        cation: Optional[str] = None,
        spin: bool = True,
        atomic_soc: bool = True,
        periodic: Tuple[bool, bool, bool] = (True, True, True),
    ) -> "RocksaltSKModel":
        """Build an ``n = (nx, ny, nz)`` conventional rocksalt supercell model directly from a card."""
        card = get_rocksalt_card(params) if isinstance(params, str) else params
        cat = card.cations[0] if cation is None else str(cation)
        geom = build_rocksalt_supercell(n=n, a0_A=card.a0_A, anion=card.anion, cation=cat)
        return cls(geom, card, spin=spin, atomic_soc=atomic_soc, periodic=periodic)

    def _assemble_real_space_blocks(self) -> Dict[Tuple[int, int, int], sp.csr_matrix]:
        g = self.geometry
        ldim = self.local_dim
        repeat = g.repeat
        repeat_tuple = tuple(int(r) for r in repeat)
        n_basis = len(g.reference_basis_frac)
        spin_eye = np.eye(self.spin, dtype=np.complex128)
        species_arr = np.asarray(g.species)
        cell_i64 = g.cell_index.astype(np.int64)

        buckets: Dict[Tuple[int, int, int], Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]] = {}

        def _push(
            R_key: Tuple[int, int, int],
            atom_i: np.ndarray,
            atom_j: np.ndarray,
            block: np.ndarray,
            hc: bool,
        ) -> None:
            rr, cc = np.nonzero(np.abs(block) > 1e-15)
            if len(rr) == 0 or len(atom_i) == 0:
                return
            r = (atom_i[:, None] * ldim + rr[None, :]).ravel().astype(np.int32)
            c = (atom_j[:, None] * ldim + cc[None, :]).ravel().astype(np.int32)
            v = np.broadcast_to(block[rr, cc], (len(atom_i), len(rr))).ravel().astype(np.complex128, copy=True)
            b_r, b_c, b_v = buckets.setdefault(R_key, ([], [], []))
            b_r.append(r)
            b_c.append(c)
            b_v.append(v)
            if hc:
                neg_key = (-R_key[0], -R_key[1], -R_key[2])
                nb_r, nb_c, nb_v = buckets.setdefault(neg_key, ([], [], []))
                nb_r.append(c)
                nb_c.append(r)
                nb_v.append(v.conj())

        R0 = (0, 0, 0)
        for code, el in enumerate(g.species):
            ix = np.flatnonzero(g.species_codes == code).astype(np.int32)
            _push(R0, ix, ix, self._onsite_blocks[el], hc=False)

        def _assemble_stencil(
            stencil: List[Tuple[int, int, np.ndarray, np.ndarray, float]],
            is_nnn: bool,
        ) -> None:
            for ib, jb, R_ref, dv, dist in stencil:
                ia = np.flatnonzero(g.basis_index == ib).astype(np.int32)
                target = cell_i64[ia] + R_ref[None, :]
                mod_target = np.mod(target, repeat[None, :])
                key = np.ravel_multi_index(tuple(mod_target.T), repeat_tuple) * n_basis + jb
                ja = g.lookup[key]
                tr = (target - cell_i64[ja]) // repeat[None, :]

                keep = np.ones(len(ia), dtype=bool)
                for ax in range(3):
                    if not self.periodic[ax]:
                        keep &= (tr[:, ax] == 0)
                if not np.any(keep):
                    continue
                ia = ia[keep]
                ja = ja[keep]
                tr = tr[keep]

                u = dv / dist
                codepairs = np.stack((g.species_codes[ia], g.species_codes[ja]), axis=1)
                for cp in np.unique(codepairs, axis=0):
                    sel_cp = (codepairs[:, 0] == cp[0]) & (codepairs[:, 1] == cp[1])
                    ia_cp = ia[sel_cp]
                    ja_cp = ja[sel_cp]
                    tr_cp = tr[sel_cp]
                    el_i, el_j = str(species_arr[cp[0]]), str(species_arr[cp[1]])
                    n_orb = len(self.orbitals)
                    B_orb = np.zeros((n_orb, n_orb), dtype=np.float64)
                    for a_i, oa in enumerate(self.orbitals):
                        fa = orbital_family(oa)
                        for b_j, ob in enumerate(self.orbitals):
                            fb = orbital_family(ob)
                            for kind, coeff in sk_angular_coefficients(oa, ob, u).items():
                                if coeff != 0.0:
                                    ch = f"{fa}_{fb}_{kind}"
                                    val = (
                                        self.params.evaluate_nnn_sk(el_i, el_j, ch)
                                        if is_nnn
                                        else self.params.evaluate_nn_sk(el_i, el_j, ch)
                                    )
                                    B_orb[a_i, b_j] += coeff * val
                    B_spin = np.kron(B_orb, spin_eye)
                    for tr_u in np.unique(tr_cp, axis=0):
                        sel_tr = (tr_cp[:, 0] == tr_u[0]) & (tr_cp[:, 1] == tr_u[1]) & (tr_cp[:, 2] == tr_u[2])
                        R_key = (int(tr_u[0]), int(tr_u[1]), int(tr_u[2]))
                        _push(R_key, ia_cp[sel_tr], ja_cp[sel_tr], B_spin, hc=True)

        _assemble_stencil(self._nn_stencil, is_nnn=False)
        if self._nnn_stencil:
            _assemble_stencil(self._nnn_stencil, is_nnn=True)

        blocks: Dict[Tuple[int, int, int], sp.csr_matrix] = {}
        for R_key in sorted(buckets.keys()):
            r_list, c_list, v_list = buckets.pop(R_key)
            r_all = np.concatenate(r_list)
            c_all = np.concatenate(c_list)
            v_all = np.concatenate(v_list)
            mat = sp.coo_matrix(
                (v_all, (r_all, c_all)),
                shape=(self.dimension, self.dimension),
                dtype=np.complex128,
            ).tocsr()
            mat.sum_duplicates()
            mat.eliminate_zeros()
            mat.sort_indices()
            if mat.nnz > 0 or R_key == R0:
                blocks[R_key] = mat
        return blocks

    def real_space_blocks(self, copy: bool = True) -> Dict[Tuple[int, int, int], sp.csr_matrix]:
        """Return pre-separated real-space CSR blocks ``{R: H_R}``."""
        if copy:
            return {R: blk.copy() for R, blk in self._blocks.items()}
        return self._blocks

    def hamiltonian(
        self,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        sparse: bool = True,
    ) -> sp.csr_matrix | np.ndarray:
        """Assemble rocksalt Bloch Hamiltonian ``H(k_frac) = sum_R H_R exp(+2 pi i k_frac · R)``."""
        k = np.asarray(k_frac, dtype=np.float64)
        if k.shape != (3,) or not np.isfinite(k).all():
            raise ValueError("k_frac must be a finite 3-element fractional momentum vector.")
        k = np.remainder(k, 1.0)
        if not sparse and self.dimension > 4096:
            raise ValueError(
                f"Refusing to convert {self.dimension}-dim Hamiltonian to dense array; pass sparse=True."
            )

        R0 = (0, 0, 0)
        H_bnd: Optional[sp.csr_matrix] = None
        is_gamma = bool(np.all(np.abs(k) < 1e-15))
        for R, blk in self._blocks.items():
            if R == R0:
                continue
            if is_gamma:
                term = blk
            else:
                phase = complex(np.exp(2j * np.pi * (k[0] * R[0] + k[1] * R[1] + k[2] * R[2])))
                term = blk * phase
            H_bnd = term if H_bnd is None else (H_bnd + term)

        H0 = self._blocks.get(R0)
        if H0 is None:
            H = sp.csr_matrix((self.dimension, self.dimension), dtype=np.complex128) if H_bnd is None else H_bnd.copy()
        elif H_bnd is None:
            H = H0.copy()
        else:
            H = H0 + H_bnd
        H.sort_indices()
        return H if sparse else H.toarray()

    def linear_operator(self, k_frac: Sequence[float] = (0.0, 0.0, 0.0)) -> LinearOperator:
        """Return a ``scipy.sparse.linalg.LinearOperator`` wrapping ``H(k_frac)``."""
        H = self.hamiltonian(k_frac, sparse=True)
        return LinearOperator(H.shape, matvec=H.dot, matmat=H.dot, rmatvec=H.dot, dtype=np.complex128)


# ---------------------------------------------------------------------------
# Cubic Pm-3m Halide Perovskite (ABX3 / 4-Site BX3) Parameter Cards & Bulk H(k)
# ---------------------------------------------------------------------------

# 4-site BX3 cubic Pm-3m basis in simple-cubic unit cell fractional coords:
#   sub = 0: B   (Pb) at (0,   0,   0  )
#   sub = 1: X_x (X)  at (1/2, 0,   0  )
#   sub = 2: X_y (X)  at (0,   1/2, 0  )
#   sub = 3: X_z (X)  at (0,   0,   1/2)
# Spectator A-site (Cs) sits at body center (1/2, 1/2, 1/2) with negligible band-edge weight.
PEROVSKITE_BX3_BASIS_FRAC: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
    ],
    dtype=np.float64,
)

_PEROVSKITE_AXES: Tuple[np.ndarray, np.ndarray, np.ndarray] = (
    np.array([1.0, 0.0, 0.0], dtype=np.float64),
    np.array([0.0, 1.0, 0.0], dtype=np.float64),
    np.array([0.0, 0.0, 1.0], dtype=np.float64),
)


@dataclass(frozen=True)
class PerovskiteSKParams:
    """Strict provenance-tracked Slater-Koster + SOC card for cubic Pm-3m ABX3 halide perovskites.

    Models the electronically active 4-site corner-sharing ``BX3`` framework
    (``B`` at ``(0,0,0)``, ``X_x`` at ``(1/2,0,0)``, ``X_y`` at ``(0,1/2,0)``,
    ``X_z`` at ``(0,0,1/2)``) in the 20-spin-orbital ``sp3d5s*+SOC`` basis
    (``local_dim = 20``, ``80 x 80`` bulk Bloch matrix). The spectator ``A``
    cation (e.g. ``Cs`` at ``(1/2,1/2,1/2)``) is tracked explicitly for total
    ``ABX3`` atom accounting (``5/4`` of ``BX3`` sites in bulk).

    Conventions:
    - ``a0_A``: cubic ``Pm-3m`` lattice constant in Angstrom (1NN ``B-X`` bond ``a0 / 2``).
    - ``onsite[element][orbital]`` in eV.
    - ``soc[element]`` in eV: atomic p-shell spin-orbit constant ``lambda_p`` for
      ``H_SOC = lambda_p L_p·S = (lambda_p / 2) L_p·sigma`` (Nestoklon tables list
      ``Delta / 3``, so ``lambda_p = 2 * (Delta / 3)``).
    - ``nn_sk[(anion, cation)][channel]`` in eV for 1NN directed ``anion -> cation``
      bonds along ``+-x, +-y, +-z`` (matching ``RocksaltSKParams`` and Poddubny/Nestoklon).
    """

    name: str
    material: str
    a0_A: float
    cation: str
    anion: str
    onsite: Dict[str, Dict[str, float]]
    soc: Dict[str, float]
    nn_sk: Dict[Tuple[str, str], Dict[str, float]]
    lattice_type: str = "perovskite_pm3m"
    basis: str = "sp3d5s_star"
    orbitals: Tuple[str, ...] = SP3D5S_STAR_ORBITALS
    a_site: str = "Cs"
    n_occ_per_cell: int = 26
    doi: str = ""
    source: str = ""
    provenance_status: str = "primary_published_verbatim"
    eg_eV: float = 0.0
    delta_so_eV: float = 0.0
    m_e_ref: Optional[float] = None
    m_h_ref: Optional[float] = None
    d_soc: Optional[Dict[str, float]] = None
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.lattice_type != "perovskite_pm3m":
            raise ValueError(
                f"PerovskiteSKParams requires lattice_type='perovskite_pm3m', got {self.lattice_type!r}."
            )
        if self.basis not in ("sp3d5s_star", "sp3d5s*", "sp3", "sp3s*", "custom"):
            raise ValueError(
                f"Unsupported perovskite basis '{self.basis}'. "
                "Use 'sp3d5s_star', 'sp3d5s*', 'sp3', 'sp3s*', or 'custom'."
            )
        orbs = tuple(normalize_orbital(o) for o in self.orbitals)
        if not orbs or len(set(orbs)) != len(orbs):
            raise ValueError("orbitals must be a non-empty tuple of distinct canonical orbitals.")
        object.__setattr__(self, "orbitals", orbs)
        _require_finite(self.a0_A, "a0_A", positive=True)
        _require_finite(self.eg_eV, "eg_eV")
        _require_finite(self.delta_so_eV, "delta_so_eV", non_negative=True)
        if self.m_e_ref is not None:
            _require_finite(self.m_e_ref, "m_e_ref", positive=True)
        if self.m_h_ref is not None:
            _require_finite(self.m_h_ref, "m_h_ref", positive=True)
        if int(self.n_occ_per_cell) <= 0:
            raise ValueError(f"n_occ_per_cell must be > 0, got {self.n_occ_per_cell!r}.")

        has_p = any(o in P_SHELL for o in orbs)
        has_d = any(o in D_SHELL for o in orbs)
        req_channels = _required_sk_channels_for_orbitals(orbs)

        for el in (self.anion, self.cation):
            if el not in self.onsite:
                raise ValueError(f"Missing onsite parameter table for element '{el}'.")
            for o in orbs:
                _require_finite(self.onsite[el].get(o), f"onsite[{el}][{o}]")
            if has_p:
                if el not in self.soc:
                    raise ValueError(f"Missing p-shell SOC parameter soc[{el}].")
                _require_finite(self.soc[el], f"soc[{el}]")
            if has_d and self.d_soc is not None and el in self.d_soc:
                _require_finite(self.d_soc[el], f"d_soc[{el}]")

        pair = (self.anion, self.cation)
        if pair not in self.nn_sk:
            raise ValueError(f"Missing 1st-NN SK table nn_sk[{pair}].")
        for ch in req_channels:
            _require_finite(self.nn_sk[pair].get(ch), f"nn_sk[{pair}][{ch}]")

    @property
    def local_dim(self) -> int:
        """Spinful per-site Hilbert-space dimension (``20`` for ``sp3d5s_star``)."""
        return 2 * len(self.orbitals)

    @property
    def provenance_doi(self) -> str:
        """Alias for ``doi`` matching ``RocksaltSKParams.provenance_doi``."""
        return self.doi

    @property
    def reference_eg_eV(self) -> float:
        """Alias for ``eg_eV`` matching ``ZincblendeSKParams`` / ``RocksaltSKParams``."""
        return self.eg_eV

    @property
    def reference_delta_so_eV(self) -> float:
        """Alias for ``delta_so_eV`` matching ``ZincblendeSKParams`` / ``RocksaltSKParams``."""
        return self.delta_so_eV

    @property
    def has_soc(self) -> bool:
        """Return True iff at least one element carries a non-zero atomic SOC parameter."""
        if any(abs(float(v)) > 0.0 for v in self.soc.values()):
            return True
        if self.d_soc is not None and any(abs(float(v)) > 0.0 for v in self.d_soc.values()):
            return True
        return False

    @property
    def sk_ac(self) -> Dict[str, float]:
        """Directed 1NN ``anion -> cation`` Slater-Koster channel dictionary."""
        return self.nn_sk[(self.anion, self.cation)]

    def soc_shell_map(self, element: str) -> Dict[str, float]:
        """Return ``{'p': lambda_p, 'd': lambda_d}`` dict for :func:`atomic_onsite_soc_block`."""
        out: Dict[str, float] = {}
        if any(o in P_SHELL for o in self.orbitals):
            out["p"] = float(self.soc[element])
        if any(o in D_SHELL for o in self.orbitals):
            out["d"] = float(self.d_soc[element]) if (self.d_soc is not None and element in self.d_soc) else 0.0
        return out

    def bulk_band_structure(
        self,
        k_frac: Sequence[float] = (0.5, 0.5, 0.5),
        *,
        spin: bool = True,
        atomic_soc: bool = True,
    ) -> np.ndarray:
        """Build the exact 4-site ``BX3`` cubic ``Pm-3m`` Bloch matrix ``H(k_frac)`` (80x80 for ``sp3d5s_star``).

        Basis ordering: ``[B (0..d-1), X_x (d..2d-1), X_y (2d..3d-1), X_z (3d..4d-1)]``.
        ``k_frac`` is in simple-cubic reciprocal units ``k_cart = (2*pi/a0)*k_frac``,
        so ``Gamma = (0,0,0)``, ``X = (0.5,0,0)``, ``M = (0.5,0.5,0)``, ``R = (0.5,0.5,0.5)``.
        """
        return bulk_perovskite_hamiltonian(self, k_frac, spin=spin, atomic_soc=atomic_soc)

    def bulk_hamiltonian(
        self,
        k_frac: Sequence[float] = (0.5, 0.5, 0.5),
        *,
        spin: bool = True,
        atomic_soc: bool = True,
    ) -> np.ndarray:
        """Alias for :meth:`bulk_band_structure`."""
        return bulk_perovskite_hamiltonian(self, k_frac, spin=spin, atomic_soc=atomic_soc)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "material": self.material,
            "lattice_type": self.lattice_type,
            "basis": self.basis,
            "orbitals": list(self.orbitals),
            "local_dim": int(self.local_dim),
            "a0_A": float(self.a0_A),
            "a_site": self.a_site,
            "cation": self.cation,
            "anion": self.anion,
            "onsite": deepcopy(self.onsite),
            "soc": {k: float(v) for k, v in self.soc.items()},
            "nn_sk": _encode_pair_map(self.nn_sk),
            "n_occ_per_cell": int(self.n_occ_per_cell),
            "doi": self.doi,
            "source": self.source,
            "provenance_status": self.provenance_status,
            "eg_eV": float(self.eg_eV),
            "delta_so_eV": float(self.delta_so_eV),
            "m_e_ref": None if self.m_e_ref is None else float(self.m_e_ref),
            "m_h_ref": None if self.m_h_ref is None else float(self.m_h_ref),
            "notes": list(self.notes),
        }
        if self.d_soc is not None:
            out["d_soc"] = {k: float(v) for k, v in self.d_soc.items()}
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PerovskiteSKParams":
        anion = str(raw["anion"])
        cation = str(raw["cation"])
        if "nn_sk" in raw and raw["nn_sk"] is not None:
            nn_sk = _decode_pair_map(raw["nn_sk"])
            assert nn_sk is not None
        elif "sk_ac" in raw and raw["sk_ac"] is not None:
            nn_sk = {(anion, cation): {str(k): float(v) for k, v in raw["sk_ac"].items()}}
        else:
            raise ValueError("PerovskiteSKParams.from_dict requires 'nn_sk' (or 'sk_ac').")

        return cls(
            name=str(raw["name"]),
            material=str(raw.get("material", f"{raw.get('a_site', 'Cs')}{cation}{anion}3")),
            lattice_type=str(raw.get("lattice_type", "perovskite_pm3m")),
            basis=str(raw.get("basis", "sp3d5s_star")),
            orbitals=tuple(raw.get("orbitals", SP3D5S_STAR_ORBITALS)),
            a0_A=float(raw["a0_A"]),
            a_site=str(raw.get("a_site", "Cs")),
            cation=cation,
            anion=anion,
            onsite=deepcopy(dict(raw["onsite"])),
            soc={str(k): float(v) for k, v in raw["soc"].items()},
            nn_sk=nn_sk,
            n_occ_per_cell=int(raw.get("n_occ_per_cell", 26)),
            doi=str(raw.get("doi", raw.get("provenance_doi", ""))),
            source=str(raw.get("source", "")),
            provenance_status=str(raw.get("provenance_status", "")),
            eg_eV=float(raw.get("eg_eV", raw.get("reference_eg_eV", 0.0))),
            delta_so_eV=float(raw.get("delta_so_eV", raw.get("reference_delta_so_eV", 0.0))),
            m_e_ref=float(raw["m_e_ref"]) if raw.get("m_e_ref") is not None else None,
            m_h_ref=float(raw["m_h_ref"]) if raw.get("m_h_ref") is not None else None,
            d_soc={str(k): float(v) for k, v in raw["d_soc"].items()} if raw.get("d_soc") is not None else None,
            notes=tuple(raw.get("notes", ())),
        )

    def to_json(self, path: Optional[Union[str, Path]] = None, *, indent: int = 2) -> str:
        """Serialize perovskite parameter card to JSON string (and optionally write to ``path``)."""
        payload = json.dumps(self.to_dict(), indent=indent, sort_keys=False)
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload

    @classmethod
    def from_json(cls, source: Union[str, Path]) -> "PerovskiteSKParams":
        """Load a ``PerovskiteSKParams`` card from a JSON file path or raw JSON string."""
        if isinstance(source, Path):
            raw = json.loads(source.read_text(encoding="utf-8"))
        elif isinstance(source, str):
            stripped = source.lstrip()
            if stripped.startswith("{"):
                raw = json.loads(source)
            else:
                raw = json.loads(Path(source).read_text(encoding="utf-8"))
        else:
            raise TypeError(f"from_json expects str or Path, got {type(source).__name__}.")
        if not isinstance(raw, Mapping):
            raise ValueError("JSON payload must decode to a JSON object mapping.")
        return cls.from_dict(raw)


def bulk_perovskite_hamiltonian(
    params: PerovskiteSKParams,
    k_frac: Sequence[float] = (0.5, 0.5, 0.5),
    *,
    spin: bool = True,
    atomic_soc: bool = True,
) -> np.ndarray:
    """Build exact 4-site ``BX3`` cubic ``Pm-3m`` bulk Bloch Hamiltonian ``H(k_frac)`` in eV.

    Uses the site-position Peierls Bloch gauge ``exp(+2*pi*i * k_frac · dr_frac)``
    with ``dr_frac = +-0.5 * e_alpha`` matching Nestoklon (2021, 2023) and
    ``MatrixFreePerovskiteStencil`` on a ``1x1x1`` periodic supercell.
    """
    if not isinstance(params, PerovskiteSKParams):
        raise TypeError("params must be a PerovskiteSKParams instance.")
    if type(spin) is not bool or type(atomic_soc) is not bool:
        raise ValueError("spin and atomic_soc must be booleans.")
    if atomic_soc and not spin:
        raise ValueError("atomic_soc=True requires spin=True.")
    q = np.asarray(k_frac, dtype=np.float64)
    if q.shape != (3,) or not np.isfinite(q).all():
        raise ValueError("k_frac must be a finite 3-vector.")

    orbs = params.orbitals
    n_orb = len(orbs)
    n_spin = 2 if spin else 1
    d = n_orb * n_spin
    spin_eye = np.eye(n_spin, dtype=np.complex128)
    H = np.zeros((4 * d, 4 * d), dtype=np.complex128)

    H_c = atomic_onsite_soc_block(
        params.onsite[params.cation],
        params.soc_shell_map(params.cation),
        orbs,
        spin=spin,
        atomic_soc=atomic_soc,
        element_label=params.cation,
    )
    H_a = atomic_onsite_soc_block(
        params.onsite[params.anion],
        params.soc_shell_map(params.anion),
        orbs,
        spin=spin,
        atomic_soc=atomic_soc,
        element_label=params.anion,
    )
    H[0:d, 0:d] = H_c
    for s_idx in (1, 2, 3):
        H[s_idx * d : (s_idx + 1) * d, s_idx * d : (s_idx + 1) * d] = H_a

    ch_map = params.sk_ac
    for s_idx, axis in enumerate(_PEROVSKITE_AXES, start=1):
        H_ac = np.zeros((n_orb, n_orb), dtype=np.complex128)
        for sgn in (-1.0, +1.0):
            u = sgn * axis  # directed anion -> cation unit vector
            phase = _clean_bloch_phase(q, 0.5 * u)
            H_ac += phase * _rs_orbital_block_from_channels(orbs, ch_map, u, reverse=False)
        blk_ac = np.kron(H_ac, spin_eye)
        H[s_idx * d : (s_idx + 1) * d, 0:d] = blk_ac
        H[0:d, s_idx * d : (s_idx + 1) * d] = blk_ac.conj().T

    return H


# Verbatim Verified Nestoklon et al., Nano Lett. 23, 8218 (2023) [arXiv:2305.10586]
# SI Table S1 (modifying Kirstein & Nestoklon, Nat. Commun. 13, 3062, 2022, SI Table S1)
CSPBBR3_NESTOKLON_2023_SP3D5S_STAR = PerovskiteSKParams(
    name="CsPbBr3_nestoklon2023_sp3d5s_star",
    material="CsPbBr3",
    lattice_type="perovskite_pm3m",
    basis="sp3d5s_star",
    orbitals=SP3D5S_STAR_ORBITALS,
    a0_A=5.865,
    a_site="Cs",
    cation="Pb",
    anion="Br",
    onsite={
        "Pb": _sp3d5s_star_onsite(-4.9645, 5.3900, 22.0026, 15.9568),
        "Br": _sp3d5s_star_onsite(-13.3903, -2.5653, 19.7944, 12.9468),
    },
    soc={
        "Pb": 2.0 * 0.5469,
        "Br": 2.0 * 0.0944,
    },
    nn_sk={
        ("Br", "Pb"): {
            "s_s_sigma": 0.0,
            "s*_s*_sigma": 0.0,
            "s*_s_sigma": 0.0,
            "s_s*_sigma": 0.0,
            "s_p_sigma": 0.0,
            "p_s_sigma": 1.0288,
            "s*_p_sigma": 2.5482,
            "p_s*_sigma": 0.0,
            "s_d_sigma": 0.0,
            "d_s_sigma": -0.7094,
            "s*_d_sigma": 0.0,
            "d_s*_sigma": 0.0,
            "p_p_sigma": -2.6100,
            "p_p_pi": 0.0500,
            "p_d_sigma": 2.9000,
            "d_p_sigma": 0.0,
            "p_d_pi": 0.0,
            "d_p_pi": -0.7768,
            "d_d_sigma": -1.1429,
            "d_d_pi": 2.0000,
            "d_d_delta": -1.4000,
        },
    },
    n_occ_per_cell=26,
    doi="10.1021/acs.nanolett.3c02349",
    source=(
        "Nestoklon et al., Nano Lett. 23, 8218 (2023), SI Table S1 modifying "
        "Kirstein, Nestoklon et al., Nat. Commun. 13, 3062 (2022), SI Table S1 (arXiv:2305.10586)"
    ),
    provenance_status="primary_published_verbatim",
    eg_eV=2.3517,
    delta_so_eV=1.4357,
    m_e_ref=0.2183,
    m_h_ref=0.1912,
    notes=(
        "Verbatim cubic Pm-3m 4-site BX3 sp3d5s*+SOC CsPbBr3 card (expt/g-factor calibrated).",
        "Exact R=(0.5,0.5,0.5) diagonalization: Eg(R)=2.35167 eV, Delta_SO(R)=1.43573 eV, me*=0.21828, mh*=0.19118.",
        "Finite {100} nanocubes in vacuum exhibit zero mid-gap surface states without passivation.",
    ),
)

CSPBI3_NESTOKLON_2023_SP3D5S_STAR = PerovskiteSKParams(
    name="CsPbI3_nestoklon2023_sp3d5s_star",
    material="CsPbI3",
    lattice_type="perovskite_pm3m",
    basis="sp3d5s_star",
    orbitals=SP3D5S_STAR_ORBITALS,
    a0_A=6.238,
    a_site="Cs",
    cation="Pb",
    anion="I",
    onsite={
        "Pb": _sp3d5s_star_onsite(-5.7767, 4.8100, 22.0026, 13.9357),
        "I": _sp3d5s_star_onsite(-13.3903, -2.3350, 19.6780, 10.8491),
    },
    soc={
        "Pb": 2.0 * 0.4892,
        "I": 2.0 * 0.3250,
    },
    nn_sk={
        ("I", "Pb"): {
            "s_s_sigma": 0.0,
            "s*_s*_sigma": 0.0,
            "s*_s_sigma": 0.0,
            "s_s*_sigma": 0.0,
            "s_p_sigma": 0.0,
            "p_s_sigma": 1.0421,
            "s*_p_sigma": 2.7092,
            "p_s*_sigma": 0.0,
            "s_d_sigma": 0.0,
            "d_s_sigma": 0.3749,
            "s*_d_sigma": 0.0,
            "d_s*_sigma": 0.0,
            "p_p_sigma": -2.4700,
            "p_p_pi": 0.0000,
            "p_d_sigma": 2.6200,
            "d_p_sigma": 0.0,
            "p_d_pi": 0.0,
            "d_p_pi": -0.7960,
            "d_d_sigma": -1.1231,
            "d_d_pi": 2.0000,
            "d_d_delta": -1.4000,
        },
    },
    n_occ_per_cell=26,
    doi="10.1021/acs.nanolett.3c02349",
    source=(
        "Nestoklon et al., Nano Lett. 23, 8218 (2023), SI Table S1 modifying "
        "Kirstein, Nestoklon et al., Nat. Commun. 13, 3062 (2022), SI Table S1 (arXiv:2305.10586)"
    ),
    provenance_status="primary_published_verbatim",
    eg_eV=1.6516,
    delta_so_eV=1.2581,
    m_e_ref=0.1677,
    m_h_ref=0.1447,
    notes=(
        "Verbatim cubic Pm-3m 4-site BX3 sp3d5s*+SOC CsPbI3 card (expt/g-factor calibrated).",
        "Exact R=(0.5,0.5,0.5) diagonalization: Eg(R)=1.65156 eV, Delta_SO(R)=1.25807 eV, me*=0.16771, mh*=0.14470.",
        "Finite {100} nanocubes in vacuum exhibit zero mid-gap surface states without passivation.",
    ),
)

CSPBCL3_NESTOKLON_2023_SP3D5S_STAR = PerovskiteSKParams(
    name="CsPbCl3_nestoklon2023_sp3d5s_star",
    material="CsPbCl3",
    lattice_type="perovskite_pm3m",
    basis="sp3d5s_star",
    orbitals=SP3D5S_STAR_ORBITALS,
    a0_A=5.610,
    a_site="Cs",
    cation="Pb",
    anion="Cl",
    onsite={
        "Pb": _sp3d5s_star_onsite(-4.5816, 6.4600, 22.0026, 15.9638),
        "Cl": _sp3d5s_star_onsite(-13.3903, -3.4496, 8.6310, 14.1585),
    },
    soc={
        "Pb": 2.0 * 0.7071,
        "Cl": 2.0 * 0.2290,
    },
    nn_sk={
        ("Cl", "Pb"): {
            "s_s_sigma": 0.0,
            "s*_s*_sigma": 0.0,
            "s*_s_sigma": 0.0,
            "s_s*_sigma": 0.0,
            "s_p_sigma": 0.0,
            "p_s_sigma": 1.1429,
            "s*_p_sigma": 1.3349,
            "p_s*_sigma": 0.0,
            "s_d_sigma": 0.0,
            "d_s_sigma": 0.7972,
            "s*_d_sigma": 0.0,
            "d_s*_sigma": 0.0,
            "p_p_sigma": -2.7900,
            "p_p_pi": 0.2000,
            "p_d_sigma": 3.5100,
            "d_p_sigma": 0.0,
            "p_d_pi": 0.0,
            "d_p_pi": -0.9618,
            "d_d_sigma": -1.1768,
            "d_d_pi": 2.0000,
            "d_d_delta": -1.4000,
        },
    },
    n_occ_per_cell=26,
    doi="10.1021/acs.nanolett.3c02349",
    source=(
        "Nestoklon et al., Nano Lett. 23, 8218 (2023), SI Table S1 modifying "
        "Kirstein, Nestoklon et al., Nat. Commun. 13, 3062 (2022), SI Table S1 (arXiv:2305.10586)"
    ),
    provenance_status="primary_published_verbatim",
    eg_eV=3.0906,
    delta_so_eV=1.5255,
    m_e_ref=0.3143,
    m_h_ref=0.2495,
    notes=(
        "Verbatim cubic Pm-3m 4-site BX3 sp3d5s*+SOC CsPbCl3 card (expt/g-factor calibrated).",
        "Exact R=(0.5,0.5,0.5) diagonalization: Eg(R)=3.09056 eV, Delta_SO(R)=1.52555 eV, me*=0.31431, mh*=0.24947.",
        "Finite {100} nanocubes in vacuum exhibit zero mid-gap surface states without passivation.",
    ),
)


# ---------------------------------------------------------------------------
# Material Registries & Lookup Helpers
# ---------------------------------------------------------------------------

ZINCBLENDE_MATERIAL_CARDS: Dict[str, ZincblendeSKParams] = {
    "HgTe": HGTE_HALASZ_2012_SP3S_STAR,
    "CdTe": CDTE_HALASZ_2012_SP3S_STAR,
    "HgSe": HGSE_SAPRA_2002_SP3D5,
    "CdSe": CDSE_MALKOC_2025_SP3S_STAR,
    "ZnSe": ZNSE_BERTHO_NESTOKLON_2004_SP3S_STAR,
    "ZnS": ZNS_MALKOC_2025_SP3S_STAR,
    "InAs": INAS_KLIMECK_NESTOKLON_2004_SP3S_STAR,
    "GaAs": GAAS_USMAN_2011_SP3S_STAR,
}

ZINCBLENDE_VARIANT_CARDS: Dict[str, ZincblendeSKParams] = {
    "HgTe_sp3d5s_star": HGTE_ALLAN_DELERUE_2012_SP3D5S_STAR,
    "CdTe_sp3d5s_star": CDTE_KALESAKI_2013_SP3D5S_STAR,
    "CdSe_sp3d5s_star": CDSE_BENCHAMEKH_2014_SP3D5S_STAR,
    "CdSe_sapra2002": CDSE_SAPRA_2002_SP3D5,
    "GaAs_sp3d5s_star": GAAS_TAN_2012_SP3D5S_STAR,
}

ROCKSALT_MATERIAL_CARDS: Dict[str, RocksaltSKParams] = {
    "PbS": PBS_PODDUBNY_2012_SP3D5S_STAR,
    "PbSe": PBSE_PODDUBNY_2012_SP3D5S_STAR,
    "PbTe": PBTE_BUCZKO_2012_SP3,
}

PEROVSKITE_CARDS: Dict[str, PerovskiteSKParams] = {
    "CsPbBr3": CSPBBR3_NESTOKLON_2023_SP3D5S_STAR,
    "CsPbI3": CSPBI3_NESTOKLON_2023_SP3D5S_STAR,
    "CsPbCl3": CSPBCL3_NESTOKLON_2023_SP3D5S_STAR,
}

PEROVSKITE_MATERIAL_CARDS: Dict[str, PerovskiteSKParams] = PEROVSKITE_CARDS

ALL_MATERIAL_CARDS: Dict[str, Union[ZincblendeSKParams, RocksaltSKParams, PerovskiteSKParams]] = {
    **ZINCBLENDE_MATERIAL_CARDS,
    **ZINCBLENDE_VARIANT_CARDS,
    **ROCKSALT_MATERIAL_CARDS,
    **PEROVSKITE_CARDS,
}

_CASEFOLD_REGISTRY: Dict[str, str] = {k.lower(): k for k in ALL_MATERIAL_CARDS}

# Published default unstrained valence-band offsets VBO = E_v(shell) - E_v(core) in eV
DEFAULT_ZB_VBO_EV: Dict[Tuple[str, str], float] = {
    ("HgTe", "CdTe"): -0.57,     # Novik et al., PRB 72, 035321 (2005)
    ("HgSe", "CdSe"): -0.50,     # Wei & Zunger, APL 72, 2011 (1998)
    ("CdSe", "ZnS"): -0.60,      # Wei & Zunger, APL 72, 2011 (1998)
    ("CdSe", "ZnSe"): -0.10,     # Wei & Zunger, APL 72, 2011 (1998)
    ("ZnSe", "ZnS"): -0.50,      # Wei & Zunger, APL 72, 2011 (1998)
    ("InAs", "GaAs"): -0.21,     # Vurgaftman et al., JAP 89, 5815 (2001)
}


def list_material_cards(*, lattice_type: Optional[str] = None, include_variants: bool = False) -> Tuple[str, ...]:
    """Return sorted material card names (filtered by ``'zincblende'``, ``'rocksalt'``, or ``'perovskite_pm3m'``)."""
    if lattice_type is None:
        pool = (
            ALL_MATERIAL_CARDS
            if include_variants
            else {**ZINCBLENDE_MATERIAL_CARDS, **ROCKSALT_MATERIAL_CARDS, **PEROVSKITE_CARDS}
        )
        return tuple(sorted(pool.keys()))
    lt = str(lattice_type).strip().lower()
    if lt == "zincblende":
        pool_zb = {**ZINCBLENDE_MATERIAL_CARDS, **ZINCBLENDE_VARIANT_CARDS} if include_variants else ZINCBLENDE_MATERIAL_CARDS
        return tuple(sorted(pool_zb.keys()))
    if lt == "rocksalt":
        return tuple(sorted(ROCKSALT_MATERIAL_CARDS.keys()))
    if lt in ("perovskite_pm3m", "perovskite", "pm3m"):
        return tuple(sorted(PEROVSKITE_CARDS.keys()))
    raise ValueError(
        f"Unknown lattice_type '{lattice_type}'. Use 'zincblende', 'rocksalt', 'perovskite_pm3m', or None."
    )


def get_material_card(name: str) -> Union[ZincblendeSKParams, RocksaltSKParams, PerovskiteSKParams]:
    """Look up a built-in Zincblende, Rocksalt, or Perovskite SK parameter card by name (case-insensitive)."""
    if name in ALL_MATERIAL_CARDS:
        return ALL_MATERIAL_CARDS[name]
    key = _CASEFOLD_REGISTRY.get(str(name).strip().lower())
    if key is not None:
        return ALL_MATERIAL_CARDS[key]
    raise KeyError(
        f"Unknown material card '{name}'. Available: {', '.join(list_material_cards(include_variants=True))}."
    )


def get_zb_card(name: str, *, basis: Optional[str] = None) -> ZincblendeSKParams:
    """Look up a Zincblende SK card by name, optionally selecting a specific orbital basis."""
    if basis is not None:
        b_norm = basis.strip().lower().replace("*", "_star")
        variant_key = f"{name}_{b_norm}"
        if variant_key.lower() in _CASEFOLD_REGISTRY:
            card = get_material_card(variant_key)
            if isinstance(card, ZincblendeSKParams):
                return card
    card = get_material_card(name)
    if not isinstance(card, ZincblendeSKParams):
        raise ValueError(f"Material '{name}' is '{card.lattice_type}', not zincblende.")
    if basis is not None and card.basis != basis:
        raise ValueError(
            f"Zincblende card '{name}' has basis '{card.basis}', requested '{basis}'."
        )
    return card


def get_rocksalt_card(name: str) -> RocksaltSKParams:
    """Look up a Rocksalt SK card by name (``PbS``, ``PbSe``, ``PbTe``)."""
    card = get_material_card(name)
    if not isinstance(card, RocksaltSKParams):
        raise ValueError(f"Material '{name}' is '{card.lattice_type}', not rocksalt.")
    return card


def get_perovskite_card(name: str) -> PerovskiteSKParams:
    """Look up a Cubic Pm-3m Halide Perovskite SK card by name (``CsPbBr3``, ``CsPbI3``, ``CsPbCl3``)."""
    card = get_material_card(name)
    if not isinstance(card, PerovskiteSKParams):
        raise ValueError(f"Material '{name}' is '{card.lattice_type}', not perovskite_pm3m.")
    return card


# ---------------------------------------------------------------------------
# Zincblende Heterostructure Builder
# ---------------------------------------------------------------------------

def _resolve_het_pair(
    core: Union[str, ZincblendeSKParams],
    shell: Union[str, ZincblendeSKParams],
    basis: Optional[str] = None,
) -> Tuple[ZincblendeSKParams, ZincblendeSKParams, str, str]:
    """Resolve compatible (same-orbital-basis) core & shell ``ZincblendeSKParams`` cards."""
    if isinstance(core, ZincblendeSKParams):
        c_card = core
        c_name = core.cations[0] + core.anion
    else:
        c_name = str(core)
        c_card = get_zb_card(c_name, basis=basis)

    if isinstance(shell, ZincblendeSKParams):
        s_card = shell
        s_name = shell.cations[0] + shell.anion
    else:
        s_name = str(shell)
        # Automatically pick a basis-compatible variant if default shell basis differs (e.g. HgSe/CdSe -> sp3d5)
        if basis is not None:
            s_card = get_zb_card(s_name, basis=basis)
        else:
            cand = get_zb_card(s_name)
            if cand.orbitals == c_card.orbitals:
                s_card = cand
            else:
                matched = None
                for k, v in ALL_MATERIAL_CARDS.items():
                    if (
                        isinstance(v, ZincblendeSKParams)
                        and k.lower().startswith(s_name.lower())
                        and v.orbitals == c_card.orbitals
                    ):
                        matched = v
                        break
                if matched is None:
                    raise ValueError(
                        f"Incompatible orbital bases for heterostructure {c_name} ({c_card.orbitals}) / "
                        f"{s_name} ({cand.orbitals}). Specify compatible cards or basis."
                    )
                s_card = matched

    if c_card.orbitals != s_card.orbitals:
        raise ValueError(
            f"Core card '{c_card.name}' orbitals {c_card.orbitals} != "
            f"shell card '{s_card.name}' orbitals {s_card.orbitals}."
        )
    return c_card, s_card, c_name, s_name


def make_zb_heterostructure(
    core: Union[str, ZincblendeSKParams],
    shell: Union[str, ZincblendeSKParams],
    *,
    vbo_eV: Optional[float] = None,
    basis: Optional[str] = None,
    align_core_vbm_to_zero: bool = True,
) -> ZincblendeSKParams:
    """Build a combined zincblende core/shell ``ZincblendeSKParams`` card with exact VBO alignment.

    Parameters
    ----------
    core, shell:
        Material names (e.g. ``"HgTe"``, ``"CdTe"``, ``"HgSe"``, ``"CdSe"``,
        ``"ZnS"``, ``"ZnSe"``, ``"InAs"``, ``"GaAs"``) or ``ZincblendeSKParams`` cards.
    vbo_eV:
        Signed valence-band offset ``E_v(shell) - E_v(core)`` in eV (negative for
        Type-I confinement where the shell VBM lies below the core VBM, e.g.
        ``-0.57`` for ``HgTe/CdTe``, ``-0.60`` for ``CdSe/ZnS``, ``-0.21`` for
        ``InAs/GaAs``). If ``None``, looks up :data:`DEFAULT_ZB_VBO_EV`.
    basis:
        Optional orbital basis override (e.g. ``"sp3d5s*"`` for ``HgTe/CdTe``).
    align_core_vbm_to_zero:
        If True (default), shifts both core and shell onsite energies rigidly so
        ``E_v(core) = 0.0 eV`` and ``E_v(shell) = vbo_eV``.
    """
    c_card, s_card, c_name, s_name = _resolve_het_pair(core, shell, basis=basis)
    c_cat = c_card.cations[0]
    s_cat = s_card.cations[0]
    c_an = c_card.anion
    s_an = s_card.anion

    if c_cat == s_cat and c_an == s_an:
        raise ValueError(f"Core and shell refer to the same compound ({c_cat}{c_an}).")

    if vbo_eV is None:
        vbo = DEFAULT_ZB_VBO_EV.get((f"{c_cat}{c_an}", f"{s_cat}{s_an}"))
        if vbo is None:
            vbo = DEFAULT_ZB_VBO_EV.get((c_name, s_name))
        if vbo is None:
            raise ValueError(
                f"No default VBO registered for {c_cat}{c_an}/{s_cat}{s_an}. Pass vbo_eV explicitly."
            )
    else:
        vbo = _require_finite(vbo_eV, "vbo_eV")

    ev_core = float(bulk_gamma_diagnostics(c_card, c_cat)["e_gamma8_eV"])
    ev_shell = float(bulk_gamma_diagnostics(s_card, s_cat)["e_gamma8_eV"])

    shift_core = -ev_core if align_core_vbm_to_zero else 0.0
    ev_core_aligned = ev_core + shift_core
    shift_shell = (ev_core_aligned + vbo) - ev_shell

    def _shifted(tbl: Mapping[str, float], delta: float) -> Dict[str, float]:
        return {o: float(val) + delta for o, val in tbl.items()}

    core_an_ons = _shifted(c_card.onsite[c_an], shift_core)
    core_cat_ons = _shifted(c_card.onsite[c_cat], shift_core)
    shell_an_ons = _shifted(s_card.onsite[s_an], shift_shell)
    shell_cat_ons = _shifted(s_card.onsite[s_cat], shift_shell)

    orbs = c_card.orbitals
    req_channels = _required_sk_channels_for_orbitals(orbs)

    # Common-anion vs no-common-atom assembly
    if c_an == s_an:
        anions_field: Optional[Tuple[str, ...]] = None
        onsite: Dict[str, Dict[str, float]] = {
            c_an: deepcopy(core_an_ons),
            c_cat: core_cat_ons,
            s_cat: shell_cat_ons,
        }
        soc: Dict[str, Dict[str, float]] = {
            c_an: deepcopy(c_card.soc[c_an]),
            c_cat: deepcopy(c_card.soc[c_cat]),
            s_cat: deepcopy(s_card.soc[s_cat]),
        }
        an_ons_diff = max(abs(core_an_ons[o] - shell_an_ons[o]) for o in orbs)
        an_soc_diff = max(
            abs(float(c_card.soc[c_an][sh]) - float(s_card.soc[s_an][sh]))
            for sh in c_card.soc[c_an]
        )
        anion_onsite_by_cat = (
            {c_cat: core_an_ons, s_cat: shell_an_ons} if an_ons_diff > 1e-12 else None
        )
        anion_soc_by_cat = (
            {c_cat: deepcopy(c_card.soc[c_an]), s_cat: deepcopy(s_card.soc[s_an])}
            if an_soc_diff > 1e-12
            else None
        )
        pair_sk = None
        pair_a0 = None
        sk = {c_cat: deepcopy(c_card.sk[c_cat]), s_cat: deepcopy(s_card.sk[s_cat])}
        a0_map = {c_cat: float(c_card.a0_A[c_cat]), s_cat: float(s_card.a0_A[s_cat])}
    else:
        # No-common-atom heterostructure (e.g. CdSe/ZnS)
        anions_field = (c_an, s_an)
        onsite = {
            c_an: core_an_ons,
            s_an: shell_an_ons,
            c_cat: core_cat_ons,
            s_cat: shell_cat_ons,
        }
        soc = {
            c_an: deepcopy(c_card.soc[c_an]),
            s_an: deepcopy(s_card.soc[s_an]),
            c_cat: deepcopy(c_card.soc[c_cat]),
            s_cat: deepcopy(s_card.soc[s_cat]),
        }
        anion_onsite_by_cat = None
        anion_soc_by_cat = None

        # Populate exact published interface cross-pair SK tables when available (e.g. Malkoç 2025 CdSe/ZnS),
        # otherwise use arithmetic mean of constituent SK tables for the interface bond.
        cross_1 = (c_an, s_cat)
        cross_2 = (s_an, c_cat)
        c_sk_tbl = deepcopy(c_card.sk[c_cat])
        s_sk_tbl = deepcopy(s_card.sk[s_cat])
        if c_card.basis == "sp3s*" and cross_1 in _MALKOC_2025_CROSS_SK and cross_2 in _MALKOC_2025_CROSS_SK:
            cross_1_sk = deepcopy(_MALKOC_2025_CROSS_SK[cross_1])
            cross_2_sk = deepcopy(_MALKOC_2025_CROSS_SK[cross_2])
            a0_cross_1 = _MALKOC_2025_CROSS_A0_A[cross_1]
            a0_cross_2 = _MALKOC_2025_CROSS_A0_A[cross_2]
        else:
            avg_cross = {ch: 0.5 * (c_sk_tbl[ch] + s_sk_tbl[ch]) for ch in req_channels}
            cross_1_sk = dict(avg_cross)
            cross_2_sk = dict(avg_cross)
            a0_cross_1 = 0.5 * (float(c_card.a0_A[c_cat]) + float(s_card.a0_A[s_cat]))
            a0_cross_2 = a0_cross_1

        pair_sk = {
            (c_an, c_cat): c_sk_tbl,
            (s_an, s_cat): s_sk_tbl,
            cross_1: cross_1_sk,
            cross_2: cross_2_sk,
        }
        pair_a0 = {
            (c_an, c_cat): float(c_card.a0_A[c_cat]),
            (s_an, s_cat): float(s_card.a0_A[s_cat]),
            cross_1: float(a0_cross_1),
            cross_2: float(a0_cross_2),
        }
        sk = {c_cat: c_sk_tbl, s_cat: s_sk_tbl}
        a0_map = {c_cat: float(c_card.a0_A[c_cat]), s_cat: float(s_card.a0_A[s_cat])}

    # Merge optional Harrison eta if both constituent cards specify it
    harrison_eta = None
    if c_card.harrison_eta is not None and s_card.harrison_eta is not None:
        harrison_eta = {
            c_cat: deepcopy(c_card.harrison_eta[c_cat]),
            s_cat: deepcopy(s_card.harrison_eta[s_cat]),
        }

    cutoff = max(float(c_card.cutoff_A), float(s_card.cutoff_A))
    dois = tuple(dict.fromkeys(d for d in (c_card.doi, s_card.doi) if d))
    return ZincblendeSKParams(
        name=f"{c_cat}{c_an}_{s_cat}{s_an}_{c_card.basis.replace('*', '_star')}",
        basis=c_card.basis,
        orbitals=orbs,
        anion=c_an,
        cations=(c_cat, s_cat) if c_cat != s_cat else (c_cat,),
        a0_A=a0_map,
        onsite=onsite,
        soc=soc,
        sk=sk,
        cutoff_A=cutoff,
        harrison_eta=harrison_eta,
        source=f"Heterostructure {c_cat}{c_an}/{s_cat}{s_an} (VBO = {vbo:+.4f} eV) from {c_card.name} + {s_card.name}",
        doi="; ".join(dois),
        provenance_status="primary_published_heterostructure",
        notes=(
            f"Aligned valence band offset E_v({s_cat}{s_an}) - E_v({c_cat}{c_an}) = {vbo:+.6f} eV.",
            f"Core VBM aligned to {ev_core_aligned:+.6f} eV; shell VBM at {ev_core_aligned + vbo:+.6f} eV.",
        ),
        anions=anions_field,
        pair_sk=pair_sk,
        pair_a0_A=pair_a0,
        anion_onsite_by_cation=anion_onsite_by_cat,
        anion_soc_by_cation=anion_soc_by_cat,
    )


# ---------------------------------------------------------------------------
# Exact Bulk Band-Structure Verifier (Gamma, X, L)
# ---------------------------------------------------------------------------

def _check_hermitian_kramers(H: np.ndarray) -> Tuple[float, float, float, float, np.ndarray, np.ndarray]:
    """Return ``(herm_err, trs_err, kramers_abs_err, kramers_norm_err, evals, evecs)`` for a spinful bulk H(q)."""
    herm_err = float(np.max(np.abs(H - H.conj().T)))
    n_orbs_total = H.shape[0] // 2
    U_tr = np.kron(np.eye(n_orbs_total, dtype=np.complex128), -1j * PAULI_MATRICES[1])
    trs_err = float(np.max(np.abs(U_tr @ H.conj() @ U_tr.conj().T - H)))
    evals, evecs = np.linalg.eigh(H)
    doublet_diffs = np.abs(evals[1::2] - evals[0::2])
    kramers_abs_err = float(np.max(doublet_diffs))
    spec_scale = max(1.0, float(np.max(np.abs(evals))))
    kramers_norm_err = kramers_abs_err / spec_scale
    return herm_err, trs_err, kramers_abs_err, kramers_norm_err, evals, evecs


def verify_bulk_bands(
    card: Union[ZincblendeSKParams, RocksaltSKParams, PerovskiteSKParams, str],
    *,
    cation: Optional[str] = None,
    anion: Optional[str] = None,
    hermitian_tol: float = 1e-15,
    kramers_tol: float = 1e-14,
) -> Dict[str, Any]:
    """Exact bulk band-structure verifier at high-symmetry Brillouin-zone points.

    Diagonalizes the bulk primitive Hamiltonian at Gamma, X, and L (for
    Zincblende and Rocksalt) or Gamma, X, M, and R (for cubic ``Pm-3m``
    Perovskite), verifying:
    - Exact Hermiticity (``max|H - H^H| < hermitian_tol``)
    - Exact time-reversal symmetry (``||Theta H Theta^-1 - H||_max < kramers_tol``)
      and normalized Kramers doublet splitting (``max|E_{2m+1}-E_{2m}| / max(1, ||H||_2) < kramers_tol``)
    - Exact fundamental gap ``Eg`` and spin-orbit splitting ``Delta_SO``
    - Direct band-edge location (``Gamma`` for Zincblende, ``L`` for Rocksalt, ``R`` for Perovskite)
    - Valence / conduction orbital ordering and explicit ``has_soc`` flag
    """
    obj = get_material_card(card) if isinstance(card, str) else card
    q_points = {
        "Gamma": (0.0, 0.0, 0.0),
        "X": (1.0, 0.0, 0.0),
        "L": (0.5, 0.5, 0.5),
    }

    if isinstance(obj, ZincblendeSKParams):
        cat = obj.cations[0] if cation is None else str(cation)
        an = obj.anion if anion is None else str(anion)
        diag_g = bulk_gamma_diagnostics(obj, cat, anion=an)
        e_g6 = float(diag_g["e_gamma6_eV"])
        e_g8 = float(diag_g["e_gamma8_eV"])
        e_g7 = float(diag_g["e_gamma7_eV"])
        eg_gamma = float(diag_g["eg_eV"])
        delta_so = float(diag_g["delta_so_eV"])
        inverted = bool(diag_g["inverted"])

        # Determine exact number of occupied valence spin-orbitals per primitive cell:
        # 8 for sp3 / sp3s* / sp3d5s* (shallow/empty d), 18 for sp3d5 with occupied cation d-shell below VBM.
        H_g = bulk_primitive_hamiltonian(obj, cat, q_points["Gamma"], anion=an, spin=True, atomic_soc=True)
        evals_g = np.linalg.eigvalsh(H_g)
        if inverted:
            n_below_g8 = int(np.count_nonzero(evals_g < e_g8 - 1e-4))
            deg_g8 = int(np.count_nonzero(np.abs(evals_g - e_g8) <= 1e-4))
            n_occ = n_below_g8 + (deg_g8 - 2)
        else:
            n_occ = int(np.count_nonzero(evals_g <= e_g8 + 1e-4))

        point_metrics: Dict[str, Dict[str, float]] = {}
        max_herm = 0.0
        max_trs = 0.0
        max_kramers_abs = 0.0
        max_kramers_norm = 0.0
        for label, q in q_points.items():
            H_q = bulk_primitive_hamiltonian(obj, cat, q, anion=an, spin=True, atomic_soc=True)
            h_err, trs_err, kr_abs, kr_norm, ev, _ = _check_hermitian_kramers(H_q)
            max_herm = max(max_herm, h_err)
            max_trs = max(max_trs, trs_err)
            max_kramers_abs = max(max_kramers_abs, kr_abs)
            max_kramers_norm = max(max_kramers_norm, kr_norm)
            if label == "Gamma":
                vbm = e_g8
                cbm = e_g6
                gap = eg_gamma
            else:
                vbm = float(ev[n_occ - 1])
                cbm = float(ev[n_occ])
                gap = cbm - vbm
            point_metrics[label] = {
                "vbm_eV": vbm,
                "cbm_eV": cbm,
                "gap_eV": gap,
                "hermitian_err_eV": h_err,
                "trs_err_eV": trs_err,
                "kramers_abs_err_eV": kr_abs,
                "kramers_err_eV": kr_norm,
            }

        best_loc = min(point_metrics, key=lambda k: point_metrics[k]["gap_eV"])
        ordering = "inverted (Gamma_6 < Gamma_8)" if inverted else "normal (Gamma_8 < Gamma_6)"
        passed = bool(
            max_herm < hermitian_tol
            and max_trs < kramers_tol
            and max_kramers_norm < kramers_tol
            and best_loc == "Gamma"
        )
        return {
            "name": obj.name,
            "compound": f"{cat}{an}",
            "lattice_type": "zincblende",
            "basis": obj.basis,
            "doi": obj.doi,
            "has_soc": bool(obj.has_soc),
            "eg_eV": eg_gamma,
            "reference_eg_eV": obj.reference_eg_eV,
            "delta_so_eV": delta_so,
            "reference_delta_so_eV": obj.reference_delta_so_eV,
            "e_gamma6_eV": e_g6,
            "e_gamma8_eV": e_g8,
            "e_gamma7_eV": e_g7,
            "inverted": inverted,
            "band_edge_location": best_loc,
            "valence_conduction_ordering": ordering,
            "n_occupied": n_occ,
            "hermitian_err_eV": max_herm,
            "trs_err_eV": max_trs,
            "kramers_abs_err_eV": max_kramers_abs,
            "kramers_err_eV": max_kramers_norm,
            "points": point_metrics,
            "passed": passed,
        }

    if isinstance(obj, RocksaltSKParams):
        cat = obj.cations[0] if cation is None else str(cation)
        n_occ = 10  # Pb (6s^2 6p^2 = 4) + chalcogen (ns^2 np^4 = 6) = 10 occupied spin-orbitals / primitive cell
        orbs = obj.orbitals
        d_atom = 2 * len(orbs)
        an_p_dofs = [2 * orbs.index(o) + s for o in P_SHELL if o in orbs for s in (0, 1)]
        cat_p_dofs = [d_atom + 2 * orbs.index(o) + s for o in P_SHELL if o in orbs for s in (0, 1)]
        all_p_dofs = an_p_dofs + cat_p_dofs

        point_metrics = {}
        max_herm = 0.0
        max_trs = 0.0
        max_kramers_abs = 0.0
        max_kramers_norm = 0.0
        delta_so_v_gamma = float("nan")
        delta_so_c_gamma = float("nan")
        vbm_L_cat_p_weight = 0.0
        cbm_L_cat_p_weight = 0.0

        for label, q in q_points.items():
            H_q = bulk_rocksalt_hamiltonian(obj, q, cation=cat, spin=True, atomic_soc=True)
            h_err, trs_err, kr_abs, kr_norm, ev, evec = _check_hermitian_kramers(H_q)
            max_herm = max(max_herm, h_err)
            max_trs = max(max_trs, trs_err)
            max_kramers_abs = max(max_kramers_abs, kr_abs)
            max_kramers_norm = max(max_kramers_norm, kr_norm)
            vbm = float(ev[n_occ - 1])
            cbm = float(ev[n_occ])
            point_metrics[label] = {
                "vbm_eV": vbm,
                "cbm_eV": cbm,
                "gap_eV": cbm - vbm,
                "hermitian_err_eV": h_err,
                "trs_err_eV": trs_err,
                "kramers_abs_err_eV": kr_abs,
                "kramers_err_eV": kr_norm,
            }
            if label == "Gamma":
                # Identify occupied valence p-manifold Gamma_8^- (4-fold) vs Gamma_6^- (2-fold)
                # and unoccupied conduction p-manifold Gamma_8^+ (4-fold) vs Gamma_6^+ (2-fold).
                groups_g: List[Tuple[float, int, float]] = []
                idx = 0
                while idx < len(ev):
                    j = idx + 1
                    while j < len(ev) and abs(ev[j] - ev[idx]) < 1e-4:
                        j += 1
                    V = evec[:, idx:j]
                    deg = j - idx
                    w_p = float(np.sum(np.abs(V[all_p_dofs, :]) ** 2)) / deg
                    groups_g.append((float(np.mean(ev[idx:j])), deg, w_p))
                    idx = j

                v_g8 = [g[0] for g in groups_g if g[1] == 4 and g[2] > 0.5 and g[0] <= vbm + 1e-4]
                v_g6 = [g[0] for g in groups_g if g[1] == 2 and g[2] > 0.5 and g[0] <= vbm + 1e-4]
                if v_g8 and v_g6:
                    delta_so_v_gamma = abs(max(v_g8) - max(v_g6))
                c_g8 = [g[0] for g in groups_g if g[1] == 4 and g[2] > 0.5 and g[0] >= cbm - 1e-4]
                c_g6 = [g[0] for g in groups_g if g[1] == 2 and g[2] > 0.5 and g[0] >= cbm - 1e-4]
                if c_g8 and c_g6:
                    delta_so_c_gamma = abs(min(c_g8) - min(c_g6))
            elif label == "L":
                V_vbm = evec[:, n_occ - 2:n_occ]
                V_cbm = evec[:, n_occ:n_occ + 2]
                vbm_L_cat_p_weight = float(np.sum(np.abs(V_vbm[cat_p_dofs, :]) ** 2)) / 2.0
                cbm_L_cat_p_weight = float(np.sum(np.abs(V_cbm[cat_p_dofs, :]) ** 2)) / 2.0

        best_loc = min(point_metrics, key=lambda k: point_metrics[k]["gap_eV"])
        eg_L = point_metrics["L"]["gap_eV"]
        inverted_L = bool(vbm_L_cat_p_weight > cbm_L_cat_p_weight)
        ordering = (
            "inverted_rocksalt (L6- < L6+)"
            if inverted_L
            else "normal_rocksalt (L6+ < L6-)"
        )
        passed = bool(
            max_herm < hermitian_tol
            and max_trs < kramers_tol
            and max_kramers_norm < kramers_tol
            and best_loc == "L"
            and eg_L > 0.0
            and not inverted_L
        )
        return {
            "name": obj.name,
            "compound": f"{cat}{obj.anion}",
            "lattice_type": "rocksalt",
            "basis": obj.basis,
            "doi": obj.provenance_doi,
            "has_soc": bool(obj.has_soc),
            "eg_eV": eg_L,
            "reference_eg_eV": obj.reference_eg_eV,
            "delta_so_eV": delta_so_v_gamma,
            "reference_delta_so_eV": obj.reference_delta_so_eV,
            "delta_so_c_gamma_eV": delta_so_c_gamma,
            "reference_delta_so_c_eV": obj.reference_delta_so_c_eV,
            "inverted": inverted_L,
            "band_edge_location": best_loc,
            "valence_conduction_ordering": ordering,
            "n_occupied": n_occ,
            "hermitian_err_eV": max_herm,
            "trs_err_eV": max_trs,
            "kramers_abs_err_eV": max_kramers_abs,
            "kramers_err_eV": max_kramers_norm,
            "points": point_metrics,
            "passed": passed,
        }

    if isinstance(obj, PerovskiteSKParams):
        q_points_pv = {
            "Gamma": (0.0, 0.0, 0.0),
            "X": (0.5, 0.0, 0.0),
            "M": (0.5, 0.5, 0.0),
            "R": (0.5, 0.5, 0.5),
        }
        n_occ = int(obj.n_occ_per_cell)
        point_metrics = {}
        max_herm = 0.0
        max_trs = 0.0
        max_kramers_abs = 0.0
        max_kramers_norm = 0.0
        delta_so_R = float("nan")
        vbm_R = float("nan")
        cbm_R = float("nan")

        d_site = obj.local_dim
        for label, q in q_points_pv.items():
            H_q = obj.bulk_band_structure(q, spin=True, atomic_soc=True)
            h_err = float(np.max(np.abs(H_q - H_q.conj().T)))
            # In site-position Peierls gauge H(-q) = D(2q) H(q) D(2q)^H at TRIM points 2q in Z^3
            q_arr = np.asarray(q, dtype=np.float64)
            site_phases = np.exp(-4j * np.pi * (PEROVSKITE_BX3_BASIS_FRAC @ q_arr))
            site_phases = np.where(np.abs(site_phases.imag) < 1e-14, np.round(site_phases.real), site_phases)
            D_gauge = np.diag(np.repeat(site_phases, d_site))
            U_tr = D_gauge @ np.kron(np.eye(H_q.shape[0] // 2, dtype=np.complex128), -1j * PAULI_MATRICES[1])
            trs_err = float(np.max(np.abs(U_tr @ H_q.conj() @ U_tr.conj().T - H_q)))
            ev = np.linalg.eigvalsh(H_q)
            kr_abs = float(np.max(np.abs(ev[1::2] - ev[0::2])))
            kr_norm = kr_abs / max(1.0, float(np.max(np.abs(ev))))
            max_herm = max(max_herm, h_err)
            max_trs = max(max_trs, trs_err)
            max_kramers_abs = max(max_kramers_abs, kr_abs)
            max_kramers_norm = max(max_kramers_norm, kr_norm)
            vbm = float(ev[n_occ - 1])
            cbm = float(ev[n_occ])
            point_metrics[label] = {
                "vbm_eV": vbm,
                "cbm_eV": cbm,
                "gap_eV": cbm - vbm,
                "hermitian_err_eV": h_err,
                "trs_err_eV": trs_err,
                "kramers_abs_err_eV": kr_abs,
                "kramers_err_eV": kr_norm,
            }
            if label == "R":
                vbm_R = vbm
                cbm_R = cbm
                # Conduction-band spin-orbit split-off: R_8^- (4-fold) - R_6^- (2-fold CBM)
                delta_so_R = float(ev[n_occ + 2] - cbm)

        # Isotropic effective masses at R=(0.5, 0.5, 0.5) along [100], [110], [111]
        q_R = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        dq = 1e-4
        dk_Ainv = (2.0 * math.pi / float(obj.a0_A)) * dq
        masses: Dict[str, Tuple[float, float]] = {}
        for d_lbl, u_dir in (
            ("100", np.array([1.0, 0.0, 0.0], dtype=np.float64)),
            ("110", np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)),
            ("111", np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)),
        ):
            ev_p = np.linalg.eigvalsh(obj.bulk_band_structure(q_R + dq * u_dir, spin=True, atomic_soc=True))
            ev_m = np.linalg.eigvalsh(obj.bulk_band_structure(q_R - dq * u_dir, spin=True, atomic_soc=True))
            d2c = (float(ev_p[n_occ]) + float(ev_m[n_occ]) - 2.0 * cbm_R) / (dk_Ainv ** 2)
            d2v = (float(ev_p[n_occ - 1]) + float(ev_m[n_occ - 1]) - 2.0 * vbm_R) / (dk_Ainv ** 2)
            masses[d_lbl] = ((2.0 * _HBAR2_OVER_2M0_EVA2) / d2c, -(2.0 * _HBAR2_OVER_2M0_EVA2) / d2v)

        me_R, mh_R = masses["100"]
        me_aniso = max(abs(me_R - masses["110"][0]), abs(me_R - masses["111"][0]))
        mh_aniso = max(abs(mh_R - masses["110"][1]), abs(mh_R - masses["111"][1]))

        best_loc = min(point_metrics, key=lambda k: point_metrics[k]["gap_eV"])
        eg_R = point_metrics["R"]["gap_eV"]
        passed = bool(
            max_herm < hermitian_tol
            and max_trs < kramers_tol
            and max_kramers_norm < kramers_tol
            and best_loc == "R"
            and eg_R > 0.0
        )
        return {
            "name": obj.name,
            "compound": obj.material,
            "lattice_type": "perovskite_pm3m",
            "basis": obj.basis,
            "doi": obj.doi,
            "has_soc": bool(obj.has_soc),
            "eg_eV": eg_R,
            "reference_eg_eV": obj.eg_eV,
            "delta_so_eV": delta_so_R,
            "reference_delta_so_eV": obj.delta_so_eV,
            "m_e_R": me_R,
            "m_h_R": mh_R,
            "m_e_ref": obj.m_e_ref,
            "m_h_ref": obj.m_h_ref,
            "mass_isotropy_err_e": me_aniso,
            "mass_isotropy_err_h": mh_aniso,
            "inverted": False,
            "band_edge_location": best_loc,
            "valence_conduction_ordering": "normal_perovskite (R6+ < R6- < R8-)",
            "n_occupied": n_occ,
            "hermitian_err_eV": max_herm,
            "trs_err_eV": max_trs,
            "kramers_abs_err_eV": max_kramers_abs,
            "kramers_err_eV": max_kramers_norm,
            "points": point_metrics,
            "passed": passed,
        }

    raise TypeError(f"Unsupported card type {type(obj).__name__}.")


__all__ = [
    # Zincblende built-in primary-source cards
    "HGTE_HALASZ_2012_SP3S_STAR",
    "CDTE_HALASZ_2012_SP3S_STAR",
    "HGTE_ALLAN_DELERUE_2012_SP3D5S_STAR",
    "CDTE_KALESAKI_2013_SP3D5S_STAR",
    "HGSE_SAPRA_2002_SP3D5",
    "CDSE_SAPRA_2002_SP3D5",
    "CDSE_MALKOC_2025_SP3S_STAR",
    "CDSE_BENCHAMEKH_2014_SP3D5S_STAR",
    "ZNSE_BERTHO_NESTOKLON_2004_SP3S_STAR",
    "ZNS_MALKOC_2025_SP3S_STAR",
    "INAS_KLIMECK_NESTOKLON_2004_SP3S_STAR",
    "GAAS_USMAN_2011_SP3S_STAR",
    "GAAS_TAN_2012_SP3D5S_STAR",
    # Rocksalt classes, builders, and cards
    "ROCKSALT_CONV_BASIS_FRAC",
    "RocksaltSKParams",
    "RocksaltSupercell",
    "build_rocksalt_supercell",
    "bulk_rocksalt_hamiltonian",
    "RocksaltSKModel",
    "PBS_PODDUBNY_2012_SP3D5S_STAR",
    "PBSE_PODDUBNY_2012_SP3D5S_STAR",
    "PBTE_BUCZKO_2012_SP3",
    # Cubic Pm-3m Perovskite classes, builders, and cards
    "PEROVSKITE_BX3_BASIS_FRAC",
    "PerovskiteSKParams",
    "bulk_perovskite_hamiltonian",
    "CSPBBR3_NESTOKLON_2023_SP3D5S_STAR",
    "CSPBI3_NESTOKLON_2023_SP3D5S_STAR",
    "CSPBCL3_NESTOKLON_2023_SP3D5S_STAR",
    # Registries, heterostructure builder & verifier
    "ZINCBLENDE_MATERIAL_CARDS",
    "ZINCBLENDE_VARIANT_CARDS",
    "ROCKSALT_MATERIAL_CARDS",
    "PEROVSKITE_CARDS",
    "PEROVSKITE_MATERIAL_CARDS",
    "ALL_MATERIAL_CARDS",
    "DEFAULT_ZB_VBO_EV",
    "list_material_cards",
    "get_material_card",
    "get_zb_card",
    "get_rocksalt_card",
    "get_perovskite_card",
    "make_zb_heterostructure",
    "verify_bulk_bands",
]
