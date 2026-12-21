"""Zero-CSR, bit-packed matrix-free 3D rocksalt (NaCl) Slater-Koster + atomic SOC stencil.

Operates natively on the exact same 2-atom primitive-FCC torus ``grid_shape = (2*nx, 2*ny, nz)``
as ``MatrixFreeZincblendeStencil`` (supporting ``PbS``, ``PbSe``, ``PbTe``, ``PbS/CdS``
core-shell QDs, and necked rocksalt CQD supercrystals scaling cleanly past 100M atoms):

- Half-conventional integer FCC coordinates ``u = 2*c + FCC_SUBLATTICE_HALF_INT[s]``
  (parity ``u_x + u_y + u_z == 0 (mod 2)``).
- Grid indices ``p1 = u_x % (2*nx)``, ``p2 = u_y % (2*ny)``,
  ``p0 = ((u_x + u_y + u_z) // 2) % nz`` (requires ``nz | nx`` and ``nz | ny``).
- 2-atom rocksalt basis inside each primitive cell ``u``:
  - ``alpha = 1`` (cation, e.g. ``Pb`` / ``Cd``) at ``r_cat(u) = (a0 / 2) * u``
  - ``alpha = 0`` (anion, e.g. ``S`` / ``Se`` / ``Te``) at ``r_an(u) = (a0 / 2) * (u + (1, 0, 0))``
- **6 octahedral 1st-NN bonds** (distance ``a0 / 2``) connecting anion ``u`` to cations
  at ``u + du_b`` with ``du_b in {(0,0,0), (+2,0,0), (+1,+1,0), (+1,-1,0), (+1,0,+1), (+1,0,-1)}``
  (equivalently cation ``u`` to anions at ``u - du_b``).
- **Optional 12 2nd-NN same-sublattice bonds** (distance ``a0 / sqrt(2)``) along FCC
  ``(+-1, +-1, 0)``, ``(+-1, 0, +-1)``, ``(0, +-1, +-1)`` — required for Lent et al. (1986)
  lead-chalcogenide ``PbS`` / ``PbSe`` / ``PbTe`` tight-binding models.
- Full support for 1-bit periodic and 2-bit vacuum/core/shell/surface masks with exact
  octahedral missing-bond ``sp`` hybrid passivation, fused ``float64`` KPM Chebyshev steps,
  batched multi-vector ``spMMVM``, and exact zero-memory Hermitian velocity operator
  ``v_alpha = i [H, r_alpha]`` (including both 1st-NN and 2nd-NN contributions).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator

from kane3d.gpu_tb.stencil_cuda import (
    ANION_ALPHA,
    CATION_ALPHA,
    SITE_CORE,
    SITE_SHELL,
    SITE_SURFACE,
    SITE_VACUUM,
    _POPCOUNT_LUT,
    _import_cupy,
    _sanitize_2bit_packed,
    count_2bit_codes,
    unpack_2bit,
)
from kane3d.hamiltonians.atomistic_sk import (
    D_SHELL,
    P_SHELL,
    _normalize_repeat,
    _require_finite,
    _required_sk_channels_for_orbitals,
    atomic_onsite_soc_block,
    normalize_orbital,
    orbital_family,
    sk_angular_coefficients,
)

# ---------------------------------------------------------------------------
# Rocksalt Primitive-FCC Lattice Constants (6 1st-NN + 12 2nd-NN)
# ---------------------------------------------------------------------------

SP3_ORBITALS: Tuple[str, ...] = ("s", "px", "py", "pz")

# 6 octahedral nearest-neighbor anion -> cation primitive-FCC steps du_b = u_cat - u_an
# Anion at (u + (1,0,0))*a0/2 -> Cation at (u + du_b)*a0/2 has displacement (du_b - (1,0,0))*a0/2:
#   b=0: du=( 0,  0,  0), dir=(-1,  0,  0) -> dp=( 0,  0,  0)
#   b=1: du=(+2,  0,  0), dir=(+1,  0,  0) -> dp=(+2,  0, +1)
#   b=2: du=(+1, +1,  0), dir=( 0, +1,  0) -> dp=(+1, +1, +1)
#   b=3: du=(+1, -1,  0), dir=( 0, -1,  0) -> dp=(+1, -1,  0)
#   b=4: du=(+1,  0, +1), dir=( 0,  0, +1) -> dp=(+1,  0, +1)
#   b=5: du=(+1,  0, -1), dir=( 0,  0, -1) -> dp=(+1,  0,  0)
RS_NN_DU: np.ndarray = np.array(
    [
        [0, 0, 0],
        [2, 0, 0],
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
    ],
    dtype=np.int64,
)
RS_NN_DIRS: np.ndarray = np.array(
    [
        [-1.0, 0.0, 0.0],
        [+1.0, 0.0, 0.0],
        [0.0, +1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, +1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)
RS_NN_OFFSETS: np.ndarray = np.array(
    [
        [int(du[0]), int(du[1]), int(du[0] + du[1] + du[2]) // 2]
        for du in RS_NN_DU
    ],
    dtype=np.int64,
)
# (axis_idx, sigma_an) for each NN bond b=0..5 (cation missing bond has -sigma_an)
RS_NN_AXIS_SIGN: Tuple[Tuple[int, int], ...] = (
    (0, -1),
    (0, +1),
    (1, +1),
    (1, -1),
    (2, +1),
    (2, -1),
)

# 12 second-nearest-neighbor FCC same-sublattice steps du_m (distance a0 / sqrt(2))
# Ordered in 6 exact opposite pairs (2k, 2k+1) with du[2k+1] = -du[2k].
RS_NNN_DU: np.ndarray = np.array(
    [
        [+1, +1, 0],
        [-1, -1, 0],
        [+1, -1, 0],
        [-1, +1, 0],
        [+1, 0, +1],
        [-1, 0, -1],
        [+1, 0, -1],
        [-1, 0, +1],
        [0, +1, +1],
        [0, -1, -1],
        [0, +1, -1],
        [0, -1, +1],
    ],
    dtype=np.int64,
)
RS_NNN_DIRS: np.ndarray = RS_NNN_DU.astype(np.float64) / math.sqrt(2.0)
RS_NNN_OFFSETS: np.ndarray = np.array(
    [
        [int(du[0]), int(du[1]), int(du[0] + du[1] + du[2]) // 2]
        for du in RS_NNN_DU
    ],
    dtype=np.int64,
)

PBS_REFERENCE_A_ANGSTROM: float = 5.936


# ---------------------------------------------------------------------------
# Provenance-tracked Rocksalt SK Parameter Card & Reference Preset
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RocksaltSKParams:
    """Slater-Koster + atomic SOC parameter card for rocksalt (NaCl) crystals.

    Conventions:
    - ``onsite[element][orbital]`` in eV.
    - ``soc[element][shell]`` in eV for ``H_SOC = lambda_p L_p·S + lambda_d L_d·S``.
    - ``sk[cation][channel]`` in eV for 1st-NN directed ``anion -> cation`` bonds
      at distance ``a0 / 2``.
    - Optional ``nnn_sk[element][channel]`` in eV for 2nd-NN same-sublattice bonds
      at distance ``a0 / sqrt(2)`` (homonuclear symmetric: ``fa_fb_kind == fb_fa_kind``
      so ``T(-d) = T(d)^T`` guarantees exact Hermiticity).
    """

    name: str
    basis: str
    orbitals: Tuple[str, ...]
    anion: str
    cations: Tuple[str, ...]
    a0_A: Dict[str, float]
    onsite: Dict[str, Dict[str, float]]
    soc: Dict[str, Dict[str, float]]
    sk: Dict[str, Dict[str, float]]
    nnn_sk: Optional[Dict[str, Dict[str, float]]] = None
    source: str = ""
    doi: str = ""
    provenance_status: str = ""
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        orbs = tuple(normalize_orbital(o) for o in self.orbitals)
        if not orbs or len(set(orbs)) != len(orbs):
            raise ValueError("orbitals must be a non-empty tuple of distinct canonical orbitals.")
        object.__setattr__(self, "orbitals", orbs)

        all_elements = (self.anion, *self.cations)
        has_p = any(o in P_SHELL for o in orbs)
        has_d = any(o in D_SHELL for o in orbs)
        req_channels = _required_sk_channels_for_orbitals(orbs)

        for el in all_elements:
            if el not in self.onsite:
                raise ValueError(f"Missing onsite parameter table for element '{el}'.")
            for o in orbs:
                _require_finite(self.onsite[el].get(o), f"onsite[{el}][{o}]")
            if el not in self.soc:
                raise ValueError(f"Missing SOC parameter table for element '{el}'.")
            if has_p:
                _require_finite(self.soc[el].get("p"), f"soc[{el}]['p']")
            if has_d:
                _require_finite(self.soc[el].get("d"), f"soc[{el}]['d']")

        for cat in self.cations:
            _require_finite(self.a0_A.get(cat), f"a0_A[{cat}]", positive=True)
            if cat not in self.sk:
                raise ValueError(f"Missing 1st-NN SK table for cation '{cat}'.")
            for ch in req_channels:
                _require_finite(self.sk[cat].get(ch), f"sk[{cat}][{ch}]")

        if self.nnn_sk is not None:
            for el in all_elements:
                if el not in self.nnn_sk:
                    raise ValueError(f"Missing 2nd-NN nnn_sk table for element '{el}'.")
                for ch in req_channels:
                    _require_finite(self.nnn_sk[el].get(ch), f"nnn_sk[{el}][{ch}]")
                # Enforce homonuclear radial symmetry fa_fb_kind == fb_fa_kind for exact Hermiticity
                for ch in req_channels:
                    fa, fb, kind = ch.split("_")
                    rev = f"{fb}_{fa}_{kind}"
                    v1 = float(self.nnn_sk[el][ch])
                    v2 = float(self.nnn_sk[el][rev])
                    if abs(v1 - v2) > 1e-12:
                        raise ValueError(
                            f"2nd-NN homonuclear SK integral nnn_sk[{el}][{ch}]={v1} != "
                            f"nnn_sk[{el}][{rev}]={v2}; must be symmetric for Hermiticity."
                        )


# Built-in rocksalt PbS/CdS sp3 + atomic p-SOC + 2nd-NN reference model card
# (Lent et al. 1986 rocksalt framework with direct narrow gap at L=(0.5,0.5,0.5) for PbS
# and wider gap barrier CdS).
PBS_CDS_SP3_SOC_MODEL = RocksaltSKParams(
    name="pbs_cds_rocksalt_sp3_soc_ref",
    basis="sp3",
    orbitals=SP3_ORBITALS,
    anion="S",
    cations=("Pb", "Cd"),
    a0_A={"Pb": 5.936, "Cd": 5.832},
    onsite={
        "S": {"s": -11.50, "px": -0.60, "py": -0.60, "pz": -0.60},
        "Pb": {"s": -6.80, "px": 3.25, "py": 3.25, "pz": 3.25},
        "Cd": {"s": -5.40, "px": 4.90, "py": 4.90, "pz": 4.90},
    },
    soc={
        "S": {"p": 0.08},
        "Pb": {"p": 1.35},
        "Cd": {"p": 0.12},
    },
    sk={
        "Pb": {
            "s_s_sigma": -0.52,
            "s_p_sigma": 0.78,
            "p_s_sigma": 1.08,
            "p_p_sigma": 1.72,
            "p_p_pi": -0.34,
        },
        "Cd": {
            "s_s_sigma": -0.60,
            "s_p_sigma": 0.85,
            "p_s_sigma": 1.25,
            "p_p_sigma": 1.95,
            "p_p_pi": -0.30,
        },
    },
    nnn_sk={
        "S": {
            "s_s_sigma": -0.05,
            "s_p_sigma": 0.06,
            "p_s_sigma": 0.06,
            "p_p_sigma": 0.22,
            "p_p_pi": -0.04,
        },
        "Pb": {
            "s_s_sigma": -0.04,
            "s_p_sigma": 0.05,
            "p_s_sigma": 0.05,
            "p_p_sigma": 0.28,
            "p_p_pi": -0.06,
        },
        "Cd": {
            "s_s_sigma": -0.03,
            "s_p_sigma": 0.04,
            "p_s_sigma": 0.04,
            "p_p_sigma": 0.18,
            "p_p_pi": -0.04,
        },
    },
    source=(
        "Rocksalt sp3+SOC+2nd-NN reference parameter card in the Lent et al. "
        "(Superlattices Microstruct. 2, 491, 1986) framework for PbS/CdS stencil testing."
    ),
    doi="10.1016/0749-6036(86)90017-0",
    provenance_status="reference_model_card",
    notes=(
        "Not a verbatim reprint of Lent (1986) sp3d5s* Table I; provides an exact "
        "Hermitian, Kramers-symmetric 6-NN + 12 2nd-NN rocksalt sp3+SOC card.",
    ),
)


def _sk_block_from_channel_dict(
    orbitals: Sequence[str],
    channels: Mapping[str, float],
    direction: np.ndarray,
) -> np.ndarray:
    """Build real ``(n_orb, n_orb)`` Slater-Koster hopping block along unit ``direction``."""
    n_orb = len(orbitals)
    block = np.zeros((n_orb, n_orb), dtype=np.float64)
    for ia, oa in enumerate(orbitals):
        fa = orbital_family(oa)
        for ib, ob in enumerate(orbitals):
            fb = orbital_family(ob)
            for kind, coeff in sk_angular_coefficients(oa, ob, direction).items():
                if coeff != 0.0:
                    ch = f"{fa}_{fb}_{kind}"
                    block[ia, ib] += coeff * float(channels[ch])
    return block


def _octahedral_sp_projector(
    orbitals: Sequence[str],
    spin: int,
    axis: int,
    sigma: int,
) -> np.ndarray:
    """Build exact normalized rank-1 octahedral ``sp`` dangling-bond projector ``|h><h| kron I_spin``.

    ``|h> = (|s> + sigma * |p_axis>) / sqrt(2)`` for ``axis in (0, 1, 2)``, ``sigma in (-1, +1)``.
    """
    n_orb = len(orbitals)
    idx_s = orbitals.index("s")
    p_name = ("px", "py", "pz")[int(axis)]
    idx_p = orbitals.index(p_name)
    h = np.zeros(n_orb, dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    h[idx_s] = inv_s2
    h[idx_p] = float(sigma) * inv_s2
    proj_orb = np.outer(h, h)
    return np.ascontiguousarray(np.kron(proj_orb, np.eye(spin, dtype=np.float64)), dtype=np.float64)


def recommended_rocksalt_passivation(params: Any) -> Tuple[float, float]:
    """Return basis-aware default octahedral ``(pass_anion_eV, pass_cation_eV)`` passivation shifts.

    - ``sp3`` rocksalt cards (``n_orb == 4``, ``local_dim == 8`` with spin, e.g.
      Buczko & Cywinski 2012 ``PbTe``): returns ``(-4.0, +4.0)`` eV, which
      expels unphysical mid-gap dangling-bond surface states (dropping ``PbTe``
      ``d = 3.0 nm`` surface weight from ``~56.5%`` to ``10.6–14.4%`` and
      matching Murphy *JACS* 2006 within ``< 20%`` across ``3.0–6.0 nm``).
    - ``sp3d5s*`` rocksalt cards (``n_orb == 10``, ``local_dim == 20`` with
      spin, e.g. Poddubny et al. 2012 ``PbS`` and ``PbSe``): returns
      ``(0.0, 0.0)`` eV because the 20-orbital basis is self-passivating and
      nonzero ``sp`` shifts push ``Pb 6s`` states into the band gap.
    """
    if isinstance(params, str):
        basis_str = params.strip().lower()
        if basis_str == "sp3":
            return (-4.0, +4.0)
        return (0.0, 0.0)

    n_orb: Optional[int] = None
    orbitals = getattr(params, "orbitals", None)
    if orbitals is not None:
        n_orb = len(orbitals)
    elif hasattr(params, "n_orb"):
        n_orb = int(params.n_orb)
    elif hasattr(params, "local_dim"):
        spin_val = int(getattr(params, "spin", 2))
        n_orb = int(params.local_dim) // max(1, spin_val)

    basis_attr = str(getattr(params, "basis", "")).strip().lower()
    if n_orb == 4 or (n_orb is None and basis_attr == "sp3"):
        return (-4.0, +4.0)
    if (n_orb is not None and n_orb >= 10) or "d5" in basis_attr:
        return (0.0, 0.0)
    return (0.0, 0.0)


def bulk_rocksalt_hamiltonian(
    params: Any,
    cation: str,
    q_conv: Sequence[float] = (0.5, 0.5, 0.5),
    *,
    spin: bool = True,
    atomic_soc: bool = True,
) -> np.ndarray:
    """Build exact 2-atom primitive rocksalt bulk ``H(q_conv)`` in eV.

    ``q_conv`` is in conventional-cubic reciprocal units ``k_cart = (2*pi/a0)*q_conv``
    so ``Gamma = (0,0,0)``, ``X = (1,0,0)``, ``L = (0.5, 0.5, 0.5)``.
    Matches ``MatrixFreeRocksaltStencil`` primitive-FCC gauge directly.
    """
    q = np.asarray(q_conv, dtype=np.float64)
    if q.shape != (3,) or not np.isfinite(q).all():
        raise ValueError("q_conv must be a finite 3-vector.")
    orbs = tuple(normalize_orbital(o) for o in params.orbitals)
    n_orb = len(orbs)
    n_spin = 2 if spin else 1
    d_atom = n_orb * n_spin
    spin_eye = np.eye(n_spin, dtype=np.complex128)

    H = np.zeros((2 * d_atom, 2 * d_atom), dtype=np.complex128)
    H[:d_atom, :d_atom] = atomic_onsite_soc_block(
        params.onsite[params.anion], params.soc[params.anion], orbs,
        spin=spin, atomic_soc=atomic_soc, element_label=params.anion,
    )
    H[d_atom:, d_atom:] = atomic_onsite_soc_block(
        params.onsite[cation], params.soc[cation], orbs,
        spin=spin, atomic_soc=atomic_soc, element_label=cation,
    )

    T_nn = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for b in range(6):
        dr_fcc = 0.5 * RS_NN_DU[b].astype(np.float64)
        phase = np.exp(2j * np.pi * float(np.dot(q, dr_fcc)))
        Tb = _sk_block_from_channel_dict(orbs, params.sk[cation], RS_NN_DIRS[b])
        T_nn += phase * Tb
    T_nn_spin = np.kron(T_nn, spin_eye)
    H[:d_atom, d_atom:] = T_nn_spin
    H[d_atom:, :d_atom] = T_nn_spin.conj().T

    nnn_sk = getattr(params, "nnn_sk", None)
    if nnn_sk is None:
        nnn_sk = getattr(params, "sk_nnn", None)
    if nnn_sk is not None:
        T_an = np.zeros((n_orb, n_orb), dtype=np.complex128)
        T_cat = np.zeros((n_orb, n_orb), dtype=np.complex128)
        for m in range(12):
            dr_fcc = 0.5 * RS_NNN_DU[m].astype(np.float64)
            phase = np.exp(2j * np.pi * float(np.dot(q, dr_fcc)))
            T_an += phase * _sk_block_from_channel_dict(orbs, nnn_sk[params.anion], RS_NNN_DIRS[m])
            T_cat += phase * _sk_block_from_channel_dict(orbs, nnn_sk[cation], RS_NNN_DIRS[m])
        H[:d_atom, :d_atom] += np.kron(T_an, spin_eye)
        H[d_atom:, d_atom:] += np.kron(T_cat, spin_eye)

    return H


# ---------------------------------------------------------------------------
# 64-bit-indexed Rocksalt CUDA C++ Kernel Template
# ---------------------------------------------------------------------------

_CUDA_ROCKSALT_KERNEL_TEMPLATE = r"""
#define N_ORB {n_orb}
#define N_SPIN {n_spin}
#define LOCAL_DIM ({n_orb} * {n_spin})
#define HAS_NNN {has_nnn}
#define IDX_S {idx_s}
#define IDX_PX {idx_px}
#define IDX_PY {idx_py}
#define IDX_PZ {idx_pz}

typedef {real_t} Real;
typedef {cplx_t} Cplx;

static __device__ __forceinline__ Cplx make_cplx(Real r, Real i) {{
    return {make_cplx}(r, i);
}}

static __device__ __forceinline__ int read_cation_bit(
    const unsigned char* __restrict__ bits,
    long long cell_idx
) {{
    return (int)((bits[cell_idx >> 3] >> (cell_idx & 7LL)) & 1u);
}}

static __device__ __forceinline__ int read_site_code2(
    const unsigned char* __restrict__ codes,
    long long cell_idx
) {{
    return (int)((codes[cell_idx >> 2] >> ((cell_idx & 3LL) << 1)) & 3u);
}}

static __device__ __forceinline__ void atomic_add_f64(double* addr, double val) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 600)
    unsigned long long* addr_ull = (unsigned long long*)addr;
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    do {{
        assumed = old;
        old = atomicCAS(
            addr_ull,
            assumed,
            __double_as_longlong(val + __longlong_as_double(assumed))
        );
    }} while (assumed != old);
#elif defined(__CUDACC__)
    atomicAdd(addr, val);
#else
    *addr += val;
#endif
}}

static __device__ __forceinline__ void block_reduce_add_pair_f64(
    double local_a,
    double local_b,
    double* out_a,
    double* out_b
) {{
#if defined(__CUDACC__)
    const unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {{
        local_a += __shfl_down_sync(mask, local_a, offset);
        local_b += __shfl_down_sync(mask, local_b, offset);
    }}
    __shared__ double smem_a[32];
    __shared__ double smem_b[32];
    const int lane = (int)(threadIdx.x & 31u);
    const int warp = (int)(threadIdx.x >> 5);
    const int n_warps = (int)((blockDim.x + 31u) >> 5);
    if (lane == 0) {{
        smem_a[warp] = local_a;
        smem_b[warp] = local_b;
    }}
    __syncthreads();
    if (warp == 0) {{
        double val_a = (lane < n_warps) ? smem_a[lane] : 0.0;
        double val_b = (lane < n_warps) ? smem_b[lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {{
            val_a += __shfl_down_sync(mask, val_a, offset);
            val_b += __shfl_down_sync(mask, val_b, offset);
        }}
        if (lane == 0) {{
            atomic_add_f64(out_a, val_a);
            atomic_add_f64(out_b, val_b);
        }}
    }}
#else
    atomic_add_f64(out_a, local_a);
    atomic_add_f64(out_b, local_b);
#endif
}}

static __device__ __forceinline__ void apply_octa_sp_passivation_bond(
    Real* acc_r,
    Real* acc_i,
    const Cplx* x_loc,
    const Real pass_e,
    const int axis,
    const int sigma
) {{
#if (IDX_S >= 0 && IDX_PX >= 0 && IDX_PY >= 0 && IDX_PZ >= 0)
    const int idx_p = (axis == 0) ? IDX_PX : ((axis == 1) ? IDX_PY : IDX_PZ);
    const Real half_e = (Real)0.5 * pass_e;
    const Real rsig = (Real)sigma;
    #pragma unroll
    for (int s = 0; s < N_SPIN; ++s) {{
        const int ms = IDX_S * N_SPIN + s;
        const int mp = idx_p * N_SPIN + s;
        const Real pr = x_loc[ms].x + rsig * x_loc[mp].x;
        const Real pi = x_loc[ms].y + rsig * x_loc[mp].y;
        const Real cr = half_e * pr;
        const Real ci = half_e * pi;
        acc_r[ms] += cr;        acc_i[ms] += ci;
        acc_r[mp] += rsig * cr; acc_i[mp] += rsig * ci;
    }}
#else
    (void)acc_r; (void)acc_i; (void)x_loc; (void)pass_e; (void)axis; (void)sigma;
#endif
}}

static __device__ __forceinline__ void rs_compute_neighbors(
    const long long idx,
    const long long N1,
    const long long N2,
    const long long N0,
    long long an_nb[6],
    long long cat_nb[6],
    long long nnn_nb[12]
) {{
    const long long N2N0 = N2 * N0;
    const long long p1 = idx / N2N0;
    const long long rem = idx - p1 * N2N0;
    const long long p2 = rem / N0;
    const long long p0 = rem - p2 * N0;

    const long long p1_m = (p1 == 0LL) ? (N1 - 1LL) : (p1 - 1LL);
    const long long p2_m = (p2 == 0LL) ? (N2 - 1LL) : (p2 - 1LL);
    const long long p0_m = (p0 == 0LL) ? (N0 - 1LL) : (p0 - 1LL);

    const long long p1_p = (p1 + 1LL == N1) ? 0LL : (p1 + 1LL);
    const long long p2_p = (p2 + 1LL == N2) ? 0LL : (p2 + 1LL);
    const long long p0_p = (p0 + 1LL == N0) ? 0LL : (p0 + 1LL);

    const long long p1_p2 = (p1 + 2LL >= N1) ? (p1 + 2LL - N1) : (p1 + 2LL);
    const long long p1_m2 = (p1 < 2LL) ? (p1 - 2LL + N1) : (p1 - 2LL);

    // 6 octahedral NN offsets: dp = (0,0,0), (+2,0,+1), (+1,+1,+1), (+1,-1,0), (+1,0,+1), (+1,0,0)
    an_nb[0] = idx;
    an_nb[1] = (p1_p2 * N2 + p2  ) * N0 + p0_p;
    an_nb[2] = (p1_p  * N2 + p2_p) * N0 + p0_p;
    an_nb[3] = (p1_p  * N2 + p2_m) * N0 + p0;
    an_nb[4] = (p1_p  * N2 + p2  ) * N0 + p0_p;
    an_nb[5] = (p1_p  * N2 + p2  ) * N0 + p0;

    // Reverse 6 NN offsets (-dp)
    cat_nb[0] = idx;
    cat_nb[1] = (p1_m2 * N2 + p2  ) * N0 + p0_m;
    cat_nb[2] = (p1_m  * N2 + p2_m) * N0 + p0_m;
    cat_nb[3] = (p1_m  * N2 + p2_p) * N0 + p0;
    cat_nb[4] = (p1_m  * N2 + p2  ) * N0 + p0_m;
    cat_nb[5] = (p1_m  * N2 + p2  ) * N0 + p0;

#if HAS_NNN
    nnn_nb[0]  = (p1_p * N2 + p2_p) * N0 + p0_p;
    nnn_nb[1]  = (p1_m * N2 + p2_m) * N0 + p0_m;
    nnn_nb[2]  = (p1_p * N2 + p2_m) * N0 + p0;
    nnn_nb[3]  = (p1_m * N2 + p2_p) * N0 + p0;
    nnn_nb[4]  = (p1_p * N2 + p2  ) * N0 + p0_p;
    nnn_nb[5]  = (p1_m * N2 + p2  ) * N0 + p0_m;
    nnn_nb[6]  = (p1_p * N2 + p2  ) * N0 + p0;
    nnn_nb[7]  = (p1_m * N2 + p2  ) * N0 + p0;
    nnn_nb[8]  = (p1   * N2 + p2_p) * N0 + p0_p;
    nnn_nb[9]  = (p1   * N2 + p2_m) * N0 + p0_m;
    nnn_nb[10] = (p1   * N2 + p2_p) * N0 + p0;
    nnn_nb[11] = (p1   * N2 + p2_m) * N0 + p0;
#else
    (void)nnn_nb;
#endif
}}

// =========================================================================
// UNIFIED ROCKSALT 2-BIT / 1-BIT KERNELS (supports 6-NN and optional 12-NNN)
// =========================================================================

template <bool USE_2BIT, bool DO_CHEB, bool DO_FUSED>
static __device__ __forceinline__ void rs_stencil_body(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ mask_an,
    const unsigned char* __restrict__ mask_cat,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl,
    const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl,
    const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const int surface_is_shell,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    const long long n_prim = N1 * N2 * N0;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const int nn_axes[6] = {{0, 0, 1, 1, 2, 2}};
    const int nn_s_an[6] = {{-1, +1, +1, -1, +1, -1}};
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    Cplx phis[6];
    #pragma unroll
    for (int b = 0; b < 6; ++b) phis[b] = bond_phases[b];
#if HAS_NNN
    Cplx nnn_phis[12];
    #pragma unroll
    for (int m = 0; m < 12; ++m) nnn_phis[m] = nnn_phases[m];
#else
    (void)hop_nnn_an; (void)hop_nnn_cat_tbl; (void)nnn_phases; (void)surface_is_shell;
#endif

    double local_n2 = 0.0;
    double local_dot = 0.0;

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim;
         idx += stride) {{
        const int an_code = USE_2BIT ? read_site_code2(mask_an, idx) : 1;
        const int cat_code = USE_2BIT ? read_site_code2(mask_cat, idx) : (1 + read_cation_bit(mask_cat, idx));
        const long long an_off = idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;

        if (USE_2BIT && an_code == 0 && cat_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[an_off + (long long)m] = zero_c;
                y[cat_off + (long long)m] = zero_c;
            }}
            continue;
        }}

        long long an_nb[6];
        long long cat_nb[6];
        long long nnn_nb[12];
        rs_compute_neighbors(idx, N1, N2, N0, an_nb, cat_nb, nnn_nb);

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_an_self[LOCAL_DIM];
        Cplx x_cat_self[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        if (!USE_2BIT || an_code != 0) {{
            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) x_an_self[k] = x[an_off + (long long)k];
        }}
        if (!USE_2BIT || cat_code != 0) {{
            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) x_cat_self[k] = x[cat_off + (long long)k];
        }}

        // 1. ANION row
        if (USE_2BIT && an_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) y[an_off + (long long)m] = zero_c;
        }} else {{
            const Cplx* ons_a = onsite_an_tbl + (an_code - 1) * (LOCAL_DIM * LOCAL_DIM);
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                Real sr = (Real)0.0;
                Real si = (Real)0.0;
                const int rb = m * LOCAL_DIM;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx h = ons_a[rb + k];
                    const Cplx v = x_an_self[k];
                    sr += h.x * v.x - h.y * v.y;
                    si += h.x * v.y + h.y * v.x;
                }}
                acc_r[m] = sr;
                acc_i[m] = si;
            }}

            // 6 NN bonds: anion -> cation
            for (int b = 0; b < 6; ++b) {{
                const long long nb = an_nb[b];
                const int nb_c = (b == 0)
                    ? cat_code
                    : (USE_2BIT ? read_site_code2(mask_cat, nb) : (1 + read_cation_bit(mask_cat, nb)));
                if (USE_2BIT && nb_c == 0) {{
                    if (pass_an_eV != (Real)0.0) {{
                        apply_octa_sp_passivation_bond(
                            acc_r, acc_i, x_an_self, pass_an_eV, nn_axes[b], nn_s_an[b]
                        );
                    }}
                    continue;
                }}
                const Real* hop_b = hop_nn_tbl + ((nb_c - 1) * 6 + b) * (N_ORB * N_ORB);
                const Cplx phi = phis[b];
                if (b == 0) {{
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = x_cat_self[k];
                        x_nb[k].x = phi.x * v.x - phi.y * v.y;
                        x_nb[k].y = phi.x * v.y + phi.y * v.x;
                    }}
                }} else {{
                    const long long nb_cat_off = nb * cell_stride + (long long)LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = x[nb_cat_off + (long long)k];
                        x_nb[k].x = phi.x * v.x - phi.y * v.y;
                        x_nb[k].y = phi.x * v.y + phi.y * v.x;
                    }}
                }}
                for (int oa = 0; oa < N_ORB; ++oa) {{
                    const int hr = oa * N_ORB;
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int m = oa * N_SPIN + s;
                        Real sr = acc_r[m];
                        Real si = acc_i[m];
                        #pragma unroll
                        for (int oc = 0; oc < N_ORB; ++oc) {{
                            const Real t = hop_b[hr + oc];
                            const Cplx v = x_nb[oc * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[m] = sr;
                        acc_i[m] = si;
                    }}
                }}
            }}

#if HAS_NNN
            // 12 2nd-NN bonds: anion -> anion
            for (int m_b = 0; m_b < 12; ++m_b) {{
                const long long nb = nnn_nb[m_b];
                if (USE_2BIT && read_site_code2(mask_an, nb) == 0) continue;
                const Real* hop_m = hop_nnn_an + m_b * (N_ORB * N_ORB);
                const long long nb_an_off = nb * cell_stride;
                const Cplx phi = nnn_phis[m_b];
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx v = x[nb_an_off + (long long)k];
                    x_nb[k].x = phi.x * v.x - phi.y * v.y;
                    x_nb[k].y = phi.x * v.y + phi.y * v.x;
                }}
                for (int oa = 0; oa < N_ORB; ++oa) {{
                    const int hr = oa * N_ORB;
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int mm = oa * N_SPIN + s;
                        Real sr = acc_r[mm];
                        Real si = acc_i[mm];
                        #pragma unroll
                        for (int ob = 0; ob < N_ORB; ++ob) {{
                            const Real t = hop_m[hr + ob];
                            const Cplx v = x_nb[ob * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[mm] = sr;
                        acc_i[mm] = si;
                    }}
                }}
            }}
#endif

            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                if (DO_CHEB) {{
                    const Cplx old_v = y[an_off + (long long)m];
                    const Real hr = acc_r[m] - b_shift * x_an_self[m].x;
                    const Real hi = acc_i[m] - b_shift * x_an_self[m].y;
                    const Real nr = two_over_a * hr - old_v.x;
                    const Real ni = two_over_a * hi - old_v.y;
                    y[an_off + (long long)m] = make_cplx(nr, ni);
                    if (DO_FUSED) {{
                        const double xr = (double)x_an_self[m].x;
                        const double xi = (double)x_an_self[m].y;
                        local_n2 += xr * xr + xi * xi;
                        local_dot += (double)nr * xr + (double)ni * xi;
                    }}
                }} else {{
                    y[an_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
                }}
            }}
        }}

        // 2. CATION row
        if (USE_2BIT && cat_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) y[cat_off + (long long)m] = zero_c;
        }} else {{
            const Cplx* ons_c = onsite_cat_tbl + (cat_code - 1) * (LOCAL_DIM * LOCAL_DIM);
            const Real* hop_base = hop_nn_tbl + (cat_code - 1) * (6 * N_ORB * N_ORB);
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                Real sr = (Real)0.0;
                Real si = (Real)0.0;
                const int rb = m * LOCAL_DIM;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx h = ons_c[rb + k];
                    const Cplx v = x_cat_self[k];
                    sr += h.x * v.x - h.y * v.y;
                    si += h.x * v.y + h.y * v.x;
                }}
                acc_r[m] = sr;
                acc_i[m] = si;
            }}

            // 6 NN bonds: cation -> anion
            for (int b = 0; b < 6; ++b) {{
                const long long nb = cat_nb[b];
                const int nb_a = (b == 0)
                    ? an_code
                    : (USE_2BIT ? read_site_code2(mask_an, nb) : 1);
                if (USE_2BIT && nb_a == 0) {{
                    if (pass_cat_eV != (Real)0.0) {{
                        apply_octa_sp_passivation_bond(
                            acc_r, acc_i, x_cat_self, pass_cat_eV, nn_axes[b], -nn_s_an[b]
                        );
                    }}
                    continue;
                }}
                const Real* hop_b = hop_base + b * (N_ORB * N_ORB);
                const Cplx phi = phis[b];
                if (b == 0) {{
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = x_an_self[k];
                        x_nb[k].x = phi.x * v.x + phi.y * v.y;
                        x_nb[k].y = phi.x * v.y - phi.y * v.x;
                    }}
                }} else {{
                    const long long nb_an_off = nb * cell_stride;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = x[nb_an_off + (long long)k];
                        x_nb[k].x = phi.x * v.x + phi.y * v.y;
                        x_nb[k].y = phi.x * v.y - phi.y * v.x;
                    }}
                }}
                for (int oc = 0; oc < N_ORB; ++oc) {{
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int m = oc * N_SPIN + s;
                        Real sr = acc_r[m];
                        Real si = acc_i[m];
                        #pragma unroll
                        for (int oa = 0; oa < N_ORB; ++oa) {{
                            const Real t = hop_b[oa * N_ORB + oc];
                            const Cplx v = x_nb[oa * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[m] = sr;
                        acc_i[m] = si;
                    }}
                }}
            }}

#if HAS_NNN
            // 12 2nd-NN bonds: cation -> cation
            const int self_w = (cat_code == 2) ? 1 : ((cat_code == 3) ? surface_is_shell : 0);
            for (int m_b = 0; m_b < 12; ++m_b) {{
                const long long nb = nnn_nb[m_b];
                const int nb_c = USE_2BIT ? read_site_code2(mask_cat, nb) : (1 + read_cation_bit(mask_cat, nb));
                if (USE_2BIT && nb_c == 0) continue;
                const int nb_w = (nb_c == 2) ? 1 : ((nb_c == 3) ? surface_is_shell : 0);
                const int pair_idx = (self_w == nb_w) ? self_w : 2;
                const Real* hop_m = hop_nnn_cat_tbl + (pair_idx * 12 + m_b) * (N_ORB * N_ORB);
                const long long nb_cat_off = nb * cell_stride + (long long)LOCAL_DIM;
                const Cplx phi = nnn_phis[m_b];
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx v = x[nb_cat_off + (long long)k];
                    x_nb[k].x = phi.x * v.x - phi.y * v.y;
                    x_nb[k].y = phi.x * v.y + phi.y * v.x;
                }}
                for (int oc = 0; oc < N_ORB; ++oc) {{
                    const int hr = oc * N_ORB;
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int mm = oc * N_SPIN + s;
                        Real sr = acc_r[mm];
                        Real si = acc_i[mm];
                        #pragma unroll
                        for (int ob = 0; ob < N_ORB; ++ob) {{
                            const Real t = hop_m[hr + ob];
                            const Cplx v = x_nb[ob * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[mm] = sr;
                        acc_i[mm] = si;
                    }}
                }}
            }}
#endif

            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                if (DO_CHEB) {{
                    const Cplx old_v = y[cat_off + (long long)m];
                    const Real hr = acc_r[m] - b_shift * x_cat_self[m].x;
                    const Real hi = acc_i[m] - b_shift * x_cat_self[m].y;
                    const Real nr = two_over_a * hr - old_v.x;
                    const Real ni = two_over_a * hi - old_v.y;
                    y[cat_off + (long long)m] = make_cplx(nr, ni);
                    if (DO_FUSED) {{
                        const double xr = (double)x_cat_self[m].x;
                        const double xi = (double)x_cat_self[m].y;
                        local_n2 += xr * xr + xi * xi;
                        local_dot += (double)nr * xr + (double)ni * xi;
                    }}
                }} else {{
                    y[cat_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
                }}
            }}
        }}
    }}

    if (DO_FUSED) {{
        block_reduce_add_pair_f64(local_n2, local_dot, norm2_dev, dot_dev);
    }} else {{
        (void)local_n2; (void)local_dot; (void)norm2_dev; (void)dot_dev;
    }}
}}

template <bool USE_2BIT, bool DO_CHEB>
static __device__ __forceinline__ void rs_stencil_batch_body(
    const Cplx* __restrict__ X,
    Cplx* __restrict__ Y,
    const unsigned char* __restrict__ mask_an,
    const unsigned char* __restrict__ mask_cat,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl,
    const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl,
    const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const long long B,
    const int surface_is_shell,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real two_over_a,
    const Real b_shift
) {{
    const long long n_prim = N1 * N2 * N0;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long vec_stride = n_prim * cell_stride;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const int nn_axes[6] = {{0, 0, 1, 1, 2, 2}};
    const int nn_s_an[6] = {{-1, +1, +1, -1, +1, -1}};
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    Cplx phis[6];
    #pragma unroll
    for (int b = 0; b < 6; ++b) phis[b] = bond_phases[b];
#if HAS_NNN
    Cplx nnn_phis[12];
    #pragma unroll
    for (int m = 0; m < 12; ++m) nnn_phis[m] = nnn_phases[m];
#else
    (void)hop_nnn_an; (void)hop_nnn_cat_tbl; (void)nnn_phases; (void)surface_is_shell;
#endif

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim;
         idx += stride) {{
        const int an_code = USE_2BIT ? read_site_code2(mask_an, idx) : 1;
        const int cat_code = USE_2BIT ? read_site_code2(mask_cat, idx) : (1 + read_cation_bit(mask_cat, idx));
        const long long an_off = idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;

        if (USE_2BIT && an_code == 0 && cat_code == 0) {{
            for (long long bv = 0; bv < B; ++bv) {{
                Cplx* y = Y + bv * vec_stride;
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    y[an_off + (long long)m] = zero_c;
                    y[cat_off + (long long)m] = zero_c;
                }}
            }}
            continue;
        }}

        long long an_nb[6];
        long long cat_nb[6];
        long long nnn_nb[12];
        rs_compute_neighbors(idx, N1, N2, N0, an_nb, cat_nb, nnn_nb);

        int an_nb_c[6];
        int cat_nb_c[6];
        an_nb_c[0] = cat_code;
        cat_nb_c[0] = an_code;
        for (int b = 1; b < 6; ++b) {{
            an_nb_c[b] = (!USE_2BIT || an_code != 0)
                ? (USE_2BIT ? read_site_code2(mask_cat, an_nb[b]) : (1 + read_cation_bit(mask_cat, an_nb[b])))
                : 0;
            cat_nb_c[b] = (!USE_2BIT || cat_code != 0)
                ? (USE_2BIT ? read_site_code2(mask_an, cat_nb[b]) : 1)
                : 0;
        }}
#if HAS_NNN
        int nnn_an_c[12];
        int nnn_cat_c[12];
        for (int m_b = 0; m_b < 12; ++m_b) {{
            nnn_an_c[m_b] = (!USE_2BIT || an_code != 0)
                ? (USE_2BIT ? read_site_code2(mask_an, nnn_nb[m_b]) : 1)
                : 0;
            nnn_cat_c[m_b] = (!USE_2BIT || cat_code != 0)
                ? (USE_2BIT ? read_site_code2(mask_cat, nnn_nb[m_b]) : (1 + read_cation_bit(mask_cat, nnn_nb[m_b])))
                : 0;
        }}
        const int self_w = (cat_code == 2) ? 1 : ((cat_code == 3) ? surface_is_shell : 0);
#endif

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_an_self[LOCAL_DIM];
        Cplx x_cat_self[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        for (long long bv = 0; bv < B; ++bv) {{
            const long long vbase = bv * vec_stride;
            const Cplx* x = X + vbase;
            Cplx* y = Y + vbase;

            if (!USE_2BIT || an_code != 0) {{
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) x_an_self[k] = x[an_off + (long long)k];
            }}
            if (!USE_2BIT || cat_code != 0) {{
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) x_cat_self[k] = x[cat_off + (long long)k];
            }}

            // ANION
            if (USE_2BIT && an_code == 0) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) y[an_off + (long long)m] = zero_c;
            }} else {{
                const Cplx* ons_a = onsite_an_tbl + (an_code - 1) * (LOCAL_DIM * LOCAL_DIM);
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    Real sr = (Real)0.0;
                    Real si = (Real)0.0;
                    const int rb = m * LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx h = ons_a[rb + k];
                        const Cplx v = x_an_self[k];
                        sr += h.x * v.x - h.y * v.y;
                        si += h.x * v.y + h.y * v.x;
                    }}
                    acc_r[m] = sr;
                    acc_i[m] = si;
                }}
                for (int b = 0; b < 6; ++b) {{
                    const int nb_c = an_nb_c[b];
                    if (USE_2BIT && nb_c == 0) {{
                        if (pass_an_eV != (Real)0.0) {{
                            apply_octa_sp_passivation_bond(
                                acc_r, acc_i, x_an_self, pass_an_eV, nn_axes[b], nn_s_an[b]
                            );
                        }}
                        continue;
                    }}
                    const Real* hop_b = hop_nn_tbl + ((nb_c - 1) * 6 + b) * (N_ORB * N_ORB);
                    const Cplx phi = phis[b];
                    if (b == 0) {{
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = x_cat_self[k];
                            x_nb[k].x = phi.x * v.x - phi.y * v.y;
                            x_nb[k].y = phi.x * v.y + phi.y * v.x;
                        }}
                    }} else {{
                        const long long nb_cat_off = an_nb[b] * cell_stride + (long long)LOCAL_DIM;
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = x[nb_cat_off + (long long)k];
                            x_nb[k].x = phi.x * v.x - phi.y * v.y;
                            x_nb[k].y = phi.x * v.y + phi.y * v.x;
                        }}
                    }}
                    for (int oa = 0; oa < N_ORB; ++oa) {{
                        const int hr = oa * N_ORB;
                        #pragma unroll
                        for (int s = 0; s < N_SPIN; ++s) {{
                            const int m = oa * N_SPIN + s;
                            Real sr = acc_r[m];
                            Real si = acc_i[m];
                            #pragma unroll
                            for (int oc = 0; oc < N_ORB; ++oc) {{
                                const Real t = hop_b[hr + oc];
                                const Cplx v = x_nb[oc * N_SPIN + s];
                                sr += t * v.x;
                                si += t * v.y;
                            }}
                            acc_r[m] = sr;
                            acc_i[m] = si;
                        }}
                    }}
                }}
#if HAS_NNN
                for (int m_b = 0; m_b < 12; ++m_b) {{
                    if (USE_2BIT && nnn_an_c[m_b] == 0) continue;
                    const Real* hop_m = hop_nnn_an + m_b * (N_ORB * N_ORB);
                    const long long nb_an_off = nnn_nb[m_b] * cell_stride;
                    const Cplx phi = nnn_phis[m_b];
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = x[nb_an_off + (long long)k];
                        x_nb[k].x = phi.x * v.x - phi.y * v.y;
                        x_nb[k].y = phi.x * v.y + phi.y * v.x;
                    }}
                    for (int oa = 0; oa < N_ORB; ++oa) {{
                        const int hr = oa * N_ORB;
                        #pragma unroll
                        for (int s = 0; s < N_SPIN; ++s) {{
                            const int mm = oa * N_SPIN + s;
                            Real sr = acc_r[mm];
                            Real si = acc_i[mm];
                            #pragma unroll
                            for (int ob = 0; ob < N_ORB; ++ob) {{
                                const Real t = hop_m[hr + ob];
                                const Cplx v = x_nb[ob * N_SPIN + s];
                                sr += t * v.x;
                                si += t * v.y;
                            }}
                            acc_r[mm] = sr;
                            acc_i[mm] = si;
                        }}
                    }}
                }}
#endif
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    if (DO_CHEB) {{
                        const Cplx old_v = y[an_off + (long long)m];
                        const Real hr = acc_r[m] - b_shift * x_an_self[m].x;
                        const Real hi = acc_i[m] - b_shift * x_an_self[m].y;
                        y[an_off + (long long)m] = make_cplx(
                            two_over_a * hr - old_v.x,
                            two_over_a * hi - old_v.y
                        );
                    }} else {{
                        y[an_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
                    }}
                }}
            }}

            // CATION
            if (USE_2BIT && cat_code == 0) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) y[cat_off + (long long)m] = zero_c;
            }} else {{
                const Cplx* ons_c = onsite_cat_tbl + (cat_code - 1) * (LOCAL_DIM * LOCAL_DIM);
                const Real* hop_base = hop_nn_tbl + (cat_code - 1) * (6 * N_ORB * N_ORB);
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    Real sr = (Real)0.0;
                    Real si = (Real)0.0;
                    const int rb = m * LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx h = ons_c[rb + k];
                        const Cplx v = x_cat_self[k];
                        sr += h.x * v.x - h.y * v.y;
                        si += h.x * v.y + h.y * v.x;
                    }}
                    acc_r[m] = sr;
                    acc_i[m] = si;
                }}
                for (int b = 0; b < 6; ++b) {{
                    const int nb_a = cat_nb_c[b];
                    if (USE_2BIT && nb_a == 0) {{
                        if (pass_cat_eV != (Real)0.0) {{
                            apply_octa_sp_passivation_bond(
                                acc_r, acc_i, x_cat_self, pass_cat_eV, nn_axes[b], -nn_s_an[b]
                            );
                        }}
                        continue;
                    }}
                    const Real* hop_b = hop_base + b * (N_ORB * N_ORB);
                    const Cplx phi = phis[b];
                    if (b == 0) {{
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = x_an_self[k];
                            x_nb[k].x = phi.x * v.x + phi.y * v.y;
                            x_nb[k].y = phi.x * v.y - phi.y * v.x;
                        }}
                    }} else {{
                        const long long nb_an_off = cat_nb[b] * cell_stride;
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = x[nb_an_off + (long long)k];
                            x_nb[k].x = phi.x * v.x + phi.y * v.y;
                            x_nb[k].y = phi.x * v.y - phi.y * v.x;
                        }}
                    }}
                    for (int oc = 0; oc < N_ORB; ++oc) {{
                        #pragma unroll
                        for (int s = 0; s < N_SPIN; ++s) {{
                            const int m = oc * N_SPIN + s;
                            Real sr = acc_r[m];
                            Real si = acc_i[m];
                            #pragma unroll
                            for (int oa = 0; oa < N_ORB; ++oa) {{
                                const Real t = hop_b[oa * N_ORB + oc];
                                const Cplx v = x_nb[oa * N_SPIN + s];
                                sr += t * v.x;
                                si += t * v.y;
                            }}
                            acc_r[m] = sr;
                            acc_i[m] = si;
                        }}
                    }}
                }}
#if HAS_NNN
                for (int m_b = 0; m_b < 12; ++m_b) {{
                    const int nb_c = nnn_cat_c[m_b];
                    if (USE_2BIT && nb_c == 0) continue;
                    const int nb_w = (nb_c == 2) ? 1 : ((nb_c == 3) ? surface_is_shell : 0);
                    const int pair_idx = (self_w == nb_w) ? self_w : 2;
                    const Real* hop_m = hop_nnn_cat_tbl + (pair_idx * 12 + m_b) * (N_ORB * N_ORB);
                    const long long nb_cat_off = nnn_nb[m_b] * cell_stride + (long long)LOCAL_DIM;
                    const Cplx phi = nnn_phis[m_b];
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = x[nb_cat_off + (long long)k];
                        x_nb[k].x = phi.x * v.x - phi.y * v.y;
                        x_nb[k].y = phi.x * v.y + phi.y * v.x;
                    }}
                    for (int oc = 0; oc < N_ORB; ++oc) {{
                        const int hr = oc * N_ORB;
                        #pragma unroll
                        for (int s = 0; s < N_SPIN; ++s) {{
                            const int mm = oc * N_SPIN + s;
                            Real sr = acc_r[mm];
                            Real si = acc_i[mm];
                            #pragma unroll
                            for (int ob = 0; ob < N_ORB; ++ob) {{
                                const Real t = hop_m[hr + ob];
                                const Cplx v = x_nb[ob * N_SPIN + s];
                                sr += t * v.x;
                                si += t * v.y;
                            }}
                            acc_r[mm] = sr;
                            acc_i[mm] = si;
                        }}
                    }}
                }}
#endif
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    if (DO_CHEB) {{
                        const Cplx old_v = y[cat_off + (long long)m];
                        const Real hr = acc_r[m] - b_shift * x_cat_self[m].x;
                        const Real hi = acc_i[m] - b_shift * x_cat_self[m].y;
                        y[cat_off + (long long)m] = make_cplx(
                            two_over_a * hr - old_v.x,
                            two_over_a * hi - old_v.y
                        );
                    }} else {{
                        y[cat_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
                    }}
                }}
            }}
        }}
    }}
}}

template <bool USE_2BIT>
static __device__ __forceinline__ void rs_stencil_velocity_body(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ mask_an,
    const unsigned char* __restrict__ mask_cat,
    const Real* __restrict__ hop_nn_tbl,
    const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl,
    const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const int surface_is_shell,
    const int axis,
    const Real a_ref_A
) {{
    const long long n_prim = N1 * N2 * N0;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const Real half_a = (Real)0.5 * a_ref_A;
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    // Only the 2 NN bonds along `axis` have non-zero d_b[axis] = +- a0/2
    const int b_neg = (axis == 0) ? 0 : ((axis == 1) ? 3 : 5);
    const int b_pos = (axis == 0) ? 1 : ((axis == 1) ? 2 : 4);
    const int active_b[2] = {{b_neg, b_pos}};
    const Real active_d[2] = {{-half_a, +half_a}};
    Cplx eff_nn[2];
    for (int j = 0; j < 2; ++j) {{
        const Cplx p = bond_phases[active_b[j]];
        eff_nn[j] = make_cplx(-active_d[j] * p.y, active_d[j] * p.x);
    }}

#if HAS_NNN
    const int nnn_du_x[12] = {{+1, -1, +1, -1, +1, -1, +1, -1,  0,  0,  0,  0}};
    const int nnn_du_y[12] = {{+1, -1, -1, +1,  0,  0,  0,  0, +1, -1, +1, -1}};
    const int nnn_du_z[12] = {{ 0,  0,  0,  0, +1, -1, -1, +1, +1, -1, -1, +1}};
    Cplx eff_nnn[12];
    int nnn_active[12];
    for (int m = 0; m < 12; ++m) {{
        const int du_ax = (axis == 0) ? nnn_du_x[m] : ((axis == 1) ? nnn_du_y[m] : nnn_du_z[m]);
        nnn_active[m] = (du_ax != 0) ? 1 : 0;
        const Real dm = half_a * (Real)du_ax;
        const Cplx p = nnn_phases[m];
        eff_nnn[m] = make_cplx(-dm * p.y, dm * p.x);
    }}
#else
    (void)hop_nnn_an; (void)hop_nnn_cat_tbl; (void)nnn_phases; (void)surface_is_shell;
#endif

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim;
         idx += stride) {{
        const int an_code = USE_2BIT ? read_site_code2(mask_an, idx) : 1;
        const int cat_code = USE_2BIT ? read_site_code2(mask_cat, idx) : (1 + read_cation_bit(mask_cat, idx));
        const long long an_off = idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;

        if (USE_2BIT && an_code == 0 && cat_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[an_off + (long long)m] = zero_c;
                y[cat_off + (long long)m] = zero_c;
            }}
            continue;
        }}

        long long an_nb[6];
        long long cat_nb[6];
        long long nnn_nb[12];
        rs_compute_neighbors(idx, N1, N2, N0, an_nb, cat_nb, nnn_nb);

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        // ANION row
        if (USE_2BIT && an_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) y[an_off + (long long)m] = zero_c;
        }} else {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                acc_r[m] = (Real)0.0;
                acc_i[m] = (Real)0.0;
            }}
            for (int j = 0; j < 2; ++j) {{
                const int b = active_b[j];
                const long long nb = an_nb[b];
                const int nb_c = (b == 0)
                    ? cat_code
                    : (USE_2BIT ? read_site_code2(mask_cat, nb) : (1 + read_cation_bit(mask_cat, nb)));
                if (USE_2BIT && nb_c == 0) continue;
                const Real* hop_b = hop_nn_tbl + ((nb_c - 1) * 6 + b) * (N_ORB * N_ORB);
                const long long nb_cat_off = nb * cell_stride + (long long)LOCAL_DIM;
                const Cplx ep = eff_nn[j];
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx v = x[nb_cat_off + (long long)k];
                    x_nb[k].x = ep.x * v.x - ep.y * v.y;
                    x_nb[k].y = ep.x * v.y + ep.y * v.x;
                }}
                for (int oa = 0; oa < N_ORB; ++oa) {{
                    const int hr = oa * N_ORB;
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int m = oa * N_SPIN + s;
                        Real sr = acc_r[m];
                        Real si = acc_i[m];
                        #pragma unroll
                        for (int oc = 0; oc < N_ORB; ++oc) {{
                            const Real t = hop_b[hr + oc];
                            const Cplx v = x_nb[oc * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[m] = sr;
                        acc_i[m] = si;
                    }}
                }}
            }}
#if HAS_NNN
            for (int m_b = 0; m_b < 12; ++m_b) {{
                if (!nnn_active[m_b]) continue;
                const long long nb = nnn_nb[m_b];
                if (USE_2BIT && read_site_code2(mask_an, nb) == 0) continue;
                const Real* hop_m = hop_nnn_an + m_b * (N_ORB * N_ORB);
                const long long nb_an_off = nb * cell_stride;
                const Cplx ep = eff_nnn[m_b];
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx v = x[nb_an_off + (long long)k];
                    x_nb[k].x = ep.x * v.x - ep.y * v.y;
                    x_nb[k].y = ep.x * v.y + ep.y * v.x;
                }}
                for (int oa = 0; oa < N_ORB; ++oa) {{
                    const int hr = oa * N_ORB;
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int mm = oa * N_SPIN + s;
                        Real sr = acc_r[mm];
                        Real si = acc_i[mm];
                        #pragma unroll
                        for (int ob = 0; ob < N_ORB; ++ob) {{
                            const Real t = hop_m[hr + ob];
                            const Cplx v = x_nb[ob * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[mm] = sr;
                        acc_i[mm] = si;
                    }}
                }}
            }}
#endif
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[an_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
            }}
        }}

        // CATION row
        if (USE_2BIT && cat_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) y[cat_off + (long long)m] = zero_c;
        }} else {{
            const Real* hop_base = hop_nn_tbl + (cat_code - 1) * (6 * N_ORB * N_ORB);
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                acc_r[m] = (Real)0.0;
                acc_i[m] = (Real)0.0;
            }}
            for (int j = 0; j < 2; ++j) {{
                const int b = active_b[j];
                const long long nb = cat_nb[b];
                const int nb_a = (b == 0)
                    ? an_code
                    : (USE_2BIT ? read_site_code2(mask_an, nb) : 1);
                if (USE_2BIT && nb_a == 0) continue;
                const Real* hop_b = hop_base + b * (N_ORB * N_ORB);
                const long long nb_an_off = nb * cell_stride;
                const Cplx ep = eff_nn[j];
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx v = x[nb_an_off + (long long)k];
                    x_nb[k].x = ep.x * v.x + ep.y * v.y;
                    x_nb[k].y = ep.x * v.y - ep.y * v.x;
                }}
                for (int oc = 0; oc < N_ORB; ++oc) {{
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int m = oc * N_SPIN + s;
                        Real sr = acc_r[m];
                        Real si = acc_i[m];
                        #pragma unroll
                        for (int oa = 0; oa < N_ORB; ++oa) {{
                            const Real t = hop_b[oa * N_ORB + oc];
                            const Cplx v = x_nb[oa * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[m] = sr;
                        acc_i[m] = si;
                    }}
                }}
            }}
#if HAS_NNN
            const int self_w = (cat_code == 2) ? 1 : ((cat_code == 3) ? surface_is_shell : 0);
            for (int m_b = 0; m_b < 12; ++m_b) {{
                if (!nnn_active[m_b]) continue;
                const long long nb = nnn_nb[m_b];
                const int nb_c = USE_2BIT ? read_site_code2(mask_cat, nb) : (1 + read_cation_bit(mask_cat, nb));
                if (USE_2BIT && nb_c == 0) continue;
                const int nb_w = (nb_c == 2) ? 1 : ((nb_c == 3) ? surface_is_shell : 0);
                const int pair_idx = (self_w == nb_w) ? self_w : 2;
                const Real* hop_m = hop_nnn_cat_tbl + (pair_idx * 12 + m_b) * (N_ORB * N_ORB);
                const long long nb_cat_off = nb * cell_stride + (long long)LOCAL_DIM;
                const Cplx ep = eff_nnn[m_b];
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx v = x[nb_cat_off + (long long)k];
                    x_nb[k].x = ep.x * v.x - ep.y * v.y;
                    x_nb[k].y = ep.x * v.y + ep.y * v.x;
                }}
                for (int oc = 0; oc < N_ORB; ++oc) {{
                    const int hr = oc * N_ORB;
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int mm = oc * N_SPIN + s;
                        Real sr = acc_r[mm];
                        Real si = acc_i[mm];
                        #pragma unroll
                        for (int ob = 0; ob < N_ORB; ++ob) {{
                            const Real t = hop_m[hr + ob];
                            const Cplx v = x_nb[ob * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[mm] = sr;
                        acc_i[mm] = si;
                    }}
                }}
            }}
#endif
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[cat_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
            }}
        }}
    }}
}}

// --- 1-bit entry points ---
extern "C" __global__ void rs_stencil_matvec(
    const Cplx* __restrict__ x, Cplx* __restrict__ y,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0
) {{
    rs_stencil_body<false, false, false>(
        x, y, nullptr, cation_bits, onsite_an_tbl, onsite_cat_tbl,
        hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl, bond_phases, nnn_phases,
        N1, N2, N0, 0, (Real)0.0, (Real)0.0, (Real)0.0, (Real)0.0, nullptr, nullptr
    );
}}

extern "C" __global__ void rs_stencil_cheb_step(
    const Cplx* __restrict__ v_cur, Cplx* __restrict__ v_old,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0,
    const Real two_over_a, const Real b_shift
) {{
    rs_stencil_body<false, true, false>(
        v_cur, v_old, nullptr, cation_bits, onsite_an_tbl, onsite_cat_tbl,
        hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl, bond_phases, nnn_phases,
        N1, N2, N0, 0, (Real)0.0, (Real)0.0, two_over_a, b_shift, nullptr, nullptr
    );
}}

extern "C" __global__ void rs_stencil_cheb_step_fused(
    const Cplx* __restrict__ v_cur, Cplx* __restrict__ v_old,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0,
    const Real two_over_a, const Real b_shift,
    double* __restrict__ norm2_dev, double* __restrict__ dot_dev
) {{
    rs_stencil_body<false, true, true>(
        v_cur, v_old, nullptr, cation_bits, onsite_an_tbl, onsite_cat_tbl,
        hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl, bond_phases, nnn_phases,
        N1, N2, N0, 0, (Real)0.0, (Real)0.0, two_over_a, b_shift, norm2_dev, dot_dev
    );
}}

extern "C" __global__ void rs_stencil_matvec_batch(
    const Cplx* __restrict__ X, Cplx* __restrict__ Y,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0, const long long B
) {{
    rs_stencil_batch_body<false, false>(
        X, Y, nullptr, cation_bits, onsite_an_tbl, onsite_cat_tbl,
        hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl, bond_phases, nnn_phases,
        N1, N2, N0, B, 0, (Real)0.0, (Real)0.0, (Real)0.0, (Real)0.0
    );
}}

extern "C" __global__ void rs_stencil_cheb_step_batch(
    const Cplx* __restrict__ V_cur, Cplx* __restrict__ V_old,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0, const long long B,
    const Real two_over_a, const Real b_shift
) {{
    rs_stencil_batch_body<false, true>(
        V_cur, V_old, nullptr, cation_bits, onsite_an_tbl, onsite_cat_tbl,
        hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl, bond_phases, nnn_phases,
        N1, N2, N0, B, 0, (Real)0.0, (Real)0.0, two_over_a, b_shift
    );
}}

extern "C" __global__ void rs_stencil_velocity(
    const Cplx* __restrict__ x, Cplx* __restrict__ y,
    const unsigned char* __restrict__ cation_bits,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0,
    const int axis, const Real a_ref_A
) {{
    rs_stencil_velocity_body<false>(
        x, y, nullptr, cation_bits, hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl,
        bond_phases, nnn_phases, N1, N2, N0, 0, axis, a_ref_A
    );
}}

// --- 2-bit entry points ---
extern "C" __global__ void rs_stencil_2bit_matvec(
    const Cplx* __restrict__ x, Cplx* __restrict__ y,
    const unsigned char* __restrict__ anion_codes, const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0,
    const int surface_is_shell, const Real pass_an_eV, const Real pass_cat_eV
) {{
    rs_stencil_body<true, false, false>(
        x, y, anion_codes, cation_codes, onsite_an_tbl, onsite_cat_tbl,
        hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl, bond_phases, nnn_phases,
        N1, N2, N0, surface_is_shell, pass_an_eV, pass_cat_eV,
        (Real)0.0, (Real)0.0, nullptr, nullptr
    );
}}

extern "C" __global__ void rs_stencil_2bit_cheb_step(
    const Cplx* __restrict__ v_cur, Cplx* __restrict__ v_old,
    const unsigned char* __restrict__ anion_codes, const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0,
    const int surface_is_shell, const Real pass_an_eV, const Real pass_cat_eV,
    const Real two_over_a, const Real b_shift
) {{
    rs_stencil_body<true, true, false>(
        v_cur, v_old, anion_codes, cation_codes, onsite_an_tbl, onsite_cat_tbl,
        hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl, bond_phases, nnn_phases,
        N1, N2, N0, surface_is_shell, pass_an_eV, pass_cat_eV,
        two_over_a, b_shift, nullptr, nullptr
    );
}}

extern "C" __global__ void rs_stencil_2bit_cheb_step_fused(
    const Cplx* __restrict__ v_cur, Cplx* __restrict__ v_old,
    const unsigned char* __restrict__ anion_codes, const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0,
    const int surface_is_shell, const Real pass_an_eV, const Real pass_cat_eV,
    const Real two_over_a, const Real b_shift,
    double* __restrict__ norm2_dev, double* __restrict__ dot_dev
) {{
    rs_stencil_body<true, true, true>(
        v_cur, v_old, anion_codes, cation_codes, onsite_an_tbl, onsite_cat_tbl,
        hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl, bond_phases, nnn_phases,
        N1, N2, N0, surface_is_shell, pass_an_eV, pass_cat_eV,
        two_over_a, b_shift, norm2_dev, dot_dev
    );
}}

extern "C" __global__ void rs_stencil_2bit_matvec_batch(
    const Cplx* __restrict__ X, Cplx* __restrict__ Y,
    const unsigned char* __restrict__ anion_codes, const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0, const long long B,
    const int surface_is_shell, const Real pass_an_eV, const Real pass_cat_eV
) {{
    rs_stencil_batch_body<true, false>(
        X, Y, anion_codes, cation_codes, onsite_an_tbl, onsite_cat_tbl,
        hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl, bond_phases, nnn_phases,
        N1, N2, N0, B, surface_is_shell, pass_an_eV, pass_cat_eV,
        (Real)0.0, (Real)0.0
    );
}}

extern "C" __global__ void rs_stencil_2bit_cheb_step_batch(
    const Cplx* __restrict__ V_cur, Cplx* __restrict__ V_old,
    const unsigned char* __restrict__ anion_codes, const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0, const long long B,
    const int surface_is_shell, const Real pass_an_eV, const Real pass_cat_eV,
    const Real two_over_a, const Real b_shift
) {{
    rs_stencil_batch_body<true, true>(
        V_cur, V_old, anion_codes, cation_codes, onsite_an_tbl, onsite_cat_tbl,
        hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl, bond_phases, nnn_phases,
        N1, N2, N0, B, surface_is_shell, pass_an_eV, pass_cat_eV,
        two_over_a, b_shift
    );
}}

extern "C" __global__ void rs_stencil_2bit_velocity(
    const Cplx* __restrict__ x, Cplx* __restrict__ y,
    const unsigned char* __restrict__ anion_codes, const unsigned char* __restrict__ cation_codes,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long N1, const long long N2, const long long N0,
    const int surface_is_shell, const int axis, const Real a_ref_A
) {{
    rs_stencil_velocity_body<true>(
        x, y, anion_codes, cation_codes, hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl,
        bond_phases, nnn_phases, N1, N2, N0, surface_is_shell, axis, a_ref_A
    );
}}

extern "C" __global__ void rs_stencil_2bit_zero_vacuum(
    Cplx* __restrict__ X,
    const unsigned char* __restrict__ anion_codes,
    const unsigned char* __restrict__ cation_codes,
    const long long n_prim,
    const long long B
) {{
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long vec_stride = n_prim * cell_stride;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim;
         idx += stride) {{
        const int an_code = read_site_code2(anion_codes, idx);
        const int cat_code = read_site_code2(cation_codes, idx);
        if (an_code != 0 && cat_code != 0) continue;
        const long long an_off = idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;
        for (long long bv = 0; bv < B; ++bv) {{
            Cplx* v = X + bv * vec_stride;
            if (an_code == 0) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) v[an_off + (long long)m] = zero_c;
            }}
            if (cat_code == 0) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) v[cat_off + (long long)m] = zero_c;
            }}
        }}
    }}
}}
"""


def build_rocksalt_cuda_kernel_source(
    dtype: Any = np.complex64,
    *,
    n_orb: int = 4,
    n_spin: int = 2,
    has_nnn: bool = True,
    idx_s: Optional[int] = None,
    idx_px: Optional[int] = None,
    idx_py: Optional[int] = None,
    idx_pz: Optional[int] = None,
) -> str:
    """Render the 64-bit-indexed rocksalt CUDA C++ kernel source."""
    dt = np.dtype(dtype)
    if dt == np.dtype(np.complex64):
        real_t, cplx_t, make_cplx = "float", "float2", "make_float2"
    elif dt == np.dtype(np.complex128):
        real_t, cplx_t, make_cplx = "double", "double2", "make_double2"
    else:
        raise ValueError(f"Unsupported CUDA kernel dtype {dtype!r}; expected complex64 or complex128.")
    no = int(n_orb)
    ns = int(n_spin)
    if no < 1 or ns not in (1, 2):
        raise ValueError(f"Invalid (n_orb={n_orb}, n_spin={n_spin}); require n_orb >= 1 and n_spin in (1, 2).")

    if idx_s is None and idx_px is None and idx_py is None and idx_pz is None:
        if no == 4:
            is_, ipx, ipy, ipz = 0, 1, 2, 3
        elif no >= 5:
            is_, ipx, ipy, ipz = 0, 2, 3, 4
        else:
            is_, ipx, ipy, ipz = -1, -1, -1, -1
    else:
        is_ = -1 if idx_s is None else int(idx_s)
        ipx = -1 if idx_px is None else int(idx_px)
        ipy = -1 if idx_py is None else int(idx_py)
        ipz = -1 if idx_pz is None else int(idx_pz)

    return _CUDA_ROCKSALT_KERNEL_TEMPLATE.format(
        n_orb=no,
        n_spin=ns,
        has_nnn=1 if bool(has_nnn) else 0,
        idx_s=is_,
        idx_px=ipx,
        idx_py=ipy,
        idx_pz=ipz,
        real_t=real_t,
        cplx_t=cplx_t,
        make_cplx=make_cplx,
    )


# ---------------------------------------------------------------------------
# Matrix-free 3D Rocksalt Stencil Operator
# ---------------------------------------------------------------------------

class MatrixFreeRocksaltStencil:
    """Zero-CSR, bit-packed matrix-free 3D rocksalt (6-NN + optional 12 2nd-NN) SK + SOC operator.

    Operates natively on the 2-atom primitive-FCC grid ``(2*nx, 2*ny, nz, 2, local_dim)``
    with ``alpha = 0`` (anion at ``u/2 + (1/2,0,0)``) and ``alpha = 1`` (cation at ``u/2``).
    Satisfies ``MatrixFreeStencilProtocol`` seamlessly for KPM, CheFSI, and Kubo workflows.
    """

    ANION_ALPHA: int = ANION_ALPHA
    CATION_ALPHA: int = CATION_ALPHA

    def __init__(
        self,
        repeat: int | Sequence[int],
        cation_bits: Optional[np.ndarray] = None,
        params: Any = PBS_CDS_SP3_SOC_MODEL,
        *,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        a_ref_A: Optional[float] = None,
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        core_cation: Optional[str] = None,
        barrier_cation: Optional[str] = None,
        include_nnn: bool = True,
        morphology: str = "rocksalt",
        anion_codes: Optional[np.ndarray] = None,
        cation_codes: Optional[np.ndarray] = None,
        passivation_shift_eV: Optional[float] = None,
        passivation_anion_shift_eV: Optional[float] = None,
        passivation_cation_shift_eV: Optional[float] = None,
        surface_anion_shift_eV: float = 0.0,
        surface_cation_shift_eV: float = 0.0,
        surface_material: str = "auto",
        onsite_anion_wall: Optional[np.ndarray] = None,
        onsite_anion_surface: Optional[np.ndarray] = None,
        onsite_cation_surface: Optional[np.ndarray] = None,
        hop_surface: Optional[np.ndarray] = None,
    ) -> None:
        if type(spin) is not bool:
            raise ValueError("spin must be a bool.")
        eff_soc = spin if atomic_soc is None else atomic_soc
        if type(eff_soc) is not bool:
            raise ValueError("atomic_soc must be a bool or None.")
        if eff_soc and not spin:
            raise ValueError("atomic_soc=True requires spin=True.")

        rep_arr = _normalize_repeat(repeat)
        nx, ny, nz = int(rep_arr[0]), int(rep_arr[1]), int(rep_arr[2])
        if (nx % nz != 0) or (ny % nz != 0):
            raise ValueError(
                f"Primitive-FCC rocksalt stencil requires nz dividing nx and ny; got repeat={(nx, ny, nz)}."
            )

        self.params: Any = params
        self.orbitals: Tuple[str, ...] = tuple(normalize_orbital(o) for o in params.orbitals)
        self.n_orb: int = len(self.orbitals)
        self.spin: int = 2 if spin else 1
        self.atomic_soc: bool = bool(eff_soc)
        self.local_dim: int = self.n_orb * self.spin
        self.repeat: Tuple[int, int, int] = (nx, ny, nz)
        self.grid_shape: Tuple[int, int, int] = (2 * nx, 2 * ny, nz)
        self.n_prim: int = int(2 * nx) * int(2 * ny) * int(nz)
        self.n_atoms: int = 2 * self.n_prim
        self.dimension: int = self.n_atoms * self.local_dim
        self.morphology: str = str(morphology)

        self.anion: str = str(params.anion)
        self.core_cation: str = params.cations[0] if core_cation is None else str(core_cation)
        self.barrier_cation: str = (
            (params.cations[1] if len(params.cations) > 1 else params.cations[0])
            if barrier_cation is None
            else str(barrier_cation)
        )
        if self.core_cation not in params.cations:
            raise ValueError(f"core_cation={self.core_cation!r} not in params.cations={params.cations}.")
        if self.barrier_cation not in params.cations:
            raise ValueError(f"barrier_cation={self.barrier_cation!r} not in params.cations={params.cations}.")

        if a_ref_A is None:
            a_ref = (
                float(params.a0_A[self.core_cation])
                if isinstance(params.a0_A, Mapping)
                else float(params.a0_A)
            )
        else:
            a_ref = float(a_ref_A)
        if not (math.isfinite(a_ref) and a_ref > 0.0):
            raise ValueError(f"a_ref_A must be finite and positive, got {a_ref!r}.")
        self.a_ref_A: float = a_ref

        self._idx_s: int = self.orbitals.index("s") if "s" in self.orbitals else -1
        self._idx_px: int = self.orbitals.index("px") if "px" in self.orbitals else -1
        self._idx_py: int = self.orbitals.index("py") if "py" in self.orbitals else -1
        self._idx_pz: int = self.orbitals.index("pz") if "pz" in self.orbitals else -1

        if (anion_codes is None) != (cation_codes is None):
            raise ValueError("anion_codes and cation_codes must either both be provided or both be None.")
        self._use_2bit: bool = (anion_codes is not None)

        if passivation_shift_eV is None:
            rec_an, rec_cat = recommended_rocksalt_passivation(params) if self._use_2bit else (0.0, 0.0)
            self.passivation_shift_eV: float = 0.0
            self.passivation_anion_shift_eV: float = (
                float(rec_an) if passivation_anion_shift_eV is None else float(passivation_anion_shift_eV)
            )
            self.passivation_cation_shift_eV: float = (
                float(rec_cat) if passivation_cation_shift_eV is None else float(passivation_cation_shift_eV)
            )
        else:
            self.passivation_shift_eV = float(passivation_shift_eV)
            self.passivation_anion_shift_eV = (
                self.passivation_shift_eV
                if passivation_anion_shift_eV is None
                else float(passivation_anion_shift_eV)
            )
            self.passivation_cation_shift_eV = (
                self.passivation_shift_eV
                if passivation_cation_shift_eV is None
                else float(passivation_cation_shift_eV)
            )
        self.surface_anion_shift_eV: float = float(surface_anion_shift_eV)
        self.surface_cation_shift_eV: float = float(surface_cation_shift_eV)
        for lbl, val in (
            ("passivation_shift_eV", self.passivation_shift_eV),
            ("passivation_anion_shift_eV", self.passivation_anion_shift_eV),
            ("passivation_cation_shift_eV", self.passivation_cation_shift_eV),
            ("surface_anion_shift_eV", self.surface_anion_shift_eV),
            ("surface_cation_shift_eV", self.surface_cation_shift_eV),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{lbl} must be finite, got {val!r}.")

        if not self._use_2bit:
            if cation_bits is None:
                bits = np.zeros((self.n_prim + 7) // 8, dtype=np.uint8)
            else:
                bits = np.ascontiguousarray(cation_bits, dtype=np.uint8).ravel()
                expected_bytes = (self.n_prim + 7) // 8
                if len(bits) != expected_bytes:
                    raise ValueError(
                        f"cation_bits length must be ceil(n_prim/8) = {expected_bytes}, got {len(bits)}."
                    )
                rem_bits = self.n_prim & 7
                if rem_bits != 0 and (bits[-1] & (~((1 << rem_bits) - 1) & 0xFF)) != 0:
                    bits = bits.copy()
                    bits[-1] = np.uint8(bits[-1] & ((1 << rem_bits) - 1))
            self.cation_bits: Optional[np.ndarray] = bits
            self.anion_codes: Optional[np.ndarray] = None
            self.cation_codes: Optional[np.ndarray] = None
            self._n_barrier_cations: int = int(np.sum(_POPCOUNT_LUT[self.cation_bits], dtype=np.int64))
            self._anion_code_counts: Tuple[int, int, int, int] = (0, self.n_prim, 0, 0)
            self._cation_code_counts: Tuple[int, int, int, int] = (
                0,
                self.n_prim - self._n_barrier_cations,
                self._n_barrier_cations,
                0,
            )
            self._has_vacuum: bool = False
            self._n_active_atoms: int = self.n_atoms
            self._surface_is_shell: bool = False
        else:
            self.cation_bits = None
            self.anion_codes = _sanitize_2bit_packed(anion_codes, self.n_prim, "anion_codes")  # type: ignore[arg-type]
            self.cation_codes = _sanitize_2bit_packed(cation_codes, self.n_prim, "cation_codes")  # type: ignore[arg-type]
            self._anion_code_counts = count_2bit_codes(self.anion_codes, self.n_prim)
            self._cation_code_counts = count_2bit_codes(self.cation_codes, self.n_prim)
            n_vac_an = self._anion_code_counts[0]
            n_vac_cat, _, n_shell_cat, n_surf_cat = self._cation_code_counts
            self._has_vacuum = (n_vac_an + n_vac_cat) > 0
            self._n_active_atoms = self.n_atoms - (n_vac_an + n_vac_cat)
            sm = str(surface_material).strip().lower()
            if sm == "auto":
                self._surface_is_shell = (n_shell_cat > 0)
            elif sm == "core":
                self._surface_is_shell = False
            elif sm in ("shell", "barrier", "wall"):
                self._surface_is_shell = True
            else:
                raise ValueError(f"surface_material must be 'auto', 'core', or 'shell', got {surface_material!r}.")
            self._n_barrier_cations = int(n_shell_cat + (n_surf_cat if self._surface_is_shell else 0))
            if (self.passivation_anion_shift_eV != 0.0 or self.passivation_cation_shift_eV != 0.0) and (
                min(self._idx_s, self._idx_px, self._idx_py, self._idx_pz) < 0
            ):
                raise ValueError(
                    "Non-zero octahedral missing-bond sp passivation requires s, px, py, pz in orbitals."
                )

        # Onsite + atomic SOC blocks
        self.onsite_anion: np.ndarray = np.ascontiguousarray(
            atomic_onsite_soc_block(
                params.onsite[self.anion], params.soc[self.anion], self.orbitals,
                spin=spin, atomic_soc=self.atomic_soc, element_label=self.anion,
            ),
            dtype=np.complex128,
        )
        self.onsite_core: np.ndarray = np.ascontiguousarray(
            atomic_onsite_soc_block(
                params.onsite[self.core_cation], params.soc[self.core_cation], self.orbitals,
                spin=spin, atomic_soc=self.atomic_soc, element_label=self.core_cation,
            ),
            dtype=np.complex128,
        )
        self.onsite_wall: np.ndarray = np.ascontiguousarray(
            atomic_onsite_soc_block(
                params.onsite[self.barrier_cation], params.soc[self.barrier_cation], self.orbitals,
                spin=spin, atomic_soc=self.atomic_soc, element_label=self.barrier_cation,
            ),
            dtype=np.complex128,
        )

        # 6 octahedral 1st-NN hopping tables (6, n_orb, n_orb) float64: directed anion -> cation
        hop_core = np.empty((6, self.n_orb, self.n_orb), dtype=np.float64)
        hop_wall = np.empty((6, self.n_orb, self.n_orb), dtype=np.float64)
        for b in range(6):
            hop_core[b] = _sk_block_from_channel_dict(self.orbitals, params.sk[self.core_cation], RS_NN_DIRS[b])
            hop_wall[b] = _sk_block_from_channel_dict(self.orbitals, params.sk[self.barrier_cation], RS_NN_DIRS[b])
        self.hop_core: np.ndarray = np.ascontiguousarray(hop_core, dtype=np.float64)
        self.hop_wall: np.ndarray = np.ascontiguousarray(hop_wall, dtype=np.float64)

        eye_loc = np.eye(self.local_dim, dtype=np.complex128)
        ons_an_wall = self.onsite_anion.copy() if onsite_anion_wall is None else np.ascontiguousarray(onsite_anion_wall, dtype=np.complex128)
        ons_an_surf = (
            (ons_an_wall if self._surface_is_shell else self.onsite_anion) + self.surface_anion_shift_eV * eye_loc
            if onsite_anion_surface is None
            else np.ascontiguousarray(onsite_anion_surface, dtype=np.complex128)
        )
        ons_cat_surf = (
            (self.onsite_wall if self._surface_is_shell else self.onsite_core) + self.surface_cation_shift_eV * eye_loc
            if onsite_cation_surface is None
            else np.ascontiguousarray(onsite_cation_surface, dtype=np.complex128)
        )
        hop_surf = (
            (self.hop_wall.copy() if self._surface_is_shell else self.hop_core.copy())
            if hop_surface is None
            else np.ascontiguousarray(hop_surface, dtype=np.float64)
        )
        for name_m, mat in (
            ("onsite_anion_wall", ons_an_wall),
            ("onsite_anion_surface", ons_an_surf),
            ("onsite_cation_surface", ons_cat_surf),
        ):
            if mat.shape != (self.local_dim, self.local_dim):
                raise ValueError(f"{name_m} must have shape {(self.local_dim, self.local_dim)}.")
            if float(np.max(np.abs(mat - mat.conj().T))) > 1e-12:
                raise ValueError(f"{name_m} must be Hermitian.")
        if hop_surf.shape != (6, self.n_orb, self.n_orb):
            raise ValueError(f"hop_surface must have shape {(6, self.n_orb, self.n_orb)}.")

        self.onsite_anion_wall: np.ndarray = ons_an_wall
        self.onsite_anion_surface: np.ndarray = ons_an_surf
        self.onsite_cation_surface: np.ndarray = ons_cat_surf
        self.hop_surface: np.ndarray = hop_surf

        self._onsite_an_tbl: np.ndarray = np.ascontiguousarray(
            np.stack([self.onsite_anion, self.onsite_anion_wall, self.onsite_anion_surface], axis=0),
            dtype=np.complex128,
        )
        self._onsite_cat_tbl: np.ndarray = np.ascontiguousarray(
            np.stack([self.onsite_core, self.onsite_wall, self.onsite_cation_surface], axis=0),
            dtype=np.complex128,
        )
        self._hop_nn_tbl: np.ndarray = np.ascontiguousarray(
            np.stack([self.hop_core, self.hop_wall, self.hop_surface], axis=0),
            dtype=np.float64,
        )

        # Optional 12 2nd-NN same-sublattice hopping tables
        nnn_sk = getattr(params, "nnn_sk", None)
        if nnn_sk is None:
            nnn_sk = getattr(params, "sk_nnn", None)
        self.has_nnn: bool = bool(include_nnn and nnn_sk is not None)

        spin_eye = np.eye(self.spin, dtype=np.float64)
        self._hop_nn_spin_T: Tuple[np.ndarray, np.ndarray, np.ndarray] = tuple(  # type: ignore[assignment]
            np.ascontiguousarray(
                np.stack([np.kron(self._hop_nn_tbl[ci, b], spin_eye).T for b in range(6)], axis=0),
                dtype=np.float64,
            )
            for ci in range(3)
        )
        self._hop_nn_spin: Tuple[np.ndarray, np.ndarray, np.ndarray] = tuple(  # type: ignore[assignment]
            np.ascontiguousarray(
                np.stack([np.kron(self._hop_nn_tbl[ci, b], spin_eye) for b in range(6)], axis=0),
                dtype=np.float64,
            )
            for ci in range(3)
        )

        if self.has_nnn:
            assert nnn_sk is not None
            hop_nnn_an = np.empty((12, self.n_orb, self.n_orb), dtype=np.float64)
            hop_nnn_c0 = np.empty((12, self.n_orb, self.n_orb), dtype=np.float64)
            hop_nnn_c1 = np.empty((12, self.n_orb, self.n_orb), dtype=np.float64)
            for m in range(12):
                hop_nnn_an[m] = _sk_block_from_channel_dict(self.orbitals, nnn_sk[self.anion], RS_NNN_DIRS[m])
                hop_nnn_c0[m] = _sk_block_from_channel_dict(self.orbitals, nnn_sk[self.core_cation], RS_NNN_DIRS[m])
                hop_nnn_c1[m] = _sk_block_from_channel_dict(self.orbitals, nnn_sk[self.barrier_cation], RS_NNN_DIRS[m])
            # Symmetric cross-species average guarantees exact Hermiticity at core/shell interfaces
            hop_nnn_mix = 0.5 * (hop_nnn_c0 + hop_nnn_c1)
            self.hop_nnn_anion: Optional[np.ndarray] = np.ascontiguousarray(hop_nnn_an, dtype=np.float64)
            self.hop_nnn_cat_tbl: Optional[np.ndarray] = np.ascontiguousarray(
                np.stack([hop_nnn_c0, hop_nnn_c1, hop_nnn_mix], axis=0),
                dtype=np.float64,
            )
            self._hop_nnn_an_spin_T: Optional[np.ndarray] = np.ascontiguousarray(
                np.stack([np.kron(hop_nnn_an[m], spin_eye).T for m in range(12)], axis=0),
                dtype=np.float64,
            )
            self._hop_nnn_cat_spin_T: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = tuple(  # type: ignore[assignment]
                np.ascontiguousarray(
                    np.stack([np.kron(self.hop_nnn_cat_tbl[pi, m], spin_eye).T for m in range(12)], axis=0),
                    dtype=np.float64,
                )
                for pi in range(3)
            )
        else:
            self.hop_nnn_anion = None
            self.hop_nnn_cat_tbl = None
            self._hop_nnn_an_spin_T = None
            self._hop_nnn_cat_spin_T = None

        # Octahedral missing-bond sp projectors (6, local_dim, local_dim)
        if min(self._idx_s, self._idx_px, self._idx_py, self._idx_pz) >= 0:
            self._octa_proj_an_unit: Optional[np.ndarray] = np.ascontiguousarray(
                np.stack(
                    [_octahedral_sp_projector(self.orbitals, self.spin, ax, sig) for ax, sig in RS_NN_AXIS_SIGN],
                    axis=0,
                ),
                dtype=np.float64,
            )
            self._octa_proj_cat_unit: Optional[np.ndarray] = np.ascontiguousarray(
                np.stack(
                    [_octahedral_sp_projector(self.orbitals, self.spin, ax, -sig) for ax, sig in RS_NN_AXIS_SIGN],
                    axis=0,
                ),
                dtype=np.float64,
            )
        else:
            self._octa_proj_an_unit = None
            self._octa_proj_cat_unit = None

        self.bond_offsets: np.ndarray = RS_NN_OFFSETS.copy()
        self.bond_du: np.ndarray = RS_NN_DU.copy()
        self.nnn_offsets: np.ndarray = RS_NNN_OFFSETS.copy()
        self.nnn_du: np.ndarray = RS_NNN_DU.copy()

        # Lazy GPU state
        self._on_gpu: bool = False
        self._gpu_cation_bits: Any = None
        self._gpu_anion_codes: Any = None
        self._gpu_cation_codes: Any = None
        self._gpu_tables: Dict[str, Dict[str, Any]] = {}
        self._gpu_kernels: Dict[str, Dict[str, Any]] = {}

        # k-point Bloch phases
        self.k_frac: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._is_gamma: bool = True
        self.bond_phases: np.ndarray = np.ones(6, dtype=np.complex128)
        self.nnn_bond_phases: np.ndarray = np.ones(12, dtype=np.complex128)
        self.set_k_frac(k_frac)

    # -----------------------------------------------------------------------
    # Constructors
    # -----------------------------------------------------------------------

    @classmethod
    def from_bulk(
        cls,
        repeat: int | Sequence[int] = 4,
        params: Any = PBS_CDS_SP3_SOC_MODEL,
        *,
        bulk_cation: Optional[str] = None,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        a_ref_A: Optional[float] = None,
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        include_nnn: bool = True,
    ) -> "MatrixFreeRocksaltStencil":
        """Construct a periodic bulk rocksalt stencil with zero geometry allocation."""
        rep = _normalize_repeat(repeat)
        n_prim = int(2 * rep[0]) * int(2 * rep[1]) * int(rep[2])
        n_bytes = (n_prim + 7) // 8
        core_c = params.cations[0]
        wall_c = params.cations[1] if len(params.cations) > 1 else core_c
        bc = core_c if bulk_cation is None else str(bulk_cation)
        if bc == core_c:
            bits = np.zeros(n_bytes, dtype=np.uint8)
        elif bc == wall_c:
            bits = np.full(n_bytes, 0xFF, dtype=np.uint8)
            rem = n_prim & 7
            if rem != 0:
                bits[-1] = np.uint8((1 << rem) - 1)
        else:
            raise ValueError(f"bulk_cation={bc!r} not in ({core_c!r}, {wall_c!r}).")
        return cls(
            (int(rep[0]), int(rep[1]), int(rep[2])),
            bits,
            params,
            k_frac=k_frac,
            a_ref_A=a_ref_A,
            spin=spin,
            atomic_soc=atomic_soc,
            core_cation=core_c,
            barrier_cation=wall_c,
            include_nnn=include_nnn,
            morphology="bulk_rocksalt",
        )

    @classmethod
    def from_2bit_masks(
        cls,
        repeat: int | Sequence[int],
        anion_codes: np.ndarray,
        cation_codes: np.ndarray,
        params: Any = PBS_CDS_SP3_SOC_MODEL,
        *,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        a_ref_A: Optional[float] = None,
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        core_cation: Optional[str] = None,
        barrier_cation: Optional[str] = None,
        include_nnn: bool = True,
        morphology: str = "rocksalt_qd_2bit",
        passivation_shift_eV: Optional[float] = None,
        passivation_anion_shift_eV: Optional[float] = None,
        passivation_cation_shift_eV: Optional[float] = None,
        surface_anion_shift_eV: float = 0.0,
        surface_cation_shift_eV: float = 0.0,
        surface_material: str = "auto",
        onsite_anion_wall: Optional[np.ndarray] = None,
        onsite_anion_surface: Optional[np.ndarray] = None,
        onsite_cation_surface: Optional[np.ndarray] = None,
        hop_surface: Optional[np.ndarray] = None,
    ) -> "MatrixFreeRocksaltStencil":
        """Construct a 2-bit vacuum/core-shell/passivated rocksalt stencil."""
        return cls(
            repeat,
            None,
            params,
            k_frac=k_frac,
            a_ref_A=a_ref_A,
            spin=spin,
            atomic_soc=atomic_soc,
            core_cation=core_cation,
            barrier_cation=barrier_cation,
            include_nnn=include_nnn,
            morphology=morphology,
            anion_codes=anion_codes,
            cation_codes=cation_codes,
            passivation_shift_eV=passivation_shift_eV,
            passivation_anion_shift_eV=passivation_anion_shift_eV,
            passivation_cation_shift_eV=passivation_cation_shift_eV,
            surface_anion_shift_eV=surface_anion_shift_eV,
            surface_cation_shift_eV=surface_cation_shift_eV,
            surface_material=surface_material,
            onsite_anion_wall=onsite_anion_wall,
            onsite_anion_surface=onsite_anion_surface,
            onsite_cation_surface=onsite_cation_surface,
            hop_surface=hop_surface,
        )

    # -----------------------------------------------------------------------
    # k-point / Bloch phase management
    # -----------------------------------------------------------------------

    def set_k_frac(self, k_frac: Sequence[float]) -> None:
        """Update fractional supercell Bloch wavevector ``k_frac`` and 1st/2nd-NN bond phases."""
        k = np.asarray(k_frac, dtype=np.float64)
        if k.shape != (3,) or not np.isfinite(k).all():
            raise ValueError("k_frac must be a finite 3-vector.")
        k = np.remainder(k, 1.0)
        self.k_frac = (float(k[0]), float(k[1]), float(k[2]))
        self._is_gamma = bool(np.all(np.abs(k) < 1e-15))

        if self._is_gamma:
            self.bond_phases = np.ones(6, dtype=np.complex128)
            self.nnn_bond_phases = np.ones(12, dtype=np.complex128)
        else:
            nx, ny, nz = self.repeat
            ang_nn = (2.0 * np.pi) * (
                k[0] * RS_NN_DU[:, 0] / (2.0 * nx)
                + k[1] * RS_NN_DU[:, 1] / (2.0 * ny)
                + k[2] * RS_NN_DU[:, 2] / (2.0 * nz)
            )
            ang_nnn = (2.0 * np.pi) * (
                k[0] * RS_NNN_DU[:, 0] / (2.0 * nx)
                + k[1] * RS_NNN_DU[:, 1] / (2.0 * ny)
                + k[2] * RS_NNN_DU[:, 2] / (2.0 * nz)
            )
            self.bond_phases = np.ascontiguousarray(np.exp(1j * ang_nn), dtype=np.complex128)
            self.nnn_bond_phases = np.ascontiguousarray(np.exp(1j * ang_nnn), dtype=np.complex128)

        if self._on_gpu and self._gpu_tables:
            cp = _import_cupy()
            for key, tbl in self._gpu_tables.items():
                cdt = cp.complex64 if key == "c64" else cp.complex128
                tbl["bond_phases"] = cp.asarray(self.bond_phases, dtype=cdt)
                tbl["nnn_phases"] = cp.asarray(self.nnn_bond_phases, dtype=cdt)

    # -----------------------------------------------------------------------
    # Introspection properties & vacuum masking
    # -----------------------------------------------------------------------

    @property
    def is_2bit(self) -> bool:
        return self._use_2bit

    @property
    def has_vacuum(self) -> bool:
        return self._has_vacuum

    @property
    def n_active_atoms(self) -> int:
        return self._n_active_atoms

    @property
    def n_active_dofs(self) -> int:
        return self._n_active_atoms * self.local_dim

    @property
    def mask_nbytes(self) -> int:
        if self._use_2bit:
            assert self.anion_codes is not None and self.cation_codes is not None
            return int(self.anion_codes.nbytes + self.cation_codes.nbytes)
        assert self.cation_bits is not None
        return int(self.cation_bits.nbytes)

    @property
    def n_barrier_cations(self) -> int:
        return self._n_barrier_cations

    @property
    def n_core_cations(self) -> int:
        return (self.n_prim - self._cation_code_counts[0]) - self._n_barrier_cations

    @property
    def xbar_actual(self) -> float:
        n_act_cat = self.n_prim - self._cation_code_counts[0]
        return float(self._n_barrier_cations) / float(n_act_cat) if n_act_cat > 0 else 0.0

    @property
    def is_on_gpu(self) -> bool:
        return self._on_gpu

    def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
        itemsize = int(np.dtype(dtype).itemsize)
        return int(2 * self.dimension * itemsize + self.mask_nbytes)

    def active_atom_mask_slice(self, p1_start: int, p1_end: int) -> np.ndarray:
        n1, n2, n0 = self.grid_shape
        s1 = max(0, int(p1_start))
        e1 = min(n1, int(p1_end))
        if e1 <= s1:
            return np.empty((0, n2, n0, 2), dtype=bool)
        if not self._has_vacuum:
            return np.ones((e1 - s1, n2, n0, 2), dtype=bool)
        assert self.anion_codes is not None and self.cation_codes is not None
        slice_cells = n2 * n0
        c_start = s1 * slice_cells
        c_end = e1 * slice_cells
        b_start = c_start >> 2
        b_end = (c_end + 3) >> 2
        offset = c_start - (b_start << 2)
        n_unpack = (b_end - b_start) * 4
        an_c = unpack_2bit(self.anion_codes[b_start:b_end], n_unpack)[offset : offset + (c_end - c_start)]
        cat_c = unpack_2bit(self.cation_codes[b_start:b_end], n_unpack)[offset : offset + (c_end - c_start)]
        out = np.empty((e1 - s1, n2, n0, 2), dtype=bool)
        out[..., 0] = (an_c != SITE_VACUUM).reshape(e1 - s1, n2, n0)
        out[..., 1] = (cat_c != SITE_VACUUM).reshape(e1 - s1, n2, n0)
        return out

    def active_atom_mask_cpu(self) -> np.ndarray:
        if not self._has_vacuum:
            return np.ones((*self.grid_shape, 2), dtype=bool)
        return self.active_atom_mask_slice(0, self.grid_shape[0])

    def zero_vacuum_inplace(self, vec: Any, backend: str = "auto") -> None:
        if not self._has_vacuum:
            return
        bk = str(backend).strip().lower()
        is_numpy = isinstance(vec, np.ndarray)
        use_gpu = (not is_numpy) if bk == "auto" else (bk == "gpu")
        if bk not in ("auto", "cpu", "gpu"):
            raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpu', or 'gpu'.")

        grid_full = (*self.grid_shape, 2, self.local_dim)
        if vec.shape in ((self.dimension,), grid_full):
            n_batch = 1
        elif vec.ndim == 2 and vec.shape[1] == self.dimension:
            n_batch = int(vec.shape[0])
        elif vec.ndim == 6 and vec.shape[1:] == grid_full:
            n_batch = int(vec.shape[0])
        else:
            raise ValueError(f"Incompatible vec shape {vec.shape} for dimension {self.dimension}.")
        if n_batch == 0:
            return

        if use_gpu:
            _import_cupy()
            if not vec.flags.c_contiguous:
                raise ValueError("vec must be C-contiguous for GPU zero_vacuum_inplace.")
            _, _, kernels = self._ensure_gpu_dtype(vec.dtype)
            grid, block = self._gpu_launch_dims()
            kernels["zero_vacuum"](
                grid,
                block,
                (
                    vec,
                    self._gpu_anion_codes,
                    self._gpu_cation_codes,
                    np.int64(self.n_prim),
                    np.int64(n_batch),
                ),
            )
            return

        v_view = vec.reshape(n_batch, *self.grid_shape, 2, self.local_dim)
        n1, n2, n0 = self.grid_shape
        slice_cells = n2 * n0
        chunk_p1 = max(4, min(n1, (1_048_576 // max(1, slice_cells)) // 4 * 4 or 4))
        for p1_s in range(0, n1, chunk_p1):
            p1_e = min(n1, p1_s + chunk_p1)
            vac = ~self.active_atom_mask_slice(p1_s, p1_e)
            if np.any(vac):
                v_view[:, p1_s:p1_e, :, :, :, :][:, vac, :] = 0

    def cuda_kernel_source(self, dtype: Any = np.complex64) -> str:
        return build_rocksalt_cuda_kernel_source(
            dtype,
            n_orb=self.n_orb,
            n_spin=self.spin,
            has_nnn=self.has_nnn,
            idx_s=self._idx_s,
            idx_px=self._idx_px,
            idx_py=self._idx_py,
            idx_pz=self._idx_pz,
        )

    # -----------------------------------------------------------------------
    # Rigorous Analytic Gershgorin / Block-Gershgorin Spectral Bounds
    # -----------------------------------------------------------------------

    def estimate_spectral_bounds(self, margin: float = 0.05) -> Tuple[float, float]:
        """Return rigorous O(1) Gershgorin / block-Gershgorin spectral bounds ``(e_min, e_max)``."""
        m_val = float(margin)
        if not (math.isfinite(m_val) and m_val >= 0.0):
            raise ValueError(f"margin must be finite and >= 0, got {margin!r}.")

        elem_lo, elem_hi = math.inf, -math.inf
        blk_lo, blk_hi = math.inf, -math.inf

        def _upd(ons: np.ndarray, hop_row_l1: np.ndarray, spec_rad: float) -> None:
            nonlocal elem_lo, elem_hi, blk_lo, blk_hi
            diag = np.real(np.diag(ons))
            off_ons = np.sum(np.abs(ons), axis=1) - np.abs(np.diag(ons))
            rad = off_ons + np.repeat(hop_row_l1, self.spin)
            elem_lo = min(elem_lo, float(np.min(diag - rad)))
            elem_hi = max(elem_hi, float(np.max(diag + rad)))
            ev = np.linalg.eigvalsh(ons)
            blk_lo = min(blk_lo, float(ev[0]) - spec_rad)
            blk_hi = max(blk_hi, float(ev[-1]) + spec_rad)

        if self._has_vacuum:
            elem_lo = min(elem_lo, 0.0)
            elem_hi = max(elem_hi, 0.0)
            blk_lo = min(blk_lo, 0.0)
            blk_hi = max(blk_hi, 0.0)

        active_an_codes = [c for c in (1, 2, 3) if self._anion_code_counts[c] > 0]
        active_cat_codes = [c for c in (1, 2, 3) if self._cation_code_counts[c] > 0]
        mask_list = list(range(64)) if self._has_vacuum else [0]

        # NN per-bond norms
        an_nn_l1 = np.zeros((6, self.n_orb), dtype=np.float64)
        an_nn_spec = np.zeros(6, dtype=np.float64)
        for cc in active_cat_codes:
            h_cc = self._hop_nn_tbl[cc - 1]
            an_nn_l1 = np.maximum(an_nn_l1, np.sum(np.abs(h_cc), axis=2))
            for b in range(6):
                an_nn_spec[b] = max(an_nn_spec[b], float(np.linalg.norm(h_cc[b], ord=2)))

        # 2nd-NN norms
        an_nnn_l1 = np.zeros(self.n_orb, dtype=np.float64)
        an_nnn_spec = 0.0
        cat_nnn_l1_by_w = [np.zeros(self.n_orb, dtype=np.float64), np.zeros(self.n_orb, dtype=np.float64)]
        cat_nnn_spec_by_w = [0.0, 0.0]
        if self.has_nnn:
            assert self.hop_nnn_anion is not None and self.hop_nnn_cat_tbl is not None
            an_nnn_l1 = np.sum(np.abs(self.hop_nnn_anion), axis=(0, 2))
            an_nnn_spec = sum(float(np.linalg.norm(self.hop_nnn_anion[m], ord=2)) for m in range(12))
            has_w = [
                any(c == 1 or (c == 3 and not self._surface_is_shell) for c in active_cat_codes),
                any(c == 2 or (c == 3 and self._surface_is_shell) for c in active_cat_codes),
            ]
            for sw in (0, 1):
                if not has_w[sw]:
                    continue
                pair_candidates = [sw] + ([2] if has_w[1 - sw] else [])
                l1_per_m = np.zeros((12, self.n_orb), dtype=np.float64)
                spec_per_m = np.zeros(12, dtype=np.float64)
                for pi in pair_candidates:
                    hm = self.hop_nnn_cat_tbl[pi]
                    l1_per_m = np.maximum(l1_per_m, np.sum(np.abs(hm), axis=2))
                    for m in range(12):
                        spec_per_m[m] = max(spec_per_m[m], float(np.linalg.norm(hm[m], ord=2)))
                cat_nnn_l1_by_w[sw] = np.sum(l1_per_m, axis=0)
                cat_nnn_spec_by_w[sw] = float(np.sum(spec_per_m))

        for ac in active_an_codes:
            ons_base = self._onsite_an_tbl[ac - 1]
            for miss_mask in mask_list:
                ons = ons_base
                if miss_mask != 0 and self.passivation_anion_shift_eV != 0.0:
                    assert self._octa_proj_an_unit is not None
                    p_sum = np.zeros((self.local_dim, self.local_dim), dtype=np.float64)
                    for b in range(6):
                        if miss_mask & (1 << b):
                            p_sum += self._octa_proj_an_unit[b]
                    ons = ons_base + self.passivation_anion_shift_eV * p_sum
                l1_row = an_nnn_l1.copy()
                spec_r = an_nnn_spec
                if active_cat_codes:
                    for b in range(6):
                        if not (miss_mask & (1 << b)):
                            l1_row += an_nn_l1[b]
                            spec_r += an_nn_spec[b]
                _upd(ons, l1_row, spec_r)

        for cc in active_cat_codes:
            ons_base = self._onsite_cat_tbl[cc - 1]
            h_cc = self._hop_nn_tbl[cc - 1]
            cat_b_l1 = np.sum(np.abs(h_cc), axis=1)  # (6, n_orb)
            cat_b_spec = np.array([float(np.linalg.norm(h_cc[b], ord=2)) for b in range(6)])
            sw = 1 if (cc == 2 or (cc == 3 and self._surface_is_shell)) else 0
            for miss_mask in mask_list:
                ons = ons_base
                if miss_mask != 0 and self.passivation_cation_shift_eV != 0.0:
                    assert self._octa_proj_cat_unit is not None
                    p_sum = np.zeros((self.local_dim, self.local_dim), dtype=np.float64)
                    for b in range(6):
                        if miss_mask & (1 << b):
                            p_sum += self._octa_proj_cat_unit[b]
                    ons = ons_base + self.passivation_cation_shift_eV * p_sum
                l1_row = cat_nnn_l1_by_w[sw].copy()
                spec_r = cat_nnn_spec_by_w[sw]
                if active_an_codes:
                    for b in range(6):
                        if not (miss_mask & (1 << b)):
                            l1_row += cat_b_l1[b]
                            spec_r += cat_b_spec[b]
                _upd(ons, l1_row, spec_r)

        if not math.isfinite(elem_lo):
            elem_lo, elem_hi, blk_lo, blk_hi = -1.0, 1.0, -1.0, 1.0

        e_lo_raw = max(elem_lo, blk_lo)
        e_hi_raw = min(elem_hi, blk_hi)
        center = 0.5 * (e_lo_raw + e_hi_raw)
        half_w = 0.5 * (e_hi_raw - e_lo_raw)
        half_padded = half_w * (1.0 + m_val) if half_w > 0.0 else max(m_val, 1e-6)
        return (float(center - half_padded), float(center + half_padded))

    def spectral_bounds_gershgorin(self, margin: float = 0.05) -> Tuple[float, float]:
        """Alias for ``estimate_spectral_bounds(margin)``."""
        return self.estimate_spectral_bounds(margin=margin)

    # -----------------------------------------------------------------------
    # Fast Vectorized NumPy CPU Backend (1-bit, 2-bit, NNN, batch, velocity)
    # -----------------------------------------------------------------------

    def _resolve_cpu_view(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...], np.dtype]:
        arr = np.asarray(x)
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if arr.shape == (self.dimension,):
            orig_shape = (self.dimension,)
        elif arr.shape == grid_full:
            orig_shape = grid_full
        else:
            raise ValueError(f"Expected input shape ({self.dimension},) or {grid_full}, got {arr.shape}.")
        work_dtype = (
            np.dtype(np.complex64)
            if arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32))
            else np.dtype(np.complex128)
        )
        return arr.astype(work_dtype, copy=False).reshape(grid_full), orig_shape, work_dtype

    def _resolve_cpu_batch_view(self, X: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...], np.dtype]:
        arr = np.asarray(X)
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if arr.ndim == 2 and arr.shape[1] == self.dimension:
            orig_shape = arr.shape
            n_batch = int(arr.shape[0])
        elif arr.ndim == 6 and arr.shape[1:] == grid_full:
            orig_shape = arr.shape
            n_batch = int(arr.shape[0])
        else:
            raise ValueError(f"Expected batch shape (B, {self.dimension}) or (B, *grid_full), got {arr.shape}.")
        work_dtype = (
            np.dtype(np.complex64)
            if arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32))
            else np.dtype(np.complex128)
        )
        return arr.astype(work_dtype, copy=False).reshape(n_batch, *grid_full), orig_shape, work_dtype

    def _matvec_cpu_core(
        self,
        x_batch: np.ndarray,
        cdt: np.dtype,
        *,
        velocity_axis: Optional[int] = None,
    ) -> np.ndarray:
        n_batch = int(x_batch.shape[0])
        if n_batch == 0:
            return np.empty_like(x_batch)

        ldim = self.local_dim
        n_prim = self.n_prim
        is_vel = velocity_axis is not None

        if is_vel:
            ax = int(velocity_axis)
            if ax not in (0, 1, 2):
                raise ValueError(f"axis must be 0, 1, or 2; got {velocity_axis!r}.")
            d_nn = (0.5 * self.a_ref_A) * RS_NN_DIRS[:, ax]
            eff_nn = ((1j * d_nn) * self.bond_phases).astype(cdt, copy=False)
            d_nnn = (0.5 * self.a_ref_A) * RS_NNN_DU[:, ax].astype(np.float64)
            eff_nnn = ((1j * d_nnn) * self.nnn_bond_phases).astype(cdt, copy=False)
            nn_active_list = [b for b in range(6) if d_nn[b] != 0.0]
            nnn_active_list = [m for m in range(12) if d_nnn[m] != 0.0]
            apply_phase = True
        else:
            eff_nn = self.bond_phases.astype(cdt, copy=False)
            eff_nnn = self.nnn_bond_phases.astype(cdt, copy=False)
            nn_active_list = list(range(6))
            nnn_active_list = list(range(12))
            apply_phase = not self._is_gamma

        x_an = x_batch[..., 0, :]
        x_cat = x_batch[..., 1, :]
        x_an_flat = x_an.reshape(n_batch, n_prim, ldim)
        x_cat_flat = x_cat.reshape(n_batch, n_prim, ldim)

        y_batch = np.zeros_like(x_batch)
        y_an = y_batch[..., 0, :]
        y_cat = y_batch[..., 1, :]
        y_an_flat = y_an.reshape(n_batch, n_prim, ldim)
        y_cat_flat = y_cat.reshape(n_batch, n_prim, ldim)

        if self._use_2bit:
            assert self.anion_codes is not None and self.cation_codes is not None
            an_c = unpack_2bit(self.anion_codes, n_prim)
            cat_c = unpack_2bit(self.cation_codes, n_prim)
        else:
            assert self.cation_bits is not None
            an_c = np.full(n_prim, SITE_CORE, dtype=np.uint8)
            is_w = np.unpackbits(self.cation_bits, bitorder="little")[:n_prim].astype(bool, copy=False)
            cat_c = np.where(is_w, np.uint8(SITE_SHELL), np.uint8(SITE_CORE))

        an_active = an_c != SITE_VACUUM
        cat_active = cat_c != SITE_VACUUM
        an_masks = [an_c == c for c in (1, 2, 3)]
        cat_masks = [cat_c == c for c in (1, 2, 3)]
        an_has = [bool(self._anion_code_counts[c] > 0) for c in (1, 2, 3)]
        cat_has = [bool(self._cation_code_counts[c] > 0) for c in (1, 2, 3)]

        # Mask vacuum DOFs on inputs so vacuum sites never hop into active neighbors
        if self._anion_code_counts[0] > 0:
            x_an_m = x_an.copy()
            x_an_m.reshape(n_batch, n_prim, ldim)[:, ~an_active, :] = 0
        else:
            x_an_m = x_an

        if self._cation_code_counts[0] > 0:
            x_cat_m = x_cat.copy()
            x_cat_m.reshape(n_batch, n_prim, ldim)[:, ~cat_active, :] = 0
        else:
            x_cat_m = x_cat

        # 1. Onsite + atomic SOC
        if not is_vel:
            for ci in range(3):
                if an_has[ci]:
                    ons_T = np.ascontiguousarray(self._onsite_an_tbl[ci].T, dtype=cdt)
                    y_an_flat[:, an_masks[ci], :] = x_an_flat[:, an_masks[ci], :] @ ons_T
                if cat_has[ci]:
                    ons_T = np.ascontiguousarray(self._onsite_cat_tbl[ci].T, dtype=cdt)
                    y_cat_flat[:, cat_masks[ci], :] = x_cat_flat[:, cat_masks[ci], :] @ ons_T

        # 2. 6 octahedral 1st-NN bonds + missing-bond sp passivation
        buf_flat = np.empty((n_batch, n_prim, ldim), dtype=cdt)
        buf_grid = buf_flat.reshape(n_batch, *self.grid_shape, ldim)
        an_c_grid = an_c.reshape(self.grid_shape)
        cat_c_grid = cat_c.reshape(self.grid_shape)

        for b in nn_active_list:
            dp1, dp2, dp0 = (int(v) for v in RS_NN_OFFSETS[b])
            ep = eff_nn[b]
            ep_conj = np.conj(ep)

            # (a) ANION row <- cation neighbor at p + dp_b
            buf_flat.fill(0)
            for ci in range(3):
                if cat_has[ci]:
                    T_T = self._hop_nn_spin_T[ci][b].astype(cdt, copy=False)
                    buf_flat[:, cat_masks[ci], :] = x_cat_flat[:, cat_masks[ci], :] @ T_T
            if apply_phase:
                buf_flat *= ep

            if dp1 == 0 and dp2 == 0 and dp0 == 0:
                rolled_flat = buf_flat
                nb_cat_c = cat_c
            else:
                rolled_flat = np.roll(buf_grid, shift=(-dp1, -dp2, -dp0), axis=(1, 2, 3)).reshape(
                    n_batch, n_prim, ldim
                )
                nb_cat_c = np.roll(cat_c_grid, shift=(-dp1, -dp2, -dp0), axis=(0, 1, 2)).ravel()

            if self._anion_code_counts[0] > 0:
                y_an_flat[:, an_active, :] += rolled_flat[:, an_active, :]
            else:
                y_an_flat += rolled_flat

            if (not is_vel) and self.passivation_anion_shift_eV != 0.0 and self._cation_code_counts[0] > 0:
                miss_an = an_active & (nb_cat_c == SITE_VACUUM)
                if np.any(miss_an):
                    assert self._octa_proj_an_unit is not None
                    P_an = (self.passivation_anion_shift_eV * self._octa_proj_an_unit[b]).astype(cdt, copy=False)
                    y_an_flat[:, miss_an, :] += x_an_flat[:, miss_an, :] @ P_an

            # (b) CATION row <- anion neighbor at p - dp_b
            if dp1 == 0 and dp2 == 0 and dp0 == 0:
                x_an_nb_flat = x_an_m.reshape(n_batch, n_prim, ldim)
                nb_an_c = an_c
            else:
                x_an_nb_flat = np.roll(x_an_m, shift=(dp1, dp2, dp0), axis=(1, 2, 3)).reshape(
                    n_batch, n_prim, ldim
                )
                nb_an_c = np.roll(an_c_grid, shift=(dp1, dp2, dp0), axis=(0, 1, 2)).ravel()

            for ci in range(3):
                if cat_has[ci]:
                    T = self._hop_nn_spin[ci][b].astype(cdt, copy=False)
                    contrib = x_an_nb_flat[:, cat_masks[ci], :] @ T
                    if apply_phase:
                        contrib *= ep_conj
                    y_cat_flat[:, cat_masks[ci], :] += contrib

            if (not is_vel) and self.passivation_cation_shift_eV != 0.0 and self._anion_code_counts[0] > 0:
                miss_cat = cat_active & (nb_an_c == SITE_VACUUM)
                if np.any(miss_cat):
                    assert self._octa_proj_cat_unit is not None
                    P_cat = (self.passivation_cation_shift_eV * self._octa_proj_cat_unit[b]).astype(cdt, copy=False)
                    y_cat_flat[:, miss_cat, :] += x_cat_flat[:, miss_cat, :] @ P_cat

        # 3. Optional 12 2nd-NN same-sublattice bonds
        if self.has_nnn:
            assert self._hop_nnn_an_spin_T is not None and self._hop_nnn_cat_spin_T is not None
            # Species index for cations: 0 = core, 1 = wall, -1 = vacuum
            cat_w = np.where(
                cat_c == SITE_VACUUM,
                -1,
                np.where((cat_c == SITE_SHELL) | ((cat_c == SITE_SURFACE) & self._surface_is_shell), 1, 0),
            ).astype(np.int8)
            cat_w_grid = cat_w.reshape(self.grid_shape)

            for m in nnn_active_list:
                dp1, dp2, dp0 = (int(v) for v in RS_NNN_OFFSETS[m])
                ep = eff_nnn[m]

                # (a) Anion -> Anion at p + dp_m
                x_an_nb = np.roll(x_an_m, shift=(-dp1, -dp2, -dp0), axis=(1, 2, 3)).reshape(
                    n_batch, n_prim, ldim
                )
                Tm_an_T = self._hop_nnn_an_spin_T[m].astype(cdt, copy=False)
                if self._anion_code_counts[0] > 0:
                    contrib_a = x_an_nb[:, an_active, :] @ Tm_an_T
                    if apply_phase:
                        contrib_a *= ep
                    y_an_flat[:, an_active, :] += contrib_a
                else:
                    np.matmul(x_an_nb, Tm_an_T, out=buf_flat)
                    if apply_phase:
                        buf_flat *= ep
                    y_an_flat += buf_flat

                # (b) Cation -> Cation at p + dp_m (pair_idx: 0=core-core, 1=wall-wall, 2=mixed)
                x_cat_nb = np.roll(x_cat_m, shift=(-dp1, -dp2, -dp0), axis=(1, 2, 3)).reshape(
                    n_batch, n_prim, ldim
                )
                nb_w = np.roll(cat_w_grid, shift=(-dp1, -dp2, -dp0), axis=(0, 1, 2)).ravel()
                valid = (cat_w >= 0) & (nb_w >= 0)

                for pair_idx, cond in (
                    (0, valid & (cat_w == 0) & (nb_w == 0)),
                    (1, valid & (cat_w == 1) & (nb_w == 1)),
                    (2, valid & (cat_w != nb_w)),
                ):
                    if np.any(cond):
                        Tm_c_T = self._hop_nnn_cat_spin_T[pair_idx][m].astype(cdt, copy=False)
                        contrib_c = x_cat_nb[:, cond, :] @ Tm_c_T
                        if apply_phase:
                            contrib_c *= ep
                        y_cat_flat[:, cond, :] += contrib_c

        return y_batch

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        x_grid, orig_shape, cdt = self._resolve_cpu_view(x)
        return self._matvec_cpu_core(x_grid[None, ...], cdt, velocity_axis=None)[0].reshape(orig_shape)

    def matvec_batch_cpu(self, X: np.ndarray) -> np.ndarray:
        x_batch, orig_shape, cdt = self._resolve_cpu_batch_view(X)
        return self._matvec_cpu_core(x_batch, cdt, velocity_axis=None).reshape(orig_shape)

    def velocity_matvec_cpu(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        x_grid, orig_shape, cdt = self._resolve_cpu_view(x)
        return self._matvec_cpu_core(x_grid[None, ...], cdt, velocity_axis=axis)[0].reshape(orig_shape)

    def chebyshev_step_cpu(
        self,
        v_cur: np.ndarray,
        v_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> None:
        a = float(a_scale)
        b = float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        if v_cur.shape != v_old.shape:
            raise ValueError(f"Shape mismatch: v_cur={v_cur.shape} vs v_old={v_old.shape}.")
        if np.shares_memory(v_cur, v_old):
            raise ValueError("v_cur and v_old must not alias in memory.")
        if v_old.dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise ValueError(f"v_old must be complex64 or complex128, got {v_old.dtype}.")

        hv = self.matvec_cpu(v_cur)
        rdt = np.float32 if v_old.dtype == np.dtype(np.complex64) else np.float64
        two_over_a = rdt(2.0 / a)
        b_typed = rdt(b)
        if hv.dtype != v_old.dtype:
            hv = hv.astype(v_old.dtype, copy=False)
        vc = v_cur if v_cur.dtype == v_old.dtype else v_cur.astype(v_old.dtype, copy=False)
        if b != 0.0:
            hv -= b_typed * vc
        hv *= two_over_a
        np.subtract(hv, v_old, out=v_old)
        if self._has_vacuum:
            self.zero_vacuum_inplace(v_old, backend="cpu")

    def chebyshev_step_fused_cpu(
        self,
        v_cur: np.ndarray,
        v_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> Tuple[float, float]:
        self.chebyshev_step_cpu(v_cur, v_old, a_scale, b_shift)
        vc = v_cur.reshape(self.n_atoms, self.local_dim)
        vn = v_old.reshape(self.n_atoms, self.local_dim)
        if self._has_vacuum:
            act = self.active_atom_mask_cpu().ravel()
            vc_act = vc[act].astype(np.complex128, copy=False)
            vn_act = vn[act].astype(np.complex128, copy=False)
        else:
            vc_act = vc.astype(np.complex128, copy=False)
            vn_act = vn.astype(np.complex128, copy=False)
        vc_r = vc_act.view(np.float64).ravel()
        vn_r = vn_act.view(np.float64).ravel()
        return float(np.dot(vc_r, vc_r)), float(np.dot(vn_r, vc_r))

    def chebyshev_step_batch_cpu(
        self,
        V_cur: np.ndarray,
        V_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> None:
        a = float(a_scale)
        b = float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        if V_cur.shape != V_old.shape:
            raise ValueError(f"Shape mismatch: V_cur={V_cur.shape} vs V_old={V_old.shape}.")
        if np.shares_memory(V_cur, V_old):
            raise ValueError("V_cur and V_old must not alias in memory.")
        if V_old.dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise ValueError(f"V_old must be complex64 or complex128, got {V_old.dtype}.")

        hv = self.matvec_batch_cpu(V_cur)
        rdt = np.float32 if V_old.dtype == np.dtype(np.complex64) else np.float64
        two_over_a = rdt(2.0 / a)
        b_typed = rdt(b)
        if hv.dtype != V_old.dtype:
            hv = hv.astype(V_old.dtype, copy=False)
        vc = V_cur if V_cur.dtype == V_old.dtype else V_cur.astype(V_old.dtype, copy=False)
        if b != 0.0:
            hv -= b_typed * vc
        hv *= two_over_a
        np.subtract(hv, V_old, out=V_old)
        if self._has_vacuum:
            self.zero_vacuum_inplace(V_old, backend="cpu")

    def as_linear_operator(self, *, dtype: Any = np.complex128) -> LinearOperator:
        dt = np.dtype(dtype)
        return LinearOperator(
            (self.dimension, self.dimension),
            matvec=lambda v: self.matvec_cpu(np.asarray(v, dtype=dt)),
            rmatvec=lambda v: self.matvec_cpu(np.asarray(v, dtype=dt)),
            dtype=dt,
        )

    # -----------------------------------------------------------------------
    # Lazy CuPy GPU Backend
    # -----------------------------------------------------------------------

    def _ensure_gpu_dtype(self, dtype: Any) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        cp = _import_cupy()
        dt = np.dtype(dtype)
        if dt == np.dtype(np.complex64):
            key = "c64"
            cdt, rdt = cp.complex64, cp.float32
        elif dt == np.dtype(np.complex128):
            key = "c128"
            cdt, rdt = cp.complex128, cp.float64
        else:
            raise ValueError(f"GPU stencil requires complex64 or complex128, got {dtype!r}.")

        if not self._on_gpu:
            self.to_gpu()

        if key not in self._gpu_tables:
            dummy_r = cp.zeros(1, dtype=rdt)
            self._gpu_tables[key] = {
                "onsite_an_tbl": cp.asarray(self._onsite_an_tbl, dtype=cdt),
                "onsite_cat_tbl": cp.asarray(self._onsite_cat_tbl, dtype=cdt),
                "hop_nn_tbl": cp.asarray(self._hop_nn_tbl, dtype=rdt),
                "hop_nnn_an": cp.asarray(self.hop_nnn_anion, dtype=rdt) if self.has_nnn else dummy_r,
                "hop_nnn_cat_tbl": cp.asarray(self.hop_nnn_cat_tbl, dtype=rdt) if self.has_nnn else dummy_r,
                "bond_phases": cp.asarray(self.bond_phases, dtype=cdt),
                "nnn_phases": cp.asarray(self.nnn_bond_phases, dtype=cdt),
            }

        if key not in self._gpu_kernels:
            src = self.cuda_kernel_source(dt)
            if not self._use_2bit:
                self._gpu_kernels[key] = {
                    "matvec": cp.RawKernel(src, "rs_stencil_matvec"),
                    "cheb": cp.RawKernel(src, "rs_stencil_cheb_step"),
                    "cheb_fused": cp.RawKernel(src, "rs_stencil_cheb_step_fused"),
                    "matvec_batch": cp.RawKernel(src, "rs_stencil_matvec_batch"),
                    "cheb_batch": cp.RawKernel(src, "rs_stencil_cheb_step_batch"),
                    "velocity": cp.RawKernel(src, "rs_stencil_velocity"),
                }
            else:
                self._gpu_kernels[key] = {
                    "matvec": cp.RawKernel(src, "rs_stencil_2bit_matvec"),
                    "cheb": cp.RawKernel(src, "rs_stencil_2bit_cheb_step"),
                    "cheb_fused": cp.RawKernel(src, "rs_stencil_2bit_cheb_step_fused"),
                    "matvec_batch": cp.RawKernel(src, "rs_stencil_2bit_matvec_batch"),
                    "cheb_batch": cp.RawKernel(src, "rs_stencil_2bit_cheb_step_batch"),
                    "velocity": cp.RawKernel(src, "rs_stencil_2bit_velocity"),
                    "zero_vacuum": cp.RawKernel(src, "rs_stencil_2bit_zero_vacuum"),
                }

        return key, self._gpu_tables[key], self._gpu_kernels[key]

    def to_gpu(self) -> "MatrixFreeRocksaltStencil":
        cp = _import_cupy()
        if not self._on_gpu:
            if not self._use_2bit:
                self._gpu_cation_bits = cp.asarray(self.cation_bits, dtype=cp.uint8)
            else:
                self._gpu_anion_codes = cp.asarray(self.anion_codes, dtype=cp.uint8)
                self._gpu_cation_codes = cp.asarray(self.cation_codes, dtype=cp.uint8)
            self._on_gpu = True
        return self

    def free_gpu(self) -> None:
        self._gpu_cation_bits = None
        self._gpu_anion_codes = None
        self._gpu_cation_codes = None
        self._gpu_tables.clear()
        self._gpu_kernels.clear()
        self._on_gpu = False

    def _gpu_launch_dims(self) -> Tuple[Tuple[int], Tuple[int]]:
        block = 256
        grid = min((self.n_prim + block - 1) // block, 65535 * 16)
        return (int(grid),), (int(block),)

    def matvec_gpu(self, x_gpu: Any, y_gpu: Any = None) -> Any:
        cp = _import_cupy()
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if x_gpu.shape not in ((self.dimension,), grid_full):
            raise ValueError(f"Expected x_gpu shape ({self.dimension},) or {grid_full}, got {x_gpu.shape}.")
        x_in = cp.ascontiguousarray(x_gpu)
        key, tbl, kernels = self._ensure_gpu_dtype(x_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        if y_gpu is None:
            y_out = cp.empty(x_in.shape, dtype=x_in.dtype)
        else:
            if y_gpu.shape != x_in.shape or y_gpu.dtype != x_in.dtype or not y_gpu.flags.c_contiguous:
                raise ValueError("y_gpu must match x_gpu shape/dtype and be C-contiguous.")
            if int(y_gpu.data.ptr) == int(x_in.data.ptr):
                raise ValueError("x_gpu and y_gpu must not alias.")
            y_out = y_gpu

        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        if not self._use_2bit:
            kernels["matvec"](
                grid, block,
                (
                    x_in, y_out, self._gpu_cation_bits,
                    tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0),
                ),
            )
        else:
            kernels["matvec"](
                grid, block,
                (
                    x_in, y_out, self._gpu_anion_codes, self._gpu_cation_codes,
                    tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0),
                    np.int32(1 if self._surface_is_shell else 0),
                    rdt(self.passivation_anion_shift_eV),
                    rdt(self.passivation_cation_shift_eV),
                ),
            )
        return y_out

    def chebyshev_step_gpu(
        self,
        v_cur_gpu: Any,
        v_old_gpu: Any,
        a_scale: float,
        b_shift: float,
    ) -> None:
        cp = _import_cupy()
        a, b = float(a_scale), float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if v_cur_gpu.shape not in ((self.dimension,), grid_full) or v_old_gpu.shape != v_cur_gpu.shape:
            raise ValueError("Incompatible shapes for chebyshev_step_gpu.")
        if v_old_gpu.dtype != v_cur_gpu.dtype or not v_old_gpu.flags.c_contiguous:
            raise ValueError("v_old_gpu must match dtype and be C-contiguous.")
        v_cur_in = cp.ascontiguousarray(v_cur_gpu)
        if int(v_cur_in.data.ptr) == int(v_old_gpu.data.ptr):
            raise ValueError("v_cur_gpu and v_old_gpu must not alias.")

        key, tbl, kernels = self._ensure_gpu_dtype(v_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        if not self._use_2bit:
            kernels["cheb"](
                grid, block,
                (
                    v_cur_in, v_old_gpu, self._gpu_cation_bits,
                    tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0),
                    rdt(2.0 / a), rdt(b),
                ),
            )
        else:
            kernels["cheb"](
                grid, block,
                (
                    v_cur_in, v_old_gpu, self._gpu_anion_codes, self._gpu_cation_codes,
                    tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0),
                    np.int32(1 if self._surface_is_shell else 0),
                    rdt(self.passivation_anion_shift_eV),
                    rdt(self.passivation_cation_shift_eV),
                    rdt(2.0 / a), rdt(b),
                ),
            )

    def chebyshev_step_fused_gpu(
        self,
        v_cur_gpu: Any,
        v_old_gpu: Any,
        a_scale: float,
        b_shift: float,
        norm2_dev: Any = None,
        dot_dev: Any = None,
    ) -> Tuple[Any, Any]:
        cp = _import_cupy()
        a, b = float(a_scale), float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if v_cur_gpu.shape not in ((self.dimension,), grid_full) or v_old_gpu.shape != v_cur_gpu.shape:
            raise ValueError("Incompatible shapes for chebyshev_step_fused_gpu.")
        if v_old_gpu.dtype != v_cur_gpu.dtype or not v_old_gpu.flags.c_contiguous:
            raise ValueError("v_old_gpu must match dtype and be C-contiguous.")
        v_cur_in = cp.ascontiguousarray(v_cur_gpu)
        if int(v_cur_in.data.ptr) == int(v_old_gpu.data.ptr):
            raise ValueError("v_cur_gpu and v_old_gpu must not alias.")

        norm2_out = cp.zeros(1, dtype=cp.float64) if norm2_dev is None else norm2_dev
        dot_out = cp.zeros(1, dtype=cp.float64) if dot_dev is None else dot_dev
        norm2_out.fill(0.0)
        dot_out.fill(0.0)

        key, tbl, kernels = self._ensure_gpu_dtype(v_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        if not self._use_2bit:
            kernels["cheb_fused"](
                grid, block,
                (
                    v_cur_in, v_old_gpu, self._gpu_cation_bits,
                    tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0),
                    rdt(2.0 / a), rdt(b), norm2_out, dot_out,
                ),
            )
        else:
            kernels["cheb_fused"](
                grid, block,
                (
                    v_cur_in, v_old_gpu, self._gpu_anion_codes, self._gpu_cation_codes,
                    tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0),
                    np.int32(1 if self._surface_is_shell else 0),
                    rdt(self.passivation_anion_shift_eV),
                    rdt(self.passivation_cation_shift_eV),
                    rdt(2.0 / a), rdt(b), norm2_out, dot_out,
                ),
            )
        return norm2_out, dot_out

    def matvec_batch_gpu(self, X_gpu: Any, out: Any = None) -> Any:
        cp = _import_cupy()
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if X_gpu.ndim == 2 and X_gpu.shape[1] == self.dimension:
            n_batch = int(X_gpu.shape[0])
        elif X_gpu.ndim == 6 and X_gpu.shape[1:] == grid_full:
            n_batch = int(X_gpu.shape[0])
        else:
            raise ValueError(f"Expected X_gpu shape (B, {self.dimension}) or (B, *grid_full), got {X_gpu.shape}.")
        X_in = cp.ascontiguousarray(X_gpu)
        Y_out = cp.empty(X_in.shape, dtype=X_in.dtype) if out is None else out
        if out is not None:
            if out.shape != X_in.shape or out.dtype != X_in.dtype or not out.flags.c_contiguous:
                raise ValueError("out must match X_gpu shape/dtype and be C-contiguous.")
            if int(out.data.ptr) == int(X_in.data.ptr):
                raise ValueError("X_gpu and out must not alias.")
        if n_batch == 0:
            return Y_out

        key, tbl, kernels = self._ensure_gpu_dtype(X_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        if not self._use_2bit:
            kernels["matvec_batch"](
                grid, block,
                (
                    X_in, Y_out, self._gpu_cation_bits,
                    tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0), np.int64(n_batch),
                ),
            )
        else:
            kernels["matvec_batch"](
                grid, block,
                (
                    X_in, Y_out, self._gpu_anion_codes, self._gpu_cation_codes,
                    tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0), np.int64(n_batch),
                    np.int32(1 if self._surface_is_shell else 0),
                    rdt(self.passivation_anion_shift_eV),
                    rdt(self.passivation_cation_shift_eV),
                ),
            )
        return Y_out

    def chebyshev_step_batch_gpu(
        self,
        V_cur_gpu: Any,
        V_old_gpu: Any,
        a_scale: float,
        b_shift: float,
    ) -> None:
        cp = _import_cupy()
        a, b = float(a_scale), float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if V_cur_gpu.ndim == 2 and V_cur_gpu.shape[1] == self.dimension:
            n_batch = int(V_cur_gpu.shape[0])
        elif V_cur_gpu.ndim == 6 and V_cur_gpu.shape[1:] == grid_full:
            n_batch = int(V_cur_gpu.shape[0])
        else:
            raise ValueError("Incompatible batch shape for chebyshev_step_batch_gpu.")
        if V_old_gpu.shape != V_cur_gpu.shape or V_old_gpu.dtype != V_cur_gpu.dtype or not V_old_gpu.flags.c_contiguous:
            raise ValueError("V_old_gpu must match V_cur_gpu shape/dtype and be C-contiguous.")
        V_cur_in = cp.ascontiguousarray(V_cur_gpu)
        if int(V_cur_in.data.ptr) == int(V_old_gpu.data.ptr):
            raise ValueError("V_cur_gpu and V_old_gpu must not alias.")
        if n_batch == 0:
            return

        key, tbl, kernels = self._ensure_gpu_dtype(V_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        if not self._use_2bit:
            kernels["cheb_batch"](
                grid, block,
                (
                    V_cur_in, V_old_gpu, self._gpu_cation_bits,
                    tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0), np.int64(n_batch),
                    rdt(2.0 / a), rdt(b),
                ),
            )
        else:
            kernels["cheb_batch"](
                grid, block,
                (
                    V_cur_in, V_old_gpu, self._gpu_anion_codes, self._gpu_cation_codes,
                    tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0), np.int64(n_batch),
                    np.int32(1 if self._surface_is_shell else 0),
                    rdt(self.passivation_anion_shift_eV),
                    rdt(self.passivation_cation_shift_eV),
                    rdt(2.0 / a), rdt(b),
                ),
            )

    def velocity_matvec_gpu(self, x_gpu: Any, out: Any = None, axis: int = 0) -> Any:
        cp = _import_cupy()
        ax = int(axis)
        if ax not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2; got {axis!r}.")
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if x_gpu.shape not in ((self.dimension,), grid_full):
            raise ValueError(f"Expected x_gpu shape ({self.dimension},) or {grid_full}, got {x_gpu.shape}.")
        x_in = cp.ascontiguousarray(x_gpu)
        key, tbl, kernels = self._ensure_gpu_dtype(x_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        y_out = cp.empty(x_in.shape, dtype=x_in.dtype) if out is None else out
        if out is not None:
            if out.shape != x_in.shape or out.dtype != x_in.dtype or not out.flags.c_contiguous:
                raise ValueError("out must match x_gpu shape/dtype and be C-contiguous.")
            if int(out.data.ptr) == int(x_in.data.ptr):
                raise ValueError("x_gpu and out must not alias.")

        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        if not self._use_2bit:
            kernels["velocity"](
                grid, block,
                (
                    x_in, y_out, self._gpu_cation_bits,
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0),
                    np.int32(ax), rdt(self.a_ref_A),
                ),
            )
        else:
            kernels["velocity"](
                grid, block,
                (
                    x_in, y_out, self._gpu_anion_codes, self._gpu_cation_codes,
                    tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                    tbl["bond_phases"], tbl["nnn_phases"],
                    np.int64(n1), np.int64(n2), np.int64(n0),
                    np.int32(1 if self._surface_is_shell else 0),
                    np.int32(ax), rdt(self.a_ref_A),
                ),
            )
        return y_out


__all__ = [
    "SP3_ORBITALS",
    "RS_NN_DU",
    "RS_NN_DIRS",
    "RS_NN_OFFSETS",
    "RS_NN_AXIS_SIGN",
    "RS_NNN_DU",
    "RS_NNN_DIRS",
    "RS_NNN_OFFSETS",
    "PBS_REFERENCE_A_ANGSTROM",
    "RocksaltSKParams",
    "PBS_CDS_SP3_SOC_MODEL",
    "recommended_rocksalt_passivation",
    "bulk_rocksalt_hamiltonian",
    "build_rocksalt_cuda_kernel_source",
    "MatrixFreeRocksaltStencil",
]
