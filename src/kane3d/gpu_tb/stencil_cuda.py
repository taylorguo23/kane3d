"""Zero-CSR, bit-packed matrix-free 3D zincblende Slater-Koster + atomic SOC stencil.

Operates natively on the 2-atom primitive-FCC grid ``grid_shape = (2*nx, 2*ny, nz)``
matching ``FFTVcaPreconditioner._build_primitive_fcc_mapping``:
- Half-conventional integer FCC coordinates ``u = 2*c + FCC_SUBLATTICE_HALF_INT[s]``
- Grid indices ``p1 = u_x % (2*nx)``, ``p2 = u_y % (2*ny)``,
  ``p0 = ((u_x + u_y + u_z) // 2) % nz``
- Basis ordering inside each primitive cell: ``alpha = b // 4``, so
  ``alpha = 0`` is the anion (e.g. Te) at ``u/2`` and
  ``alpha = 1`` is the cation (e.g. Hg/Cd) at ``u/2 + (1/4, 1/4, 1/4)``.
- Local spin-orbital ordering per atom: orbital-major, spin-minor
  ``m = orb * spin + s``, with ``local_dim = n_orb * (2 if spin else 1)``.
- State tensor shape: ``(2*nx, 2*ny, nz, 2, local_dim)`` (flat ``(dimension,)``
  is also accepted and preserved).

Memory scaling at ``n = 256`` (134,217,728 atoms; 1,342,177,280 spin-orbitals in
``sp3s*+SOC``):
- Bit-packed cation species mask ``cation_bits``: ``8,388,608`` bytes (``8.0 MiB``,
  1 bit per primitive cell: ``0 = core_cation``, ``1 = barrier_cation``).
- Onsite + hopping lookup tables: ``< 8 KiB`` (``sp3s*+SOC``) / ``< 26 KiB``
  (``sp3d5s*+SOC``).
- Zero CSR index arrays, zero ``AtomisticSupercell`` allocation.
- Two ``complex64`` Chebyshev state vectors fit in ``21.5 GB`` VRAM on a single
  24 GB NVIDIA L4 GPU, with in-place fused 64-bit-indexed CUDA kernels.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator

from kane3d.hamiltonians.atomistic_sk import (
    FCC_SUBLATTICE_HALF_INT,
    GEOMETRY_TOL_A,
    HALASZ_BALENTS_2012_SP3S_STAR,
    REFERENCE_A_ANGSTROM,
    AtomisticSKModel,
    ZincblendeSKParams,
    _PRIMITIVE_NN_BONDS,
    _hopping_orbital_block,
    _nominal_dimensions_A,
    _normalize_repeat,
    atomic_onsite_soc_block,
    get_sk_preset,
    normalize_morphology,
)

# ---------------------------------------------------------------------------
# Primitive-FCC zincblende lattice constants
# ---------------------------------------------------------------------------

ANION_ALPHA: int = 0
CATION_ALPHA: int = 1

# 4 tetrahedral anion -> cation half-integer FCC steps du_b = u_cat - u_an
# matching atomistic_sk._PRIMITIVE_NN_BONDS exactly:
#   b=0: du=( 0,  0,  0), dir=(+1,+1,+1)/sqrt(3) -> dp=( 0,  0,  0)
#   b=1: du=( 0, -1, -1), dir=(+1,-1,-1)/sqrt(3) -> dp=( 0, -1, -1)
#   b=2: du=(-1,  0, -1), dir=(-1,+1,-1)/sqrt(3) -> dp=(-1,  0, -1)
#   b=3: du=(-1, -1,  0), dir=(-1,-1,+1)/sqrt(3) -> dp=(-1, -1, -1)
PRIMITIVE_BOND_DU: np.ndarray = np.array(
    [du for du, _ in _PRIMITIVE_NN_BONDS],
    dtype=np.int64,
)
PRIMITIVE_BOND_DIRS: np.ndarray = np.array(
    [u for _, u in _PRIMITIVE_NN_BONDS],
    dtype=np.float64,
)
PRIMITIVE_BOND_OFFSETS: np.ndarray = np.array(
    [
        [int(du[0]), int(du[1]), int(du[0] + du[1] + du[2]) // 2]
        for du, _ in _PRIMITIVE_NN_BONDS
    ],
    dtype=np.int64,
)

_SQRT2: float = math.sqrt(2.0)
_SQRT3: float = math.sqrt(3.0)
_POPCOUNT_LUT: np.ndarray = np.array(
    [bin(i).count("1") for i in range(256)], dtype=np.uint8
)

# 2-bit per-site geometry / passivation codes (packed 4 sites per uint8 byte, little-endian)
SITE_VACUUM: int = 0   # 00: vacuum (zero onsite, zero hopping on incident bonds)
SITE_CORE: int = 1     # 01: core crystal site
SITE_SHELL: int = 2    # 10: shell / barrier crystal site
SITE_SURFACE: int = 3  # 11: ligand-passivated surface crystal site

# Exact tetrahedral bond sign vectors (sx, sy, sz) matching PRIMITIVE_BOND_DIRS = signs / sqrt(3)
ZB_BOND_SIGNS: np.ndarray = np.array(
    [
        [+1, +1, +1],
        [+1, -1, -1],
        [-1, +1, -1],
        [-1, -1, +1],
    ],
    dtype=np.int64,
)

# Precomputed 256x4 LUT counting occurrences of 2-bit codes {0,1,2,3} in each packed byte
_CODE2_COUNT_LUT: np.ndarray = np.zeros((256, 4), dtype=np.uint8)
for _byte_val in range(256):
    for _slot in range(4):
        _CODE2_COUNT_LUT[_byte_val, (_byte_val >> (2 * _slot)) & 3] += 1


def pack_2bit(codes: np.ndarray) -> np.ndarray:
    """Pack an array of 2-bit site codes in ``{0, 1, 2, 3}`` into ``uint8`` (4 sites/byte, little-endian)."""
    flat = np.asarray(codes, dtype=np.uint8).ravel()
    if flat.size == 0:
        return np.empty(0, dtype=np.uint8)
    if int(np.max(flat)) > 3:
        raise ValueError("2-bit site codes must lie in {0, 1, 2, 3}.")
    rem = flat.size & 3
    if rem != 0:
        padded = np.zeros(flat.size + (4 - rem), dtype=np.uint8)
        padded[: flat.size] = flat
        flat = padded
    g = flat.reshape(-1, 4)
    return np.ascontiguousarray(
        g[:, 0]
        | (g[:, 1] << np.uint8(2))
        | (g[:, 2] << np.uint8(4))
        | (g[:, 3] << np.uint8(6)),
        dtype=np.uint8,
    )


def unpack_2bit(packed: np.ndarray, n_items: int) -> np.ndarray:
    """Unpack a little-endian 2-bit ``uint8`` array into ``n_items`` ``uint8`` codes in ``{0,1,2,3}``."""
    n_it = int(n_items)
    if n_it < 0:
        raise ValueError(f"n_items must be >= 0, got {n_items}.")
    if n_it == 0:
        return np.empty(0, dtype=np.uint8)
    p = np.asarray(packed, dtype=np.uint8).ravel()
    expected = (n_it + 3) // 4
    if p.size < expected:
        raise ValueError(f"packed length {p.size} < ceil({n_it}/4) = {expected}.")
    p_use = p[:expected]
    out = np.empty(expected * 4, dtype=np.uint8)
    out[0::4] = p_use & np.uint8(3)
    out[1::4] = (p_use >> np.uint8(2)) & np.uint8(3)
    out[2::4] = (p_use >> np.uint8(4)) & np.uint8(3)
    out[3::4] = (p_use >> np.uint8(6)) & np.uint8(3)
    return out[:n_it]


def count_2bit_codes(packed: np.ndarray, n_items: int) -> Tuple[int, int, int, int]:
    """Count exact occurrences of codes ``(0, 1, 2, 3)`` in a packed 2-bit array without unpacking."""
    n_it = int(n_items)
    if n_it == 0:
        return (0, 0, 0, 0)
    p = np.asarray(packed, dtype=np.uint8).ravel()
    expected = (n_it + 3) // 4
    if p.size != expected:
        raise ValueError(f"packed length must be ceil({n_it}/4) = {expected}, got {p.size}.")
    counts = np.sum(_CODE2_COUNT_LUT[p], axis=0, dtype=np.int64)
    rem = n_it & 3
    if rem != 0:
        # Subtract unused padding slots in the last byte
        last = int(p[-1])
        for slot in range(rem, 4):
            counts[(last >> (2 * slot)) & 3] -= 1
    return (int(counts[0]), int(counts[1]), int(counts[2]), int(counts[3]))


def _sanitize_2bit_packed(packed: np.ndarray, n_items: int, label: str) -> np.ndarray:
    arr = np.ascontiguousarray(packed, dtype=np.uint8).ravel()
    expected = (int(n_items) + 3) // 4
    if len(arr) != expected:
        raise ValueError(f"{label} length must be ceil(n_prim/4) = {expected}, got {len(arr)}.")
    rem = int(n_items) & 3
    if rem != 0:
        keep_mask = (1 << (2 * rem)) - 1
        if (int(arr[-1]) & (~keep_mask & 0xFF)) != 0:
            arr = arr.copy()
            arr[-1] = np.uint8(int(arr[-1]) & keep_mask)
    return arr


def _sp3_hybrid_projector(
    orbitals: Sequence[str],
    spin: int,
    sx: int,
    sy: int,
    sz: int,
) -> np.ndarray:
    """Build exact rank-1 real symmetric sp3 dangling-bond projector ``|h_b><h_b| kron I_spin``."""
    n_orb = len(orbitals)
    idx_s = orbitals.index("s")
    idx_px = orbitals.index("px")
    idx_py = orbitals.index("py")
    idx_pz = orbitals.index("pz")
    h = np.zeros(n_orb, dtype=np.float64)
    h[idx_s] = 0.5
    h[idx_px] = 0.5 * float(sx)
    h[idx_py] = 0.5 * float(sy)
    h[idx_pz] = 0.5 * float(sz)
    proj_orb = np.outer(h, h)
    return np.ascontiguousarray(np.kron(proj_orb, np.eye(spin, dtype=np.float64)), dtype=np.float64)


# ---------------------------------------------------------------------------
# 64-bit-indexed CuPy CUDA C++ kernel builder (c64 and c128)
# ---------------------------------------------------------------------------

_CUDA_STENCIL_KERNEL_TEMPLATE = r"""
#define N_ORB {n_orb}
#define N_SPIN {n_spin}
#define LOCAL_DIM ({n_orb} * {n_spin})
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

static __device__ __forceinline__ void apply_sp3_passivation_bond(
    Real* acc_r,
    Real* acc_i,
    const Cplx* x_loc,
    const Real pass_e,
    const int sx,
    const int sy,
    const int sz
) {{
#if (IDX_S >= 0 && IDX_PX >= 0 && IDX_PY >= 0 && IDX_PZ >= 0)
    const Real q_e = (Real)0.25 * pass_e;
    const Real rsx = (Real)sx;
    const Real rsy = (Real)sy;
    const Real rsz = (Real)sz;
    #pragma unroll
    for (int s = 0; s < N_SPIN; ++s) {{
        const int ms = IDX_S * N_SPIN + s;
        const int mx = IDX_PX * N_SPIN + s;
        const int my = IDX_PY * N_SPIN + s;
        const int mz = IDX_PZ * N_SPIN + s;
        const Real pr = x_loc[ms].x + rsx * x_loc[mx].x + rsy * x_loc[my].x + rsz * x_loc[mz].x;
        const Real pi = x_loc[ms].y + rsx * x_loc[mx].y + rsy * x_loc[my].y + rsz * x_loc[mz].y;
        const Real cr = q_e * pr;
        const Real ci = q_e * pi;
        acc_r[ms] += cr;       acc_i[ms] += ci;
        acc_r[mx] += rsx * cr; acc_i[mx] += rsx * ci;
        acc_r[my] += rsy * cr; acc_i[my] += rsy * ci;
        acc_r[mz] += rsz * cr; acc_i[mz] += rsz * ci;
    }}
#else
    (void)acc_r; (void)acc_i; (void)x_loc; (void)pass_e;
    (void)sx; (void)sy; (void)sz;
#endif
}}

// =========================================================================
// 1-BIT PERIODIC ZINCBLENDE KERNELS (matvec, cheb, fused cheb, batch, vel)
// =========================================================================

template <bool DO_CHEB, bool DO_FUSED>
static __device__ __forceinline__ void zb_stencil_body(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an,
    const Cplx* __restrict__ onsite_core,
    const Cplx* __restrict__ onsite_wall,
    const Real* __restrict__ hop_core,
    const Real* __restrict__ hop_wall,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    const long long N2N0 = N2 * N0;
    const long long n_prim = N1 * N2N0;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;

    const Cplx phi0 = bond_phases[0];
    const Cplx phi1 = bond_phases[1];
    const Cplx phi2 = bond_phases[2];
    const Cplx phi3 = bond_phases[3];
    const Cplx phis[4] = {{phi0, phi1, phi2, phi3}};

    double local_n2 = 0.0;
    double local_dot = 0.0;

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim;
         idx += stride) {{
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

        long long an_nb[4];
        an_nb[0] = idx;
        an_nb[1] = (p1   * N2 + p2_m) * N0 + p0_m;
        an_nb[2] = (p1_m * N2 + p2  ) * N0 + p0_m;
        an_nb[3] = (p1_m * N2 + p2_m) * N0 + p0_m;

        long long cat_nb[4];
        cat_nb[0] = idx;
        cat_nb[1] = (p1   * N2 + p2_p) * N0 + p0_p;
        cat_nb[2] = (p1_p * N2 + p2  ) * N0 + p0_p;
        cat_nb[3] = (p1_p * N2 + p2_p) * N0 + p0_p;

        const long long an_off = idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;
        const int self_wall = read_cation_bit(cation_bits, idx);

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_an_self[LOCAL_DIM];
        Cplx x_cat_self[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        // Load self cell once (eliminates redundant b=0 global loads)
        #pragma unroll
        for (int k = 0; k < LOCAL_DIM; ++k) {{
            x_an_self[k] = x[an_off + (long long)k];
            x_cat_self[k] = x[cat_off + (long long)k];
        }}

        // -----------------------------------------------------------------
        // 1. ANION row (alpha = 0) at primitive cell idx
        // -----------------------------------------------------------------
        for (int m = 0; m < LOCAL_DIM; ++m) {{
            Real sr = (Real)0.0;
            Real si = (Real)0.0;
            const int row_base = m * LOCAL_DIM;
            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) {{
                const Cplx h = onsite_an[row_base + k];
                const Cplx v = x_an_self[k];
                sr += h.x * v.x - h.y * v.y;
                si += h.x * v.y + h.y * v.x;
            }}
            acc_r[m] = sr;
            acc_i[m] = si;
        }}

        for (int b = 0; b < 4; ++b) {{
            const long long nb = an_nb[b];
            const int nb_wall = (b == 0) ? self_wall : read_cation_bit(cation_bits, nb);
            const Real* hop_b = (nb_wall ? hop_wall : hop_core) + b * (N_ORB * N_ORB);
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
                const int h_row = oa * N_ORB;
                #pragma unroll
                for (int s = 0; s < N_SPIN; ++s) {{
                    const int m = oa * N_SPIN + s;
                    Real sr = acc_r[m];
                    Real si = acc_i[m];
                    #pragma unroll
                    for (int oc = 0; oc < N_ORB; ++oc) {{
                        const Real t = hop_b[h_row + oc];
                        const Cplx v = x_nb[oc * N_SPIN + s];
                        sr += t * v.x;
                        si += t * v.y;
                    }}
                    acc_r[m] = sr;
                    acc_i[m] = si;
                }}
            }}
        }}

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

        // -----------------------------------------------------------------
        // 2. CATION row (alpha = 1) at primitive cell idx
        // -----------------------------------------------------------------
        const Cplx* ons_c = self_wall ? onsite_wall : onsite_core;
        const Real* hop_base = self_wall ? hop_wall : hop_core;

        for (int m = 0; m < LOCAL_DIM; ++m) {{
            Real sr = (Real)0.0;
            Real si = (Real)0.0;
            const int row_base = m * LOCAL_DIM;
            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) {{
                const Cplx h = ons_c[row_base + k];
                const Cplx v = x_cat_self[k];
                sr += h.x * v.x - h.y * v.y;
                si += h.x * v.y + h.y * v.x;
            }}
            acc_r[m] = sr;
            acc_i[m] = si;
        }}

        for (int b = 0; b < 4; ++b) {{
            const long long nb = cat_nb[b];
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
                    // Multiply by conj(phi) = (phi.x, -phi.y)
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

    if (DO_FUSED) {{
        block_reduce_add_pair_f64(local_n2, local_dot, norm2_dev, dot_dev);
    }} else {{
        (void)local_n2; (void)local_dot; (void)norm2_dev; (void)dot_dev;
    }}
}}

extern "C" __global__ void zb_stencil_matvec(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an,
    const Cplx* __restrict__ onsite_core,
    const Cplx* __restrict__ onsite_wall,
    const Real* __restrict__ hop_core,
    const Real* __restrict__ hop_wall,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0
) {{
    zb_stencil_body<false, false>(
        x, y, cation_bits,
        onsite_an, onsite_core, onsite_wall,
        hop_core, hop_wall, bond_phases,
        N1, N2, N0,
        (Real)0.0, (Real)0.0,
        nullptr, nullptr
    );
}}

extern "C" __global__ void zb_stencil_cheb_step(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an,
    const Cplx* __restrict__ onsite_core,
    const Cplx* __restrict__ onsite_wall,
    const Real* __restrict__ hop_core,
    const Real* __restrict__ hop_wall,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const Real two_over_a,
    const Real b_shift
) {{
    zb_stencil_body<true, false>(
        v_cur, v_old, cation_bits,
        onsite_an, onsite_core, onsite_wall,
        hop_core, hop_wall, bond_phases,
        N1, N2, N0,
        two_over_a, b_shift,
        nullptr, nullptr
    );
}}

extern "C" __global__ void zb_stencil_cheb_step_fused(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an,
    const Cplx* __restrict__ onsite_core,
    const Cplx* __restrict__ onsite_wall,
    const Real* __restrict__ hop_core,
    const Real* __restrict__ hop_wall,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    zb_stencil_body<true, true>(
        v_cur, v_old, cation_bits,
        onsite_an, onsite_core, onsite_wall,
        hop_core, hop_wall, bond_phases,
        N1, N2, N0,
        two_over_a, b_shift,
        norm2_dev, dot_dev
    );
}}

template <bool DO_CHEB>
static __device__ __forceinline__ void zb_stencil_batch_body(
    const Cplx* __restrict__ X,
    Cplx* __restrict__ Y,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an,
    const Cplx* __restrict__ onsite_core,
    const Cplx* __restrict__ onsite_wall,
    const Real* __restrict__ hop_core,
    const Real* __restrict__ hop_wall,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const long long B,
    const Real two_over_a,
    const Real b_shift
) {{
    const long long N2N0 = N2 * N0;
    const long long n_prim = N1 * N2N0;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long vec_stride = n_prim * cell_stride;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;

    const Cplx phis[4] = {{bond_phases[0], bond_phases[1], bond_phases[2], bond_phases[3]}};

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim;
         idx += stride) {{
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

        long long an_nb[4];
        an_nb[0] = idx;
        an_nb[1] = (p1   * N2 + p2_m) * N0 + p0_m;
        an_nb[2] = (p1_m * N2 + p2  ) * N0 + p0_m;
        an_nb[3] = (p1_m * N2 + p2_m) * N0 + p0_m;

        long long cat_nb[4];
        cat_nb[0] = idx;
        cat_nb[1] = (p1   * N2 + p2_p) * N0 + p0_p;
        cat_nb[2] = (p1_p * N2 + p2  ) * N0 + p0_p;
        cat_nb[3] = (p1_p * N2 + p2_p) * N0 + p0_p;

        const int self_wall = read_cation_bit(cation_bits, idx);
        const Real* an_hop_ptrs[4];
        an_hop_ptrs[0] = (self_wall ? hop_wall : hop_core);
        for (int b = 1; b < 4; ++b) {{
            const int nb_w = read_cation_bit(cation_bits, an_nb[b]);
            an_hop_ptrs[b] = (nb_w ? hop_wall : hop_core) + b * (N_ORB * N_ORB);
        }}
        const Cplx* ons_c = self_wall ? onsite_wall : onsite_core;
        const Real* hop_base = self_wall ? hop_wall : hop_core;

        const long long an_cell_off = idx * cell_stride;
        const long long cat_cell_off = an_cell_off + (long long)LOCAL_DIM;

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_an_self[LOCAL_DIM];
        Cplx x_cat_self[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        for (long long bv = 0; bv < B; ++bv) {{
            const long long vbase = bv * vec_stride;
            const Cplx* x = X + vbase;
            Cplx* y = Y + vbase;

            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) {{
                x_an_self[k] = x[an_cell_off + (long long)k];
                x_cat_self[k] = x[cat_cell_off + (long long)k];
            }}

            // ANION row
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                Real sr = (Real)0.0;
                Real si = (Real)0.0;
                const int row_base = m * LOCAL_DIM;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx h = onsite_an[row_base + k];
                    const Cplx v = x_an_self[k];
                    sr += h.x * v.x - h.y * v.y;
                    si += h.x * v.y + h.y * v.x;
                }}
                acc_r[m] = sr;
                acc_i[m] = si;
            }}
            for (int b = 0; b < 4; ++b) {{
                const Real* hop_b = an_hop_ptrs[b];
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
                    const int h_row = oa * N_ORB;
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int m = oa * N_SPIN + s;
                        Real sr = acc_r[m];
                        Real si = acc_i[m];
                        #pragma unroll
                        for (int oc = 0; oc < N_ORB; ++oc) {{
                            const Real t = hop_b[h_row + oc];
                            const Cplx v = x_nb[oc * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[m] = sr;
                        acc_i[m] = si;
                    }}
                }}
            }}
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                if (DO_CHEB) {{
                    const Cplx old_v = y[an_cell_off + (long long)m];
                    const Real hr = acc_r[m] - b_shift * x_an_self[m].x;
                    const Real hi = acc_i[m] - b_shift * x_an_self[m].y;
                    y[an_cell_off + (long long)m] = make_cplx(
                        two_over_a * hr - old_v.x,
                        two_over_a * hi - old_v.y
                    );
                }} else {{
                    y[an_cell_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
                }}
            }}

            // CATION row
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                Real sr = (Real)0.0;
                Real si = (Real)0.0;
                const int row_base = m * LOCAL_DIM;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx h = ons_c[row_base + k];
                    const Cplx v = x_cat_self[k];
                    sr += h.x * v.x - h.y * v.y;
                    si += h.x * v.y + h.y * v.x;
                }}
                acc_r[m] = sr;
                acc_i[m] = si;
            }}
            for (int b = 0; b < 4; ++b) {{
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
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                if (DO_CHEB) {{
                    const Cplx old_v = y[cat_cell_off + (long long)m];
                    const Real hr = acc_r[m] - b_shift * x_cat_self[m].x;
                    const Real hi = acc_i[m] - b_shift * x_cat_self[m].y;
                    y[cat_cell_off + (long long)m] = make_cplx(
                        two_over_a * hr - old_v.x,
                        two_over_a * hi - old_v.y
                    );
                }} else {{
                    y[cat_cell_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
                }}
            }}
        }}
    }}
}}

extern "C" __global__ void zb_stencil_matvec_batch(
    const Cplx* __restrict__ X,
    Cplx* __restrict__ Y,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an,
    const Cplx* __restrict__ onsite_core,
    const Cplx* __restrict__ onsite_wall,
    const Real* __restrict__ hop_core,
    const Real* __restrict__ hop_wall,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const long long B
) {{
    zb_stencil_batch_body<false>(
        X, Y, cation_bits,
        onsite_an, onsite_core, onsite_wall,
        hop_core, hop_wall, bond_phases,
        N1, N2, N0, B,
        (Real)0.0, (Real)0.0
    );
}}

extern "C" __global__ void zb_stencil_cheb_step_batch(
    const Cplx* __restrict__ V_cur,
    Cplx* __restrict__ V_old,
    const unsigned char* __restrict__ cation_bits,
    const Cplx* __restrict__ onsite_an,
    const Cplx* __restrict__ onsite_core,
    const Cplx* __restrict__ onsite_wall,
    const Real* __restrict__ hop_core,
    const Real* __restrict__ hop_wall,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const long long B,
    const Real two_over_a,
    const Real b_shift
) {{
    zb_stencil_batch_body<true>(
        V_cur, V_old, cation_bits,
        onsite_an, onsite_core, onsite_wall,
        hop_core, hop_wall, bond_phases,
        N1, N2, N0, B,
        two_over_a, b_shift
    );
}}

extern "C" __global__ void zb_stencil_velocity(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ cation_bits,
    const Real* __restrict__ hop_core,
    const Real* __restrict__ hop_wall,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const int axis,
    const Real a_ref_A
) {{
    const long long N2N0 = N2 * N0;
    const long long n_prim = N1 * N2N0;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;

    // Effective velocity bond factor: eff_phi[b] = i * d_b[axis] * bond_phases[b]
    // For reverse bond (cation->anion): conj(eff_phi[b]) = -i * d_b[axis] * conj(phi[b]) = i * (-d_b[axis]) * conj(phi[b])
    const Real qa = (Real)0.25 * a_ref_A;
    const Real d0 = qa;
    const Real d1 = (axis == 0) ? qa : -qa;
    const Real d2 = (axis == 1) ? qa : -qa;
    const Real d3 = (axis == 2) ? qa : -qa;
    const Real disps[4] = {{d0, d1, d2, d3}};
    Cplx eff_phis[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {{
        const Cplx p = bond_phases[b];
        eff_phis[b] = make_cplx(-disps[b] * p.y, disps[b] * p.x);
    }}

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim;
         idx += stride) {{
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

        long long an_nb[4];
        an_nb[0] = idx;
        an_nb[1] = (p1   * N2 + p2_m) * N0 + p0_m;
        an_nb[2] = (p1_m * N2 + p2  ) * N0 + p0_m;
        an_nb[3] = (p1_m * N2 + p2_m) * N0 + p0_m;

        long long cat_nb[4];
        cat_nb[0] = idx;
        cat_nb[1] = (p1   * N2 + p2_p) * N0 + p0_p;
        cat_nb[2] = (p1_p * N2 + p2  ) * N0 + p0_p;
        cat_nb[3] = (p1_p * N2 + p2_p) * N0 + p0_p;

        const long long an_off = idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;
        const int self_wall = read_cation_bit(cation_bits, idx);

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        // 1. ANION row (onsite is strictly zero)
        #pragma unroll
        for (int m = 0; m < LOCAL_DIM; ++m) {{
            acc_r[m] = (Real)0.0;
            acc_i[m] = (Real)0.0;
        }}
        for (int b = 0; b < 4; ++b) {{
            const long long nb = an_nb[b];
            const int nb_wall = (b == 0) ? self_wall : read_cation_bit(cation_bits, nb);
            const Real* hop_b = (nb_wall ? hop_wall : hop_core) + b * (N_ORB * N_ORB);
            const long long nb_cat_off = nb * cell_stride + (long long)LOCAL_DIM;
            const Cplx ep = eff_phis[b];

            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) {{
                const Cplx v = x[nb_cat_off + (long long)k];
                x_nb[k].x = ep.x * v.x - ep.y * v.y;
                x_nb[k].y = ep.x * v.y + ep.y * v.x;
            }}
            for (int oa = 0; oa < N_ORB; ++oa) {{
                const int h_row = oa * N_ORB;
                #pragma unroll
                for (int s = 0; s < N_SPIN; ++s) {{
                    const int m = oa * N_SPIN + s;
                    Real sr = acc_r[m];
                    Real si = acc_i[m];
                    #pragma unroll
                    for (int oc = 0; oc < N_ORB; ++oc) {{
                        const Real t = hop_b[h_row + oc];
                        const Cplx v = x_nb[oc * N_SPIN + s];
                        sr += t * v.x;
                        si += t * v.y;
                    }}
                    acc_r[m] = sr;
                    acc_i[m] = si;
                }}
            }}
        }}
        #pragma unroll
        for (int m = 0; m < LOCAL_DIM; ++m) {{
            y[an_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
        }}

        // 2. CATION row (onsite is strictly zero)
        const Real* hop_base = self_wall ? hop_wall : hop_core;
        #pragma unroll
        for (int m = 0; m < LOCAL_DIM; ++m) {{
            acc_r[m] = (Real)0.0;
            acc_i[m] = (Real)0.0;
        }}
        for (int b = 0; b < 4; ++b) {{
            const long long nb = cat_nb[b];
            const Real* hop_b = hop_base + b * (N_ORB * N_ORB);
            const long long nb_an_off = nb * cell_stride;
            const Cplx ep = eff_phis[b];

            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) {{
                const Cplx v = x[nb_an_off + (long long)k];
                // Multiply by conj(ep) = (ep.x, -ep.y)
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
        #pragma unroll
        for (int m = 0; m < LOCAL_DIM; ++m) {{
            y[cat_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
        }}
    }}
}}

// =========================================================================
// 2-BIT VACUUM / CORE-SHELL / PASSIVATION ZINCBLENDE KERNELS
// =========================================================================

template <bool DO_CHEB, bool DO_FUSED>
static __device__ __forceinline__ void zb_stencil_2bit_body(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ anion_codes,
    const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    const long long N2N0 = N2 * N0;
    const long long n_prim = N1 * N2N0;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;

    const Cplx phis[4] = {{bond_phases[0], bond_phases[1], bond_phases[2], bond_phases[3]}};
    const int sx_b[4] = {{+1, +1, -1, -1}};
    const int sy_b[4] = {{+1, -1, +1, -1}};
    const int sz_b[4] = {{+1, -1, -1, +1}};
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    double local_n2 = 0.0;
    double local_dot = 0.0;

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim;
         idx += stride) {{
        const int an_code = read_site_code2(anion_codes, idx);
        const int cat_code = read_site_code2(cation_codes, idx);
        const long long an_off = idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;

        if (an_code == 0 && cat_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[an_off + (long long)m] = zero_c;
                y[cat_off + (long long)m] = zero_c;
            }}
            continue;
        }}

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

        long long an_nb[4];
        an_nb[0] = idx;
        an_nb[1] = (p1   * N2 + p2_m) * N0 + p0_m;
        an_nb[2] = (p1_m * N2 + p2  ) * N0 + p0_m;
        an_nb[3] = (p1_m * N2 + p2_m) * N0 + p0_m;

        long long cat_nb[4];
        cat_nb[0] = idx;
        cat_nb[1] = (p1   * N2 + p2_p) * N0 + p0_p;
        cat_nb[2] = (p1_p * N2 + p2  ) * N0 + p0_p;
        cat_nb[3] = (p1_p * N2 + p2_p) * N0 + p0_p;

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_an_self[LOCAL_DIM];
        Cplx x_cat_self[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        if (an_code != 0) {{
            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) {{
                x_an_self[k] = x[an_off + (long long)k];
            }}
        }}
        if (cat_code != 0) {{
            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) {{
                x_cat_self[k] = x[cat_off + (long long)k];
            }}
        }}

        // 1. ANION row
        if (an_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[an_off + (long long)m] = zero_c;
            }}
        }} else {{
            const Cplx* ons_a = onsite_an_tbl + (an_code - 1) * (LOCAL_DIM * LOCAL_DIM);
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                Real sr = (Real)0.0;
                Real si = (Real)0.0;
                const int row_base = m * LOCAL_DIM;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx h = ons_a[row_base + k];
                    const Cplx v = x_an_self[k];
                    sr += h.x * v.x - h.y * v.y;
                    si += h.x * v.y + h.y * v.x;
                }}
                acc_r[m] = sr;
                acc_i[m] = si;
            }}

            for (int b = 0; b < 4; ++b) {{
                const long long nb = an_nb[b];
                const int nb_code = (b == 0) ? cat_code : read_site_code2(cation_codes, nb);
                if (nb_code == 0) {{
                    if (pass_an_eV != (Real)0.0) {{
                        apply_sp3_passivation_bond(
                            acc_r, acc_i, x_an_self, pass_an_eV, sx_b[b], sy_b[b], sz_b[b]
                        );
                    }}
                    continue;
                }}
                const Real* hop_b = hop_tbl + (((an_code - 1) * 3 + (nb_code - 1)) * 4 + b) * (N_ORB * N_ORB);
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
                    const int h_row = oa * N_ORB;
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int m = oa * N_SPIN + s;
                        Real sr = acc_r[m];
                        Real si = acc_i[m];
                        #pragma unroll
                        for (int oc = 0; oc < N_ORB; ++oc) {{
                            const Real t = hop_b[h_row + oc];
                            const Cplx v = x_nb[oc * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[m] = sr;
                        acc_i[m] = si;
                    }}
                }}
            }}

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
        if (cat_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[cat_off + (long long)m] = zero_c;
            }}
        }} else {{
            const Cplx* ons_c = onsite_cat_tbl + (cat_code - 1) * (LOCAL_DIM * LOCAL_DIM);
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                Real sr = (Real)0.0;
                Real si = (Real)0.0;
                const int row_base = m * LOCAL_DIM;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx h = ons_c[row_base + k];
                    const Cplx v = x_cat_self[k];
                    sr += h.x * v.x - h.y * v.y;
                    si += h.x * v.y + h.y * v.x;
                }}
                acc_r[m] = sr;
                acc_i[m] = si;
            }}

            for (int b = 0; b < 4; ++b) {{
                const long long nb = cat_nb[b];
                const int nb_code = (b == 0) ? an_code : read_site_code2(anion_codes, nb);
                if (nb_code == 0) {{
                    if (pass_cat_eV != (Real)0.0) {{
                        // Cation -> anion bond points along -u_b
                        apply_sp3_passivation_bond(
                            acc_r, acc_i, x_cat_self, pass_cat_eV, -sx_b[b], -sy_b[b], -sz_b[b]
                        );
                    }}
                    continue;
                }}
                const Real* hop_b = hop_tbl + (((nb_code - 1) * 3 + (cat_code - 1)) * 4 + b) * (N_ORB * N_ORB);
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

extern "C" __global__ void zb_stencil_2bit_matvec(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ anion_codes,
    const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const Real pass_an_eV,
    const Real pass_cat_eV
) {{
    zb_stencil_2bit_body<false, false>(
        x, y, anion_codes, cation_codes,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        N1, N2, N0, pass_an_eV, pass_cat_eV,
        (Real)0.0, (Real)0.0, nullptr, nullptr
    );
}}

extern "C" __global__ void zb_stencil_2bit_cheb_step(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const unsigned char* __restrict__ anion_codes,
    const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real two_over_a,
    const Real b_shift
) {{
    zb_stencil_2bit_body<true, false>(
        v_cur, v_old, anion_codes, cation_codes,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        N1, N2, N0, pass_an_eV, pass_cat_eV,
        two_over_a, b_shift, nullptr, nullptr
    );
}}

extern "C" __global__ void zb_stencil_2bit_cheb_step_fused(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const unsigned char* __restrict__ anion_codes,
    const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    zb_stencil_2bit_body<true, true>(
        v_cur, v_old, anion_codes, cation_codes,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        N1, N2, N0, pass_an_eV, pass_cat_eV,
        two_over_a, b_shift, norm2_dev, dot_dev
    );
}}

template <bool DO_CHEB>
static __device__ __forceinline__ void zb_stencil_2bit_batch_body(
    const Cplx* __restrict__ X,
    Cplx* __restrict__ Y,
    const unsigned char* __restrict__ anion_codes,
    const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const long long B,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real two_over_a,
    const Real b_shift
) {{
    const long long N2N0 = N2 * N0;
    const long long n_prim = N1 * N2N0;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long vec_stride = n_prim * cell_stride;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;

    const Cplx phis[4] = {{bond_phases[0], bond_phases[1], bond_phases[2], bond_phases[3]}};
    const int sx_b[4] = {{+1, +1, -1, -1}};
    const int sy_b[4] = {{+1, -1, +1, -1}};
    const int sz_b[4] = {{+1, -1, -1, +1}};
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim;
         idx += stride) {{
        const int an_code = read_site_code2(anion_codes, idx);
        const int cat_code = read_site_code2(cation_codes, idx);
        const long long an_cell_off = idx * cell_stride;
        const long long cat_cell_off = an_cell_off + (long long)LOCAL_DIM;

        if (an_code == 0 && cat_code == 0) {{
            for (long long bv = 0; bv < B; ++bv) {{
                Cplx* y = Y + bv * vec_stride;
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    y[an_cell_off + (long long)m] = zero_c;
                    y[cat_cell_off + (long long)m] = zero_c;
                }}
            }}
            continue;
        }}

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

        long long an_nb[4];
        an_nb[0] = idx;
        an_nb[1] = (p1   * N2 + p2_m) * N0 + p0_m;
        an_nb[2] = (p1_m * N2 + p2  ) * N0 + p0_m;
        an_nb[3] = (p1_m * N2 + p2_m) * N0 + p0_m;

        long long cat_nb[4];
        cat_nb[0] = idx;
        cat_nb[1] = (p1   * N2 + p2_p) * N0 + p0_p;
        cat_nb[2] = (p1_p * N2 + p2  ) * N0 + p0_p;
        cat_nb[3] = (p1_p * N2 + p2_p) * N0 + p0_p;

        int an_nb_code[4];
        int cat_nb_code[4];
        an_nb_code[0] = cat_code;
        cat_nb_code[0] = an_code;
        for (int b = 1; b < 4; ++b) {{
            an_nb_code[b] = (an_code != 0) ? read_site_code2(cation_codes, an_nb[b]) : 0;
            cat_nb_code[b] = (cat_code != 0) ? read_site_code2(anion_codes, cat_nb[b]) : 0;
        }}

        const Cplx* ons_a = (an_code != 0) ? (onsite_an_tbl + (an_code - 1) * (LOCAL_DIM * LOCAL_DIM)) : nullptr;
        const Cplx* ons_c = (cat_code != 0) ? (onsite_cat_tbl + (cat_code - 1) * (LOCAL_DIM * LOCAL_DIM)) : nullptr;

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_an_self[LOCAL_DIM];
        Cplx x_cat_self[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        for (long long bv = 0; bv < B; ++bv) {{
            const long long vbase = bv * vec_stride;
            const Cplx* x = X + vbase;
            Cplx* y = Y + vbase;

            if (an_code != 0) {{
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    x_an_self[k] = x[an_cell_off + (long long)k];
                }}
            }}
            if (cat_code != 0) {{
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    x_cat_self[k] = x[cat_cell_off + (long long)k];
                }}
            }}

            // ANION
            if (an_code == 0) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    y[an_cell_off + (long long)m] = zero_c;
                }}
            }} else {{
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    Real sr = (Real)0.0;
                    Real si = (Real)0.0;
                    const int row_base = m * LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx h = ons_a[row_base + k];
                        const Cplx v = x_an_self[k];
                        sr += h.x * v.x - h.y * v.y;
                        si += h.x * v.y + h.y * v.x;
                    }}
                    acc_r[m] = sr;
                    acc_i[m] = si;
                }}
                for (int b = 0; b < 4; ++b) {{
                    const int nb_c = an_nb_code[b];
                    if (nb_c == 0) {{
                        if (pass_an_eV != (Real)0.0) {{
                            apply_sp3_passivation_bond(
                                acc_r, acc_i, x_an_self, pass_an_eV, sx_b[b], sy_b[b], sz_b[b]
                            );
                        }}
                        continue;
                    }}
                    const Real* hop_b = hop_tbl + (((an_code - 1) * 3 + (nb_c - 1)) * 4 + b) * (N_ORB * N_ORB);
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
                        const int h_row = oa * N_ORB;
                        #pragma unroll
                        for (int s = 0; s < N_SPIN; ++s) {{
                            const int m = oa * N_SPIN + s;
                            Real sr = acc_r[m];
                            Real si = acc_i[m];
                            #pragma unroll
                            for (int oc = 0; oc < N_ORB; ++oc) {{
                                const Real t = hop_b[h_row + oc];
                                const Cplx v = x_nb[oc * N_SPIN + s];
                                sr += t * v.x;
                                si += t * v.y;
                            }}
                            acc_r[m] = sr;
                            acc_i[m] = si;
                        }}
                    }}
                }}
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    if (DO_CHEB) {{
                        const Cplx old_v = y[an_cell_off + (long long)m];
                        const Real hr = acc_r[m] - b_shift * x_an_self[m].x;
                        const Real hi = acc_i[m] - b_shift * x_an_self[m].y;
                        y[an_cell_off + (long long)m] = make_cplx(
                            two_over_a * hr - old_v.x,
                            two_over_a * hi - old_v.y
                        );
                    }} else {{
                        y[an_cell_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
                    }}
                }}
            }}

            // CATION
            if (cat_code == 0) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    y[cat_cell_off + (long long)m] = zero_c;
                }}
            }} else {{
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    Real sr = (Real)0.0;
                    Real si = (Real)0.0;
                    const int row_base = m * LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx h = ons_c[row_base + k];
                        const Cplx v = x_cat_self[k];
                        sr += h.x * v.x - h.y * v.y;
                        si += h.x * v.y + h.y * v.x;
                    }}
                    acc_r[m] = sr;
                    acc_i[m] = si;
                }}
                for (int b = 0; b < 4; ++b) {{
                    const int nb_a = cat_nb_code[b];
                    if (nb_a == 0) {{
                        if (pass_cat_eV != (Real)0.0) {{
                            apply_sp3_passivation_bond(
                                acc_r, acc_i, x_cat_self, pass_cat_eV, -sx_b[b], -sy_b[b], -sz_b[b]
                            );
                        }}
                        continue;
                    }}
                    const Real* hop_b = hop_tbl + (((nb_a - 1) * 3 + (cat_code - 1)) * 4 + b) * (N_ORB * N_ORB);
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
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    if (DO_CHEB) {{
                        const Cplx old_v = y[cat_cell_off + (long long)m];
                        const Real hr = acc_r[m] - b_shift * x_cat_self[m].x;
                        const Real hi = acc_i[m] - b_shift * x_cat_self[m].y;
                        y[cat_cell_off + (long long)m] = make_cplx(
                            two_over_a * hr - old_v.x,
                            two_over_a * hi - old_v.y
                        );
                    }} else {{
                        y[cat_cell_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
                    }}
                }}
            }}
        }}
    }}
}}

extern "C" __global__ void zb_stencil_2bit_matvec_batch(
    const Cplx* __restrict__ X,
    Cplx* __restrict__ Y,
    const unsigned char* __restrict__ anion_codes,
    const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const long long B,
    const Real pass_an_eV,
    const Real pass_cat_eV
) {{
    zb_stencil_2bit_batch_body<false>(
        X, Y, anion_codes, cation_codes,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        N1, N2, N0, B, pass_an_eV, pass_cat_eV,
        (Real)0.0, (Real)0.0
    );
}}

extern "C" __global__ void zb_stencil_2bit_cheb_step_batch(
    const Cplx* __restrict__ V_cur,
    Cplx* __restrict__ V_old,
    const unsigned char* __restrict__ anion_codes,
    const unsigned char* __restrict__ cation_codes,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const long long B,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real two_over_a,
    const Real b_shift
) {{
    zb_stencil_2bit_batch_body<true>(
        V_cur, V_old, anion_codes, cation_codes,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        N1, N2, N0, B, pass_an_eV, pass_cat_eV,
        two_over_a, b_shift
    );
}}

extern "C" __global__ void zb_stencil_2bit_velocity(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ anion_codes,
    const unsigned char* __restrict__ cation_codes,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long N1,
    const long long N2,
    const long long N0,
    const int axis,
    const Real a_ref_A
) {{
    const long long N2N0 = N2 * N0;
    const long long n_prim = N1 * N2N0;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;

    const Real qa = (Real)0.25 * a_ref_A;
    const Real d0 = qa;
    const Real d1 = (axis == 0) ? qa : -qa;
    const Real d2 = (axis == 1) ? qa : -qa;
    const Real d3 = (axis == 2) ? qa : -qa;
    const Real disps[4] = {{d0, d1, d2, d3}};
    Cplx eff_phis[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {{
        const Cplx p = bond_phases[b];
        eff_phis[b] = make_cplx(-disps[b] * p.y, disps[b] * p.x);
    }}
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim;
         idx += stride) {{
        const int an_code = read_site_code2(anion_codes, idx);
        const int cat_code = read_site_code2(cation_codes, idx);
        const long long an_off = idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;

        if (an_code == 0 && cat_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[an_off + (long long)m] = zero_c;
                y[cat_off + (long long)m] = zero_c;
            }}
            continue;
        }}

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

        long long an_nb[4];
        an_nb[0] = idx;
        an_nb[1] = (p1   * N2 + p2_m) * N0 + p0_m;
        an_nb[2] = (p1_m * N2 + p2  ) * N0 + p0_m;
        an_nb[3] = (p1_m * N2 + p2_m) * N0 + p0_m;

        long long cat_nb[4];
        cat_nb[0] = idx;
        cat_nb[1] = (p1   * N2 + p2_p) * N0 + p0_p;
        cat_nb[2] = (p1_p * N2 + p2  ) * N0 + p0_p;
        cat_nb[3] = (p1_p * N2 + p2_p) * N0 + p0_p;

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        // ANION row
        if (an_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[an_off + (long long)m] = zero_c;
            }}
        }} else {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                acc_r[m] = (Real)0.0;
                acc_i[m] = (Real)0.0;
            }}
            for (int b = 0; b < 4; ++b) {{
                const long long nb = an_nb[b];
                const int nb_code = (b == 0) ? cat_code : read_site_code2(cation_codes, nb);
                if (nb_code == 0) continue;
                const Real* hop_b = hop_tbl + (((an_code - 1) * 3 + (nb_code - 1)) * 4 + b) * (N_ORB * N_ORB);
                const long long nb_cat_off = nb * cell_stride + (long long)LOCAL_DIM;
                const Cplx ep = eff_phis[b];
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx v = x[nb_cat_off + (long long)k];
                    x_nb[k].x = ep.x * v.x - ep.y * v.y;
                    x_nb[k].y = ep.x * v.y + ep.y * v.x;
                }}
                for (int oa = 0; oa < N_ORB; ++oa) {{
                    const int h_row = oa * N_ORB;
                    #pragma unroll
                    for (int s = 0; s < N_SPIN; ++s) {{
                        const int m = oa * N_SPIN + s;
                        Real sr = acc_r[m];
                        Real si = acc_i[m];
                        #pragma unroll
                        for (int oc = 0; oc < N_ORB; ++oc) {{
                            const Real t = hop_b[h_row + oc];
                            const Cplx v = x_nb[oc * N_SPIN + s];
                            sr += t * v.x;
                            si += t * v.y;
                        }}
                        acc_r[m] = sr;
                        acc_i[m] = si;
                    }}
                }}
            }}
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[an_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
            }}
        }}

        // CATION row
        if (cat_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[cat_off + (long long)m] = zero_c;
            }}
        }} else {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                acc_r[m] = (Real)0.0;
                acc_i[m] = (Real)0.0;
            }}
            for (int b = 0; b < 4; ++b) {{
                const long long nb = cat_nb[b];
                const int nb_code = (b == 0) ? an_code : read_site_code2(anion_codes, nb);
                if (nb_code == 0) continue;
                const Real* hop_b = hop_tbl + (((nb_code - 1) * 3 + (cat_code - 1)) * 4 + b) * (N_ORB * N_ORB);
                const long long nb_an_off = nb * cell_stride;
                const Cplx ep = eff_phis[b];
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
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[cat_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
            }}
        }}
    }}
}}

extern "C" __global__ void zb_stencil_2bit_zero_vacuum(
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
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    v[an_off + (long long)m] = zero_c;
                }}
            }}
            if (cat_code == 0) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    v[cat_off + (long long)m] = zero_c;
                }}
            }}
        }}
    }}
}}
"""


def build_cuda_kernel_source(
    dtype: Any = np.complex64,
    *,
    n_orb: int = 5,
    n_spin: int = 2,
    idx_s: Optional[int] = None,
    idx_px: Optional[int] = None,
    idx_py: Optional[int] = None,
    idx_pz: Optional[int] = None,
) -> str:
    """Render the 64-bit-indexed CUDA C++ kernel source for ``(dtype, n_orb, n_spin)``."""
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
        if no >= 5:
            is_, ipx, ipy, ipz = 0, 2, 3, 4
        elif no == 4:
            is_, ipx, ipy, ipz = 0, 1, 2, 3
        else:
            is_, ipx, ipy, ipz = -1, -1, -1, -1
    else:
        is_ = -1 if idx_s is None else int(idx_s)
        ipx = -1 if idx_px is None else int(idx_px)
        ipy = -1 if idx_py is None else int(idx_py)
        ipz = -1 if idx_pz is None else int(idx_pz)

    return _CUDA_STENCIL_KERNEL_TEMPLATE.format(
        n_orb=no,
        n_spin=ns,
        idx_s=is_,
        idx_px=ipx,
        idx_py=ipy,
        idx_pz=ipz,
        real_t=real_t,
        cplx_t=cplx_t,
        make_cplx=make_cplx,
    )


def _import_cupy() -> Any:
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError(
            "CuPy is required for GPU execution (to_gpu / matvec_gpu / chebyshev_step_gpu). "
            "Install cupy-cuda12x on a CUDA GPU host, or use matvec_cpu / chebyshev_step_cpu."
        ) from exc
    return cp


# ---------------------------------------------------------------------------
# Slice-by-slice memory-lean bit-packed morphology mask generator
# ---------------------------------------------------------------------------

def _cation_coord_lut_1d(n_rep: int, a_ref_A: float, origin_coord: float) -> np.ndarray:
    """1D LUT mapping half-integer FCC coord ``u in [0, 2*n_rep)`` to wrapped cation coord (Å).

    Exact analytical match to ``build_zincblende_supercell``'s cation ``local``
    nearest-center periodic coordinates (including ``1e-9`` boundary snapping).
    """
    u = np.arange(2 * n_rep, dtype=np.float64)
    f = np.mod((0.5 * u + 0.25 - float(origin_coord)) / float(n_rep) + 0.5, 1.0)
    f[np.abs(f) < 1e-9] = 0.0
    f[np.abs(f - 1.0) < 1e-9] = 0.0
    d_axis = float(n_rep) * float(a_ref_A)
    local = (f - 0.5) * d_axis
    local -= np.floor(local / d_axis + 0.5) * d_axis
    return local


def _build_bitpacked_morphology_mask(
    morphology: str,
    repeat: Tuple[int, int, int],
    *,
    a_ref_A: float,
    xbar: float,
    eta: Optional[float],
    cut_center_frac: Sequence[float],
    bulk_cation: str,
    qd_diameter_A: Optional[float],
    core_cation: str,
    barrier_cation: str,
    require_two_phase: bool,
) -> Tuple[np.ndarray, int, Dict[str, float]]:
    """Generate little-endian bit-packed cation mask slice-by-slice over ``p1``.

    Returns ``(cation_bits, n_barrier_cations, dims)`` where bit ``0`` denotes
    ``core_cation`` and bit ``1`` denotes ``barrier_cation``.
    Never constructs an ``AtomisticSupercell``; peak working memory stays well
    below 64 MiB even at ``n = 256`` (134.2 million atoms).
    """
    morph = normalize_morphology(morphology)
    nx, ny, nz = repeat
    n1, n2, n0 = 2 * nx, 2 * ny, nz
    n_prim = n1 * n2 * n0
    n_bytes = (n_prim + 7) // 8

    origin = np.asarray(cut_center_frac, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("cut_center_frac must be a finite 3-vector.")
    eta_eff = (0.6 if morph == "triple_neck" else 1.0) if eta is None else float(eta)
    period_nom = float(min(nx, ny, nz)) * float(a_ref_A)
    dims = _nominal_dimensions_A(morph, period_nom, float(xbar), eta_eff, qd_diameter_A=qd_diameter_A)

    if morph == "bulk":
        if bulk_cation == core_cation:
            cation_bits = np.zeros(n_bytes, dtype=np.uint8)
            return cation_bits, 0, dims
        if bulk_cation == barrier_cation:
            cation_bits = np.full(n_bytes, 0xFF, dtype=np.uint8)
            rem_bits = n_prim & 7
            if rem_bits != 0:
                cation_bits[-1] = np.uint8((1 << rem_bits) - 1)
            return cation_bits, n_prim, dims
        raise ValueError(
            f"bulk_cation={bulk_cation!r} does not match core_cation={core_cation!r} "
            f"or barrier_cation={barrier_cation!r}."
        )

    lx = _cation_coord_lut_1d(nx, a_ref_A, origin[0])  # (2*nx,)
    ly = _cation_coord_lut_1d(ny, a_ref_A, origin[1])  # (2*ny,)
    lz_lut = _cation_coord_lut_1d(nz, a_ref_A, origin[2])  # (2*nz,)

    # Precompute 2D (p2, p0) base index for uz = (2*p0 - p2 - p1) % (2*nz)
    mod_z = 2 * nz
    p2_col = np.arange(n2, dtype=np.int32)[:, None]
    two_p0_row = (2 * np.arange(n0, dtype=np.int32))[None, :]
    base_uz = np.mod(two_p0_row - p2_col, mod_z)  # (N2, N0) int32

    # Choose chunk_p1 as a multiple of 4 so chunk_p1 * N2 * N0 = (chunk_p1/4) * 8*ny*nz
    # is ALWAYS an exact multiple of 8 bits -> zero cross-chunk bit shifting!
    # Target <= ~8 MiB temporary float64 arrays per chunk.
    slice_cells = n2 * n0
    max_chunk = max(4, (1_048_576 // max(1, slice_cells)) // 4 * 4)
    chunk_p1 = min(n1, max(4, max_chunk))
    if chunk_p1 < n1 and (chunk_p1 & 3) != 0:
        chunk_p1 = max(4, (chunk_p1 // 4) * 4)

    cation_bits = np.empty(n_bytes, dtype=np.uint8)
    tol = GEOMETRY_TOL_A
    n_barrier = 0

    # Precompute morphology-specific constants & 1D x/y terms
    if morph == "200_cage":
        half_c = 0.5 * dims["L_cav_A"] + tol
        x_in = np.abs(lx) <= half_c
        y_in = np.abs(ly) <= half_c
        z_in_lut = np.abs(lz_lut) <= half_c
    elif morph == "triple_neck":
        L_c = 0.5 * dims["L_cav_A"] + tol
        w_c = 0.5 * dims["d_neck_A"] + tol
        ax_1d = np.abs(lx)
        ay_1d = np.abs(ly)
        az_lut = np.abs(lz_lut)
        x_L = ax_1d <= L_c
        y_L = ay_1d <= L_c
        z_L_lut = az_lut <= L_c
        x_w = ax_1d <= w_c
        y_w = ay_1d <= w_c
        z_w_lut = az_lut <= w_c
    elif morph == "110_edge":
        thresh_110 = dims["plane_dist_110_A"] + tol
        ax_1d = np.abs(lx)
        ay_1d = np.abs(ly)
        az_lut = np.abs(lz_lut)
    elif morph == "111_corner":
        thresh_111 = dims["plane_dist_111_A"] + tol
        ax_1d = np.abs(lx)
        ay_1d = np.abs(ly)
        az_lut = np.abs(lz_lut)
    elif morph in ("cdte_antidot", "spherical_qd"):
        r2_tol = (dims["radius_A"] + tol) ** 2
        x2_1d = lx * lx
        y2_1d = ly * ly
        z2_lut = lz_lut * lz_lut
    elif morph == "tetrahedral_qd":
        bound_tet = -0.5 * dims["diameter_A"] - tol

    byte_cursor = 0
    for p1_start in range(0, n1, chunk_p1):
        p1_end = min(n1, p1_start + chunk_p1)
        p1_vec = np.arange(p1_start, p1_end, dtype=np.int32)[:, None, None]
        uz_idx = np.mod(base_uz[None, :, :] - p1_vec, mod_z)  # (c, N2, N0)

        if morph == "200_cage":
            is_core = (
                x_in[p1_start:p1_end, None, None]
                & y_in[None, :, None]
                & z_in_lut[uz_idx]
            )
        elif morph == "triple_neck":
            xl = x_L[p1_start:p1_end, None, None]
            yl = y_L[None, :, None]
            zl = z_L_lut[uz_idx]
            xw = x_w[p1_start:p1_end, None, None]
            yw = y_w[None, :, None]
            zw = z_w_lut[uz_idx]
            is_core = (xl & yl & zl) | (xw & yw) | (yw & zw) | (zw & xw)
        elif morph == "110_edge":
            ax = ax_1d[p1_start:p1_end, None, None]
            ay = ay_1d[None, :, None]
            az = az_lut[uz_idx]
            is_core = (
                ((ax + ay) / _SQRT2 <= thresh_110)
                & ((ay + az) / _SQRT2 <= thresh_110)
                & ((az + ax) / _SQRT2 <= thresh_110)
            )
        elif morph == "111_corner":
            ax = ax_1d[p1_start:p1_end, None, None]
            ay = ay_1d[None, :, None]
            az = az_lut[uz_idx]
            is_core = ((ax + ay + az) / _SQRT3) <= thresh_111
        elif morph == "cdte_antidot":
            r2 = x2_1d[p1_start:p1_end, None, None] + y2_1d[None, :, None] + z2_lut[uz_idx]
            is_core = ~(r2 <= r2_tol)
        elif morph == "spherical_qd":
            r2 = x2_1d[p1_start:p1_end, None, None] + y2_1d[None, :, None] + z2_lut[uz_idx]
            is_core = r2 <= r2_tol
        elif morph == "tetrahedral_qd":
            px = lx[p1_start:p1_end, None, None]
            py = ly[None, :, None]
            pz = lz_lut[uz_idx]
            is_core = (
                ((px + py + pz) >= bound_tet)
                & ((px - py - pz) >= bound_tet)
                & ((-px + py - pz) >= bound_tet)
                & ((-px - py + pz) >= bound_tet)
            )
        else:
            raise ValueError(f"Unsupported morphology '{morph}'.")

        is_barrier = ~is_core
        n_barrier += int(np.count_nonzero(is_barrier))
        packed = np.packbits(is_barrier.ravel(), bitorder="little")
        n_pb = len(packed)
        cation_bits[byte_cursor:byte_cursor + n_pb] = packed
        byte_cursor += n_pb

    if byte_cursor != n_bytes:
        raise RuntimeError(
            f"Internal bit-packing length mismatch: wrote {byte_cursor} bytes, expected {n_bytes}."
        )

    if require_two_phase and (n_barrier == 0 or n_barrier == n_prim):
        raise ValueError(
            f"Morphology '{morph}' with repeat={list(repeat)} produced a single-phase "
            "cell (all core or all barrier). Increase n or adjust xbar/diameter."
        )

    return cation_bits, n_barrier, dims


# ---------------------------------------------------------------------------
# Matrix-free 3D Zincblende Stencil Operator
# ---------------------------------------------------------------------------

class MatrixFreeZincblendeStencil:
    """Zero-CSR, bit-packed matrix-free 3D zincblende Slater-Koster + atomic SOC operator.

    Operates natively on the 2-atom primitive-FCC grid ``(2*nx, 2*ny, nz, 2, local_dim)``
    with ``alpha = 0`` (anion) and ``alpha = 1`` (cation), matching
    ``FFTVcaPreconditioner._build_primitive_fcc_mapping`` and unitarily equivalent to
    ``AtomisticSKModel.hamiltonian(k_frac)`` via ``from_csr_vector`` / ``to_csr_vector``
    (exact to ``< 1e-13 eV`` at both Gamma and arbitrary non-Gamma ``k_frac``).
    """

    ANION_ALPHA: int = ANION_ALPHA
    CATION_ALPHA: int = CATION_ALPHA

    def __init__(
        self,
        repeat: int | Sequence[int],
        cation_bits: Optional[np.ndarray],
        params: ZincblendeSKParams = HALASZ_BALENTS_2012_SP3S_STAR,
        *,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        a_ref_A: float = REFERENCE_A_ANGSTROM,
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        use_harrison_scaling: bool = False,
        core_cation: Optional[str] = None,
        barrier_cation: Optional[str] = None,
        core_anion: Optional[str] = None,
        barrier_anion: Optional[str] = None,
        morphology: str = "custom",
        n_barrier_cations: Optional[int] = None,
        nominal_dimensions_A: Optional[Dict[str, float]] = None,
        anion_codes: Optional[np.ndarray] = None,
        cation_codes: Optional[np.ndarray] = None,
        passivation_shift_eV: float = 0.0,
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
        if not isinstance(params, ZincblendeSKParams):
            raise TypeError("params must be a ZincblendeSKParams instance.")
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
                f"Primitive-FCC stencil requires nz dividing nx and ny; got repeat={(nx, ny, nz)}."
            )

        a_ref = float(a_ref_A)
        if not (math.isfinite(a_ref) and a_ref > 0.0):
            raise ValueError(f"a_ref_A must be finite and positive, got {a_ref_A!r}.")

        self.repeat: Tuple[int, int, int] = (nx, ny, nz)
        self.grid_shape: Tuple[int, int, int] = (2 * nx, 2 * ny, nz)
        self.n_prim: int = int(2 * nx) * int(2 * ny) * int(nz)
        self.n_atoms: int = 2 * self.n_prim
        self.params: ZincblendeSKParams = params
        self.orbitals: Tuple[str, ...] = params.orbitals
        self.n_orb: int = len(self.orbitals)
        self.spin: int = 2 if spin else 1
        self.atomic_soc: bool = bool(eff_soc)
        self.local_dim: int = self.n_orb * self.spin
        self.dimension: int = self.n_atoms * self.local_dim
        self.a_ref_A: float = a_ref
        self.use_harrison_scaling: bool = bool(use_harrison_scaling)
        self.morphology: str = str(morphology)
        self.nominal_dimensions_A: Optional[Dict[str, float]] = (
            dict(nominal_dimensions_A) if nominal_dimensions_A is not None else None
        )

        all_anions = tuple(params.anions) if params.anions is not None else (params.anion,)
        self.core_anion: str = all_anions[0] if core_anion is None else str(core_anion)
        self.barrier_anion: str = (
            (all_anions[1] if len(all_anions) > 1 else all_anions[0])
            if barrier_anion is None
            else str(barrier_anion)
        )
        if self.core_anion not in all_anions:
            raise ValueError(f"core_anion={self.core_anion!r} not in params anions={all_anions}.")
        if self.barrier_anion not in all_anions:
            raise ValueError(f"barrier_anion={self.barrier_anion!r} not in params anions={all_anions}.")
        self.anion: str = self.core_anion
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

        # Resolve orbital indices for exact missing-bond sp3 dangling-bond passivation
        self._idx_s: int = self.orbitals.index("s") if "s" in self.orbitals else -1
        self._idx_px: int = self.orbitals.index("px") if "px" in self.orbitals else -1
        self._idx_py: int = self.orbitals.index("py") if "py" in self.orbitals else -1
        self._idx_pz: int = self.orbitals.index("pz") if "pz" in self.orbitals else -1

        # 1-bit periodic mode vs 2-bit vacuum/core-shell/passivation mode
        if (anion_codes is None) != (cation_codes is None):
            raise ValueError("anion_codes and cation_codes must either both be provided or both be None.")
        self._use_2bit: bool = (anion_codes is not None)

        self.passivation_shift_eV: float = float(passivation_shift_eV)
        self.passivation_anion_shift_eV: float = (
            self.passivation_shift_eV
            if passivation_anion_shift_eV is None
            else float(passivation_anion_shift_eV)
        )
        self.passivation_cation_shift_eV: float = (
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
                raise ValueError("cation_bits is required when anion_codes/cation_codes are None.")
            bits = np.ascontiguousarray(cation_bits, dtype=np.uint8).ravel()
            expected_bytes = (self.n_prim + 7) // 8
            if len(bits) != expected_bytes:
                raise ValueError(
                    f"cation_bits length must be ceil(n_prim/8) = {expected_bytes}, got {len(bits)}."
                )
            # Ensure unused padding bits in the last byte are zeroed so popcount is exact
            rem_bits = self.n_prim & 7
            if rem_bits != 0 and (bits[-1] & (~((1 << rem_bits) - 1) & 0xFF)) != 0:
                bits = bits.copy()
                bits[-1] = np.uint8(bits[-1] & ((1 << rem_bits) - 1))
            self.cation_bits: Optional[np.ndarray] = bits
            self.anion_codes: Optional[np.ndarray] = None
            self.cation_codes: Optional[np.ndarray] = None

            if n_barrier_cations is None:
                self._n_barrier_cations: int = int(np.sum(_POPCOUNT_LUT[self.cation_bits], dtype=np.int64))
            else:
                self._n_barrier_cations = int(n_barrier_cations)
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
            n_vac_an, _, n_shell_an, _ = self._anion_code_counts
            n_vac_cat, _, n_shell_cat, n_surf_cat = self._cation_code_counts
            self._has_vacuum = (n_vac_an + n_vac_cat) > 0
            self._n_active_atoms = self.n_atoms - (n_vac_an + n_vac_cat)

            sm = str(surface_material).strip().lower()
            if sm == "auto":
                self._surface_is_shell = (n_shell_cat > 0) or (n_shell_an > 0)
            elif sm == "core":
                self._surface_is_shell = False
            elif sm in ("shell", "barrier", "wall"):
                self._surface_is_shell = True
            else:
                raise ValueError(
                    f"surface_material must be 'auto', 'core', or 'shell', got {surface_material!r}."
                )
            if n_barrier_cations is None:
                self._n_barrier_cations = int(n_shell_cat + (n_surf_cat if self._surface_is_shell else 0))
            else:
                self._n_barrier_cations = int(n_barrier_cations)

            if (self.passivation_anion_shift_eV != 0.0 or self.passivation_cation_shift_eV != 0.0) and (
                min(self._idx_s, self._idx_px, self._idx_py, self._idx_pz) < 0
            ):
                raise ValueError(
                    "Non-zero missing-bond sp3 passivation_shift_eV requires s, px, py, pz in orbitals; "
                    f"got orbitals={self.orbitals}."
                )

        # Build exact onsite + atomic SOC blocks (local_dim, local_dim) complex128
        self.onsite_anion: np.ndarray = np.ascontiguousarray(
            atomic_onsite_soc_block(
                params.onsite[self.core_anion],
                params.soc[self.core_anion],
                self.orbitals,
                spin=spin,
                atomic_soc=self.atomic_soc,
                element_label=self.core_anion,
            ),
            dtype=np.complex128,
        )
        self.onsite_core: np.ndarray = np.ascontiguousarray(
            atomic_onsite_soc_block(
                params.onsite[self.core_cation],
                params.soc[self.core_cation],
                self.orbitals,
                spin=spin,
                atomic_soc=self.atomic_soc,
                element_label=self.core_cation,
            ),
            dtype=np.complex128,
        )
        self.onsite_wall: np.ndarray = np.ascontiguousarray(
            atomic_onsite_soc_block(
                params.onsite[self.barrier_cation],
                params.soc[self.barrier_cation],
                self.orbitals,
                spin=spin,
                atomic_soc=self.atomic_soc,
                element_label=self.barrier_cation,
            ),
            dtype=np.complex128,
        )

        # Build exact real spin-diagonal bond hopping tables for all 4 species pairs
        # bond_type = (a_is_shell << 1) | c_is_shell:
        #   0 = (core_anion, core_cation),    1 = (core_anion, barrier_cation)
        #   2 = (barrier_anion, core_cation), 3 = (barrier_anion, barrier_cation)
        dist_A = _SQRT3 * 0.25 * a_ref
        pair_species = (
            (self.core_anion, self.core_cation),
            (self.core_anion, self.barrier_cation),
            (self.barrier_anion, self.core_cation),
            (self.barrier_anion, self.barrier_cation),
        )
        hop_pair_tbl = np.empty((4, 4, self.n_orb, self.n_orb), dtype=np.float64)
        hop_cache: Dict[Tuple[str, str], np.ndarray] = {}
        for pt_idx, (el_a, el_c) in enumerate(pair_species):
            cached_h = hop_cache.get((el_a, el_c))
            if cached_h is None:
                arr_h = np.empty((4, self.n_orb, self.n_orb), dtype=np.float64)
                for b in range(4):
                    dv = dist_A * PRIMITIVE_BOND_DIRS[b]
                    arr_h[b] = _hopping_orbital_block(
                        params, el_a, el_c, dv, dist_A,
                        use_harrison_scaling=self.use_harrison_scaling,
                    )
                hop_cache[(el_a, el_c)] = arr_h
                cached_h = arr_h
            hop_pair_tbl[pt_idx] = cached_h

        self.hop_pair_tbl: np.ndarray = np.ascontiguousarray(hop_pair_tbl, dtype=np.float64)
        self.hop_core: np.ndarray = np.ascontiguousarray(self.hop_pair_tbl[0], dtype=np.float64)
        self.hop_core_wall: np.ndarray = np.ascontiguousarray(self.hop_pair_tbl[1], dtype=np.float64)
        self.hop_wall_core: np.ndarray = np.ascontiguousarray(self.hop_pair_tbl[2], dtype=np.float64)
        self.hop_wall: np.ndarray = np.ascontiguousarray(self.hop_pair_tbl[3], dtype=np.float64)
        # For 1-bit periodic mode (single anion = core_anion), barrier cations bond to core_anion
        self._hop_wall_1bit: np.ndarray = self.hop_core_wall

        # 2-bit onsite / hopping lookup tables (indexed by code - 1 for code in {1, 2, 3})
        eye_loc = np.eye(self.local_dim, dtype=np.complex128)
        if onsite_anion_wall is None:
            if self.barrier_anion != self.core_anion:
                ons_an_wall = np.ascontiguousarray(
                    atomic_onsite_soc_block(
                        params.onsite[self.barrier_anion],
                        params.soc[self.barrier_anion],
                        self.orbitals,
                        spin=spin,
                        atomic_soc=self.atomic_soc,
                        element_label=self.barrier_anion,
                    ),
                    dtype=np.complex128,
                )
            else:
                ons_an_wall = self.onsite_anion.copy()
        else:
            ons_an_wall = np.ascontiguousarray(onsite_anion_wall, dtype=np.complex128)
            if ons_an_wall.shape != (self.local_dim, self.local_dim):
                raise ValueError(f"onsite_anion_wall must have shape {(self.local_dim, self.local_dim)}.")
            if float(np.max(np.abs(ons_an_wall - ons_an_wall.conj().T))) > 1e-12:
                raise ValueError("onsite_anion_wall must be Hermitian.")

        if onsite_anion_surface is None:
            ons_an_surf = (ons_an_wall if self._surface_is_shell else self.onsite_anion) + (
                self.surface_anion_shift_eV * eye_loc
            )
        else:
            ons_an_surf = np.ascontiguousarray(onsite_anion_surface, dtype=np.complex128)
            if ons_an_surf.shape != (self.local_dim, self.local_dim):
                raise ValueError(f"onsite_anion_surface must have shape {(self.local_dim, self.local_dim)}.")
            if float(np.max(np.abs(ons_an_surf - ons_an_surf.conj().T))) > 1e-12:
                raise ValueError("onsite_anion_surface must be Hermitian.")

        if onsite_cation_surface is None:
            ons_cat_surf = (self.onsite_wall if self._surface_is_shell else self.onsite_core) + (
                self.surface_cation_shift_eV * eye_loc
            )
        else:
            ons_cat_surf = np.ascontiguousarray(onsite_cation_surface, dtype=np.complex128)
            if ons_cat_surf.shape != (self.local_dim, self.local_dim):
                raise ValueError(f"onsite_cation_surface must have shape {(self.local_dim, self.local_dim)}.")
            if float(np.max(np.abs(ons_cat_surf - ons_cat_surf.conj().T))) > 1e-12:
                raise ValueError("onsite_cation_surface must be Hermitian.")

        code_is_shell = (0, 1, 1 if self._surface_is_shell else 0)
        hop_tbl_3x3 = np.empty((3, 3, 4, self.n_orb, self.n_orb), dtype=np.float64)
        for ai in range(3):
            for ci in range(3):
                btype = (code_is_shell[ai] << 1) | code_is_shell[ci]
                hop_tbl_3x3[ai, ci] = self.hop_pair_tbl[btype]

        self._custom_hop_surface: bool = hop_surface is not None
        if hop_surface is None:
            hop_surf = self.hop_pair_tbl[3 if self._surface_is_shell else 0].copy()
        else:
            hop_surf = np.ascontiguousarray(hop_surface, dtype=np.float64)
            if hop_surf.shape != (4, self.n_orb, self.n_orb):
                raise ValueError(f"hop_surface must have shape {(4, self.n_orb, self.n_orb)}.")
            for ai in range(3):
                hop_tbl_3x3[ai, 2] = hop_surf

        self.onsite_anion_wall: np.ndarray = np.ascontiguousarray(ons_an_wall, dtype=np.complex128)
        self.onsite_anion_surface: np.ndarray = np.ascontiguousarray(ons_an_surf, dtype=np.complex128)
        self.onsite_cation_surface: np.ndarray = np.ascontiguousarray(ons_cat_surf, dtype=np.complex128)
        self.hop_surface: np.ndarray = np.ascontiguousarray(hop_surf, dtype=np.float64)

        self._onsite_an_tbl: np.ndarray = np.ascontiguousarray(
            np.stack([self.onsite_anion, self.onsite_anion_wall, self.onsite_anion_surface], axis=0),
            dtype=np.complex128,
        )
        self._onsite_cat_tbl: np.ndarray = np.ascontiguousarray(
            np.stack([self.onsite_core, self.onsite_wall, self.onsite_cation_surface], axis=0),
            dtype=np.complex128,
        )
        # Shape (3, 3, 4, n_orb, n_orb) indexed by [an_code - 1, cat_code - 1, b]
        self._hop_tbl: np.ndarray = np.ascontiguousarray(hop_tbl_3x3, dtype=np.float64)

        self.bond_offsets: np.ndarray = PRIMITIVE_BOND_OFFSETS.copy()
        self.bond_du: np.ndarray = PRIMITIVE_BOND_DU.copy()

        # Precompute spin-expanded real hopping blocks for fast BLAS CPU matvecs
        spin_eye = np.eye(self.spin, dtype=np.float64)
        self._hop_core_spin_T: np.ndarray = np.ascontiguousarray(
            np.stack([np.kron(self.hop_core[b], spin_eye).T for b in range(4)], axis=0),
            dtype=np.float64,
        )
        self._hop_wall_spin_T: np.ndarray = np.ascontiguousarray(
            np.stack([np.kron(self._hop_wall_1bit[b], spin_eye).T for b in range(4)], axis=0),
            dtype=np.float64,
        )
        self._hop_surf_spin_T: np.ndarray = np.ascontiguousarray(
            np.stack([np.kron(self.hop_surface[b], spin_eye).T for b in range(4)], axis=0),
            dtype=np.float64,
        )
        self._hop_core_spin: np.ndarray = np.ascontiguousarray(
            np.stack([np.kron(self.hop_core[b], spin_eye) for b in range(4)], axis=0),
            dtype=np.float64,
        )
        self._hop_wall_spin: np.ndarray = np.ascontiguousarray(
            np.stack([np.kron(self._hop_wall_1bit[b], spin_eye) for b in range(4)], axis=0),
            dtype=np.float64,
        )
        self._hop_surf_spin: np.ndarray = np.ascontiguousarray(
            np.stack([np.kron(self.hop_surface[b], spin_eye) for b in range(4)], axis=0),
            dtype=np.float64,
        )
        self._hop_tbl_spin_T: Tuple[Tuple[np.ndarray, ...], ...] = tuple(
            tuple(
                np.ascontiguousarray(
                    np.stack([np.kron(self._hop_tbl[ai, ci, b], spin_eye).T for b in range(4)], axis=0),
                    dtype=np.float64,
                )
                for ci in range(3)
            )
            for ai in range(3)
        )
        self._hop_tbl_spin: Tuple[Tuple[np.ndarray, ...], ...] = tuple(
            tuple(
                np.ascontiguousarray(
                    np.stack([np.kron(self._hop_tbl[ai, ci, b], spin_eye) for b in range(4)], axis=0),
                    dtype=np.float64,
                )
                for ci in range(3)
            )
            for ai in range(3)
        )

        # Exact missing-bond sp3 dangling-bond projectors (4, local_dim, local_dim) float64
        if min(self._idx_s, self._idx_px, self._idx_py, self._idx_pz) >= 0:
            self._sp3_proj_an_unit: Optional[np.ndarray] = np.ascontiguousarray(
                np.stack(
                    [
                        _sp3_hybrid_projector(
                            self.orbitals, self.spin,
                            int(ZB_BOND_SIGNS[b, 0]), int(ZB_BOND_SIGNS[b, 1]), int(ZB_BOND_SIGNS[b, 2]),
                        )
                        for b in range(4)
                    ],
                    axis=0,
                ),
                dtype=np.float64,
            )
            self._sp3_proj_cat_unit: Optional[np.ndarray] = np.ascontiguousarray(
                np.stack(
                    [
                        _sp3_hybrid_projector(
                            self.orbitals, self.spin,
                            -int(ZB_BOND_SIGNS[b, 0]), -int(ZB_BOND_SIGNS[b, 1]), -int(ZB_BOND_SIGNS[b, 2]),
                        )
                        for b in range(4)
                    ],
                    axis=0,
                ),
                dtype=np.float64,
            )
        else:
            self._sp3_proj_an_unit = None
            self._sp3_proj_cat_unit = None

        # Lazy GPU state
        self._on_gpu: bool = False
        self._gpu_cation_bits: Any = None
        self._gpu_anion_codes: Any = None
        self._gpu_cation_codes: Any = None
        self._gpu_tables: Dict[str, Dict[str, Any]] = {}
        self._gpu_kernels: Dict[str, Dict[str, Any]] = {}

        # Lazy CSR mapping cache (only populated if from_csr_vector / to_csr_vector is called)
        self._csr_map_cache: Dict[Tuple[int, Tuple[float, float, float]], Tuple[np.ndarray, Optional[np.ndarray], bool]] = {}

        # Set k_frac and exact periodic primitive-gauge Bloch phases
        self.k_frac: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._is_gamma: bool = True
        self.bond_phases: np.ndarray = np.ones(4, dtype=np.complex128)
        self.set_k_frac(k_frac)

    # -----------------------------------------------------------------------
    # Constructors
    # -----------------------------------------------------------------------

    @classmethod
    def from_2bit_masks(
        cls,
        repeat: int | Sequence[int],
        anion_codes: np.ndarray,
        cation_codes: np.ndarray,
        params: ZincblendeSKParams | str = HALASZ_BALENTS_2012_SP3S_STAR,
        *,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        a_ref_A: float = REFERENCE_A_ANGSTROM,
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        use_harrison_scaling: bool = False,
        core_cation: Optional[str] = None,
        barrier_cation: Optional[str] = None,
        core_anion: Optional[str] = None,
        barrier_anion: Optional[str] = None,
        morphology: str = "qd_2bit",
        nominal_dimensions_A: Optional[Dict[str, float]] = None,
        passivation_shift_eV: float = 0.0,
        passivation_anion_shift_eV: Optional[float] = None,
        passivation_cation_shift_eV: Optional[float] = None,
        surface_anion_shift_eV: float = 0.0,
        surface_cation_shift_eV: float = 0.0,
        surface_material: str = "auto",
        onsite_anion_wall: Optional[np.ndarray] = None,
        onsite_anion_surface: Optional[np.ndarray] = None,
        onsite_cation_surface: Optional[np.ndarray] = None,
        hop_surface: Optional[np.ndarray] = None,
    ) -> "MatrixFreeZincblendeStencil":
        """Construct a 2-bit vacuum/core-shell/passivated zincblende stencil."""
        p = get_sk_preset(params) if isinstance(params, str) else params
        if not isinstance(p, ZincblendeSKParams):
            raise TypeError("params must be a ZincblendeSKParams instance or preset name.")
        return cls(
            repeat,
            None,
            p,
            k_frac=k_frac,
            a_ref_A=a_ref_A,
            spin=spin,
            atomic_soc=atomic_soc,
            use_harrison_scaling=use_harrison_scaling,
            core_cation=core_cation,
            barrier_cation=barrier_cation,
            core_anion=core_anion,
            barrier_anion=barrier_anion,
            morphology=morphology,
            nominal_dimensions_A=nominal_dimensions_A,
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

    @classmethod
    def from_qd_mask(
        cls,
        qd_mask: Any,
        params: ZincblendeSKParams | str = HALASZ_BALENTS_2012_SP3S_STAR,
        *,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        use_harrison_scaling: bool = False,
        core_cation: Optional[str] = None,
        barrier_cation: Optional[str] = None,
        core_anion: Optional[str] = None,
        barrier_anion: Optional[str] = None,
        passivation_shift_eV: float = 0.0,
        passivation_anion_shift_eV: Optional[float] = None,
        passivation_cation_shift_eV: Optional[float] = None,
        surface_anion_shift_eV: float = 0.0,
        surface_cation_shift_eV: float = 0.0,
        surface_material: str = "auto",
        onsite_anion_wall: Optional[np.ndarray] = None,
        onsite_anion_surface: Optional[np.ndarray] = None,
        onsite_cation_surface: Optional[np.ndarray] = None,
        hop_surface: Optional[np.ndarray] = None,
    ) -> "MatrixFreeZincblendeStencil":
        """Construct a dense 2-bit zincblende stencil directly from a ``QDMaskResult``."""
        if getattr(qd_mask, "lattice", None) != "zincblende":
            raise ValueError(
                f"MatrixFreeZincblendeStencil requires lattice='zincblende', got {getattr(qd_mask, 'lattice', None)!r}."
            )
        eff_surf_mat = (
            qd_mask.surface_material
            if str(surface_material).strip().lower() == "auto"
            else surface_material
        )
        return cls.from_2bit_masks(
            qd_mask.repeat,
            qd_mask.anion_codes,
            qd_mask.cation_codes,
            params=params,
            k_frac=k_frac,
            a_ref_A=qd_mask.a_ref_A,
            spin=spin,
            atomic_soc=atomic_soc,
            use_harrison_scaling=use_harrison_scaling,
            core_cation=core_cation,
            barrier_cation=barrier_cation,
            core_anion=core_anion,
            barrier_anion=barrier_anion,
            morphology=qd_mask.geometry_kind,
            passivation_shift_eV=passivation_shift_eV,
            passivation_anion_shift_eV=passivation_anion_shift_eV,
            passivation_cation_shift_eV=passivation_cation_shift_eV,
            surface_anion_shift_eV=surface_anion_shift_eV,
            surface_cation_shift_eV=surface_cation_shift_eV,
            surface_material=eff_surf_mat,
            onsite_anion_wall=onsite_anion_wall,
            onsite_anion_surface=onsite_anion_surface,
            onsite_cation_surface=onsite_cation_surface,
            hop_surface=hop_surface,
        )

    @classmethod
    def from_morphology(
        cls,
        morphology: str = "200_cage",
        n: int | Sequence[int] = 5,
        params: ZincblendeSKParams | str = HALASZ_BALENTS_2012_SP3S_STAR,
        *,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        a_ref_A: float = REFERENCE_A_ANGSTROM,
        xbar: float = 0.25,
        eta: Optional[float] = None,
        cut_center_frac: Sequence[float] = (0.25, 0.25, 0.25),
        bulk_cation: str = "Hg",
        qd_diameter_A: Optional[float] = None,
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        use_harrison_scaling: bool = False,
        require_two_phase: bool = False,
    ) -> "MatrixFreeZincblendeStencil":
        """Construct a matrix-free stencil directly from a morphology recipe without building CSR/geometry."""
        p = get_sk_preset(params) if isinstance(params, str) else params
        if not isinstance(p, ZincblendeSKParams):
            raise TypeError("params must be a ZincblendeSKParams instance or preset name.")
        rep_arr = _normalize_repeat(n)
        rep = (int(rep_arr[0]), int(rep_arr[1]), int(rep_arr[2]))
        if (rep[0] % rep[2] != 0) or (rep[1] % rep[2] != 0):
            raise ValueError(
                f"Primitive-FCC stencil requires nz dividing nx and ny; got repeat={rep}."
            )
        morph = normalize_morphology(morphology)
        core_cat = p.cations[0]
        barrier_cat = p.cations[1] if len(p.cations) > 1 else p.cations[0]

        cation_bits, n_barrier, dims = _build_bitpacked_morphology_mask(
            morph,
            rep,
            a_ref_A=a_ref_A,
            xbar=xbar,
            eta=eta,
            cut_center_frac=cut_center_frac,
            bulk_cation=bulk_cation,
            qd_diameter_A=qd_diameter_A,
            core_cation=core_cat,
            barrier_cation=barrier_cat,
            require_two_phase=require_two_phase,
        )
        return cls(
            rep,
            cation_bits,
            p,
            k_frac=k_frac,
            a_ref_A=a_ref_A,
            spin=spin,
            atomic_soc=atomic_soc,
            use_harrison_scaling=use_harrison_scaling,
            core_cation=core_cat,
            barrier_cation=barrier_cat,
            morphology=morph,
            n_barrier_cations=n_barrier,
            nominal_dimensions_A=dims,
        )

    @classmethod
    def from_supercell(
        cls,
        model: AtomisticSKModel,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> "MatrixFreeZincblendeStencil":
        """Construct a matrix-free stencil matching an existing ``AtomisticSKModel`` bit-for-bit."""
        if not isinstance(model, AtomisticSKModel):
            raise TypeError("model must be an AtomisticSKModel instance.")
        if not model.supports_primitive_fcc_vca():
            raise ValueError(
                f"Model with repeat={model.geometry.repeat.tolist()} does not support "
                "the primitive-FCC lattice layout."
            )

        g = model.geometry
        a_ref = float(g.reference_vectors_A[0, 0])

        # Verify nearest-neighbor anion-cation stencil compatibility
        valid_dus = {tuple(int(v) for v in row) for row in PRIMITIVE_BOND_DU}
        if len(model._stencil) != 16:
            raise ValueError(
                f"MatrixFreeZincblendeStencil supports nearest-neighbor zincblende bonds "
                f"(16 conventional half-bonds); got {len(model._stencil)} (cutoff_A={model.cutoff_A})."
            )
        for ib, jb, _R_ref, dv, _dist in model._stencil:
            alpha_i, alpha_j = ib // 4, jb // 4
            if not (alpha_i == 0 and alpha_j == 1):
                raise ValueError(
                    "MatrixFreeZincblendeStencil requires strictly anion->cation nearest-neighbor bonds."
                )
            du_f = 2.0 * (dv / a_ref - 0.25)
            du_i = tuple(int(v) for v in np.rint(du_f))
            if float(np.max(np.abs(du_f - du_i))) > 1e-7 or du_i not in valid_dus:
                raise ValueError(
                    f"Encountered non-tetrahedral bond displacement dv={dv.tolist()} in model stencil."
                )

        p = model.params
        all_anions = tuple(p.anions) if p.anions is not None else (p.anion,)
        core_an = all_anions[0]
        barrier_an = all_anions[1] if len(all_anions) > 1 else all_anions[0]
        core_cat = p.cations[0]
        barrier_cat = p.cations[1] if len(p.cations) > 1 else p.cations[0]
        nx, ny, nz = (int(r) for r in g.repeat)
        grid_shape = (2 * nx, 2 * ny, nz)

        an_idx = np.flatnonzero(g.basis_index < 4)
        cat_idx = np.flatnonzero(g.basis_index >= 4)

        def _grid_coords(atom_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            c = g.cell_index[atom_idx].astype(np.int64)
            s = (g.basis_index[atom_idx] % 4).astype(np.int64)
            u = 2 * c + FCC_SUBLATTICE_HALF_INT[s]
            return (
                np.mod(u[:, 0], 2 * nx),
                np.mod(u[:, 1], 2 * ny),
                np.mod((u[:, 0] + u[:, 1] + u[:, 2]) // 2, nz),
            )

        p1_c, p2_c, p0_c = _grid_coords(cat_idx)
        is_wall_cat = np.zeros(len(cat_idx), dtype=bool)
        for i_el, el in enumerate(g.species):
            if el in all_anions:
                continue
            sel = g.species_codes[cat_idx] == i_el
            if not np.any(sel):
                continue
            if el == core_cat:
                is_wall_cat[sel] = False
            elif el == barrier_cat:
                is_wall_cat[sel] = True
            else:
                raise ValueError(
                    f"Unsupported 3rd cation species {el!r}; bit-packed stencil supports 2 cations "
                    f"({core_cat!r}, {barrier_cat!r})."
                )
        if core_cat == barrier_cat:
            is_wall_cat[:] = False

        p1_a, p2_a, p0_a = _grid_coords(an_idx)
        is_wall_an = np.zeros(len(an_idx), dtype=bool)
        for i_el, el in enumerate(g.species):
            if el in p.cations:
                continue
            sel = g.species_codes[an_idx] == i_el
            if not np.any(sel):
                continue
            if el == core_an:
                is_wall_an[sel] = False
            elif el == barrier_an:
                is_wall_an[sel] = True
            else:
                raise ValueError(
                    f"Unsupported 3rd anion species {el!r}; 2-bit stencil supports 2 anions "
                    f"({core_an!r}, {barrier_an!r})."
                )
        if core_an == barrier_an:
            is_wall_an[:] = False

        has_second_anion = bool(np.any(is_wall_an))
        if has_second_anion or model._has_vacuum:
            an_grid = np.zeros(grid_shape, dtype=np.uint8)
            cat_grid = np.zeros(grid_shape, dtype=np.uint8)
            an_act = model.active_mask[an_idx] if model._has_vacuum else np.ones(len(an_idx), dtype=bool)
            cat_act = model.active_mask[cat_idx] if model._has_vacuum else np.ones(len(cat_idx), dtype=bool)
            an_vals = np.where(an_act, np.where(is_wall_an, np.uint8(SITE_SHELL), np.uint8(SITE_CORE)), np.uint8(SITE_VACUUM))
            cat_vals = np.where(cat_act, np.where(is_wall_cat, np.uint8(SITE_SHELL), np.uint8(SITE_CORE)), np.uint8(SITE_VACUUM))
            an_grid[p1_a, p2_a, p0_a] = an_vals
            cat_grid[p1_c, p2_c, p0_c] = cat_vals
            return cls.from_2bit_masks(
                (nx, ny, nz),
                pack_2bit(an_grid),
                pack_2bit(cat_grid),
                p,
                k_frac=k_frac,
                a_ref_A=a_ref,
                spin=(model.spin == 2),
                atomic_soc=model.atomic_soc,
                use_harrison_scaling=model.use_harrison_scaling,
                core_cation=core_cat,
                barrier_cation=barrier_cat,
                core_anion=core_an,
                barrier_anion=barrier_an,
                morphology=g.morphology,
                nominal_dimensions_A=g.report.get("nominal_dimensions_A"),
            )

        wall_grid = np.zeros(grid_shape, dtype=bool)
        wall_grid[p1_c, p2_c, p0_c] = is_wall_cat
        n_barrier = int(np.count_nonzero(wall_grid))
        cation_bits = np.packbits(wall_grid.ravel(), bitorder="little")

        return cls(
            (nx, ny, nz),
            cation_bits,
            p,
            k_frac=k_frac,
            a_ref_A=a_ref,
            spin=(model.spin == 2),
            atomic_soc=model.atomic_soc,
            use_harrison_scaling=model.use_harrison_scaling,
            core_cation=core_cat,
            barrier_cation=barrier_cat,
            core_anion=core_an,
            barrier_anion=barrier_an,
            morphology=g.morphology,
            n_barrier_cations=n_barrier,
            nominal_dimensions_A=g.report.get("nominal_dimensions_A"),
        )

    # -----------------------------------------------------------------------
    # k-point / Bloch phase management
    # -----------------------------------------------------------------------

    def set_k_frac(self, k_frac: Sequence[float]) -> None:
        """Update fractional supercell Bloch wavevector ``k_frac`` and bond phases."""
        k = np.asarray(k_frac, dtype=np.float64)
        if k.shape != (3,) or not np.isfinite(k).all():
            raise ValueError("k_frac must be a finite 3-vector.")
        k = np.remainder(k, 1.0)
        self.k_frac = (float(k[0]), float(k[1]), float(k[2]))
        self._is_gamma = bool(np.all(np.abs(k) < 1e-15))

        if self._is_gamma:
            self.bond_phases = np.ones(4, dtype=np.complex128)
        else:
            nx, ny, nz = self.repeat
            angles = (2.0 * np.pi) * (
                k[0] * PRIMITIVE_BOND_DU[:, 0] / (2.0 * nx)
                + k[1] * PRIMITIVE_BOND_DU[:, 1] / (2.0 * ny)
                + k[2] * PRIMITIVE_BOND_DU[:, 2] / (2.0 * nz)
            )
            self.bond_phases = np.ascontiguousarray(np.exp(1j * angles), dtype=np.complex128)

        # Keep GPU bond_phases synchronized if already uploaded
        if self._on_gpu and self._gpu_tables:
            cp = _import_cupy()
            for key, tbl in self._gpu_tables.items():
                cdt = cp.complex64 if key == "c64" else cp.complex128
                tbl["bond_phases"] = cp.asarray(self.bond_phases, dtype=cdt)

    # -----------------------------------------------------------------------
    # Exact CSR <-> Primitive-FCC gauge transforms
    # -----------------------------------------------------------------------

    def _get_csr_mapping(
        self, model: AtomisticSKModel
    ) -> Tuple[np.ndarray, Optional[np.ndarray], bool]:
        if not isinstance(model, AtomisticSKModel):
            raise TypeError("model must be an AtomisticSKModel instance.")
        if tuple(int(r) for r in model.geometry.repeat) != self.repeat:
            raise ValueError(
                f"Repeat mismatch: model has {tuple(int(r) for r in model.geometry.repeat)}, "
                f"stencil has {self.repeat}."
            )
        is_vac_csr = bool(model._has_vacuum)
        expected_atoms = self.n_active_atoms if is_vac_csr else self.n_atoms
        if model.local_dim != self.local_dim or model.n_atoms != expected_atoms:
            raise ValueError(
                f"Dimension mismatch: model ({model.n_atoms} atoms, local_dim={model.local_dim}) "
                f"vs stencil ({expected_atoms} atoms, local_dim={self.local_dim})."
            )

        cache_key = (id(model), self.k_frac)
        cached = self._csr_map_cache.get(cache_key)
        if cached is not None:
            return cached

        g = model.geometry
        nx, ny, nz = self.repeat
        n1, n2, n0 = self.grid_shape
        if is_vac_csr:
            act = model.active_atom_indices
            c = g.cell_index[act].astype(np.int64)
            b = g.basis_index[act].astype(np.int64)
        else:
            c = g.cell_index.astype(np.int64)
            b = g.basis_index.astype(np.int64)
        s = b % 4
        alpha = b // 4  # 0 = anion, 1 = cation
        u = 2 * c + FCC_SUBLATTICE_HALF_INT[s]
        p1 = np.mod(u[:, 0], n1)
        p2 = np.mod(u[:, 1], n2)
        p0 = np.mod((u[:, 0] + u[:, 1] + u[:, 2]) // 2, n0)

        if is_vac_csr:
            atom_map = ((((p1 * n2) + p2) * n0 + p0) * 2 + alpha).astype(np.int64)
            if self._is_gamma:
                phase_fwd: Optional[np.ndarray] = None
            else:
                kx, ky, kz = self.k_frac
                angle = -(2.0 * np.pi) * (
                    kx * u[:, 0] / (2.0 * nx)
                    + ky * u[:, 1] / (2.0 * ny)
                    + kz * u[:, 2] / (2.0 * nz)
                )
                phase_fwd = np.exp(1j * angle).astype(np.complex128)
        else:
            atom_map = np.empty((*self.grid_shape, 2), dtype=np.int32)
            atom_map[p1, p2, p0, alpha] = np.arange(self.n_atoms, dtype=np.int32)
            if self._is_gamma:
                phase_fwd = None
            else:
                kx, ky, kz = self.k_frac
                angle = -(2.0 * np.pi) * (
                    kx * u[:, 0] / (2.0 * nx)
                    + ky * u[:, 1] / (2.0 * ny)
                    + kz * u[:, 2] / (2.0 * nz)
                )
                phase_fwd = np.empty((*self.grid_shape, 2), dtype=np.complex128)
                phase_fwd[p1, p2, p0, alpha] = np.exp(1j * angle)

        # Keep cache bounded so parity tests never leak memory
        if len(self._csr_map_cache) >= 8:
            self._csr_map_cache.clear()
        self._csr_map_cache[cache_key] = (atom_map, phase_fwd, is_vac_csr)
        return atom_map, phase_fwd, is_vac_csr

    def from_csr_vector(
        self,
        model: AtomisticSKModel,
        x_csr: np.ndarray,
        *,
        grid: bool = False,
    ) -> np.ndarray:
        """Transform a vector from ``AtomisticSKModel`` CSR basis into primitive-FCC gauge.

        Applies ``x_prim = U @ P @ x_csr`` where ``P`` permutes atoms onto
        ``(2*nx, 2*ny, nz, 2)`` and ``U = diag(exp(-2 pi i k · u / (2*repeat)))``
        matches ``FFTVcaPreconditioner._build_primitive_fcc_mapping``.
        """
        atom_map, phase_fwd, is_vac_csr = self._get_csr_mapping(model)
        arr = np.asarray(x_csr)
        is_c64 = arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32))
        out_dtype = np.complex64 if is_c64 else np.complex128
        csr_dim = model.dimension

        if arr.ndim == 1:
            if arr.shape != (csr_dim,):
                raise ValueError(f"Expected 1D vector of length {csr_dim}, got {arr.shape}.")
            x_atoms = arr.astype(out_dtype, copy=False).reshape(model.n_atoms, self.local_dim)
            if is_vac_csr:
                out_flat = np.zeros((self.n_atoms, self.local_dim), dtype=out_dtype)
                vals = x_atoms if phase_fwd is None else (x_atoms * phase_fwd.astype(out_dtype, copy=False)[:, None])
                out_flat[atom_map] = vals
                u = out_flat.reshape(*self.grid_shape, 2, self.local_dim)
            else:
                u = x_atoms[atom_map]
                if phase_fwd is not None:
                    u = u * phase_fwd.astype(out_dtype, copy=False)[..., None]
            return np.ascontiguousarray(u) if grid else np.ascontiguousarray(u.reshape(self.dimension))

        if arr.ndim == 2 and arr.shape[0] == csr_dim:
            ncols = arr.shape[1]
            x_atoms = arr.astype(out_dtype, copy=False).reshape(model.n_atoms, self.local_dim, ncols)
            if is_vac_csr:
                out_flat = np.zeros((self.n_atoms, self.local_dim, ncols), dtype=out_dtype)
                vals = x_atoms if phase_fwd is None else (x_atoms * phase_fwd.astype(out_dtype, copy=False)[:, None, None])
                out_flat[atom_map] = vals
                u = out_flat.reshape(*self.grid_shape, 2, self.local_dim, ncols)
            else:
                u = x_atoms[atom_map]  # (*grid_shape, 2, local_dim, ncols)
                if phase_fwd is not None:
                    u = u * phase_fwd.astype(out_dtype, copy=False)[..., None, None]
            return np.ascontiguousarray(u) if grid else np.ascontiguousarray(u.reshape(self.dimension, ncols))

        raise ValueError(
            f"Expected x_csr shape ({csr_dim},) or ({csr_dim}, ncols), got {arr.shape}."
        )

    def to_csr_vector(
        self,
        model: AtomisticSKModel,
        x_prim: np.ndarray,
    ) -> np.ndarray:
        """Transform a primitive-FCC gauge vector back to ``AtomisticSKModel`` CSR basis."""
        atom_map, phase_fwd, is_vac_csr = self._get_csr_mapping(model)
        arr = np.asarray(x_prim)
        is_c64 = arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32))
        out_dtype = np.complex64 if is_c64 else np.complex128
        grid_full = (*self.grid_shape, 2, self.local_dim)

        if arr.shape == (self.dimension,) or arr.shape == grid_full:
            if is_vac_csr:
                u_flat = arr.astype(out_dtype, copy=False).reshape(self.n_atoms, self.local_dim)
                out = u_flat[atom_map]
                if phase_fwd is not None:
                    out = out * phase_fwd.conj().astype(out_dtype, copy=False)[:, None]
                return np.ascontiguousarray(out.reshape(model.dimension))
            u = arr.astype(out_dtype, copy=False).reshape(grid_full)
            if phase_fwd is not None:
                u = u * phase_fwd.conj().astype(out_dtype, copy=False)[..., None]
            out = np.empty((self.n_atoms, self.local_dim), dtype=out_dtype)
            out[atom_map] = u
            return out.reshape(self.dimension)

        if arr.ndim == 2 and arr.shape[0] == self.dimension:
            ncols = arr.shape[1]
            if is_vac_csr:
                u_flat = arr.astype(out_dtype, copy=False).reshape(self.n_atoms, self.local_dim, ncols)
                out = u_flat[atom_map]
                if phase_fwd is not None:
                    out = out * phase_fwd.conj().astype(out_dtype, copy=False)[:, None, None]
                return np.ascontiguousarray(out.reshape(model.dimension, ncols))
            u = arr.astype(out_dtype, copy=False).reshape(*grid_full, ncols)
            if phase_fwd is not None:
                u = u * phase_fwd.conj().astype(out_dtype, copy=False)[..., None, None]
            out = np.empty((self.n_atoms, self.local_dim, ncols), dtype=out_dtype)
            out[atom_map] = u
            return out.reshape(self.dimension, ncols)

        raise ValueError(
            f"Expected x_prim shape ({self.dimension},), {grid_full}, or ({self.dimension}, ncols), "
            f"got {arr.shape}."
        )

    # -----------------------------------------------------------------------
    # Introspection properties & memory accounting
    # -----------------------------------------------------------------------

    @property
    def is_2bit(self) -> bool:
        """Whether this stencil operates in 2-bit vacuum/core-shell/passivation mode."""
        return self._use_2bit

    @property
    def shell_anion(self) -> str:
        """Shell/barrier anion species (equals ``core_anion`` for common-anion systems)."""
        return self.barrier_anion

    @property
    def has_two_anions(self) -> bool:
        """Whether core and shell/barrier use two distinct anion species (e.g. Se/S in CdSe/ZnS)."""
        return self.barrier_anion != self.core_anion

    @property
    def has_vacuum(self) -> bool:
        """Whether at least one site in the primitive-FCC grid is marked vacuum (``00``)."""
        return self._has_vacuum

    @property
    def n_active_atoms(self) -> int:
        """Exact number of non-vacuum crystal atoms."""
        return self._n_active_atoms

    @property
    def n_active_dofs(self) -> int:
        """Exact number of non-vacuum spin-orbital degrees of freedom."""
        return self._n_active_atoms * self.local_dim

    @property
    def mask_nbytes(self) -> int:
        """Byte size of the bit-packed species/geometry mask(s)."""
        if self._use_2bit:
            assert self.anion_codes is not None and self.cation_codes is not None
            return int(self.anion_codes.nbytes + self.cation_codes.nbytes)
        assert self.cation_bits is not None
        return int(self.cation_bits.nbytes)

    @property
    def n_barrier_cations(self) -> int:
        """Exact count of barrier-species cations."""
        return self._n_barrier_cations

    @property
    def n_core_cations(self) -> int:
        """Exact count of core-species active cations."""
        n_act_cat = self.n_prim - self._cation_code_counts[0]
        return n_act_cat - self._n_barrier_cations

    @property
    def xbar_actual(self) -> float:
        """Exact discrete barrier cation fraction among active cations in ``[0, 1]``."""
        n_act_cat = self.n_prim - self._cation_code_counts[0]
        if n_act_cat <= 0:
            return 0.0
        return float(self._n_barrier_cations) / float(n_act_cat)

    @property
    def is_on_gpu(self) -> bool:
        """Whether the bit-packed mask and lookup tables are currently resident on GPU."""
        return self._on_gpu

    def vca_composition(self) -> Dict[str, float]:
        """Exact discrete cation fractions matching ``AtomisticSKModel.vca_composition()``."""
        if self.core_cation == self.barrier_cation:
            return {self.core_cation: 1.0}
        xb = self.xbar_actual
        return {self.core_cation: 1.0 - xb, self.barrier_cation: xb}

    def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
        """Minimum streaming memory traffic (bytes) per matrix-free ``y = H @ x`` matvec.

        Counts reading ``x`` + writing ``y`` + reading packed mask(s) (ideal L2
        stencil neighbor reuse). A fused in-place Chebyshev step additionally reads
        ``v_old`` (``+ dimension * itemsize`` bytes).
        """
        itemsize = int(np.dtype(dtype).itemsize)
        return int(2 * self.dimension * itemsize + self.mask_nbytes)

    def unpack_cation_mask(self) -> np.ndarray:
        """Unpack cation barrier mask into a ``(2*nx, 2*ny, nz)`` bool array (``True = barrier``)."""
        if not self._use_2bit:
            assert self.cation_bits is not None
            return (
                np.unpackbits(self.cation_bits, bitorder="little")[: self.n_prim]
                .reshape(self.grid_shape)
                .astype(bool, copy=False)
            )
        assert self.cation_codes is not None
        cat_c = unpack_2bit(self.cation_codes, self.n_prim).reshape(self.grid_shape)
        if self._surface_is_shell:
            return (cat_c == SITE_SHELL) | (cat_c == SITE_SURFACE)
        return cat_c == SITE_SHELL

    def unpack_site_codes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(anion_codes_grid, cation_codes_grid)`` each ``uint8`` of shape ``grid_shape``."""
        if self._use_2bit:
            assert self.anion_codes is not None and self.cation_codes is not None
            an_g = unpack_2bit(self.anion_codes, self.n_prim).reshape(self.grid_shape)
            cat_g = unpack_2bit(self.cation_codes, self.n_prim).reshape(self.grid_shape)
            return an_g, cat_g
        an_g = np.full(self.grid_shape, SITE_CORE, dtype=np.uint8)
        cat_g = np.where(self.unpack_cation_mask(), np.uint8(SITE_SHELL), np.uint8(SITE_CORE))
        return an_g, cat_g

    def active_atom_mask_slice(self, p1_start: int, p1_end: int) -> np.ndarray:
        """Return ``(p1_end - p1_start, N2, N0, 2)`` bool active-atom mask without full-grid unpack."""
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
        """Return ``(*grid_shape, 2)`` boolean mask (``True`` on non-vacuum crystal atoms)."""
        if not self._has_vacuum:
            return np.ones((*self.grid_shape, 2), dtype=bool)
        return self.active_atom_mask_slice(0, self.grid_shape[0])

    def zero_vacuum_inplace(self, vec: Any, backend: str = "auto") -> None:
        """Zero all vacuum-site DOFs in-place on CPU (NumPy) or GPU (CuPy).

        Accepts shapes ``(dimension,)``, ``(*grid_shape, 2, local_dim)``,
        ``(B, dimension)``, or ``(B, *grid_shape, 2, local_dim)``. No-op when
        ``has_vacuum`` is ``False``.
        """
        if not self._has_vacuum:
            return
        bk = str(backend).strip().lower()
        is_numpy = isinstance(vec, np.ndarray)
        if bk == "auto":
            use_gpu = not is_numpy
        elif bk == "cpu":
            use_gpu = False
        elif bk == "gpu":
            use_gpu = True
        else:
            raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpu', or 'gpu'.")

        grid_full = (*self.grid_shape, 2, self.local_dim)
        if vec.shape in ((self.dimension,), grid_full):
            n_batch = 1
        elif vec.ndim == 2 and vec.shape[1] == self.dimension:
            n_batch = int(vec.shape[0])
        elif vec.ndim == 6 and vec.shape[1:] == grid_full:
            n_batch = int(vec.shape[0])
        else:
            raise ValueError(
                f"Expected vec shape ({self.dimension},), {grid_full}, (B, {self.dimension}), "
                f"or (B, *grid_full), got {vec.shape}."
            )
        if n_batch == 0:
            return

        if use_gpu:
            cp = _import_cupy()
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

        # CPU slabbed in-place vacuum zeroing (bounded temporary memory)
        v_view = vec.reshape(n_batch, *self.grid_shape, 2, self.local_dim)
        n1, n2, n0 = self.grid_shape
        slice_cells = n2 * n0
        chunk_p1 = max(4, min(n1, (1_048_576 // max(1, slice_cells)) // 4 * 4 or 4))
        for p1_s in range(0, n1, chunk_p1):
            p1_e = min(n1, p1_s + chunk_p1)
            vac = ~self.active_atom_mask_slice(p1_s, p1_e)  # (c, N2, N0, 2)
            if np.any(vac):
                v_view[:, p1_s:p1_e, :, :, :, :][:, vac, :] = 0

    def cuda_kernel_source(self, dtype: Any = np.complex64) -> str:
        """Return the rendered 64-bit-indexed CUDA C++ kernel source for this stencil."""
        return build_cuda_kernel_source(
            dtype,
            n_orb=self.n_orb,
            n_spin=self.spin,
            idx_s=self._idx_s,
            idx_px=self._idx_px,
            idx_py=self._idx_py,
            idx_pz=self._idx_pz,
        )

    # -----------------------------------------------------------------------
    # Analytic Gershgorin / Block-Gershgorin spectral bounds
    # -----------------------------------------------------------------------

    def estimate_spectral_bounds(self, margin: float = 0.05) -> Tuple[float, float]:
        """Return rigorous O(1) analytic lower/upper spectral bounds ``(e_min, e_max)`` on ``H``.

        Combines element-wise Gershgorin and Hermitian block-Gershgorin (Feingold-Varga)
        theorems across active atomic species (taking the tighter rigorous intersection),
        then expands the half-width by relative ``margin`` (default 5%) for Chebyshev
        stability. Accounts rigorously for 2-bit vacuum truncation and missing-bond
        ``sp3`` hybrid passivation shifts.
        """
        m_val = float(margin)
        if not (math.isfinite(m_val) and m_val >= 0.0):
            raise ValueError(f"margin must be finite and >= 0, got {margin!r}.")

        elem_lo = math.inf
        elem_hi = -math.inf
        blk_lo = math.inf
        blk_hi = -math.inf

        def _update_elem(ons: np.ndarray, hop_row_l1: np.ndarray) -> None:
            nonlocal elem_lo, elem_hi
            diag = np.real(np.diag(ons))
            off_ons = np.sum(np.abs(ons), axis=1) - np.abs(np.diag(ons))
            hop_rep = np.repeat(hop_row_l1, self.spin)
            rad = off_ons + hop_rep
            elem_lo = min(elem_lo, float(np.min(diag - rad)))
            elem_hi = max(elem_hi, float(np.max(diag + rad)))

        def _update_blk(ons: np.ndarray, rad_spec: float) -> None:
            nonlocal blk_lo, blk_hi
            ev = np.linalg.eigvalsh(ons)
            blk_lo = min(blk_lo, float(ev[0]) - rad_spec)
            blk_hi = max(blk_hi, float(ev[-1]) + rad_spec)

        if not self._use_2bit:
            has_core = self._n_barrier_cations < self.n_prim
            has_wall = self._n_barrier_cations > 0

            # ---- 1. Element-wise Gershgorin bounds ----
            if has_core:
                cat_core_l1 = np.sum(np.abs(self.hop_core), axis=(0, 1))
                _update_elem(self.onsite_core, cat_core_l1)
            if has_wall:
                cat_wall_l1 = np.sum(np.abs(self._hop_wall_1bit), axis=(0, 1))
                _update_elem(self.onsite_wall, cat_wall_l1)

            an_core_per_b = np.sum(np.abs(self.hop_core), axis=2)  # (4, n_orb)
            an_wall_per_b = np.sum(np.abs(self._hop_wall_1bit), axis=2)  # (4, n_orb)
            if has_core and has_wall:
                an_l1 = np.sum(np.maximum(an_core_per_b, an_wall_per_b), axis=0)
            elif has_core:
                an_l1 = np.sum(an_core_per_b, axis=0)
            else:
                an_l1 = np.sum(an_wall_per_b, axis=0)
            _update_elem(self.onsite_anion, an_l1)

            # ---- 2. Hermitian Block-Gershgorin bounds ----
            s_core = np.array([float(np.linalg.norm(self.hop_core[b], ord=2)) for b in range(4)])
            s_wall = np.array([float(np.linalg.norm(self._hop_wall_1bit[b], ord=2)) for b in range(4)])
            if has_core:
                _update_blk(self.onsite_core, float(np.sum(s_core)))
            if has_wall:
                _update_blk(self.onsite_wall, float(np.sum(s_wall)))
            if has_core and has_wall:
                r_an = float(np.sum(np.maximum(s_core, s_wall)))
            elif has_core:
                r_an = float(np.sum(s_core))
            else:
                r_an = float(np.sum(s_wall))
            _update_blk(self.onsite_anion, r_an)
        else:
            if self._has_vacuum:
                elem_lo = min(elem_lo, 0.0)
                elem_hi = max(elem_hi, 0.0)
                blk_lo = min(blk_lo, 0.0)
                blk_hi = max(blk_hi, 0.0)

            active_cat_codes = [c for c in (1, 2, 3) if self._cation_code_counts[c] > 0]
            active_an_codes = [c for c in (1, 2, 3) if self._anion_code_counts[c] > 0]
            mask_list = list(range(16)) if self._has_vacuum else [0]

            # Active anion rows across all possible missing-bond patterns (exact 2-anion pair table)
            for ac in active_an_codes:
                ons_base = self._onsite_an_tbl[ac - 1]
                an_per_b_l1 = np.zeros((4, self.n_orb), dtype=np.float64)
                an_per_b_spec = np.zeros(4, dtype=np.float64)
                for cc in active_cat_codes:
                    h_ac = self._hop_tbl[ac - 1, cc - 1]
                    an_per_b_l1 = np.maximum(an_per_b_l1, np.sum(np.abs(h_ac), axis=2))
                    for b in range(4):
                        an_per_b_spec[b] = max(an_per_b_spec[b], float(np.linalg.norm(h_ac[b], ord=2)))
                for miss_mask in mask_list:
                    ons = ons_base
                    if miss_mask != 0 and self.passivation_anion_shift_eV != 0.0:
                        assert self._sp3_proj_an_unit is not None
                        p_sum = np.zeros((self.local_dim, self.local_dim), dtype=np.float64)
                        for b in range(4):
                            if miss_mask & (1 << b):
                                p_sum += self._sp3_proj_an_unit[b]
                        ons = ons_base + self.passivation_anion_shift_eV * p_sum
                    l1_row = np.zeros(self.n_orb, dtype=np.float64)
                    spec_rad = 0.0
                    if active_cat_codes:
                        for b in range(4):
                            if not (miss_mask & (1 << b)):
                                l1_row += an_per_b_l1[b]
                                spec_rad += an_per_b_spec[b]
                    _update_elem(ons, l1_row)
                    _update_blk(ons, spec_rad)

            # Active cation rows across all possible missing-bond patterns (exact 2-anion pair table)
            for cc in active_cat_codes:
                ons_base = self._onsite_cat_tbl[cc - 1]
                cat_b_l1 = np.zeros((4, self.n_orb), dtype=np.float64)
                cat_b_spec = np.zeros(4, dtype=np.float64)
                for ac in active_an_codes:
                    h_ac = self._hop_tbl[ac - 1, cc - 1]
                    cat_b_l1 = np.maximum(cat_b_l1, np.sum(np.abs(h_ac), axis=1))
                    for b in range(4):
                        cat_b_spec[b] = max(cat_b_spec[b], float(np.linalg.norm(h_ac[b], ord=2)))
                for miss_mask in mask_list:
                    ons = ons_base
                    if miss_mask != 0 and self.passivation_cation_shift_eV != 0.0:
                        assert self._sp3_proj_cat_unit is not None
                        p_sum = np.zeros((self.local_dim, self.local_dim), dtype=np.float64)
                        for b in range(4):
                            if miss_mask & (1 << b):
                                p_sum += self._sp3_proj_cat_unit[b]
                        ons = ons_base + self.passivation_cation_shift_eV * p_sum
                    l1_row = np.zeros(self.n_orb, dtype=np.float64)
                    spec_rad = 0.0
                    if active_an_codes:
                        for b in range(4):
                            if not (miss_mask & (1 << b)):
                                l1_row += cat_b_l1[b]
                                spec_rad += cat_b_spec[b]
                    _update_elem(ons, l1_row)
                    _update_blk(ons, spec_rad)

            if not math.isfinite(elem_lo):
                elem_lo, elem_hi, blk_lo, blk_hi = -1.0, 1.0, -1.0, 1.0

        # Both theorems are rigorous bounds on every eigenvalue, so intersection is rigorous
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
    # Fast vectorized NumPy CPU backend (1-bit, 2-bit, batched, fused, velocity)
    # -----------------------------------------------------------------------

    def _resolve_cpu_view(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...], np.dtype]:
        arr = np.asarray(x)
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if arr.shape == (self.dimension,):
            orig_shape = (self.dimension,)
        elif arr.shape == grid_full:
            orig_shape = grid_full
        else:
            raise ValueError(
                f"Expected input shape ({self.dimension},) or {grid_full}, got {arr.shape}."
            )
        if arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32)):
            work_dtype = np.dtype(np.complex64)
        elif arr.dtype in (np.dtype(np.complex128), np.dtype(np.float64)):
            work_dtype = np.dtype(np.complex128)
        else:
            work_dtype = np.dtype(np.complex128)
        view = arr.astype(work_dtype, copy=False).reshape(grid_full)
        return view, orig_shape, work_dtype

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
            raise ValueError(
                f"Expected batch shape (B, {self.dimension}) or (B, *grid_full), got {arr.shape}."
            )
        if arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32)):
            work_dtype = np.dtype(np.complex64)
        elif arr.dtype in (np.dtype(np.complex128), np.dtype(np.float64)):
            work_dtype = np.dtype(np.complex128)
        else:
            work_dtype = np.dtype(np.complex128)
        view = arr.astype(work_dtype, copy=False).reshape(n_batch, *grid_full)
        return view, orig_shape, work_dtype

    def _matvec_cpu_core(
        self,
        x_batch: np.ndarray,
        cdt: np.dtype,
        *,
        velocity_axis: Optional[int] = None,
    ) -> np.ndarray:
        """Unified vectorized NumPy stencil engine for ``(B, N1, N2, N0, 2, local_dim)``."""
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
            disps = (0.25 * self.a_ref_A) * ZB_BOND_SIGNS[:, ax].astype(np.float64)
            eff_phases = ((1j * disps) * self.bond_phases).astype(cdt, copy=False)
            apply_phase = True
        else:
            eff_phases = self.bond_phases.astype(cdt, copy=False)
            apply_phase = not self._is_gamma

        x_an = x_batch[..., 0, :]   # (B, N1, N2, N0, ldim)
        x_cat = x_batch[..., 1, :]  # (B, N1, N2, N0, ldim)
        x_an_flat = x_an.reshape(n_batch, n_prim, ldim)
        x_cat_flat = x_cat.reshape(n_batch, n_prim, ldim)

        y_batch = np.zeros_like(x_batch)
        y_an = y_batch[..., 0, :]
        y_cat = y_batch[..., 1, :]
        y_an_flat = y_an.reshape(n_batch, n_prim, ldim)
        y_cat_flat = y_cat.reshape(n_batch, n_prim, ldim)

        buf_flat = np.empty((n_batch, n_prim, ldim), dtype=cdt)
        buf_grid = buf_flat.reshape(n_batch, *self.grid_shape, ldim)

        if not self._use_2bit:
            assert self.cation_bits is not None
            is_wall_flat = (
                np.unpackbits(self.cation_bits, bitorder="little")[:n_prim].astype(bool, copy=False)
            )
            has_core = self._n_barrier_cations < n_prim
            has_wall = self._n_barrier_cations > 0
            core_idx = ~is_wall_flat if (has_core and has_wall) else None

            # ---- 1. Onsite + atomic SOC (strictly zero for velocity operator) ----
            if not is_vel:
                ons_an_T = np.ascontiguousarray(self.onsite_anion.T, dtype=cdt)
                ons_core_T = np.ascontiguousarray(self.onsite_core.T, dtype=cdt)
                ons_wall_T = np.ascontiguousarray(self.onsite_wall.T, dtype=cdt)
                np.matmul(x_an_flat, ons_an_T, out=y_an_flat)
                if has_core and has_wall:
                    assert core_idx is not None
                    y_cat_flat[:, core_idx, :] = x_cat_flat[:, core_idx, :] @ ons_core_T
                    y_cat_flat[:, is_wall_flat, :] = x_cat_flat[:, is_wall_flat, :] @ ons_wall_T
                elif has_core:
                    np.matmul(x_cat_flat, ons_core_T, out=y_cat_flat)
                else:
                    np.matmul(x_cat_flat, ons_wall_T, out=y_cat_flat)

            # ---- 2. Four tetrahedral nearest-neighbor bonds ----
            for b in range(4):
                dp1, dp2, dp0 = (int(v) for v in PRIMITIVE_BOND_OFFSETS[b])
                ep = eff_phases[b]
                ep_conj = np.conj(ep)

                Tc_T = self._hop_core_spin_T[b].astype(cdt, copy=False)
                Tw_T = self._hop_wall_spin_T[b].astype(cdt, copy=False)
                Tc = self._hop_core_spin[b].astype(cdt, copy=False)
                Tw = self._hop_wall_spin[b].astype(cdt, copy=False)

                # (a) Contribution to ANION row
                if has_core and has_wall:
                    assert core_idx is not None
                    buf_flat[:, core_idx, :] = x_cat_flat[:, core_idx, :] @ Tc_T
                    buf_flat[:, is_wall_flat, :] = x_cat_flat[:, is_wall_flat, :] @ Tw_T
                elif has_core:
                    np.matmul(x_cat_flat, Tc_T, out=buf_flat)
                else:
                    np.matmul(x_cat_flat, Tw_T, out=buf_flat)

                if apply_phase:
                    buf_flat *= ep

                if dp1 == 0 and dp2 == 0 and dp0 == 0:
                    y_an += buf_grid
                else:
                    y_an += np.roll(buf_grid, shift=(-dp1, -dp2, -dp0), axis=(1, 2, 3))

                # (b) Contribution to CATION row
                if dp1 == 0 and dp2 == 0 and dp0 == 0:
                    x_an_nb_flat = x_an_flat
                else:
                    x_an_nb_flat = np.roll(x_an, shift=(dp1, dp2, dp0), axis=(1, 2, 3)).reshape(
                        n_batch, n_prim, ldim
                    )

                if has_core and has_wall:
                    assert core_idx is not None
                    buf_flat[:, core_idx, :] = x_an_nb_flat[:, core_idx, :] @ Tc
                    buf_flat[:, is_wall_flat, :] = x_an_nb_flat[:, is_wall_flat, :] @ Tw
                elif has_core:
                    np.matmul(x_an_nb_flat, Tc, out=buf_flat)
                else:
                    np.matmul(x_an_nb_flat, Tw, out=buf_flat)

                if apply_phase:
                    buf_flat *= ep_conj

                y_cat_flat += buf_flat

            return y_batch

        # ---------------- 2-BIT MODE ----------------
        assert self.anion_codes is not None and self.cation_codes is not None
        an_c = unpack_2bit(self.anion_codes, n_prim)
        cat_c = unpack_2bit(self.cation_codes, n_prim)
        an_active = an_c != SITE_VACUUM
        cat_active = cat_c != SITE_VACUUM
        an_masks = [an_c == c for c in (1, 2, 3)]
        cat_masks = [cat_c == c for c in (1, 2, 3)]
        an_has = [bool(self._anion_code_counts[c] > 0) for c in (1, 2, 3)]
        cat_has = [bool(self._cation_code_counts[c] > 0) for c in (1, 2, 3)]

        # 1. Onsite + atomic SOC
        if not is_vel:
            for ci in range(3):
                if an_has[ci]:
                    ons_T = np.ascontiguousarray(self._onsite_an_tbl[ci].T, dtype=cdt)
                    y_an_flat[:, an_masks[ci], :] = x_an_flat[:, an_masks[ci], :] @ ons_T
                if cat_has[ci]:
                    ons_T = np.ascontiguousarray(self._onsite_cat_tbl[ci].T, dtype=cdt)
                    y_cat_flat[:, cat_masks[ci], :] = x_cat_flat[:, cat_masks[ci], :] @ ons_T

        # 2. Bonds (exact 2-anion x 2-cation pair table) + missing-bond sp3 dangling-bond passivation
        an_c_grid = an_c.reshape(self.grid_shape)
        cat_c_grid = cat_c.reshape(self.grid_shape)

        for b in range(4):
            dp1, dp2, dp0 = (int(v) for v in PRIMITIVE_BOND_OFFSETS[b])
            ep = eff_phases[b]
            ep_conj = np.conj(ep)

            # (a) ANION row: gather from active neighbor cations at +dp_b
            if dp1 == 0 and dp2 == 0 and dp0 == 0:
                x_cat_nb_flat = x_cat_flat
                nb_cat_c = cat_c
            else:
                x_cat_nb_flat = np.roll(x_cat, shift=(-dp1, -dp2, -dp0), axis=(1, 2, 3)).reshape(
                    n_batch, n_prim, ldim
                )
                nb_cat_c = np.roll(cat_c_grid, shift=(-dp1, -dp2, -dp0), axis=(0, 1, 2)).ravel()

            for ai in range(3):
                if not an_has[ai]:
                    continue
                for ci in range(3):
                    if not cat_has[ci]:
                        continue
                    sel = an_masks[ai] & (nb_cat_c == (ci + 1))
                    if not np.any(sel):
                        continue
                    T_T = self._hop_tbl_spin_T[ai][ci][b].astype(cdt, copy=False)
                    contrib = x_cat_nb_flat[:, sel, :] @ T_T
                    if apply_phase:
                        contrib *= ep
                    y_an_flat[:, sel, :] += contrib

            # Exact missing-bond sp3 passivation on anion
            if (not is_vel) and self.passivation_anion_shift_eV != 0.0 and self._cation_code_counts[0] > 0:
                miss_an = an_active & (nb_cat_c == SITE_VACUUM)
                if np.any(miss_an):
                    assert self._sp3_proj_an_unit is not None
                    P_an = (self.passivation_anion_shift_eV * self._sp3_proj_an_unit[b]).astype(cdt, copy=False)
                    y_an_flat[:, miss_an, :] += x_an_flat[:, miss_an, :] @ P_an

            # (b) CATION row: gather from active neighbor anions at -dp_b
            if dp1 == 0 and dp2 == 0 and dp0 == 0:
                x_an_nb_flat = x_an_flat
                nb_an_c = an_c
            else:
                x_an_nb_flat = np.roll(x_an, shift=(dp1, dp2, dp0), axis=(1, 2, 3)).reshape(
                    n_batch, n_prim, ldim
                )
                nb_an_c = np.roll(an_c_grid, shift=(dp1, dp2, dp0), axis=(0, 1, 2)).ravel()

            for ci in range(3):
                if not cat_has[ci]:
                    continue
                for ai in range(3):
                    if not an_has[ai]:
                        continue
                    sel = cat_masks[ci] & (nb_an_c == (ai + 1))
                    if not np.any(sel):
                        continue
                    T = self._hop_tbl_spin[ai][ci][b].astype(cdt, copy=False)
                    contrib = x_an_nb_flat[:, sel, :] @ T
                    if apply_phase:
                        contrib *= ep_conj
                    y_cat_flat[:, sel, :] += contrib

            # Exact missing-bond sp3 passivation on cation
            if (not is_vel) and self.passivation_cation_shift_eV != 0.0 and self._anion_code_counts[0] > 0:
                miss_cat = cat_active & (nb_an_c == SITE_VACUUM)
                if np.any(miss_cat):
                    assert self._sp3_proj_cat_unit is not None
                    P_cat = (self.passivation_cation_shift_eV * self._sp3_proj_cat_unit[b]).astype(cdt, copy=False)
                    y_cat_flat[:, miss_cat, :] += x_cat_flat[:, miss_cat, :] @ P_cat

        return y_batch

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        """Apply ``y = H @ x`` via vectorized NumPy stencil (exact for ``complex64`` & ``complex128``)."""
        x_grid, orig_shape, cdt = self._resolve_cpu_view(x)
        y_batch = self._matvec_cpu_core(x_grid[None, ...], cdt, velocity_axis=None)
        return y_batch[0].reshape(orig_shape)

    def matvec_batch_cpu(self, X: np.ndarray) -> np.ndarray:
        """Apply ``Y[b] = H @ X[b]`` for batched ``(B, dim)`` or ``(B, *grid_shape, 2, local_dim)`` arrays."""
        x_batch, orig_shape, cdt = self._resolve_cpu_batch_view(X)
        y_batch = self._matvec_cpu_core(x_batch, cdt, velocity_axis=None)
        return y_batch.reshape(orig_shape)

    def velocity_matvec_cpu(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """Apply exact Hermitian velocity operator ``v_axis |x> = i [H, r_axis] |x>`` (units: ``eV·Å``)."""
        x_grid, orig_shape, cdt = self._resolve_cpu_view(x)
        y_batch = self._matvec_cpu_core(x_grid[None, ...], cdt, velocity_axis=axis)
        return y_batch[0].reshape(orig_shape)

    def chebyshev_step_cpu(
        self,
        v_cur: np.ndarray,
        v_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> None:
        """In-place Chebyshev step ``v_old[:] = 2 * ((H - b_shift*I)/a_scale) @ v_cur - v_old``."""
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
        v_cur_typed = v_cur if v_cur.dtype == v_old.dtype else v_cur.astype(v_old.dtype, copy=False)

        if b != 0.0:
            hv -= b_typed * v_cur_typed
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
        """In-place Chebyshev step returning exact ``float64`` ``(norm2, dot)`` KPM reductions.

        Overwrites ``v_old`` in-place with ``v_new = (2/a)*(H - b*I) v_cur - v_old``
        (restricted to active crystal sites if ``has_vacuum``) and returns
        ``(sum_active |v_cur|^2, sum_active Re(conj(v_new) * v_cur))`` in ``float64``.
        """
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
        norm2 = float(np.dot(vc_r, vc_r))
        dot = float(np.dot(vn_r, vc_r))
        return norm2, dot

    def chebyshev_step_batch_cpu(
        self,
        V_cur: np.ndarray,
        V_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> None:
        """In-place batched Chebyshev step on ``(B, dim)`` or ``(B, *grid_shape, 2, local_dim)`` arrays."""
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
        v_cur_typed = V_cur if V_cur.dtype == V_old.dtype else V_cur.astype(V_old.dtype, copy=False)
        if b != 0.0:
            hv -= b_typed * v_cur_typed
        hv *= two_over_a
        np.subtract(hv, V_old, out=V_old)
        if self._has_vacuum:
            self.zero_vacuum_inplace(V_old, backend="cpu")

    def as_linear_operator(self, *, dtype: Any = np.complex128) -> LinearOperator:
        """Wrap the CPU matrix-free stencil as a ``scipy.sparse.linalg.LinearOperator``."""
        dt = np.dtype(dtype)
        return LinearOperator(
            (self.dimension, self.dimension),
            matvec=lambda v: self.matvec_cpu(np.asarray(v, dtype=dt)),
            rmatvec=lambda v: self.matvec_cpu(np.asarray(v, dtype=dt)),
            dtype=dt,
        )

    # -----------------------------------------------------------------------
    # Lazy CuPy GPU backend (64-bit indexed, fused KPM, batched, velocity)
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
            tbl: Dict[str, Any] = {
                "bond_phases": cp.asarray(self.bond_phases, dtype=cdt),
            }
            if not self._use_2bit:
                tbl["onsite_an"] = cp.asarray(self.onsite_anion, dtype=cdt)
                tbl["onsite_core"] = cp.asarray(self.onsite_core, dtype=cdt)
                tbl["onsite_wall"] = cp.asarray(self.onsite_wall, dtype=cdt)
                tbl["hop_core"] = cp.asarray(self.hop_core, dtype=rdt)
                tbl["hop_wall"] = cp.asarray(self._hop_wall_1bit, dtype=rdt)
            else:
                tbl["onsite_an_tbl"] = cp.asarray(self._onsite_an_tbl, dtype=cdt)
                tbl["onsite_cat_tbl"] = cp.asarray(self._onsite_cat_tbl, dtype=cdt)
                tbl["hop_tbl"] = cp.asarray(self._hop_tbl, dtype=rdt)
            self._gpu_tables[key] = tbl

        if key not in self._gpu_kernels:
            src = self.cuda_kernel_source(dt)
            if not self._use_2bit:
                self._gpu_kernels[key] = {
                    "matvec": cp.RawKernel(src, "zb_stencil_matvec"),
                    "cheb": cp.RawKernel(src, "zb_stencil_cheb_step"),
                    "cheb_fused": cp.RawKernel(src, "zb_stencil_cheb_step_fused"),
                    "matvec_batch": cp.RawKernel(src, "zb_stencil_matvec_batch"),
                    "cheb_batch": cp.RawKernel(src, "zb_stencil_cheb_step_batch"),
                    "velocity": cp.RawKernel(src, "zb_stencil_velocity"),
                }
            else:
                self._gpu_kernels[key] = {
                    "matvec": cp.RawKernel(src, "zb_stencil_2bit_matvec"),
                    "cheb": cp.RawKernel(src, "zb_stencil_2bit_cheb_step"),
                    "cheb_fused": cp.RawKernel(src, "zb_stencil_2bit_cheb_step_fused"),
                    "matvec_batch": cp.RawKernel(src, "zb_stencil_2bit_matvec_batch"),
                    "cheb_batch": cp.RawKernel(src, "zb_stencil_2bit_cheb_step_batch"),
                    "velocity": cp.RawKernel(src, "zb_stencil_2bit_velocity"),
                    "zero_vacuum": cp.RawKernel(src, "zb_stencil_2bit_zero_vacuum"),
                }

        return key, self._gpu_tables[key], self._gpu_kernels[key]

    def to_gpu(self) -> "MatrixFreeZincblendeStencil":
        """Upload bit-packed mask(s) to the active CUDA device (tables/kernels compiled lazily per dtype)."""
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
        """Release all GPU device buffers and compiled kernel references held by this stencil."""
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
        """Apply ``y_gpu = H @ x_gpu`` on GPU via 64-bit-indexed CuPy RawKernel."""
        cp = _import_cupy()
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if x_gpu.shape not in ((self.dimension,), grid_full):
            raise ValueError(
                f"Expected x_gpu shape ({self.dimension},) or {grid_full}, got {x_gpu.shape}."
            )
        x_in = cp.ascontiguousarray(x_gpu)
        key, tbl, kernels = self._ensure_gpu_dtype(x_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64

        if y_gpu is None:
            y_out = cp.empty(x_in.shape, dtype=x_in.dtype)
        else:
            if y_gpu.shape != x_in.shape:
                raise ValueError(f"y_gpu shape {y_gpu.shape} must match x_gpu shape {x_in.shape}.")
            if y_gpu.dtype != x_in.dtype:
                raise ValueError(f"y_gpu dtype {y_gpu.dtype} must match x_gpu dtype {x_in.dtype}.")
            if not y_gpu.flags.c_contiguous:
                raise ValueError("y_gpu must be C-contiguous.")
            if int(y_gpu.data.ptr) == int(x_in.data.ptr):
                raise ValueError("x_gpu and y_gpu must not alias in matvec_gpu.")
            y_out = y_gpu

        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        if not self._use_2bit:
            kernels["matvec"](
                grid,
                block,
                (
                    x_in,
                    y_out,
                    self._gpu_cation_bits,
                    tbl["onsite_an"],
                    tbl["onsite_core"],
                    tbl["onsite_wall"],
                    tbl["hop_core"],
                    tbl["hop_wall"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                ),
            )
        else:
            kernels["matvec"](
                grid,
                block,
                (
                    x_in,
                    y_out,
                    self._gpu_anion_codes,
                    self._gpu_cation_codes,
                    tbl["onsite_an_tbl"],
                    tbl["onsite_cat_tbl"],
                    tbl["hop_tbl"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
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
        """Fused single-pass in-place GPU Chebyshev step with zero extra vector allocation.

        Overwrites ``v_old_gpu`` in place with:
        ``v_old_gpu[:] = (2 / a_scale) * (H @ v_cur_gpu - b_shift * v_cur_gpu) - v_old_gpu``.
        """
        cp = _import_cupy()
        a = float(a_scale)
        b = float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if v_cur_gpu.shape not in ((self.dimension,), grid_full):
            raise ValueError(
                f"Expected v_cur_gpu shape ({self.dimension},) or {grid_full}, got {v_cur_gpu.shape}."
            )
        if v_old_gpu.shape != v_cur_gpu.shape:
            raise ValueError(
                f"Shape mismatch: v_cur_gpu={v_cur_gpu.shape} vs v_old_gpu={v_old_gpu.shape}."
            )
        if v_old_gpu.dtype != v_cur_gpu.dtype:
            raise ValueError(
                f"Dtype mismatch: v_cur_gpu={v_cur_gpu.dtype} vs v_old_gpu={v_old_gpu.dtype}."
            )
        if not v_old_gpu.flags.c_contiguous:
            raise ValueError("v_old_gpu must be C-contiguous for in-place chebyshev_step_gpu.")
        v_cur_in = cp.ascontiguousarray(v_cur_gpu)
        if int(v_cur_in.data.ptr) == int(v_old_gpu.data.ptr):
            raise ValueError("v_cur_gpu and v_old_gpu must not alias in memory.")

        key, tbl, kernels = self._ensure_gpu_dtype(v_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64

        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        if not self._use_2bit:
            kernels["cheb"](
                grid,
                block,
                (
                    v_cur_in,
                    v_old_gpu,
                    self._gpu_cation_bits,
                    tbl["onsite_an"],
                    tbl["onsite_core"],
                    tbl["onsite_wall"],
                    tbl["hop_core"],
                    tbl["hop_wall"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                    rdt(2.0 / a),
                    rdt(b),
                ),
            )
        else:
            kernels["cheb"](
                grid,
                block,
                (
                    v_cur_in,
                    v_old_gpu,
                    self._gpu_anion_codes,
                    self._gpu_cation_codes,
                    tbl["onsite_an_tbl"],
                    tbl["onsite_cat_tbl"],
                    tbl["hop_tbl"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                    rdt(self.passivation_anion_shift_eV),
                    rdt(self.passivation_cation_shift_eV),
                    rdt(2.0 / a),
                    rdt(b),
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
        """Fused in-place GPU Chebyshev step + ``float64`` warp/block-reduced ``(norm2, dot)``.

        Zeroes ``norm2_dev[0]`` and ``dot_dev[0]`` asynchronously, executes the stencil
        recurrence and register-level ``float64`` reductions in one pass, and returns
        ``(norm2_dev, dot_dev)`` (1-element ``float64`` device arrays).
        """
        cp = _import_cupy()
        a = float(a_scale)
        b = float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if v_cur_gpu.shape not in ((self.dimension,), grid_full):
            raise ValueError(
                f"Expected v_cur_gpu shape ({self.dimension},) or {grid_full}, got {v_cur_gpu.shape}."
            )
        if v_old_gpu.shape != v_cur_gpu.shape or v_old_gpu.dtype != v_cur_gpu.dtype:
            raise ValueError("v_cur_gpu and v_old_gpu must share identical shape and dtype.")
        if not v_old_gpu.flags.c_contiguous:
            raise ValueError("v_old_gpu must be C-contiguous for in-place chebyshev_step_fused_gpu.")
        v_cur_in = cp.ascontiguousarray(v_cur_gpu)
        if int(v_cur_in.data.ptr) == int(v_old_gpu.data.ptr):
            raise ValueError("v_cur_gpu and v_old_gpu must not alias in memory.")

        if norm2_dev is None:
            norm2_out = cp.zeros(1, dtype=cp.float64)
        else:
            if norm2_dev.dtype != cp.float64 or norm2_dev.size < 1:
                raise ValueError("norm2_dev must be a float64 device array with at least 1 element.")
            norm2_out = norm2_dev
            norm2_out.fill(0.0)

        if dot_dev is None:
            dot_out = cp.zeros(1, dtype=cp.float64)
        else:
            if dot_dev.dtype != cp.float64 or dot_dev.size < 1:
                raise ValueError("dot_dev must be a float64 device array with at least 1 element.")
            dot_out = dot_dev
            dot_out.fill(0.0)

        key, tbl, kernels = self._ensure_gpu_dtype(v_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape

        if not self._use_2bit:
            kernels["cheb_fused"](
                grid,
                block,
                (
                    v_cur_in,
                    v_old_gpu,
                    self._gpu_cation_bits,
                    tbl["onsite_an"],
                    tbl["onsite_core"],
                    tbl["onsite_wall"],
                    tbl["hop_core"],
                    tbl["hop_wall"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                    rdt(2.0 / a),
                    rdt(b),
                    norm2_out,
                    dot_out,
                ),
            )
        else:
            kernels["cheb_fused"](
                grid,
                block,
                (
                    v_cur_in,
                    v_old_gpu,
                    self._gpu_anion_codes,
                    self._gpu_cation_codes,
                    tbl["onsite_an_tbl"],
                    tbl["onsite_cat_tbl"],
                    tbl["hop_tbl"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                    rdt(self.passivation_anion_shift_eV),
                    rdt(self.passivation_cation_shift_eV),
                    rdt(2.0 / a),
                    rdt(b),
                    norm2_out,
                    dot_out,
                ),
            )
        return norm2_out, dot_out

    def matvec_batch_gpu(self, X_gpu: Any, out: Any = None) -> Any:
        """Apply batched ``Y[b] = H @ X[b]`` on GPU for ``(B, dim)`` or ``(B, *grid_full)``."""
        cp = _import_cupy()
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if X_gpu.ndim == 2 and X_gpu.shape[1] == self.dimension:
            n_batch = int(X_gpu.shape[0])
        elif X_gpu.ndim == 6 and X_gpu.shape[1:] == grid_full:
            n_batch = int(X_gpu.shape[0])
        else:
            raise ValueError(
                f"Expected X_gpu shape (B, {self.dimension}) or (B, *grid_full), got {X_gpu.shape}."
            )
        X_in = cp.ascontiguousarray(X_gpu)
        if out is None:
            Y_out = cp.empty(X_in.shape, dtype=X_in.dtype)
        else:
            if out.shape != X_in.shape or out.dtype != X_in.dtype:
                raise ValueError("out must match X_gpu shape and dtype.")
            if not out.flags.c_contiguous:
                raise ValueError("out must be C-contiguous.")
            if int(out.data.ptr) == int(X_in.data.ptr):
                raise ValueError("X_gpu and out must not alias in matvec_batch_gpu.")
            Y_out = out
        if n_batch == 0:
            return Y_out

        key, tbl, kernels = self._ensure_gpu_dtype(X_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape

        if not self._use_2bit:
            kernels["matvec_batch"](
                grid,
                block,
                (
                    X_in,
                    Y_out,
                    self._gpu_cation_bits,
                    tbl["onsite_an"],
                    tbl["onsite_core"],
                    tbl["onsite_wall"],
                    tbl["hop_core"],
                    tbl["hop_wall"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                    np.int64(n_batch),
                ),
            )
        else:
            kernels["matvec_batch"](
                grid,
                block,
                (
                    X_in,
                    Y_out,
                    self._gpu_anion_codes,
                    self._gpu_cation_codes,
                    tbl["onsite_an_tbl"],
                    tbl["onsite_cat_tbl"],
                    tbl["hop_tbl"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                    np.int64(n_batch),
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
        """In-place batched GPU Chebyshev step amortizing geometry/mask math across ``B`` vectors."""
        cp = _import_cupy()
        a = float(a_scale)
        b = float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if V_cur_gpu.ndim == 2 and V_cur_gpu.shape[1] == self.dimension:
            n_batch = int(V_cur_gpu.shape[0])
        elif V_cur_gpu.ndim == 6 and V_cur_gpu.shape[1:] == grid_full:
            n_batch = int(V_cur_gpu.shape[0])
        else:
            raise ValueError(
                f"Expected V_cur_gpu shape (B, {self.dimension}) or (B, *grid_full), got {V_cur_gpu.shape}."
            )
        if V_old_gpu.shape != V_cur_gpu.shape or V_old_gpu.dtype != V_cur_gpu.dtype:
            raise ValueError("V_cur_gpu and V_old_gpu must share identical shape and dtype.")
        if not V_old_gpu.flags.c_contiguous:
            raise ValueError("V_old_gpu must be C-contiguous for in-place chebyshev_step_batch_gpu.")
        V_cur_in = cp.ascontiguousarray(V_cur_gpu)
        if int(V_cur_in.data.ptr) == int(V_old_gpu.data.ptr):
            raise ValueError("V_cur_gpu and V_old_gpu must not alias in memory.")
        if n_batch == 0:
            return

        key, tbl, kernels = self._ensure_gpu_dtype(V_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape

        if not self._use_2bit:
            kernels["cheb_batch"](
                grid,
                block,
                (
                    V_cur_in,
                    V_old_gpu,
                    self._gpu_cation_bits,
                    tbl["onsite_an"],
                    tbl["onsite_core"],
                    tbl["onsite_wall"],
                    tbl["hop_core"],
                    tbl["hop_wall"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                    np.int64(n_batch),
                    rdt(2.0 / a),
                    rdt(b),
                ),
            )
        else:
            kernels["cheb_batch"](
                grid,
                block,
                (
                    V_cur_in,
                    V_old_gpu,
                    self._gpu_anion_codes,
                    self._gpu_cation_codes,
                    tbl["onsite_an_tbl"],
                    tbl["onsite_cat_tbl"],
                    tbl["hop_tbl"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                    np.int64(n_batch),
                    rdt(self.passivation_anion_shift_eV),
                    rdt(self.passivation_cation_shift_eV),
                    rdt(2.0 / a),
                    rdt(b),
                ),
            )

    def velocity_matvec_gpu(self, x_gpu: Any, out: Any = None, axis: int = 0) -> Any:
        """Apply exact Hermitian velocity operator ``v_axis |x> = i [H, r_axis] |x>`` (``eV·Å``) on GPU."""
        cp = _import_cupy()
        ax = int(axis)
        if ax not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2; got {axis!r}.")
        grid_full = (*self.grid_shape, 2, self.local_dim)
        if x_gpu.shape not in ((self.dimension,), grid_full):
            raise ValueError(
                f"Expected x_gpu shape ({self.dimension},) or {grid_full}, got {x_gpu.shape}."
            )
        x_in = cp.ascontiguousarray(x_gpu)
        key, tbl, kernels = self._ensure_gpu_dtype(x_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64

        if out is None:
            y_out = cp.empty(x_in.shape, dtype=x_in.dtype)
        else:
            if out.shape != x_in.shape or out.dtype != x_in.dtype:
                raise ValueError("out must match x_gpu shape and dtype.")
            if not out.flags.c_contiguous:
                raise ValueError("out must be C-contiguous.")
            if int(out.data.ptr) == int(x_in.data.ptr):
                raise ValueError("x_gpu and out must not alias in velocity_matvec_gpu.")
            y_out = out

        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        if not self._use_2bit:
            kernels["velocity"](
                grid,
                block,
                (
                    x_in,
                    y_out,
                    self._gpu_cation_bits,
                    tbl["hop_core"],
                    tbl["hop_wall"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                    np.int32(ax),
                    rdt(self.a_ref_A),
                ),
            )
        else:
            kernels["velocity"](
                grid,
                block,
                (
                    x_in,
                    y_out,
                    self._gpu_anion_codes,
                    self._gpu_cation_codes,
                    tbl["hop_tbl"],
                    tbl["bond_phases"],
                    np.int64(n1),
                    np.int64(n2),
                    np.int64(n0),
                    np.int32(ax),
                    rdt(self.a_ref_A),
                ),
            )
        return y_out


__all__ = [
    "ANION_ALPHA",
    "CATION_ALPHA",
    "SITE_VACUUM",
    "SITE_CORE",
    "SITE_SHELL",
    "SITE_SURFACE",
    "ZB_BOND_SIGNS",
    "PRIMITIVE_BOND_DU",
    "PRIMITIVE_BOND_DIRS",
    "PRIMITIVE_BOND_OFFSETS",
    "pack_2bit",
    "unpack_2bit",
    "count_2bit_codes",
    "build_cuda_kernel_source",
    "MatrixFreeZincblendeStencil",
]
