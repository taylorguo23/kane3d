"""Block-sparse (B x B x B) void-skipping 3D rocksalt (NaCl) Slater-Koster + atomic SOC CUDA stencil.

Compacts the 2-atom primitive-FCC rocksalt grid ``(2*nx, 2*ny, nz)`` into occupied
``B x B x B`` macro-blocks (default ``B = 4`` whenever ``4 | N1, N2, N0``), skipping
empty vacuum/ligand void blocks with zero VRAM allocation and zero CUDA warps launched
on voids. Supports both 6 octahedral 1st-NN models (e.g. Poddubny et al. 2012 ``PbS``
``sp3d5s*+SOC``, 20 orbitals/atom) and 6-NN + 12-NNN models (e.g. Lent ``sp3+SOC``),
including exact octahedral missing-bond ``sp`` passivation, batched ``spMMVM``, fused
``float64`` Chebyshev steps, and the exact Hermitian velocity operator
``v_alpha = i [H, r_alpha]``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.sparse.linalg import LinearOperator

from kane3d.gpu_tb.block_sparse_stencil import (
    _pack_2bit_into_blocks,
    resolve_block_size,
)
from kane3d.gpu_tb.qd_geometries import QDMaskResult
from kane3d.gpu_tb.stencil_cuda import (
    ANION_ALPHA,
    CATION_ALPHA,
    SITE_VACUUM,
    _import_cupy,
    _sanitize_2bit_packed,
    unpack_2bit,
)
from kane3d.gpu_tb.stencil_rocksalt_cuda import (
    PBS_CDS_SP3_SOC_MODEL,
    RS_NN_AXIS_SIGN,
    RS_NN_DIRS,
    RS_NN_DU,
    RS_NN_OFFSETS,
    RS_NNN_DIRS,
    RS_NNN_DU,
    RS_NNN_OFFSETS,
    MatrixFreeRocksaltStencil,
    _octahedral_sp_projector,
    _sk_block_from_channel_dict,
    recommended_rocksalt_passivation,
)
from kane3d.hamiltonians.atomistic_sk import (
    _normalize_repeat,
    atomic_onsite_soc_block,
    normalize_orbital,
)


def resolve_rocksalt_block_size(
    grid_shape: Tuple[int, int, int],
    block_size: Optional[int] = None,
) -> int:
    """Resolve macro-block edge ``B`` dividing ``grid_shape``, defaulting to ``gcd(4, N1, N2, N0)``."""
    n1, n2, n0 = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
    if block_size is None:
        return math.gcd(4, math.gcd(n1, math.gcd(n2, n0)))
    return resolve_block_size(grid_shape, block_size)


# ---------------------------------------------------------------------------
# 64-bit Indexed Block-Sparse Rocksalt CUDA Kernel Template
# ---------------------------------------------------------------------------

_CUDA_BS_ROCKSALT_TEMPLATE = r"""
#define N_ORB {n_orb}
#define N_SPIN {n_spin}
#define LOCAL_DIM (N_ORB * N_SPIN)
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

// Compact cell ids fit in 32 bits at n=320, but a PbS vector does not.
// Use the same wide arithmetic for local, neighbour and batch offsets.
static __device__ __forceinline__ long long rs_bs_offset(const long long cell) {{
    return cell * (2LL * LOCAL_DIM);
}}

static __device__ __forceinline__ int read_site_code2(
    const unsigned char* __restrict__ codes,
    const long long idx
) {{
    return (int)((codes[idx >> 2] >> ((idx & 3LL) << 1)) & 3U);
}}

static __device__ __forceinline__ void atomic_add_f64(double* addr, double val) {{
#if __CUDA_ARCH__ >= 600
    atomicAdd(addr, val);
#else
    unsigned long long int* addr_ull = (unsigned long long int*)addr;
    unsigned long long int old = *addr_ull;
    unsigned long long int assumed;
    do {{
        assumed = old;
        old = atomicCAS(
            addr_ull,
            assumed,
            __double_as_longlong(val + __longlong_as_double(assumed))
        );
    }} while (assumed != old);
#endif
}}

static __device__ __forceinline__ void block_reduce_add_pair_f64(
    double local_a,
    double local_b,
    double* out_a,
    double* out_b
) {{
#if __CUDA_ARCH__ >= 300
    unsigned int mask = 0xffffffffU;
    for (int offset = 16; offset > 0; offset >>= 1) {{
        local_a += __shfl_down_sync(mask, local_a, offset);
        local_b += __shfl_down_sync(mask, local_b, offset);
    }}
    __shared__ double smem_a[32];
    __shared__ double smem_b[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) {{
        smem_a[wid] = local_a;
        smem_b[wid] = local_b;
    }}
    __syncthreads();
    const int n_warps = (blockDim.x + 31) >> 5;
    if (wid == 0) {{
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

static __device__ __forceinline__ long long rs_bs_lookup(
    const int* __restrict__ block_table,
    const long long q1,
    const long long q2,
    const long long q0,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const long long BS,
    const long long B3
) {{
    const long long b1 = q1 / BS;
    const long long b2 = q2 / BS;
    const long long b0 = q0 / BS;
    const int blk = block_table[(b1 * NB2 + b2) * NB0 + b0];
    if (blk < 0) return -1LL;
    const long long l1 = q1 - b1 * BS;
    const long long l2 = q2 - b2 * BS;
    const long long l0 = q0 - b0 * BS;
    return (long long)blk * B3 + (l1 * BS + l2) * BS + l0;
}}

static __device__ __forceinline__ void rs_bs_compute_neighbors(
    const long long idx,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const long long N1,
    const long long N2,
    const long long N0,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const long long BS,
    long long an_nb[6],
    long long cat_nb[6],
    long long nnn_nb[12]
) {{
    const long long B2 = BS * BS;
    const long long B3 = B2 * BS;
    const long long blk = idx / B3;
    const long long rem = idx - blk * B3;
    const long long l1 = rem / B2;
    const long long rem2 = rem - l1 * B2;
    const long long l2 = rem2 / BS;
    const long long l0 = rem2 - l2 * BS;

    const long long p1 = (long long)block_coords[blk * 3LL + 0LL] * BS + l1;
    const long long p2 = (long long)block_coords[blk * 3LL + 1LL] * BS + l2;
    const long long p0 = (long long)block_coords[blk * 3LL + 2LL] * BS + l0;

    const long long p1_m = (p1 == 0LL) ? (N1 - 1LL) : (p1 - 1LL);
    const long long p2_m = (p2 == 0LL) ? (N2 - 1LL) : (p2 - 1LL);
    const long long p0_m = (p0 == 0LL) ? (N0 - 1LL) : (p0 - 1LL);

    const long long p1_p = (p1 + 1LL == N1) ? 0LL : (p1 + 1LL);
    const long long p2_p = (p2 + 1LL == N2) ? 0LL : (p2 + 1LL);
    const long long p0_p = (p0 + 1LL == N0) ? 0LL : (p0 + 1LL);

    const long long p1_p2 = (p1 + 2LL >= N1) ? (p1 + 2LL - N1) : (p1 + 2LL);
    const long long p1_m2 = (p1 < 2LL) ? (p1 - 2LL + N1) : (p1 - 2LL);

    an_nb[0] = idx;
    an_nb[1] = rs_bs_lookup(block_table, p1_p2, p2,   p0_p, NB1, NB2, NB0, BS, B3);
    an_nb[2] = rs_bs_lookup(block_table, p1_p,  p2_p, p0_p, NB1, NB2, NB0, BS, B3);
    an_nb[3] = rs_bs_lookup(block_table, p1_p,  p2_m, p0,   NB1, NB2, NB0, BS, B3);
    an_nb[4] = rs_bs_lookup(block_table, p1_p,  p2,   p0_p, NB1, NB2, NB0, BS, B3);
    an_nb[5] = rs_bs_lookup(block_table, p1_p,  p2,   p0,   NB1, NB2, NB0, BS, B3);

    cat_nb[0] = idx;
    cat_nb[1] = rs_bs_lookup(block_table, p1_m2, p2,   p0_m, NB1, NB2, NB0, BS, B3);
    cat_nb[2] = rs_bs_lookup(block_table, p1_m,  p2_m, p0_m, NB1, NB2, NB0, BS, B3);
    cat_nb[3] = rs_bs_lookup(block_table, p1_m,  p2_p, p0,   NB1, NB2, NB0, BS, B3);
    cat_nb[4] = rs_bs_lookup(block_table, p1_m,  p2,   p0_m, NB1, NB2, NB0, BS, B3);
    cat_nb[5] = rs_bs_lookup(block_table, p1_m,  p2,   p0,   NB1, NB2, NB0, BS, B3);

#if HAS_NNN
    nnn_nb[0]  = rs_bs_lookup(block_table, p1_p, p2_p, p0_p, NB1, NB2, NB0, BS, B3);
    nnn_nb[1]  = rs_bs_lookup(block_table, p1_m, p2_m, p0_m, NB1, NB2, NB0, BS, B3);
    nnn_nb[2]  = rs_bs_lookup(block_table, p1_p, p2_m, p0,   NB1, NB2, NB0, BS, B3);
    nnn_nb[3]  = rs_bs_lookup(block_table, p1_m, p2_p, p0,   NB1, NB2, NB0, BS, B3);
    nnn_nb[4]  = rs_bs_lookup(block_table, p1_p, p2,   p0_p, NB1, NB2, NB0, BS, B3);
    nnn_nb[5]  = rs_bs_lookup(block_table, p1_m, p2,   p0_m, NB1, NB2, NB0, BS, B3);
    nnn_nb[6]  = rs_bs_lookup(block_table, p1_p, p2,   p0,   NB1, NB2, NB0, BS, B3);
    nnn_nb[7]  = rs_bs_lookup(block_table, p1_m, p2,   p0,   NB1, NB2, NB0, BS, B3);
    nnn_nb[8]  = rs_bs_lookup(block_table, p1,   p2_p, p0_p, NB1, NB2, NB0, BS, B3);
    nnn_nb[9]  = rs_bs_lookup(block_table, p1,   p2_m, p0_m, NB1, NB2, NB0, BS, B3);
    nnn_nb[10] = rs_bs_lookup(block_table, p1,   p2_p, p0,   NB1, NB2, NB0, BS, B3);
    nnn_nb[11] = rs_bs_lookup(block_table, p1,   p2_m, p0,   NB1, NB2, NB0, BS, B3);
#else
    (void)nnn_nb;
#endif
}}

template <bool DO_CHEB, bool DO_FUSED>
static __device__ __forceinline__ void rs_bs_body(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ mask_an,
    const unsigned char* __restrict__ mask_cat,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl,
    const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl,
    const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long n_prim_occ,
    const long long N1,
    const long long N2,
    const long long N0,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const long long BS,
    const int surface_is_shell,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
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
         idx < n_prim_occ;
         idx += stride) {{
        const int an_code = read_site_code2(mask_an, idx);
        const int cat_code = read_site_code2(mask_cat, idx);
        const long long an_off = rs_bs_offset(idx);
        const long long cat_off = an_off + (long long)LOCAL_DIM;

        if (an_code == 0 && cat_code == 0) {{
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
        rs_bs_compute_neighbors(
            idx, block_table, block_coords, N1, N2, N0, NB1, NB2, NB0, BS,
            an_nb, cat_nb, nnn_nb
        );

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_an_self[LOCAL_DIM];
        Cplx x_cat_self[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        if (an_code != 0) {{
            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) x_an_self[k] = x[an_off + (long long)k];
        }}
        if (cat_code != 0) {{
            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) x_cat_self[k] = x[cat_off + (long long)k];
        }}

        // 1. ANION row
        if (an_code == 0) {{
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
                const long long nb = an_nb[b];
                const int nb_c = (b == 0)
                    ? cat_code
                    : ((nb < 0LL) ? 0 : read_site_code2(mask_cat, nb));
                if (nb_c == 0) {{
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
                    const long long nb_cat_off = rs_bs_offset(nb) + (long long)LOCAL_DIM;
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
                const long long nb = nnn_nb[m_b];
                if (nb < 0LL || read_site_code2(mask_an, nb) == 0) continue;
                const Real* hop_m = hop_nnn_an + m_b * (N_ORB * N_ORB);
                const long long nb_an_off = rs_bs_offset(nb);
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
        if (cat_code == 0) {{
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
                const long long nb = cat_nb[b];
                const int nb_a = (b == 0)
                    ? an_code
                    : ((nb < 0LL) ? 0 : read_site_code2(mask_an, nb));
                if (nb_a == 0) {{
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
                    const long long nb_an_off = rs_bs_offset(nb);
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
            const int self_w = (cat_code == 2) ? 1 : ((cat_code == 3) ? surface_is_shell : 0);
            for (int m_b = 0; m_b < 12; ++m_b) {{
                const long long nb = nnn_nb[m_b];
                if (nb < 0LL) continue;
                const int nb_c = read_site_code2(mask_cat, nb);
                if (nb_c == 0) continue;
                const int nb_w = (nb_c == 2) ? 1 : ((nb_c == 3) ? surface_is_shell : 0);
                const int pair_idx = (self_w == nb_w) ? self_w : 2;
                const Real* hop_m = hop_nnn_cat_tbl + (pair_idx * 12 + m_b) * (N_ORB * N_ORB);
                const long long nb_cat_off = rs_bs_offset(nb) + (long long)LOCAL_DIM;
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

template <bool DO_CHEB>
static __device__ __forceinline__ void rs_bs_batch_body(
    const Cplx* __restrict__ X,
    Cplx* __restrict__ Y,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ mask_an,
    const unsigned char* __restrict__ mask_cat,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl,
    const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl,
    const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long n_prim_occ,
    const long long N1,
    const long long N2,
    const long long N0,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const long long BS,
    const long long B_batch,
    const int surface_is_shell,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real two_over_a,
    const Real b_shift
) {{
    const long long vec_stride = rs_bs_offset(n_prim_occ);
    for (long long bv = 0; bv < B_batch; ++bv) {{
        rs_bs_body<DO_CHEB, false>(
            X + bv * vec_stride,
            Y + bv * vec_stride,
            block_table, block_coords, mask_an, mask_cat,
            onsite_an_tbl, onsite_cat_tbl, hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl,
            bond_phases, nnn_phases,
            n_prim_occ, N1, N2, N0, NB1, NB2, NB0, BS,
            surface_is_shell, pass_an_eV, pass_cat_eV, two_over_a, b_shift,
            nullptr, nullptr
        );
    }}
}}

extern "C" __global__ void rs_bs_matvec(
    const Cplx* __restrict__ x, Cplx* __restrict__ y,
    const int* __restrict__ block_table, const int* __restrict__ block_coords,
    const unsigned char* __restrict__ mask_an, const unsigned char* __restrict__ mask_cat,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long n_prim_occ,
    const long long N1, const long long N2, const long long N0,
    const long long NB1, const long long NB2, const long long NB0, const long long BS,
    const int surface_is_shell, const Real pass_an_eV, const Real pass_cat_eV
) {{
    rs_bs_body<false, false>(
        x, y, block_table, block_coords, mask_an, mask_cat,
        onsite_an_tbl, onsite_cat_tbl, hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl,
        bond_phases, nnn_phases,
        n_prim_occ, N1, N2, N0, NB1, NB2, NB0, BS,
        surface_is_shell, pass_an_eV, pass_cat_eV, (Real)0.0, (Real)0.0, nullptr, nullptr
    );
}}

extern "C" __global__ void rs_bs_cheb_step(
    const Cplx* __restrict__ v_cur, Cplx* __restrict__ v_old,
    const int* __restrict__ block_table, const int* __restrict__ block_coords,
    const unsigned char* __restrict__ mask_an, const unsigned char* __restrict__ mask_cat,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long n_prim_occ,
    const long long N1, const long long N2, const long long N0,
    const long long NB1, const long long NB2, const long long NB0, const long long BS,
    const int surface_is_shell, const Real pass_an_eV, const Real pass_cat_eV,
    const Real two_over_a, const Real b_shift
) {{
    rs_bs_body<true, false>(
        v_cur, v_old, block_table, block_coords, mask_an, mask_cat,
        onsite_an_tbl, onsite_cat_tbl, hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl,
        bond_phases, nnn_phases,
        n_prim_occ, N1, N2, N0, NB1, NB2, NB0, BS,
        surface_is_shell, pass_an_eV, pass_cat_eV, two_over_a, b_shift, nullptr, nullptr
    );
}}

extern "C" __global__ void rs_bs_cheb_step_fused(
    const Cplx* __restrict__ v_cur, Cplx* __restrict__ v_old,
    const int* __restrict__ block_table, const int* __restrict__ block_coords,
    const unsigned char* __restrict__ mask_an, const unsigned char* __restrict__ mask_cat,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long n_prim_occ,
    const long long N1, const long long N2, const long long N0,
    const long long NB1, const long long NB2, const long long NB0, const long long BS,
    const int surface_is_shell, const Real pass_an_eV, const Real pass_cat_eV,
    const Real two_over_a, const Real b_shift,
    double* __restrict__ norm2_dev, double* __restrict__ dot_dev
) {{
    rs_bs_body<true, true>(
        v_cur, v_old, block_table, block_coords, mask_an, mask_cat,
        onsite_an_tbl, onsite_cat_tbl, hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl,
        bond_phases, nnn_phases,
        n_prim_occ, N1, N2, N0, NB1, NB2, NB0, BS,
        surface_is_shell, pass_an_eV, pass_cat_eV, two_over_a, b_shift, norm2_dev, dot_dev
    );
}}

extern "C" __global__ void rs_bs_matvec_batch(
    const Cplx* __restrict__ X, Cplx* __restrict__ Y,
    const int* __restrict__ block_table, const int* __restrict__ block_coords,
    const unsigned char* __restrict__ mask_an, const unsigned char* __restrict__ mask_cat,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long n_prim_occ,
    const long long N1, const long long N2, const long long N0,
    const long long NB1, const long long NB2, const long long NB0, const long long BS,
    const long long B_batch,
    const int surface_is_shell, const Real pass_an_eV, const Real pass_cat_eV
) {{
    rs_bs_batch_body<false>(
        X, Y, block_table, block_coords, mask_an, mask_cat,
        onsite_an_tbl, onsite_cat_tbl, hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl,
        bond_phases, nnn_phases,
        n_prim_occ, N1, N2, N0, NB1, NB2, NB0, BS, B_batch,
        surface_is_shell, pass_an_eV, pass_cat_eV, (Real)0.0, (Real)0.0
    );
}}

extern "C" __global__ void rs_bs_cheb_step_batch(
    const Cplx* __restrict__ V_cur, Cplx* __restrict__ V_old,
    const int* __restrict__ block_table, const int* __restrict__ block_coords,
    const unsigned char* __restrict__ mask_an, const unsigned char* __restrict__ mask_cat,
    const Cplx* __restrict__ onsite_an_tbl, const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long n_prim_occ,
    const long long N1, const long long N2, const long long N0,
    const long long NB1, const long long NB2, const long long NB0, const long long BS,
    const long long B_batch,
    const int surface_is_shell, const Real pass_an_eV, const Real pass_cat_eV,
    const Real two_over_a, const Real b_shift
) {{
    rs_bs_batch_body<true>(
        V_cur, V_old, block_table, block_coords, mask_an, mask_cat,
        onsite_an_tbl, onsite_cat_tbl, hop_nn_tbl, hop_nnn_an, hop_nnn_cat_tbl,
        bond_phases, nnn_phases,
        n_prim_occ, N1, N2, N0, NB1, NB2, NB0, BS, B_batch,
        surface_is_shell, pass_an_eV, pass_cat_eV, two_over_a, b_shift
    );
}}

extern "C" __global__ void rs_bs_velocity(
    const Cplx* __restrict__ x, Cplx* __restrict__ y,
    const int* __restrict__ block_table, const int* __restrict__ block_coords,
    const unsigned char* __restrict__ mask_an, const unsigned char* __restrict__ mask_cat,
    const Real* __restrict__ hop_nn_tbl, const Real* __restrict__ hop_nnn_an,
    const Real* __restrict__ hop_nnn_cat_tbl, const Cplx* __restrict__ bond_phases,
    const Cplx* __restrict__ nnn_phases,
    const long long n_prim_occ,
    const long long N1, const long long N2, const long long N0,
    const long long NB1, const long long NB2, const long long NB0, const long long BS,
    const int surface_is_shell, const int axis, const Real a_ref_A
) {{
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const Real half_a = (Real)0.5 * a_ref_A;
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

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
         idx < n_prim_occ;
         idx += stride) {{
        const int an_code = read_site_code2(mask_an, idx);
        const int cat_code = read_site_code2(mask_cat, idx);
        const long long an_off = rs_bs_offset(idx);
        const long long cat_off = an_off + (long long)LOCAL_DIM;

        if (an_code == 0 && cat_code == 0) {{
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
        rs_bs_compute_neighbors(
            idx, block_table, block_coords, N1, N2, N0, NB1, NB2, NB0, BS,
            an_nb, cat_nb, nnn_nb
        );

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        // ANION row
        if (an_code == 0) {{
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
                    : ((nb < 0LL) ? 0 : read_site_code2(mask_cat, nb));
                if (nb_c == 0) continue;
                const Real* hop_b = hop_nn_tbl + ((nb_c - 1) * 6 + b) * (N_ORB * N_ORB);
                const long long nb_cat_off = rs_bs_offset(nb) + (long long)LOCAL_DIM;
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
                if (nb < 0LL || read_site_code2(mask_an, nb) == 0) continue;
                const Real* hop_m = hop_nnn_an + m_b * (N_ORB * N_ORB);
                const long long nb_an_off = rs_bs_offset(nb);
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
        if (cat_code == 0) {{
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
                    : ((nb < 0LL) ? 0 : read_site_code2(mask_an, nb));
                if (nb_a == 0) continue;
                const Real* hop_b = hop_base + b * (N_ORB * N_ORB);
                const long long nb_an_off = rs_bs_offset(nb);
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
                if (nb < 0LL) continue;
                const int nb_c = read_site_code2(mask_cat, nb);
                if (nb_c == 0) continue;
                const int nb_w = (nb_c == 2) ? 1 : ((nb_c == 3) ? surface_is_shell : 0);
                const int pair_idx = (self_w == nb_w) ? self_w : 2;
                const Real* hop_m = hop_nnn_cat_tbl + (pair_idx * 12 + m_b) * (N_ORB * N_ORB);
                const long long nb_cat_off = rs_bs_offset(nb) + (long long)LOCAL_DIM;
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

extern "C" __global__ void rs_bs_zero_vacuum(
    Cplx* __restrict__ vec,
    const unsigned char* __restrict__ mask_an,
    const unsigned char* __restrict__ mask_cat,
    const long long n_prim_occ,
    const long long n_batch
) {{
    const long long vec_stride = rs_bs_offset(n_prim_occ);
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         idx < n_prim_occ;
         idx += stride) {{
        const int an_zero = (read_site_code2(mask_an, idx) == 0);
        const int cat_zero = (read_site_code2(mask_cat, idx) == 0);
        if (!an_zero && !cat_zero) continue;
        const long long an_off = rs_bs_offset(idx);
        const long long cat_off = an_off + (long long)LOCAL_DIM;
        for (long long bv = 0; bv < n_batch; ++bv) {{
            Cplx* v = vec + bv * vec_stride;
            if (an_zero) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) v[an_off + (long long)m] = zero_c;
            }}
            if (cat_zero) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) v[cat_off + (long long)m] = zero_c;
            }}
        }}
    }}
}}
"""


def build_block_sparse_rocksalt_cuda_source(
    dtype: Any = np.complex64,
    *,
    n_orb: int = 10,
    n_spin: int = 2,
    has_nnn: bool = False,
    idx_s: Optional[int] = None,
    idx_px: Optional[int] = None,
    idx_py: Optional[int] = None,
    idx_pz: Optional[int] = None,
) -> str:
    """Render the 64-bit-indexed block-sparse rocksalt CUDA C++ kernel source."""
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

    if any(i < -1 or i >= no for i in (is_, ipx, ipy, ipz)):
        raise ValueError("Passivation orbital indices must be -1 or in [0, n_orb).")

    return _CUDA_BS_ROCKSALT_TEMPLATE.format(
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


class BlockSparseRocksaltStencil:
    """Block-sparse ``B x B x B`` void-skipping 3D rocksalt SK + atomic SOC operator.

    Satisfies ``MatrixFreeStencilProtocol`` directly for ``compute_kpm_dos``,
    ``estimate_spectral_bounds_lanczos``, ``compute_kubo_optical_conductivity``,
    and ``kubo_hutchpp``.
    """

    ANION_ALPHA: int = ANION_ALPHA
    CATION_ALPHA: int = CATION_ALPHA

    def __init__(
        self,
        repeat: int | Sequence[int],
        block_size: int,
        block_table: np.ndarray,
        block_coords: np.ndarray,
        anion_codes_blk: np.ndarray,
        cation_codes_blk: np.ndarray,
        params: Any = PBS_CDS_SP3_SOC_MODEL,
        *,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        a_ref_A: Optional[float] = None,
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        core_cation: Optional[str] = None,
        barrier_cation: Optional[str] = None,
        include_nnn: bool = True,
        morphology: str = "block_sparse_rocksalt",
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
        _anion_code_counts: Optional[Tuple[int, int, int, int]] = None,
        _cation_code_counts: Optional[Tuple[int, int, int, int]] = None,
        _n_intra_block_vac: Optional[int] = None,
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

        self.repeat: Tuple[int, int, int] = (nx, ny, nz)
        self.grid_shape: Tuple[int, int, int] = (2 * nx, 2 * ny, nz)
        self.box_n_prim: int = int(2 * nx) * int(2 * ny) * int(nz)
        self.box_equivalent_atoms: int = 2 * self.box_n_prim

        bs = resolve_rocksalt_block_size(self.grid_shape, block_size)
        self.block_size: int = bs
        self.block_cells: int = bs * bs * bs
        nb1, nb2, nb0 = self.grid_shape[0] // bs, self.grid_shape[1] // bs, self.grid_shape[2] // bs
        self.block_grid_shape: Tuple[int, int, int] = (nb1, nb2, nb0)
        self.n_total_blocks: int = nb1 * nb2 * nb0

        bt = np.asarray(block_table)
        if bt.shape != self.block_grid_shape:
            raise ValueError(f"block_table shape {bt.shape} != {self.block_grid_shape}.")
        bc = np.asarray(block_coords)
        if bc.ndim != 2 or bc.shape[1] != 3 or bc.shape[0] < 1:
            raise ValueError(f"Invalid block_coords shape {bc.shape}.")
        # The CUDA lookup trusts both directions of this map. Validate before
        # narrowing to int32: a stray block id would index past the packed masks.
        if not all(np.issubdtype(arr.dtype, np.integer) for arr in (bt, bc)):
            raise ValueError("Block indices and coordinates must be integers.")
        if max(*self.block_grid_shape, len(bc)) > np.iinfo(np.int32).max:
            raise ValueError("Block indices and coordinates must fit int32.")
        if bt.min() < -1 or np.count_nonzero(bt >= 0) != len(bc):
            raise ValueError("block_table must contain one entry per occupied block and -1 for voids.")
        for start in range(0, len(bc), 1 << 20):
            coords = bc[start : start + (1 << 20)]
            if np.any(coords < 0) or np.any(coords >= self.block_grid_shape):
                raise ValueError("block_coords outside the block grid.")
            if not np.array_equal(bt[tuple(coords.T)], np.arange(start, start + len(coords))):
                raise ValueError("block_table and block_coords must be inverse maps.")
        self.block_table = np.ascontiguousarray(bt, dtype=np.int32)
        self.block_coords = np.ascontiguousarray(bc, dtype=np.int32)
        self.n_occ_blocks: int = int(bc.shape[0])
        self.n_void_blocks: int = self.n_total_blocks - self.n_occ_blocks

        self.n_prim: int = self.n_occ_blocks * self.block_cells
        self.n_atoms: int = 2 * self.n_prim

        if hasattr(params, "to_gpu_stencil_params") and callable(params.to_gpu_stencil_params):
            params = params.to_gpu_stencil_params()
        self.params: Any = params
        self.orbitals: Tuple[str, ...] = tuple(normalize_orbital(o) for o in params.orbitals)
        self.n_orb: int = len(self.orbitals)
        self.spin: int = 2 if spin else 1
        self.atomic_soc: bool = bool(eff_soc)
        self.local_dim: int = self.n_orb * self.spin
        self.dimension: int = self.n_atoms * self.local_dim
        self.morphology: str = str(morphology)

        self.anion: str = str(params.anion)
        self.core_cation: str = params.cations[0] if core_cation is None else str(core_cation)
        self.barrier_cation: str = (
            (params.cations[1] if len(params.cations) > 1 else params.cations[0])
            if barrier_cation is None
            else str(barrier_cation)
        )
        if self.core_cation not in params.cations or self.barrier_cation not in params.cations:
            raise ValueError("core_cation and barrier_cation must belong to params.cations.")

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

        self.anion_codes_blk: np.ndarray = _sanitize_2bit_packed(anion_codes_blk, self.n_prim, "anion_codes_blk")
        self.cation_codes_blk: np.ndarray = _sanitize_2bit_packed(cation_codes_blk, self.n_prim, "cation_codes_blk")

        if _anion_code_counts is None or _cation_code_counts is None:
            an_u = unpack_2bit(self.anion_codes_blk, self.n_prim)
            cat_u = unpack_2bit(self.cation_codes_blk, self.n_prim)
            an_bc = np.bincount(an_u, minlength=4)
            cat_bc = np.bincount(cat_u, minlength=4)
            void_cells = self.n_void_blocks * self.block_cells
            _anion_code_counts = (int(an_bc[0]) + void_cells, int(an_bc[1]), int(an_bc[2]), int(an_bc[3]))
            _cation_code_counts = (int(cat_bc[0]) + void_cells, int(cat_bc[1]), int(cat_bc[2]), int(cat_bc[3]))
            _n_intra_block_vac = int(an_bc[0] + cat_bc[0])

        self._anion_code_counts: Tuple[int, int, int, int] = _anion_code_counts
        self._cation_code_counts: Tuple[int, int, int, int] = _cation_code_counts
        self._n_intra_block_vac: int = int(_n_intra_block_vac or 0)
        n_vac_tot = self._anion_code_counts[0] + self._cation_code_counts[0]
        self._has_vacuum: bool = n_vac_tot > 0
        self._n_active_atoms: int = self.box_equivalent_atoms - n_vac_tot

        _, _, n_shell_cat, n_surf_cat = self._cation_code_counts
        sm = str(surface_material).strip().lower()
        if sm == "auto":
            self._surface_is_shell = (n_shell_cat > 0)
        elif sm == "core":
            self._surface_is_shell = False
        elif sm in ("shell", "barrier", "wall"):
            self._surface_is_shell = True
        else:
            raise ValueError(f"surface_material must be 'auto', 'core', or 'shell', got {surface_material!r}.")
        self._n_barrier_cations: int = int(n_shell_cat + (n_surf_cat if self._surface_is_shell else 0))

        if passivation_shift_eV is None:
            rec_an, rec_cat = recommended_rocksalt_passivation(params)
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

        shifts = (
            self.passivation_shift_eV, self.passivation_anion_shift_eV, self.passivation_cation_shift_eV,
            self.surface_anion_shift_eV, self.surface_cation_shift_eV,
        )
        if not all(math.isfinite(v) for v in shifts):
            raise ValueError("Surface and passivation shifts must be finite.")
        if (self.passivation_anion_shift_eV or self.passivation_cation_shift_eV) and min(
            self._idx_s, self._idx_px, self._idx_py, self._idx_pz
        ) < 0:
            raise ValueError("Nonzero sp passivation requires s, px, py, pz in orbitals.")

        # Build exact onsite & hopping tables matching MatrixFreeRocksaltStencil bit-for-bit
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
        if hop_surface is not None and np.any(np.imag(hop_surface) != 0):
            raise ValueError("hop_surface must be real.")
        hop_surf = (
            (self.hop_wall.copy() if self._surface_is_shell else self.hop_core.copy())
            if hop_surface is None
            else np.ascontiguousarray(np.real(hop_surface), dtype=np.float64)
        )
        if hop_surf.shape != hop_core.shape or not np.isfinite(hop_surf).all():
            raise ValueError(f"hop_surface must be finite with shape {hop_core.shape}.")

        def _hermitian_onsite(name: str, mat: np.ndarray) -> np.ndarray:
            if mat.shape != eye_loc.shape or not np.isfinite(mat).all() or not np.allclose(
                mat, mat.conj().T, rtol=0, atol=1e-12
            ):
                raise ValueError(f"{name} must be a finite Hermitian matrix of shape {eye_loc.shape}.")
            # Do not propagate even a roundoff-sized skew into H or its rmatvec.
            return 0.5 * mat + 0.5 * mat.conj().T

        self.onsite_anion_wall = _hermitian_onsite("onsite_anion_wall", ons_an_wall)
        self.onsite_anion_surface = _hermitian_onsite("onsite_anion_surface", ons_an_surf)
        self.onsite_cation_surface = _hermitian_onsite("onsite_cation_surface", ons_cat_surf)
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

        nnn_sk = getattr(params, "nnn_sk", None)
        if nnn_sk is None:
            nnn_sk = getattr(params, "sk_nnn", None)
        self.has_nnn: bool = bool(include_nnn and nnn_sk is not None)

        spin_eye = np.eye(self.spin, dtype=np.float64)
        self._hop_nn_spin_T = tuple(
            np.ascontiguousarray(
                np.stack([np.kron(self._hop_nn_tbl[ci, b], spin_eye).T for b in range(6)], axis=0),
                dtype=np.float64,
            )
            for ci in range(3)
        )
        self._hop_nn_spin = tuple(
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
            # Also cover custom parameter objects without RocksaltSKParams validation.
            for hops in (hop_nnn_an, hop_nnn_c0, hop_nnn_c1):
                reverse = hops[::2].transpose(0, 2, 1)
                if not np.isfinite(hops).all() or not np.allclose(hops[1::2], reverse, rtol=0, atol=1e-12):
                    raise ValueError("Opposite second-neighbour hoppings must be transposes.")
                hops[1::2] = reverse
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
            self._hop_nnn_cat_spin_T = tuple(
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

        # Lazy CPU & GPU caches
        self._cpu_cache: Optional[Dict[str, Any]] = None
        self._on_gpu: bool = False
        self._gpu_block_table: Any = None
        self._gpu_block_coords: Any = None
        self._gpu_anion_codes_blk: Any = None
        self._gpu_cation_codes_blk: Any = None
        self._gpu_tables: Dict[str, Dict[str, Any]] = {}
        self._gpu_kernels: Dict[str, Dict[str, Any]] = {}

        self.k_frac: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._is_gamma: bool = True
        self.bond_phases: np.ndarray = np.ones(6, dtype=np.complex128)
        self.nnn_bond_phases: np.ndarray = np.ones(12, dtype=np.complex128)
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
        params: Any = PBS_CDS_SP3_SOC_MODEL,
        *,
        block_size: Optional[int] = None,
        **kwargs: Any,
    ) -> "BlockSparseRocksaltStencil":
        rep_arr = _normalize_repeat(repeat)
        nx, ny, nz = int(rep_arr[0]), int(rep_arr[1]), int(rep_arr[2])
        grid_shape = (2 * nx, 2 * ny, nz)
        bs = resolve_rocksalt_block_size(grid_shape, block_size)
        # Validate the full grid before slicing occupied blocks.
        size = math.prod(grid_shape)
        anion_codes = _sanitize_2bit_packed(anion_codes, size, "anion_codes")
        cation_codes = _sanitize_2bit_packed(cation_codes, size, "cation_codes")
        bt, bc, an_blk, cat_blk, an_cnt, cat_cnt, n_intra = _pack_2bit_into_blocks(
            anion_codes, cation_codes, grid_shape, bs
        )
        return cls(
            (nx, ny, nz),
            bs,
            bt,
            bc,
            an_blk,
            cat_blk,
            params,
            _anion_code_counts=an_cnt,
            _cation_code_counts=cat_cnt,
            _n_intra_block_vac=n_intra,
            **kwargs,
        )

    @classmethod
    def from_qd_mask(
        cls,
        qd_mask: QDMaskResult,
        params: Any = PBS_CDS_SP3_SOC_MODEL,
        *,
        block_size: Optional[int] = None,
        **kwargs: Any,
    ) -> "BlockSparseRocksaltStencil":
        kwargs.setdefault("morphology", getattr(qd_mask, "geometry_kind", "block_sparse_rocksalt"))
        if qd_mask.a_ref_A is not None:
            kwargs.setdefault("a_ref_A", qd_mask.a_ref_A)
        return cls.from_2bit_masks(
            qd_mask.repeat,
            qd_mask.anion_codes,
            qd_mask.cation_codes,
            params,
            block_size=block_size,
            **kwargs,
        )

    @classmethod
    def from_dense_stencil(
        cls,
        dense: MatrixFreeRocksaltStencil,
        *,
        block_size: Optional[int] = None,
    ) -> "BlockSparseRocksaltStencil":
        if not dense.is_2bit or dense.anion_codes is None or dense.cation_codes is None:
            raise ValueError("from_dense_stencil requires a 2-bit MatrixFreeRocksaltStencil.")
        return cls.from_2bit_masks(
            dense.repeat,
            dense.anion_codes,
            dense.cation_codes,
            dense.params,
            block_size=block_size,
            k_frac=dense.k_frac,
            a_ref_A=dense.a_ref_A,
            spin=(dense.spin == 2),
            atomic_soc=dense.atomic_soc,
            core_cation=dense.core_cation,
            barrier_cation=dense.barrier_cation,
            include_nnn=dense.has_nnn,
            morphology=f"bs_{dense.morphology}",
            passivation_anion_shift_eV=dense.passivation_anion_shift_eV,
            passivation_cation_shift_eV=dense.passivation_cation_shift_eV,
            surface_anion_shift_eV=dense.surface_anion_shift_eV,
            surface_cation_shift_eV=dense.surface_cation_shift_eV,
            surface_material="shell" if dense._surface_is_shell else "core",
            onsite_anion_wall=dense.onsite_anion_wall,
            onsite_anion_surface=dense.onsite_anion_surface,
            onsite_cation_surface=dense.onsite_cation_surface,
            hop_surface=dense.hop_surface,
        )

    # -----------------------------------------------------------------------
    # Vector packing / unpacking between dense and block-sparse layouts
    # -----------------------------------------------------------------------

    def pack_dense_vector(self, x_dense: np.ndarray) -> np.ndarray:
        """Pack a dense ``(N1, N2, N0, 2, local_dim)`` or flat vector into compact block layout."""
        n1, n2, n0 = self.grid_shape
        bs = self.block_size
        nb1, nb2, nb0 = self.block_grid_shape
        arr = np.asarray(x_dense).reshape(n1, n2, n0, 2, self.local_dim)
        blk_view = arr.reshape(nb1, bs, nb2, bs, nb0, bs, 2, self.local_dim).transpose(
            0, 2, 4, 1, 3, 5, 6, 7
        )
        b1, b2, b0 = self.block_coords[:, 0], self.block_coords[:, 1], self.block_coords[:, 2]
        out = np.ascontiguousarray(blk_view[b1, b2, b0])
        return out.reshape(self.dimension)

    def unpack_to_dense_vector(self, x_bs: np.ndarray, *, grid: bool = False) -> np.ndarray:
        """Unpack compact block vector to dense ``(N1*N2*N0*2*local_dim,)`` (zeros in voids)."""
        n1, n2, n0 = self.grid_shape
        bs = self.block_size
        nb1, nb2, nb0 = self.block_grid_shape
        arr = np.asarray(x_bs).reshape(self.n_occ_blocks, bs, bs, bs, 2, self.local_dim)
        dense_blk = np.zeros((nb1, nb2, nb0, bs, bs, bs, 2, self.local_dim), dtype=arr.dtype)
        b1, b2, b0 = self.block_coords[:, 0], self.block_coords[:, 1], self.block_coords[:, 2]
        dense_blk[b1, b2, b0] = arr
        out = np.ascontiguousarray(
            dense_blk.transpose(0, 3, 1, 4, 2, 5, 6, 7).reshape(n1, n2, n0, 2, self.local_dim)
        )
        return out if grid else out.reshape(-1)

    # -----------------------------------------------------------------------
    # Bloch phases & introspection properties
    # -----------------------------------------------------------------------

    def set_k_frac(self, k_frac: Sequence[float]) -> None:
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
            with self._gpu_block_table.device:
                for key, tbl in self._gpu_tables.items():
                    cdt = cp.complex64 if key == "c64" else cp.complex128
                    tbl["bond_phases"] = cp.asarray(self.bond_phases, dtype=cdt)
                    tbl["nnn_phases"] = cp.asarray(self.nnn_bond_phases, dtype=cdt)

    @property
    def is_2bit(self) -> bool:
        return True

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
    def n_barrier_cations(self) -> int:
        return self._n_barrier_cations

    @property
    def is_on_gpu(self) -> bool:
        return self._on_gpu

    @property
    def mask_nbytes(self) -> int:
        return int(
            self.block_table.nbytes
            + self.block_coords.nbytes
            + self.anion_codes_blk.nbytes
            + self.cation_codes_blk.nbytes
        )

    def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
        itemsize = int(np.dtype(dtype).itemsize)
        return int(2 * self.dimension * itemsize + self.mask_nbytes)

    def memory_report(self, dtype: Any = np.complex64) -> Dict[str, Any]:
        itemsize = int(np.dtype(dtype).itemsize)
        dense_dim = self.box_equivalent_atoms * self.local_dim
        dense_vec_bytes = dense_dim * itemsize
        bs_vec_bytes = self.dimension * itemsize
        return {
            "block_size": self.block_size,
            "n_total_blocks": self.n_total_blocks,
            "n_occ_blocks": self.n_occ_blocks,
            "n_void_blocks": self.n_void_blocks,
            "block_occupancy": float(self.n_occ_blocks / self.n_total_blocks),
            "box_equivalent_atoms": self.box_equivalent_atoms,
            "n_active_atoms": self._n_active_atoms,
            "compact_atoms": self.n_atoms,
            "dense_vec_gb": dense_vec_bytes / (1024.0 ** 3),
            "bs_vec_gb": bs_vec_bytes / (1024.0 ** 3),
            "kubo_4vec_dense_gb": (4 * dense_vec_bytes) / (1024.0 ** 3),
            "kubo_4vec_bs_gb": (4 * bs_vec_bytes + self.mask_nbytes) / (1024.0 ** 3),
            "vram_savings_fraction": 1.0 - (bs_vec_bytes / max(dense_vec_bytes, 1)),
            "mask_mb": self.mask_nbytes / (1024.0 ** 2),
        }

    def active_atom_mask_cpu(self) -> np.ndarray:
        an_c = unpack_2bit(self.anion_codes_blk, self.n_prim)
        cat_c = unpack_2bit(self.cation_codes_blk, self.n_prim)
        out = np.empty((self.n_occ_blocks, self.block_size, self.block_size, self.block_size, 2), dtype=bool)
        out[..., 0] = (an_c != SITE_VACUUM).reshape(
            self.n_occ_blocks, self.block_size, self.block_size, self.block_size
        )
        out[..., 1] = (cat_c != SITE_VACUUM).reshape(
            self.n_occ_blocks, self.block_size, self.block_size, self.block_size
        )
        return out

    def zero_vacuum_inplace(self, vec: Any, backend: str = "auto") -> None:
        if self._n_intra_block_vac == 0:
            return
        bk = str(backend).strip().lower()
        is_numpy = isinstance(vec, np.ndarray)
        use_gpu = (not is_numpy) if bk == "auto" else (bk == "gpu")
        if vec.shape == (self.dimension,):
            n_batch = 1
        elif vec.ndim == 2 and vec.shape[1] == self.dimension:
            n_batch = int(vec.shape[0])
        else:
            raise ValueError(f"Incompatible vec shape {vec.shape} for dimension {self.dimension}.")
        if n_batch == 0:
            return
        if use_gpu:
            self._check_gpu_buffer(vec, "vec")
            _, _, kernels = self._ensure_gpu_dtype(vec.dtype)
            grid, block = self._gpu_launch_dims()
            kernels["zero_vacuum"](
                grid,
                block,
                (
                    vec,
                    self._gpu_anion_codes_blk,
                    self._gpu_cation_codes_blk,
                    np.int64(self.n_prim),
                    np.int64(n_batch),
                ),
            )
            return
        vac = ~self.active_atom_mask_cpu().reshape(self.n_atoms)
        v_view = vec.reshape(n_batch, self.n_atoms, self.local_dim)
        v_view[:, vac, :] = 0

    def cuda_kernel_source(self, dtype: Any = np.complex64) -> str:
        return build_block_sparse_rocksalt_cuda_source(
            dtype,
            n_orb=self.n_orb,
            n_spin=self.spin,
            has_nnn=self.has_nnn,
            idx_s=self._idx_s,
            idx_px=self._idx_px,
            idx_py=self._idx_py,
            idx_pz=self._idx_pz,
        )

    def estimate_spectral_bounds(self, margin: float = 0.05) -> Tuple[float, float]:
        """Analytic Gershgorin / block-Gershgorin bounds matching MatrixFreeRocksaltStencil."""
        m_val = float(margin)
        if not (math.isfinite(m_val) and m_val >= 0.0):
            raise ValueError(f"margin must be finite and >= 0, got {margin!r}.")
        # Exact same bound logic on active site codes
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

        an_nn_l1 = np.zeros((6, self.n_orb), dtype=np.float64)
        an_nn_spec = np.zeros(6, dtype=np.float64)
        for cc in active_cat_codes:
            h_cc = self._hop_nn_tbl[cc - 1]
            an_nn_l1 = np.maximum(an_nn_l1, np.sum(np.abs(h_cc), axis=2))
            for b in range(6):
                an_nn_spec[b] = max(an_nn_spec[b], float(np.linalg.norm(h_cc[b], ord=2)))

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
                for b in range(6):
                    if not (miss_mask & (1 << b)):
                        l1_row += an_nn_l1[b]
                        spec_r += float(an_nn_spec[b])
                _upd(ons, l1_row, spec_r)

        for cc in active_cat_codes:
            ons_base = self._onsite_cat_tbl[cc - 1]
            h_cc = self._hop_nn_tbl[cc - 1]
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
                for b in range(6):
                    if not (miss_mask & (1 << b)):
                        l1_row += np.sum(np.abs(h_cc[b]), axis=0)
                        spec_r += float(np.linalg.norm(h_cc[b], ord=2))
                _upd(ons, l1_row, spec_r)

        lo = max(elem_lo, blk_lo)
        hi = min(elem_hi, blk_hi)
        half_w = 0.5 * max(hi - lo, 1e-6)
        return (lo - m_val * half_w, hi + m_val * half_w)

    def spectral_bounds_gershgorin(self, margin: float = 0.05) -> Tuple[float, float]:
        return self.estimate_spectral_bounds(margin=margin)

    # -----------------------------------------------------------------------
    # Vectorized CPU Reference Backend
    # -----------------------------------------------------------------------

    def _ensure_cpu_cache(self) -> Dict[str, Any]:
        if self._cpu_cache is not None:
            return self._cpu_cache
        n1, n2, n0 = self.grid_shape
        nb1, nb2, nb0 = self.block_grid_shape
        bs = self.block_size
        b3 = self.block_cells

        an_c = unpack_2bit(self.anion_codes_blk, self.n_prim)
        cat_c = unpack_2bit(self.cation_codes_blk, self.n_prim)

        # Global (p1, p2, p0) for every compact cell idx in [0, n_prim)
        l_grid = np.arange(b3, dtype=np.int64)
        l1 = l_grid // (bs * bs)
        l2 = (l_grid // bs) % bs
        l0 = l_grid % bs

        p1 = (self.block_coords[:, 0:1].astype(np.int64) * bs + l1[None, :]).ravel()
        p2 = (self.block_coords[:, 1:2].astype(np.int64) * bs + l2[None, :]).ravel()
        p0 = (self.block_coords[:, 2:3].astype(np.int64) * bs + l0[None, :]).ravel()

        def _lookup_arr(q1: np.ndarray, q2: np.ndarray, q0: np.ndarray) -> np.ndarray:
            qb1 = q1 // bs
            qb2 = q2 // bs
            qb0 = q0 // bs
            blk = self.block_table[qb1, qb2, qb0].astype(np.int64)
            ql1 = q1 - qb1 * bs
            ql2 = q2 - qb2 * bs
            ql0 = q0 - qb0 * bs
            return np.where(blk >= 0, blk * b3 + (ql1 * bs + ql2) * bs + ql0, -1)

        an_nb = np.empty((6, self.n_prim), dtype=np.int64)
        cat_nb = np.empty((6, self.n_prim), dtype=np.int64)
        for b in range(6):
            dp1, dp2, dp0 = int(RS_NN_OFFSETS[b, 0]), int(RS_NN_OFFSETS[b, 1]), int(RS_NN_OFFSETS[b, 2])
            an_nb[b] = _lookup_arr((p1 + dp1) % n1, (p2 + dp2) % n2, (p0 + dp0) % n0)
            cat_nb[b] = _lookup_arr((p1 - dp1) % n1, (p2 - dp2) % n2, (p0 - dp0) % n0)

        nnn_nb = None
        if self.has_nnn:
            nnn_nb = np.empty((12, self.n_prim), dtype=np.int64)
            for m in range(12):
                dp1, dp2, dp0 = int(RS_NNN_OFFSETS[m, 0]), int(RS_NNN_OFFSETS[m, 1]), int(RS_NNN_OFFSETS[m, 2])
                nnn_nb[m] = _lookup_arr((p1 + dp1) % n1, (p2 + dp2) % n2, (p0 + dp0) % n0)

        self._cpu_cache = {
            "an_c": an_c,
            "cat_c": cat_c,
            "an_nb": an_nb,
            "cat_nb": cat_nb,
            "nnn_nb": nnn_nb,
        }
        return self._cpu_cache

    def _matvec_cpu_core(self, x_arr: np.ndarray, *, velocity_axis: Optional[int] = None) -> np.ndarray:
        cache = self._ensure_cpu_cache()
        an_c: np.ndarray = cache["an_c"]
        cat_c: np.ndarray = cache["cat_c"]
        an_nb: np.ndarray = cache["an_nb"]
        cat_nb: np.ndarray = cache["cat_nb"]
        nnn_nb: Optional[np.ndarray] = cache["nnn_nb"]

        dt = np.result_type(x_arr.dtype, np.complex64)
        if dt not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            dt = np.dtype(np.complex128)
        x_in = np.asarray(x_arr, dtype=dt)
        batched = x_in.ndim == 2
        if not batched:
            x_in = x_in[None, :]
        n_batch = x_in.shape[0]
        xv = x_in.reshape(n_batch, self.n_prim, 2, self.local_dim)
        x_an = xv[:, :, 0, :]
        x_cat = xv[:, :, 1, :]
        y_an = np.zeros_like(x_an)
        y_cat = np.zeros_like(x_cat)

        if velocity_axis is None:
            # Onsite terms
            for c_val in (1, 2, 3):
                m_a = an_c == c_val
                if np.any(m_a):
                    y_an[:, m_a, :] += x_an[:, m_a, :] @ self._onsite_an_tbl[c_val - 1].T.astype(dt)
                m_c = cat_c == c_val
                if np.any(m_c):
                    y_cat[:, m_c, :] += x_cat[:, m_c, :] @ self._onsite_cat_tbl[c_val - 1].T.astype(dt)

            # 6 octahedral 1st-NN bonds
            for b in range(6):
                phi = dt.type(self.bond_phases[b])
                phi_conj = dt.type(np.conj(self.bond_phases[b]))

                # Anion -> Cation
                nb = an_nb[b]
                nb_c = np.where(nb >= 0, cat_c[np.maximum(nb, 0)], 0)
                active_a = an_c != 0
                if self.passivation_anion_shift_eV != 0.0 and self._octa_proj_an_unit is not None:
                    miss_a = active_a & (nb_c == 0)
                    if np.any(miss_a):
                        p_mat = (self.passivation_anion_shift_eV * self._octa_proj_an_unit[b]).T.astype(dt)
                        y_an[:, miss_a, :] += x_an[:, miss_a, :] @ p_mat
                for cc in (1, 2, 3):
                    mask = active_a & (nb_c == cc)
                    if np.any(mask):
                        y_an[:, mask, :] += (phi * x_cat[:, nb[mask], :]) @ self._hop_nn_spin_T[cc - 1][b].astype(dt)

                # Cation -> Anion
                nb_r = cat_nb[b]
                nb_a = np.where(nb_r >= 0, an_c[np.maximum(nb_r, 0)], 0)
                active_c = cat_c != 0
                if self.passivation_cation_shift_eV != 0.0 and self._octa_proj_cat_unit is not None:
                    miss_c = active_c & (nb_a == 0)
                    if np.any(miss_c):
                        p_mat = (self.passivation_cation_shift_eV * self._octa_proj_cat_unit[b]).T.astype(dt)
                        y_cat[:, miss_c, :] += x_cat[:, miss_c, :] @ p_mat
                for cc in (1, 2, 3):
                    mask = (cat_c == cc) & (nb_a != 0)
                    if np.any(mask):
                        y_cat[:, mask, :] += (phi_conj * x_an[:, nb_r[mask], :]) @ self._hop_nn_spin[cc - 1][b].astype(dt)

            # 12 2nd-NN bonds
            if self.has_nnn and nnn_nb is not None:
                assert self._hop_nnn_an_spin_T is not None and self._hop_nnn_cat_spin_T is not None
                self_w = np.where(cat_c == 2, 1, np.where((cat_c == 3) & self._surface_is_shell, 1, 0))
                for m_b in range(12):
                    phi = dt.type(self.nnn_bond_phases[m_b])
                    nb = nnn_nb[m_b]
                    valid = nb >= 0
                    nb_safe = np.maximum(nb, 0)
                    # Anion -> Anion
                    mask_a = (an_c != 0) & valid & (an_c[nb_safe] != 0)
                    if np.any(mask_a):
                        y_an[:, mask_a, :] += (phi * x_an[:, nb[mask_a], :]) @ self._hop_nnn_an_spin_T[m_b].astype(dt)
                    # Cation -> Cation
                    nb_c = np.where(valid, cat_c[nb_safe], 0)
                    mask_c_any = (cat_c != 0) & (nb_c != 0)
                    if np.any(mask_c_any):
                        nb_w = np.where(nb_c == 2, 1, np.where((nb_c == 3) & self._surface_is_shell, 1, 0))
                        pair_idx = np.where(self_w == nb_w, self_w, 2)
                        for pi in (0, 1, 2):
                            mask_p = mask_c_any & (pair_idx == pi)
                            if np.any(mask_p):
                                y_cat[:, mask_p, :] += (
                                    phi * x_cat[:, nb[mask_p], :]
                                ) @ self._hop_nnn_cat_spin_T[pi][m_b].astype(dt)
        else:
            ax = int(velocity_axis)
            half_a = 0.5 * self.a_ref_A
            b_neg = 0 if ax == 0 else (3 if ax == 1 else 5)
            b_pos = 1 if ax == 0 else (2 if ax == 1 else 4)
            for b, d_val in ((b_neg, -half_a), (b_pos, +half_a)):
                ep = dt.type(1j * d_val * self.bond_phases[b])
                ep_conj = dt.type(np.conj(ep))

                nb = an_nb[b]
                nb_c = np.where(nb >= 0, cat_c[np.maximum(nb, 0)], 0)
                active_a = an_c != 0
                for cc in (1, 2, 3):
                    mask = active_a & (nb_c == cc)
                    if np.any(mask):
                        y_an[:, mask, :] += (ep * x_cat[:, nb[mask], :]) @ self._hop_nn_spin_T[cc - 1][b].astype(dt)

                nb_r = cat_nb[b]
                nb_a = np.where(nb_r >= 0, an_c[np.maximum(nb_r, 0)], 0)
                for cc in (1, 2, 3):
                    mask = (cat_c == cc) & (nb_a != 0)
                    if np.any(mask):
                        y_cat[:, mask, :] += (ep_conj * x_an[:, nb_r[mask], :]) @ self._hop_nn_spin[cc - 1][b].astype(dt)

            if self.has_nnn and nnn_nb is not None:
                assert self._hop_nnn_an_spin_T is not None and self._hop_nnn_cat_spin_T is not None
                self_w = np.where(cat_c == 2, 1, np.where((cat_c == 3) & self._surface_is_shell, 1, 0))
                for m_b in range(12):
                    du_ax = int(RS_NNN_DU[m_b, ax])
                    if du_ax == 0:
                        continue
                    ep = dt.type(1j * (half_a * du_ax) * self.nnn_bond_phases[m_b])
                    nb = nnn_nb[m_b]
                    valid = nb >= 0
                    nb_safe = np.maximum(nb, 0)
                    mask_a = (an_c != 0) & valid & (an_c[nb_safe] != 0)
                    if np.any(mask_a):
                        y_an[:, mask_a, :] += (ep * x_an[:, nb[mask_a], :]) @ self._hop_nnn_an_spin_T[m_b].astype(dt)
                    nb_c = np.where(valid, cat_c[nb_safe], 0)
                    mask_c_any = (cat_c != 0) & (nb_c != 0)
                    if np.any(mask_c_any):
                        nb_w = np.where(nb_c == 2, 1, np.where((nb_c == 3) & self._surface_is_shell, 1, 0))
                        pair_idx = np.where(self_w == nb_w, self_w, 2)
                        for pi in (0, 1, 2):
                            mask_p = mask_c_any & (pair_idx == pi)
                            if np.any(mask_p):
                                y_cat[:, mask_p, :] += (
                                    ep * x_cat[:, nb[mask_p], :]
                                ) @ self._hop_nnn_cat_spin_T[pi][m_b].astype(dt)

        out = np.empty_like(xv)
        out[:, :, 0, :] = y_an
        out[:, :, 1, :] = y_cat
        out_flat = out.reshape(n_batch, self.dimension)
        return out_flat if batched else out_flat[0]

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        return self._matvec_cpu_core(np.asarray(x).reshape(self.dimension))

    def matvec_batch_cpu(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.dimension:
            raise ValueError(f"Expected batch shape (B, {self.dimension}), got {X.shape}.")
        return self._matvec_cpu_core(X)

    def velocity_matvec_cpu(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        ax = int(axis)
        if ax not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2; got {axis!r}.")
        return self._matvec_cpu_core(np.asarray(x).reshape(self.dimension), velocity_axis=ax)

    @staticmethod
    def _cheb_scaling(a_scale: float, b_shift: float) -> Tuple[float, float]:
        a, b = float(a_scale), float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a}, b_shift={b}).")
        return a, b

    def chebyshev_step_cpu(self, v_cur: np.ndarray, v_old: np.ndarray, a_scale: float, b_shift: float) -> None:
        if v_cur.shape != (self.dimension,) or v_old.shape != v_cur.shape:
            raise ValueError(f"Expected two vectors of shape ({self.dimension},).")
        self.chebyshev_step_batch_cpu(v_cur[None, :], v_old[None, :], a_scale, b_shift)

    def chebyshev_step_fused_cpu(
        self, v_cur: np.ndarray, v_old: np.ndarray, a_scale: float, b_shift: float
    ) -> Tuple[float, float]:
        self.chebyshev_step_cpu(v_cur, v_old, a_scale, b_shift)
        # The device reduction visits only active atoms, even for unprojected
        # input. Exclude vacuum from both operands (NaN * 0 is still NaN).
        vc = v_cur.reshape(self.n_atoms, self.local_dim)
        vn = v_old.reshape(self.n_atoms, self.local_dim)
        if self._n_intra_block_vac:
            active = self.active_atom_mask_cpu().ravel()
            vc, vn = vc[active], vn[active]
        vc64 = np.asarray(vc, dtype=np.complex128).ravel()
        vn64 = np.asarray(vn, dtype=np.complex128).ravel()
        norm2 = float(np.real(np.vdot(vc64, vc64)))
        dot = float(np.real(np.vdot(vc64, vn64)))
        return norm2, dot

    def chebyshev_step_batch_cpu(self, V_cur: np.ndarray, V_old: np.ndarray, a_scale: float, b_shift: float) -> None:
        a_scale, b_shift = self._cheb_scaling(a_scale, b_shift)
        if V_old.shape != V_cur.shape or V_old.dtype not in (np.complex64, np.complex128):
            raise ValueError("V_old must match V_cur shape and be complex64 or complex128.")
        if np.shares_memory(V_old, V_cur):
            raise ValueError("V_cur and V_old must not alias.")
        hv = self.matvec_batch_cpu(V_cur).astype(V_old.dtype, copy=False)
        vc = V_cur.astype(V_old.dtype, copy=False)
        rdt = np.float32 if V_old.dtype == np.dtype(np.complex64) else np.float64
        if b_shift != 0.0:
            hv -= rdt(b_shift) * vc
        hv *= rdt(2.0 / float(a_scale))
        np.subtract(hv, V_old, out=V_old)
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

    def to_gpu(self) -> "BlockSparseRocksaltStencil":
        cp = _import_cupy()
        if self._on_gpu and self._gpu_block_table.device.id != cp.cuda.runtime.getDevice():
            raise ValueError("Stencil is resident on a different CUDA device; call free_gpu() first.")
        if not self._on_gpu:
            self._gpu_block_table = cp.asarray(self.block_table, dtype=cp.int32)
            self._gpu_block_coords = cp.asarray(self.block_coords, dtype=cp.int32)
            self._gpu_anion_codes_blk = cp.asarray(self.anion_codes_blk, dtype=cp.uint8)
            self._gpu_cation_codes_blk = cp.asarray(self.cation_codes_blk, dtype=cp.uint8)
            self._on_gpu = True
        return self

    def free_gpu(self) -> None:
        self._gpu_block_table = None
        self._gpu_block_coords = None
        self._gpu_anion_codes_blk = None
        self._gpu_cation_codes_blk = None
        self._gpu_tables.clear()
        self._gpu_kernels.clear()
        self._on_gpu = False

    def _ensure_gpu_dtype(self, dtype: Any) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        cp = _import_cupy()
        dt = np.dtype(dtype)
        if dt == np.dtype(np.complex64):
            key, cdt, rdt = "c64", cp.complex64, cp.float32
        elif dt == np.dtype(np.complex128):
            key, cdt, rdt = "c128", cp.complex128, cp.float64
        else:
            raise ValueError(f"GPU stencil requires complex64 or complex128, got {dtype!r}.")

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
            self._gpu_kernels[key] = {
                "matvec": cp.RawKernel(src, "rs_bs_matvec"),
                "cheb": cp.RawKernel(src, "rs_bs_cheb_step"),
                "cheb_fused": cp.RawKernel(src, "rs_bs_cheb_step_fused"),
                "matvec_batch": cp.RawKernel(src, "rs_bs_matvec_batch"),
                "cheb_batch": cp.RawKernel(src, "rs_bs_cheb_step_batch"),
                "velocity": cp.RawKernel(src, "rs_bs_velocity"),
                "zero_vacuum": cp.RawKernel(src, "rs_bs_zero_vacuum"),
            }
        return key, self._gpu_tables[key], self._gpu_kernels[key]

    def _gpu_launch_dims(self) -> Tuple[Tuple[int], Tuple[int]]:
        block = 128 if self.local_dim > 10 else 256
        grid = min((self.n_prim + block - 1) // block, 65535 * 16)
        return (int(max(1, grid)),), (int(block),)

    @staticmethod
    def _check_gpu_buffer(arr: Any, name: str) -> None:
        cp = _import_cupy()
        if not isinstance(arr, cp.ndarray) or arr.device.id != cp.cuda.runtime.getDevice():
            raise ValueError(f"{name} must be a CuPy array on the current CUDA device.")
        # RawKernel sees a float2/double2 or double pointer, never array strides.
        if not arr.flags.c_contiguous or arr.data.ptr % arr.itemsize:
            raise ValueError(f"{name} must be C-contiguous and aligned.")

    def _gpu_pair(self, x: Any, out: Any, *, batch: bool = False, cheb: bool = False) -> Tuple[Any, Any]:
        cp = _import_cupy()
        if not isinstance(x, cp.ndarray) or x.ndim != (2 if batch else 1) or x.shape[-1] != self.dimension:
            raise ValueError(f"Expected a CuPy {'batch' if batch else 'vector'} of width {self.dimension}.")
        if x.dtype not in (cp.complex64, cp.complex128):
            raise ValueError("GPU vectors must be complex64 or complex128.")
        x_in = cp.ascontiguousarray(x)
        self._check_gpu_buffer(x_in, "input")
        if out is None and not cheb:
            return x_in, cp.empty_like(x_in)
        self._check_gpu_buffer(out, "output")
        if out.shape != x.shape or out.dtype != x.dtype:
            raise ValueError("Output must match input shape and dtype.")
        if cp.may_share_memory(x, out):
            raise ValueError("Input and output must not alias.")
        return x_in, out

    def matvec_gpu(self, x_gpu: Any, y_gpu: Any = None) -> Any:
        x_in, y_out = self._gpu_pair(x_gpu, y_gpu)
        key, tbl, kernels = self._ensure_gpu_dtype(x_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        nb1, nb2, nb0 = self.block_grid_shape
        kernels["matvec"](
            grid, block,
            (
                x_in, y_out,
                self._gpu_block_table, self._gpu_block_coords,
                self._gpu_anion_codes_blk, self._gpu_cation_codes_blk,
                tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                tbl["bond_phases"], tbl["nnn_phases"],
                np.int64(self.n_prim),
                np.int64(n1), np.int64(n2), np.int64(n0),
                np.int64(nb1), np.int64(nb2), np.int64(nb0), np.int64(self.block_size),
                np.int32(1 if self._surface_is_shell else 0),
                rdt(self.passivation_anion_shift_eV),
                rdt(self.passivation_cation_shift_eV),
            ),
        )
        return y_out

    def chebyshev_step_gpu(self, v_cur_gpu: Any, v_old_gpu: Any, a_scale: float, b_shift: float) -> None:
        a, b = self._cheb_scaling(a_scale, b_shift)
        v_cur_in, v_old_gpu = self._gpu_pair(v_cur_gpu, v_old_gpu, cheb=True)
        key, tbl, kernels = self._ensure_gpu_dtype(v_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        nb1, nb2, nb0 = self.block_grid_shape
        kernels["cheb"](
            grid, block,
            (
                v_cur_in, v_old_gpu,
                self._gpu_block_table, self._gpu_block_coords,
                self._gpu_anion_codes_blk, self._gpu_cation_codes_blk,
                tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                tbl["bond_phases"], tbl["nnn_phases"],
                np.int64(self.n_prim),
                np.int64(n1), np.int64(n2), np.int64(n0),
                np.int64(nb1), np.int64(nb2), np.int64(nb0), np.int64(self.block_size),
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
        a, b = self._cheb_scaling(a_scale, b_shift)
        v_cur_in, v_old_gpu = self._gpu_pair(v_cur_gpu, v_old_gpu, cheb=True)
        norm2_out = cp.empty(1, dtype=cp.float64) if norm2_dev is None else norm2_dev
        dot_out = cp.empty(1, dtype=cp.float64) if dot_dev is None else dot_dev
        for name, buf in (("norm2_dev", norm2_out), ("dot_dev", dot_out)):
            self._check_gpu_buffer(buf, name)
            if buf.dtype != cp.float64 or buf.size < 1:
                raise ValueError(f"{name} must be a nonempty float64 device buffer.")
            if cp.may_share_memory(buf, v_cur_gpu) or cp.may_share_memory(buf, v_old_gpu):
                raise ValueError(f"{name} must not alias the vectors.")
        if cp.may_share_memory(norm2_out, dot_out):
            raise ValueError("norm2_dev and dot_dev must not alias.")
        key, tbl, kernels = self._ensure_gpu_dtype(v_cur_in.dtype)
        norm2_out.ravel()[:1].fill(0.0)
        dot_out.ravel()[:1].fill(0.0)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        nb1, nb2, nb0 = self.block_grid_shape
        kernels["cheb_fused"](
            grid, block,
            (
                v_cur_in, v_old_gpu,
                self._gpu_block_table, self._gpu_block_coords,
                self._gpu_anion_codes_blk, self._gpu_cation_codes_blk,
                tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                tbl["bond_phases"], tbl["nnn_phases"],
                np.int64(self.n_prim),
                np.int64(n1), np.int64(n2), np.int64(n0),
                np.int64(nb1), np.int64(nb2), np.int64(nb0), np.int64(self.block_size),
                np.int32(1 if self._surface_is_shell else 0),
                rdt(self.passivation_anion_shift_eV),
                rdt(self.passivation_cation_shift_eV),
                rdt(2.0 / a), rdt(b),
                norm2_out, dot_out,
            ),
        )
        return norm2_out, dot_out

    def matvec_batch_gpu(self, X_gpu: Any, out: Any = None) -> Any:
        X_in, Y_out = self._gpu_pair(X_gpu, out, batch=True)
        n_batch = int(X_in.shape[0])
        if n_batch == 0:
            return Y_out
        key, tbl, kernels = self._ensure_gpu_dtype(X_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        nb1, nb2, nb0 = self.block_grid_shape
        kernels["matvec_batch"](
            grid, block,
            (
                X_in, Y_out,
                self._gpu_block_table, self._gpu_block_coords,
                self._gpu_anion_codes_blk, self._gpu_cation_codes_blk,
                tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                tbl["bond_phases"], tbl["nnn_phases"],
                np.int64(self.n_prim),
                np.int64(n1), np.int64(n2), np.int64(n0),
                np.int64(nb1), np.int64(nb2), np.int64(nb0), np.int64(self.block_size),
                np.int64(n_batch),
                np.int32(1 if self._surface_is_shell else 0),
                rdt(self.passivation_anion_shift_eV),
                rdt(self.passivation_cation_shift_eV),
            ),
        )
        return Y_out

    def chebyshev_step_batch_gpu(self, V_cur_gpu: Any, V_old_gpu: Any, a_scale: float, b_shift: float) -> None:
        a_scale, b_shift = self._cheb_scaling(a_scale, b_shift)
        V_cur_in, V_old_gpu = self._gpu_pair(V_cur_gpu, V_old_gpu, batch=True, cheb=True)
        n_batch = int(V_cur_in.shape[0])
        if n_batch == 0:
            return
        key, tbl, kernels = self._ensure_gpu_dtype(V_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        nb1, nb2, nb0 = self.block_grid_shape
        kernels["cheb_batch"](
            grid, block,
            (
                V_cur_in, V_old_gpu,
                self._gpu_block_table, self._gpu_block_coords,
                self._gpu_anion_codes_blk, self._gpu_cation_codes_blk,
                tbl["onsite_an_tbl"], tbl["onsite_cat_tbl"],
                tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                tbl["bond_phases"], tbl["nnn_phases"],
                np.int64(self.n_prim),
                np.int64(n1), np.int64(n2), np.int64(n0),
                np.int64(nb1), np.int64(nb2), np.int64(nb0), np.int64(self.block_size),
                np.int64(n_batch),
                np.int32(1 if self._surface_is_shell else 0),
                rdt(self.passivation_anion_shift_eV),
                rdt(self.passivation_cation_shift_eV),
                rdt(2.0 / float(a_scale)), rdt(float(b_shift)),
            ),
        )

    def velocity_matvec_gpu(self, x_gpu: Any, out: Any = None, axis: int = 0) -> Any:
        ax = int(axis)
        if ax not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2; got {axis!r}.")
        x_in, y_out = self._gpu_pair(x_gpu, out)
        key, tbl, kernels = self._ensure_gpu_dtype(x_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        n1, n2, n0 = self.grid_shape
        nb1, nb2, nb0 = self.block_grid_shape
        kernels["velocity"](
            grid, block,
            (
                x_in, y_out,
                self._gpu_block_table, self._gpu_block_coords,
                self._gpu_anion_codes_blk, self._gpu_cation_codes_blk,
                tbl["hop_nn_tbl"], tbl["hop_nnn_an"], tbl["hop_nnn_cat_tbl"],
                tbl["bond_phases"], tbl["nnn_phases"],
                np.int64(self.n_prim),
                np.int64(n1), np.int64(n2), np.int64(n0),
                np.int64(nb1), np.int64(nb2), np.int64(nb0), np.int64(self.block_size),
                np.int32(1 if self._surface_is_shell else 0),
                np.int32(ax), rdt(self.a_ref_A),
            ),
        )
        return y_out


__all__ = [
    "resolve_rocksalt_block_size",
    "build_block_sparse_rocksalt_cuda_source",
    "BlockSparseRocksaltStencil",
]
