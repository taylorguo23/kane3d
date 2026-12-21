"""Zero-CSR, bit-packed & B=4 block-sparse matrix-free 3D cubic Pm-3m halide perovskite stencil.

Implements the dedicated 4-active-site corner-sharing ``BX3`` simple-cubic
tight-binding operator for inorganic cubic ``Pm-3m`` halide perovskites
(``CsPbBr3``, ``CsPbI3``, ``CsPbCl3``; Nestoklon et al., *Nano Lett.* 23, 8218,
2023; Kirstein & Nestoklon, *Nat. Commun.* 13, 3062, 2022) in the 20-spin-orbital
``sp3d5s*+SOC`` basis (and arbitrary ``sp3`` / ``sp3s*`` bases):

- **Grid layout**: Simple-cubic ``(nx, ny, nz)`` unit cells with ``4`` active ``BX3``
  sublattice sites per cell:
  - ``sub = 0``: ``B`` (``Pb``) at ``(0, 0, 0)`` — 6 orthogonal nearest ``X`` neighbors:
    ``+x`` ``(ix, iy, iz, 1)``, ``-x`` ``((ix-1)%nx, iy, iz, 1)``,
    ``+y`` ``(ix, iy, iz, 2)``, ``-y`` ``(ix, (iy-1)%ny, iz, 2)``,
    ``+z`` ``(ix, iy, iz, 3)``, ``-z`` ``(ix, iy, (iz-1)%nz, 3)``.
  - ``sub = 1``: ``X_x`` at ``(1/2, 0, 0)`` — 2 nearest ``B`` neighbors:
    ``-x`` ``(ix, iy, iz, 0)`` and ``+x`` ``((ix+1)%nx, iy, iz, 0)``.
  - ``sub = 2``: ``X_y`` at ``(0, 1/2, 0)`` — 2 nearest ``B`` neighbors:
    ``-y`` ``(ix, iy, iz, 0)`` and ``+y`` ``(ix, (iy+1)%ny, iz, 0)``.
  - ``sub = 3``: ``X_z`` at ``(0, 0, 1/2)`` — 2 nearest ``B`` neighbors:
    ``-z`` ``(ix, iy, iz, 0)`` and ``+z`` ``(ix, iy, (iz+1)%nz, 0)``.
- **Transparent atom accounting**: Explicitly exposes BOTH active ``BX3`` sites
  in the Hamiltonian (``n_active_bx3_atoms``, ``n_active_dofs = local_dim * n_active_bx3_atoms``)
  and total ``ABX3`` atoms including spectator ``Cs`` A-sites (``n_total_abx3_atoms``,
  ``box_equivalent_abx3_atoms = 5 * nx * ny * nz``).
- **1-bit active-site mask & native ``B=4`` block-sparse void skipping**:
  Skip completely empty ``B x B x B`` vacuum/pore macro-blocks in VRAM and CUDA
  launches (enabling ``288^3`` = 119.4M ``ABX3`` box-equivalent nanocube superlattices
  on a single 24–80 GB GPU).
- **Drop-in ``MatrixFreeStencilProtocol`` compatibility**: Plugs directly into
  ``compute_kpm_dos``, ``compute_kpm_multiregion_ldos``, ``solve_chebfd_gpu``,
  ``compute_kubo_optical_conductivity``, and ``estimate_spectral_bounds_lanczos``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator

from kane3d.gpu_tb.qd_geometries import (
    PerovskiteMaskResult,
    build_perovskite_nanocube_mask,
)
from kane3d.gpu_tb.stencil_cuda import _import_cupy
from kane3d.hamiltonians.atomistic_sk import (
    _normalize_repeat,
    atomic_onsite_soc_block,
    normalize_orbital,
    orbital_family,
    sk_angular_coefficients,
)
from kane3d.hamiltonians.materials_library import (
    CSPBBR3_NESTOKLON_2023_SP3D5S_STAR,
    PerovskiteSKParams,
    get_perovskite_card,
)


# ---------------------------------------------------------------------------
# Sublattice constants & Slater-Koster block builder
# ---------------------------------------------------------------------------

PV_SUB_B: int = 0
PV_SUB_XX: int = 1
PV_SUB_XY: int = 2
PV_SUB_XZ: int = 3

# 3 orthogonal axes and signed anion->cation unit vectors (d_idx=0: -e_ax, d_idx=1: +e_ax)
PV_AXES: np.ndarray = np.eye(3, dtype=np.float64)


def _sk_block_ac(
    orbitals: Sequence[str],
    sk_ac: Mapping[str, float],
    direction: np.ndarray,
) -> np.ndarray:
    """Build real ``(n_orb, n_orb)`` directed ``anion -> cation`` SK block along unit ``direction``."""
    n_orb = len(orbitals)
    blk = np.zeros((n_orb, n_orb), dtype=np.float64)
    for ia, oa in enumerate(orbitals):
        fa = orbital_family(oa)
        for ib, ob in enumerate(orbitals):
            fb = orbital_family(ob)
            for kind, coeff in sk_angular_coefficients(oa, ob, direction).items():
                if coeff != 0.0:
                    ch = f"{fa}_{fb}_{kind}"
                    val = float(sk_ac.get(ch, 0.0))
                    if val != 0.0:
                        blk[ia, ib] += coeff * val
    return blk


def _resolve_complex_dtype(dtype: Any) -> np.dtype:
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key in ("c64", "complex64", "f32", "float32"):
            return np.dtype(np.complex64)
        if key in ("c128", "complex128", "f64", "float64"):
            return np.dtype(np.complex128)
    dt = np.dtype(dtype)
    if dt in (np.dtype(np.complex64), np.dtype(np.complex128)):
        return dt
    raise ValueError(f"Expected complex64 ('c64') or complex128 ('c128'), got {dtype!r}.")


def _resolve_perovskite_params(params: Union[PerovskiteSKParams, str]) -> PerovskiteSKParams:
    if isinstance(params, PerovskiteSKParams):
        return params
    if isinstance(params, str):
        return get_perovskite_card(params)
    raise TypeError(f"params must be a PerovskiteSKParams or material name str, got {type(params).__name__}.")


def _count_enclosed_a_sites_from_b_mask(b_mask: np.ndarray) -> int:
    """Count unit-cell Cs cages whose all 8 corner ``B`` sites are active (periodic)."""
    c_xy = b_mask & np.roll(b_mask, shift=-1, axis=1)
    c_xyz = c_xy & np.roll(c_xy, shift=-1, axis=2)
    c_all = c_xyz & np.roll(c_xyz, shift=-1, axis=0)
    return int(np.count_nonzero(c_all))


# ---------------------------------------------------------------------------
# 64-bit-indexed Cubic Pm-3m Perovskite CUDA C++ Kernel Template
# (supports BOTH dense 1-bit masked and B x B x B block-sparse void-skipping!)
# ---------------------------------------------------------------------------

_CUDA_PEROVSKITE_KERNEL_TEMPLATE = r"""
#define N_ORB {n_orb}
#define N_SPIN {n_spin}
#define LOCAL_DIM ({n_orb} * {n_spin})
#define USE_MASK {use_mask}
#define USE_BLOCK_SPARSE {use_block_sparse}
#define BS {block_size}
#define BS2 ({block_size} * {block_size})
#define BS3 ({block_size} * {block_size} * {block_size})

typedef {real_t} Real;
typedef {cplx_t} Cplx;

static __device__ __forceinline__ Cplx make_cplx(Real r, Real i) {{
    return {make_cplx}(r, i);
}}

static __device__ __forceinline__ int read_site_bit(
    const unsigned char* __restrict__ site_bits,
    long long site_idx
) {{
#if USE_MASK
    return (int)((site_bits[site_idx >> 3] >> (site_idx & 7LL)) & 1u);
#else
    (void)site_bits; (void)site_idx;
    return 1;
#endif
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

static __device__ __forceinline__ void pv_compute_cell_neighbors(
    const long long cell_idx,
    const long long nx,
    const long long ny,
    const long long nz,
    const int* __restrict__ block_neighbors,
    long long nb_m[3],
    long long nb_p[3]
) {{
#if USE_BLOCK_SPARSE
    (void)nx; (void)ny; (void)nz;
    const long long occ_id = cell_idx / (long long)BS3;
    const int rem = (int)(cell_idx - occ_id * (long long)BS3);
    const int lx = rem / BS2;
    const int rem2 = rem - lx * BS2;
    const int ly = rem2 / BS;
    const int lz = rem2 - ly * BS;
    const int* bn = block_neighbors + occ_id * 6LL;

    if (lx > 0) {{
        nb_m[0] = cell_idx - (long long)BS2;
    }} else {{
        const int nbo = bn[0];
        nb_m[0] = (nbo >= 0) ? ((long long)nbo * (long long)BS3 + (long long)(((BS - 1) * BS + ly) * BS + lz)) : -1LL;
    }}
    if (lx + 1 < BS) {{
        nb_p[0] = cell_idx + (long long)BS2;
    }} else {{
        const int nbo = bn[1];
        nb_p[0] = (nbo >= 0) ? ((long long)nbo * (long long)BS3 + (long long)(ly * BS + lz)) : -1LL;
    }}

    if (ly > 0) {{
        nb_m[1] = cell_idx - (long long)BS;
    }} else {{
        const int nbo = bn[2];
        nb_m[1] = (nbo >= 0) ? ((long long)nbo * (long long)BS3 + (long long)((lx * BS + (BS - 1)) * BS + lz)) : -1LL;
    }}
    if (ly + 1 < BS) {{
        nb_p[1] = cell_idx + (long long)BS;
    }} else {{
        const int nbo = bn[3];
        nb_p[1] = (nbo >= 0) ? ((long long)nbo * (long long)BS3 + (long long)((lx * BS) * BS + lz)) : -1LL;
    }}

    if (lz > 0) {{
        nb_m[2] = cell_idx - 1LL;
    }} else {{
        const int nbo = bn[4];
        nb_m[2] = (nbo >= 0) ? ((long long)nbo * (long long)BS3 + (long long)((lx * BS + ly) * BS + (BS - 1))) : -1LL;
    }}
    if (lz + 1 < BS) {{
        nb_p[2] = cell_idx + 1LL;
    }} else {{
        const int nbo = bn[5];
        nb_p[2] = (nbo >= 0) ? ((long long)nbo * (long long)BS3 + (long long)((lx * BS + ly) * BS)) : -1LL;
    }}
#else
    (void)block_neighbors;
    const long long nyz = ny * nz;
    const long long ix = cell_idx / nyz;
    const long long rem = cell_idx - ix * nyz;
    const long long iy = rem / nz;
    const long long iz = rem - iy * nz;

    const long long ix_m = (ix == 0LL) ? (nx - 1LL) : (ix - 1LL);
    const long long ix_p = (ix + 1LL == nx) ? 0LL : (ix + 1LL);
    const long long iy_m = (iy == 0LL) ? (ny - 1LL) : (iy - 1LL);
    const long long iy_p = (iy + 1LL == ny) ? 0LL : (iy + 1LL);
    const long long iz_m = (iz == 0LL) ? (nz - 1LL) : (iz - 1LL);
    const long long iz_p = (iz + 1LL == nz) ? 0LL : (iz + 1LL);

    nb_m[0] = (ix_m * ny + iy) * nz + iz;
    nb_p[0] = (ix_p * ny + iy) * nz + iz;
    nb_m[1] = (ix * ny + iy_m) * nz + iz;
    nb_p[1] = (ix * ny + iy_p) * nz + iz;
    nb_m[2] = (ix * ny + iy) * nz + iz_m;
    nb_p[2] = (ix * ny + iy) * nz + iz_p;
#endif
}}

// Apply B <- X_axis hop using H_BX = conj(eff) * T_ac^T:
//   acc[oc, s] += sum_oa T_ac[oa, oc] * (conj(eff) * x_X[oa, s])
static __device__ __forceinline__ void accum_b_from_x(
    Real* acc_r,
    Real* acc_i,
    const Cplx* x_src,
    const Real* hop_ac,
    const Cplx eff_conj
) {{
    Cplx x_ph[LOCAL_DIM];
    #pragma unroll
    for (int k = 0; k < LOCAL_DIM; ++k) {{
        const Cplx v = x_src[k];
        x_ph[k].x = eff_conj.x * v.x - eff_conj.y * v.y;
        x_ph[k].y = eff_conj.x * v.y + eff_conj.y * v.x;
    }}
    for (int oc = 0; oc < N_ORB; ++oc) {{
        #pragma unroll
        for (int s = 0; s < N_SPIN; ++s) {{
            const int m = oc * N_SPIN + s;
            Real sr = acc_r[m];
            Real si = acc_i[m];
            #pragma unroll
            for (int oa = 0; oa < N_ORB; ++oa) {{
                const Real t = hop_ac[oa * N_ORB + oc];
                const Cplx v = x_ph[oa * N_SPIN + s];
                sr += t * v.x;
                si += t * v.y;
            }}
            acc_r[m] = sr;
            acc_i[m] = si;
        }}
    }}
}}

// Apply X_axis <- B hop using H_XB = eff * T_ac:
//   acc[oa, s] += sum_oc T_ac[oa, oc] * (eff * x_B[oc, s])
static __device__ __forceinline__ void accum_x_from_b(
    Real* acc_r,
    Real* acc_i,
    const Cplx* x_src,
    const Real* hop_ac,
    const Cplx eff
) {{
    Cplx x_ph[LOCAL_DIM];
    #pragma unroll
    for (int k = 0; k < LOCAL_DIM; ++k) {{
        const Cplx v = x_src[k];
        x_ph[k].x = eff.x * v.x - eff.y * v.y;
        x_ph[k].y = eff.x * v.y + eff.y * v.x;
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
                const Real t = hop_ac[hr + oc];
                const Cplx v = x_ph[oc * N_SPIN + s];
                sr += t * v.x;
                si += t * v.y;
            }}
            acc_r[m] = sr;
            acc_i[m] = si;
        }}
    }}
}}

template <bool DO_CHEB, bool DO_FUSED, bool DO_VEL>
static __device__ __forceinline__ void pv_stencil_core(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ site_bits,
    const int* __restrict__ block_neighbors,
    const Cplx* __restrict__ onsite_b,
    const Cplx* __restrict__ onsite_x,
    const Real* __restrict__ hop_ac_tbl,   // (3, 2, N_ORB, N_ORB): [axis][d_idx]
    const Cplx* __restrict__ eff_ac_tbl,   // (3, 2): eff_ac[axis][d_idx]
    const long long n_prim,
    const long long nx,
    const long long ny,
    const long long nz,
    const int vel_axis,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    const long long cell_stride = 4LL * (long long)LOCAL_DIM;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    Cplx eff[6];
    Cplx eff_c[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {{
        eff[i] = eff_ac_tbl[i];
        eff_c[i] = make_cplx(eff[i].x, -eff[i].y);
    }}

    double local_n2 = 0.0;
    double local_dot = 0.0;

    for (long long c_idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         c_idx < n_prim;
         c_idx += stride) {{
        const long long base_site = c_idx * 4LL;
        const int act_b  = read_site_bit(site_bits, base_site + 0LL);
        const int act_x0 = read_site_bit(site_bits, base_site + 1LL);
        const int act_x1 = read_site_bit(site_bits, base_site + 2LL);
        const int act_x2 = read_site_bit(site_bits, base_site + 3LL);
        const long long base_off = c_idx * cell_stride;

        if (!(act_b | act_x0 | act_x1 | act_x2)) {{
            #pragma unroll
            for (int m = 0; m < 4 * LOCAL_DIM; ++m) {{
                y[base_off + (long long)m] = zero_c;
            }}
            continue;
        }}

        long long nb_m[3];
        long long nb_p[3];
        pv_compute_cell_neighbors(c_idx, nx, ny, nz, block_neighbors, nb_m, nb_p);

        Cplx x_b_self[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];
        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];

        if (act_b) {{
            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) x_b_self[k] = x[base_off + (long long)k];
        }}

        // ---- sub = 0: B (Pb) row ----
        if (!act_b) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) y[base_off + (long long)m] = zero_c;
        }} else {{
            if (DO_VEL) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{ acc_r[m] = (Real)0.0; acc_i[m] = (Real)0.0; }}
            }} else {{
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    Real sr = (Real)0.0;
                    Real si = (Real)0.0;
                    const int rb = m * LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx h = onsite_b[rb + k];
                        const Cplx v = x_b_self[k];
                        sr += h.x * v.x - h.y * v.y;
                        si += h.x * v.y + h.y * v.x;
                    }}
                    acc_r[m] = sr;
                    acc_i[m] = si;
                }}
            }}

            const int act_x[3] = {{act_x0, act_x1, act_x2}};
            for (int ax = 0; ax < 3; ++ax) {{
                if (DO_VEL && ax != vel_axis) continue;
                // +ax neighbor: same cell, sub = 1 + ax (d_idx=0 conjugate)
                if (act_x[ax]) {{
                    const long long off_xp = base_off + (long long)(1 + ax) * (long long)LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) x_nb[k] = x[off_xp + (long long)k];
                    const Real* hop0 = hop_ac_tbl + ((ax * 2 + 0) * N_ORB * N_ORB);
                    accum_b_from_x(acc_r, acc_i, x_nb, hop0, eff_c[ax * 2 + 0]);
                }}
                // -ax neighbor: cell nb_m[ax], sub = 1 + ax (d_idx=1 conjugate)
                const long long cm = nb_m[ax];
                if (cm >= 0LL && read_site_bit(site_bits, cm * 4LL + (long long)(1 + ax))) {{
                    const long long off_xm = cm * cell_stride + (long long)(1 + ax) * (long long)LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) x_nb[k] = x[off_xm + (long long)k];
                    const Real* hop1 = hop_ac_tbl + ((ax * 2 + 1) * N_ORB * N_ORB);
                    accum_b_from_x(acc_r, acc_i, x_nb, hop1, eff_c[ax * 2 + 1]);
                }}
            }}

            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                if (DO_CHEB) {{
                    const Cplx old_v = y[base_off + (long long)m];
                    const Real hr = acc_r[m] - b_shift * x_b_self[m].x;
                    const Real hi = acc_i[m] - b_shift * x_b_self[m].y;
                    const Real nr = two_over_a * hr - old_v.x;
                    const Real ni = two_over_a * hi - old_v.y;
                    y[base_off + (long long)m] = make_cplx(nr, ni);
                    if (DO_FUSED) {{
                        const double xr = (double)x_b_self[m].x;
                        const double xi = (double)x_b_self[m].y;
                        local_n2 += xr * xr + xi * xi;
                        local_dot += (double)nr * xr + (double)ni * xi;
                    }}
                }} else {{
                    y[base_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
                }}
            }}
        }}

        // ---- sub = 1, 2, 3: X_x, X_y, X_z rows ----
        const int act_x_arr[3] = {{act_x0, act_x1, act_x2}};
        for (int ax = 0; ax < 3; ++ax) {{
            const long long x_off = base_off + (long long)(1 + ax) * (long long)LOCAL_DIM;
            if (!act_x_arr[ax]) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) y[x_off + (long long)m] = zero_c;
                continue;
            }}
            if (DO_VEL && ax != vel_axis) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) y[x_off + (long long)m] = zero_c;
                continue;
            }}

            Cplx x_self[LOCAL_DIM];
            if (!DO_VEL) {{
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) x_self[k] = x[x_off + (long long)k];
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    Real sr = (Real)0.0;
                    Real si = (Real)0.0;
                    const int rb = m * LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx h = onsite_x[rb + k];
                        const Cplx v = x_self[k];
                        sr += h.x * v.x - h.y * v.y;
                        si += h.x * v.y + h.y * v.x;
                    }}
                    acc_r[m] = sr;
                    acc_i[m] = si;
                }}
            }} else {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{ acc_r[m] = (Real)0.0; acc_i[m] = (Real)0.0; }}
            }}

            // -ax neighbor: B at same cell (d_idx=0)
            if (act_b) {{
                const Real* hop0 = hop_ac_tbl + ((ax * 2 + 0) * N_ORB * N_ORB);
                accum_x_from_b(acc_r, acc_i, x_b_self, hop0, eff[ax * 2 + 0]);
            }}
            // +ax neighbor: B at cell nb_p[ax] (d_idx=1)
            const long long cp_cell = nb_p[ax];
            if (cp_cell >= 0LL && read_site_bit(site_bits, cp_cell * 4LL)) {{
                const long long off_bp = cp_cell * cell_stride;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) x_nb[k] = x[off_bp + (long long)k];
                const Real* hop1 = hop_ac_tbl + ((ax * 2 + 1) * N_ORB * N_ORB);
                accum_x_from_b(acc_r, acc_i, x_nb, hop1, eff[ax * 2 + 1]);
            }}

            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                if (DO_CHEB) {{
                    const Cplx old_v = y[x_off + (long long)m];
                    const Real hr = acc_r[m] - b_shift * x_self[m].x;
                    const Real hi = acc_i[m] - b_shift * x_self[m].y;
                    const Real nr = two_over_a * hr - old_v.x;
                    const Real ni = two_over_a * hi - old_v.y;
                    y[x_off + (long long)m] = make_cplx(nr, ni);
                    if (DO_FUSED) {{
                        const double xr = (double)x_self[m].x;
                        const double xi = (double)x_self[m].y;
                        local_n2 += xr * xr + xi * xi;
                        local_dot += (double)nr * xr + (double)ni * xi;
                    }}
                }} else {{
                    y[x_off + (long long)m] = make_cplx(acc_r[m], acc_i[m]);
                }}
            }}
        }}
    }}

    if (DO_FUSED) {{
        block_reduce_add_pair_f64(local_n2, local_dot, norm2_dev, dot_dev);
    }}
}}

extern "C" {{

__global__ void pv_stencil_matvec(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ site_bits,
    const int* __restrict__ block_neighbors,
    const Cplx* __restrict__ onsite_b,
    const Cplx* __restrict__ onsite_x,
    const Real* __restrict__ hop_ac_tbl,
    const Cplx* __restrict__ eff_ac_tbl,
    const long long n_prim,
    const long long nx,
    const long long ny,
    const long long nz
) {{
    pv_stencil_core<false, false, false>(
        x, y, site_bits, block_neighbors, onsite_b, onsite_x, hop_ac_tbl, eff_ac_tbl,
        n_prim, nx, ny, nz, 0, (Real)0.0, (Real)0.0, nullptr, nullptr
    );
}}

__global__ void pv_stencil_cheb_step(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const unsigned char* __restrict__ site_bits,
    const int* __restrict__ block_neighbors,
    const Cplx* __restrict__ onsite_b,
    const Cplx* __restrict__ onsite_x,
    const Real* __restrict__ hop_ac_tbl,
    const Cplx* __restrict__ eff_ac_tbl,
    const long long n_prim,
    const long long nx,
    const long long ny,
    const long long nz,
    const Real two_over_a,
    const Real b_shift
) {{
    pv_stencil_core<true, false, false>(
        v_cur, v_old, site_bits, block_neighbors, onsite_b, onsite_x, hop_ac_tbl, eff_ac_tbl,
        n_prim, nx, ny, nz, 0, two_over_a, b_shift, nullptr, nullptr
    );
}}

__global__ void pv_stencil_cheb_step_fused(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const unsigned char* __restrict__ site_bits,
    const int* __restrict__ block_neighbors,
    const Cplx* __restrict__ onsite_b,
    const Cplx* __restrict__ onsite_x,
    const Real* __restrict__ hop_ac_tbl,
    const Cplx* __restrict__ eff_ac_tbl,
    const long long n_prim,
    const long long nx,
    const long long ny,
    const long long nz,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    pv_stencil_core<true, true, false>(
        v_cur, v_old, site_bits, block_neighbors, onsite_b, onsite_x, hop_ac_tbl, eff_ac_tbl,
        n_prim, nx, ny, nz, 0, two_over_a, b_shift, norm2_dev, dot_dev
    );
}}

__global__ void pv_stencil_matvec_batch(
    const Cplx* __restrict__ X,
    Cplx* __restrict__ Y,
    const unsigned char* __restrict__ site_bits,
    const int* __restrict__ block_neighbors,
    const Cplx* __restrict__ onsite_b,
    const Cplx* __restrict__ onsite_x,
    const Real* __restrict__ hop_ac_tbl,
    const Cplx* __restrict__ eff_ac_tbl,
    const long long n_prim,
    const long long nx,
    const long long ny,
    const long long nz,
    const long long n_batch
) {{
    const long long dim = n_prim * 4LL * (long long)LOCAL_DIM;
    for (long long b = 0; b < n_batch; ++b) {{
        pv_stencil_core<false, false, false>(
            X + b * dim, Y + b * dim, site_bits, block_neighbors,
            onsite_b, onsite_x, hop_ac_tbl, eff_ac_tbl,
            n_prim, nx, ny, nz, 0, (Real)0.0, (Real)0.0, nullptr, nullptr
        );
    }}
}}

__global__ void pv_stencil_cheb_step_batch(
    const Cplx* __restrict__ V_cur,
    Cplx* __restrict__ V_old,
    const unsigned char* __restrict__ site_bits,
    const int* __restrict__ block_neighbors,
    const Cplx* __restrict__ onsite_b,
    const Cplx* __restrict__ onsite_x,
    const Real* __restrict__ hop_ac_tbl,
    const Cplx* __restrict__ eff_ac_tbl,
    const long long n_prim,
    const long long nx,
    const long long ny,
    const long long nz,
    const long long n_batch,
    const Real two_over_a,
    const Real b_shift
) {{
    const long long dim = n_prim * 4LL * (long long)LOCAL_DIM;
    for (long long b = 0; b < n_batch; ++b) {{
        pv_stencil_core<true, false, false>(
            V_cur + b * dim, V_old + b * dim, site_bits, block_neighbors,
            onsite_b, onsite_x, hop_ac_tbl, eff_ac_tbl,
            n_prim, nx, ny, nz, 0, two_over_a, b_shift, nullptr, nullptr
        );
    }}
}}

__global__ void pv_stencil_velocity(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const unsigned char* __restrict__ site_bits,
    const int* __restrict__ block_neighbors,
    const Cplx* __restrict__ onsite_b,
    const Cplx* __restrict__ onsite_x,
    const Real* __restrict__ hop_ac_tbl,
    const Cplx* __restrict__ eff_vel_tbl,
    const long long n_prim,
    const long long nx,
    const long long ny,
    const long long nz,
    const int vel_axis
) {{
    pv_stencil_core<false, false, true>(
        x, y, site_bits, block_neighbors, onsite_b, onsite_x, hop_ac_tbl, eff_vel_tbl,
        n_prim, nx, ny, nz, vel_axis, (Real)0.0, (Real)0.0, nullptr, nullptr
    );
}}

__global__ void pv_stencil_zero_vacuum(
    Cplx* __restrict__ vec,
    const unsigned char* __restrict__ site_bits,
    const long long n_prim,
    const long long n_batch
) {{
    const long long n_sites = n_prim * 4LL;
    const long long dim = n_sites * (long long)LOCAL_DIM;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);
    for (long long s_idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         s_idx < n_sites;
         s_idx += stride) {{
        if (!read_site_bit(site_bits, s_idx)) {{
            const long long off = s_idx * (long long)LOCAL_DIM;
            for (long long b = 0; b < n_batch; ++b) {{
                Cplx* dst = vec + b * dim + off;
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) dst[m] = zero_c;
            }}
        }}
    }}
}}

}} // extern "C"
"""


def build_perovskite_cuda_kernel_source(
    dtype: Any = np.complex64,
    *,
    n_orb: int = 10,
    n_spin: int = 2,
    use_mask: bool = True,
    use_block_sparse: bool = False,
    block_size: int = 4,
) -> str:
    """Generate 64-bit-indexed CUDA C++ RawKernel source for ``MatrixFreePerovskiteStencil``."""
    dt = _resolve_complex_dtype(dtype)
    if dt == np.dtype(np.complex64):
        real_t, cplx_t, make_cplx = "float", "float2", "make_float2"
    else:
        real_t, cplx_t, make_cplx = "double", "double2", "make_double2"
    bs = max(1, int(block_size))
    return _CUDA_PEROVSKITE_KERNEL_TEMPLATE.format(
        n_orb=int(n_orb),
        n_spin=int(n_spin),
        use_mask=1 if use_mask else 0,
        use_block_sparse=1 if use_block_sparse else 0,
        block_size=bs,
        real_t=real_t,
        cplx_t=cplx_t,
        make_cplx=make_cplx,
    )


# ---------------------------------------------------------------------------
# Block-sparse packing helper (O(B * ny * nz) peak host RAM!)
# ---------------------------------------------------------------------------

def _build_block_sparse_tables(
    grid_shape: Tuple[int, int, int],
    block_size: int,
    *,
    site_bits: Optional[np.ndarray] = None,
    mask_obj: Optional[PerovskiteMaskResult] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Pack active ``BX3`` sites into compact ``B x B x B`` occupied macro-blocks with O(1) RAM.

    Returns ``(block_table, block_coords, block_neighbors, site_bits_blk, n_b, n_x, n_a_enc)``.
    """
    nx, ny, nz = grid_shape
    bs = int(block_size)
    if bs < 1 or (nx % bs != 0) or (ny % bs != 0) or (nz % bs != 0):
        raise ValueError(f"block_size={bs} must be >= 1 and evenly divide grid_shape={grid_shape}.")
    nbx, nby, nbz = nx // bs, ny // bs, nz // bs
    block_table = np.full((nbx, nby, nbz), -1, dtype=np.int32)
    coords_chunks: List[np.ndarray] = []
    bits_chunks: List[np.ndarray] = []
    occ_cur = 0

    n_b_total = 0
    n_x_total = 0
    n_a_enc = 0

    def _get_slab(xs: int, xe: int) -> np.ndarray:
        if mask_obj is not None:
            return mask_obj.site_mask_slice(xs, xe)
        if site_bits is None:
            return np.ones((xe - xs, ny, nz, 4), dtype=bool)
        sites_per_x = ny * nz * 4
        bit_s = xs * sites_per_x
        bit_e = xe * sites_per_x
        byte_s = bit_s >> 3
        byte_e = (bit_e + 7) >> 3
        off = bit_s - (byte_s << 3)
        unp = np.unpackbits(site_bits[byte_s:byte_e], bitorder="little")
        return unp[off : off + (bit_e - bit_s)].astype(bool, copy=False).reshape(xe - xs, ny, nz, 4)

    b_first = _get_slab(0, 1)[0, :, :, 0]
    bs3_sites = 4 * bs * bs * bs
    byte_aligned_block = (bs3_sites & 7) == 0

    for bx in range(nbx):
        xs = bx * bs
        xe = xs + bs
        slab = _get_slab(xs, xe)  # (bs, ny, nz, 4)
        b_cur = slab[..., 0]
        b_next = b_first[None, :, :] if xe == nx else _get_slab(xe, xe + 1)[..., 0]
        b_xp = np.concatenate([b_cur[1:], b_next], axis=0) if bs > 1 else b_next
        b_yp = np.roll(b_cur, shift=-1, axis=1)
        c_xy = b_cur & b_yp
        c_xy_xp = b_xp & np.roll(b_xp, shift=-1, axis=1)
        c_8 = c_xy & np.roll(c_xy, shift=-1, axis=2) & c_xy_xp & np.roll(c_xy_xp, shift=-1, axis=2)
        n_a_enc += int(np.count_nonzero(c_8))
        n_b_total += int(np.count_nonzero(b_cur))
        n_x_total += int(np.count_nonzero(slab[..., 1:]))

        # Reshape into (nby, nbz, bs, bs, bs, 4) to identify non-empty blocks
        blk_view = slab.reshape(bs, nby, bs, nbz, bs, 4).transpose(1, 3, 0, 2, 4, 5)
        occ_2d = np.any(blk_view, axis=(2, 3, 4, 5))
        ys, zs = np.nonzero(occ_2d)
        n_new = int(len(ys))
        if n_new == 0:
            continue
        block_table[bx, ys, zs] = np.arange(occ_cur, occ_cur + n_new, dtype=np.int32)
        occ_cur += n_new
        coords_chunks.append(
            np.column_stack(
                [
                    np.full(n_new, bx, dtype=np.int32),
                    ys.astype(np.int32, copy=False),
                    zs.astype(np.int32, copy=False),
                ]
            )
        )
        occ_bits = np.ascontiguousarray(blk_view[ys, zs], dtype=bool)
        if byte_aligned_block:
            bits_chunks.append(np.packbits(occ_bits.reshape(n_new, bs3_sites), axis=1, bitorder="little").ravel())
        else:
            bits_chunks.append(occ_bits.ravel())

    if occ_cur == 0:
        raise ValueError("Cannot construct block-sparse perovskite stencil from an all-vacuum mask.")

    block_coords = np.ascontiguousarray(np.vstack(coords_chunks), dtype=np.int32)
    n_occ = occ_cur

    # Precompute 6 face neighbors for every occupied block: 0=-x, 1=+x, 2=-y, 3=+y, 4=-z, 5=+z
    block_neighbors = np.empty((n_occ, 6), dtype=np.int32)
    bx_a = block_coords[:, 0]
    by_a = block_coords[:, 1]
    bz_a = block_coords[:, 2]
    block_neighbors[:, 0] = block_table[(bx_a - 1) % nbx, by_a, bz_a]
    block_neighbors[:, 1] = block_table[(bx_a + 1) % nbx, by_a, bz_a]
    block_neighbors[:, 2] = block_table[bx_a, (by_a - 1) % nby, bz_a]
    block_neighbors[:, 3] = block_table[bx_a, (by_a + 1) % nby, bz_a]
    block_neighbors[:, 4] = block_table[bx_a, by_a, (bz_a - 1) % nbz]
    block_neighbors[:, 5] = block_table[bx_a, by_a, (bz_a + 1) % nbz]

    if byte_aligned_block:
        site_bits_blk = np.ascontiguousarray(np.concatenate(bits_chunks), dtype=np.uint8)
    else:
        site_bits_blk = np.ascontiguousarray(
            np.packbits(np.concatenate(bits_chunks), bitorder="little"), dtype=np.uint8
        )

    return block_table, block_coords, block_neighbors, site_bits_blk, n_b_total, n_x_total, n_a_enc


# ---------------------------------------------------------------------------
# MatrixFreePerovskiteStencil
# ---------------------------------------------------------------------------

class MatrixFreePerovskiteStencil:
    """Zero-CSR, 1-bit masked & native ``B=4`` block-sparse 3D cubic ``Pm-3m`` perovskite stencil.

    Satisfies ``MatrixFreeStencilProtocol`` for KPM DOS/LDOS, Lanczos bounds,
    ChebFD eigenpairs, and Kubo-Greenwood optical conductivity across both CPU
    and CuPy CUDA backends.
    """

    def __init__(
        self,
        repeat: int | Sequence[int],
        params: Union[PerovskiteSKParams, str] = CSPBBR3_NESTOKLON_2023_SP3D5S_STAR,
        *,
        site_bits: Optional[np.ndarray] = None,
        active_mask: Optional[np.ndarray] = None,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        a_ref_A: Optional[float] = None,
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        block_size: Optional[int] = None,
        morphology: str = "perovskite_pm3m",
        n_spectator_a_sites: Optional[int] = None,
        _mask_obj: Optional[PerovskiteMaskResult] = None,
    ) -> None:
        if type(spin) is not bool:
            raise ValueError("spin must be a bool.")
        eff_soc = spin if atomic_soc is None else atomic_soc
        if type(eff_soc) is not bool:
            raise ValueError("atomic_soc must be a bool or None.")
        if eff_soc and not spin:
            raise ValueError("atomic_soc=True requires spin=True.")

        card = _resolve_perovskite_params(params)
        rep_arr = _normalize_repeat(repeat)
        nx, ny, nz = int(rep_arr[0]), int(rep_arr[1]), int(rep_arr[2])
        if min(nx, ny, nz) < 1:
            raise ValueError(f"repeat entries must be >= 1, got {(nx, ny, nz)}.")

        self.params: PerovskiteSKParams = card
        self.orbitals: Tuple[str, ...] = tuple(normalize_orbital(o) for o in card.orbitals)
        self.n_orb: int = len(self.orbitals)
        self.spin: int = 2 if spin else 1
        self.atomic_soc: bool = bool(eff_soc)
        self.local_dim: int = self.n_orb * self.spin
        self.repeat: Tuple[int, int, int] = (nx, ny, nz)
        self.grid_shape: Tuple[int, int, int] = (nx, ny, nz)
        self.morphology: str = str(morphology)
        self.a_ref_A: float = float(card.a0_A) if a_ref_A is None else float(a_ref_A)
        if not (math.isfinite(self.a_ref_A) and self.a_ref_A > 0.0):
            raise ValueError(f"a_ref_A must be finite and positive, got {self.a_ref_A!r}.")

        self._box_n_cells: int = nx * ny * nz
        self._box_equivalent_bx3_atoms: int = 4 * self._box_n_cells
        self._box_equivalent_abx3_atoms: int = 5 * self._box_n_cells

        # Normalize optional dense active_mask -> packed 1-bit site_bits
        if active_mask is not None and site_bits is not None:
            raise ValueError("Provide either site_bits or active_mask, not both.")
        if active_mask is not None:
            am = np.asarray(active_mask, dtype=bool)
            if am.shape == (nx, ny, nz):
                am = np.broadcast_to(am[..., None], (nx, ny, nz, 4)).copy()
            elif am.shape != (nx, ny, nz, 4):
                raise ValueError(
                    f"active_mask must have shape {(nx, ny, nz, 4)} or {(nx, ny, nz)}, got {am.shape}."
                )
            site_bits = np.ascontiguousarray(np.packbits(am.ravel(), bitorder="little"), dtype=np.uint8)
        elif site_bits is not None:
            expected_bytes = (self._box_equivalent_bx3_atoms + 7) // 8
            site_bits = np.ascontiguousarray(site_bits, dtype=np.uint8).ravel()
            if len(site_bits) != expected_bytes:
                raise ValueError(
                    f"site_bits length must be {expected_bytes} for grid {self.grid_shape}, got {len(site_bits)}."
                )

        # Configure dense vs B x B x B block-sparse storage
        self.block_size: Optional[int] = None if block_size is None else int(block_size)
        self.is_block_sparse: bool = self.block_size is not None

        if self.is_block_sparse:
            assert self.block_size is not None
            bt, bc, bn, sb_blk, n_b, n_x, n_a_enc = _build_block_sparse_tables(
                self.grid_shape,
                self.block_size,
                site_bits=site_bits,
                mask_obj=_mask_obj,
            )
            self.block_table: Optional[np.ndarray] = bt
            self.block_coords: Optional[np.ndarray] = bc
            self.block_neighbors: Optional[np.ndarray] = bn
            self.block_grid_shape: Tuple[int, int, int] = bt.shape  # type: ignore[assignment]
            self.n_total_blocks: int = int(bt.size)
            self.n_occ_blocks: int = int(len(bc))
            self.n_void_blocks: int = self.n_total_blocks - self.n_occ_blocks
            self.site_bits: Optional[np.ndarray] = sb_blk
            self.n_prim: int = self.n_occ_blocks * (self.block_size ** 3)
            self.n_atoms: int = 4 * self.n_prim
            self._n_active_B: int = n_b
            self._n_active_X: int = n_x
            self._n_active_bx3_atoms: int = n_b + n_x
            self._has_vacuum: bool = self._n_active_bx3_atoms < self.n_atoms
            self._n_spectator_a_sites: int = (
                int(n_spectator_a_sites)
                if n_spectator_a_sites is not None
                else (_mask_obj.n_spectator_a_sites if _mask_obj is not None else n_a_enc)
            )
        else:
            self.block_table = None
            self.block_coords = None
            self.block_neighbors = None
            self.block_grid_shape = (nx, ny, nz)
            self.n_total_blocks = self._box_n_cells
            self.n_occ_blocks = self._box_n_cells
            self.n_void_blocks = 0
            self.n_prim = self._box_n_cells
            self.n_atoms = 4 * self.n_prim

            if _mask_obj is not None:
                self.site_bits = _mask_obj.site_bits
                self._n_active_B = _mask_obj.n_active_B
                self._n_active_X = _mask_obj.n_active_X
                self._n_active_bx3_atoms = _mask_obj.n_active_bx3_atoms
                self._n_spectator_a_sites = (
                    int(n_spectator_a_sites)
                    if n_spectator_a_sites is not None
                    else _mask_obj.n_spectator_a_sites
                )
                self._has_vacuum = self._n_active_bx3_atoms < self.n_atoms
            elif site_bits is None:
                self.site_bits = None
                self._n_active_B = self._box_n_cells
                self._n_active_X = 3 * self._box_n_cells
                self._n_active_bx3_atoms = self._box_equivalent_bx3_atoms
                self._n_spectator_a_sites = (
                    int(n_spectator_a_sites) if n_spectator_a_sites is not None else self._box_n_cells
                )
                self._has_vacuum = False
            else:
                self.site_bits = site_bits
                full_b = np.unpackbits(site_bits, bitorder="little")[: self.n_atoms].astype(bool).reshape(nx, ny, nz, 4)
                self._n_active_B = int(np.count_nonzero(full_b[..., 0]))
                self._n_active_X = int(np.count_nonzero(full_b[..., 1:]))
                self._n_active_bx3_atoms = self._n_active_B + self._n_active_X
                self._has_vacuum = self._n_active_bx3_atoms < self.n_atoms
                if n_spectator_a_sites is not None:
                    self._n_spectator_a_sites = int(n_spectator_a_sites)
                else:
                    self._n_spectator_a_sites = _count_enclosed_a_sites_from_b_mask(full_b[..., 0])

        self.dimension: int = self.n_atoms * self.local_dim

        # Onsite + atomic SOC blocks (local_dim, local_dim) complex128
        self.onsite_b: np.ndarray = np.ascontiguousarray(
            atomic_onsite_soc_block(
                card.onsite[card.cation],
                card.soc_shell_map(card.cation),
                self.orbitals,
                spin=spin,
                atomic_soc=self.atomic_soc,
                element_label=card.cation,
            ),
            dtype=np.complex128,
        )
        self.onsite_x: np.ndarray = np.ascontiguousarray(
            atomic_onsite_soc_block(
                card.onsite[card.anion],
                card.soc_shell_map(card.anion),
                self.orbitals,
                spin=spin,
                atomic_soc=self.atomic_soc,
                element_label=card.anion,
            ),
            dtype=np.complex128,
        )

        # Directed anion -> cation SK hopping blocks: hop_ac[axis, d_idx] (3, 2, n_orb, n_orb)
        # d_idx = 0: sgn = -1 (-e_axis); d_idx = 1: sgn = +1 (+e_axis)
        hop_ac = np.empty((3, 2, self.n_orb, self.n_orb), dtype=np.float64)
        for ax in range(3):
            hop_ac[ax, 0] = _sk_block_ac(self.orbitals, card.sk_ac, -PV_AXES[ax])
            hop_ac[ax, 1] = _sk_block_ac(self.orbitals, card.sk_ac, +PV_AXES[ax])
        self.hop_ac: np.ndarray = np.ascontiguousarray(hop_ac, dtype=np.float64)

        spin_eye = np.eye(self.spin, dtype=np.float64)
        self._hop_ac_spin: np.ndarray = np.ascontiguousarray(
            np.stack(
                [
                    np.stack([np.kron(self.hop_ac[ax, d], spin_eye) for d in range(2)], axis=0)
                    for ax in range(3)
                ],
                axis=0,
            ),
            dtype=np.float64,
        )
        self._hop_ac_spin_T: np.ndarray = np.ascontiguousarray(
            self._hop_ac_spin.transpose(0, 1, 3, 2), dtype=np.float64
        )

        # Lazy GPU state
        self._on_gpu: bool = False
        self._gpu_site_bits: Any = None
        self._gpu_block_neighbors: Any = None
        self._gpu_tables: Dict[str, Dict[str, Any]] = {}
        self._gpu_kernels: Dict[str, Dict[str, Any]] = {}

        # k-point Bloch phases (3, 2) complex128: [axis, d_idx=0(-)/1(+)]
        self.k_frac: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._is_gamma: bool = True
        self.bond_phases: np.ndarray = np.ones((3, 2), dtype=np.complex128)
        self.set_k_frac(k_frac)

    # -----------------------------------------------------------------------
    # Factory Constructors
    # -----------------------------------------------------------------------

    @classmethod
    def from_bulk(
        cls,
        repeat: int | Sequence[int] = 2,
        params: Union[PerovskiteSKParams, str] = CSPBBR3_NESTOKLON_2023_SP3D5S_STAR,
        *,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        block_size: Optional[int] = None,
    ) -> "MatrixFreePerovskiteStencil":
        """Construct a periodic bulk cubic ``Pm-3m`` perovskite stencil."""
        return cls(
            repeat,
            params,
            k_frac=k_frac,
            spin=spin,
            atomic_soc=atomic_soc,
            block_size=block_size,
            morphology="bulk_perovskite",
        )

    @classmethod
    def from_nanocube(
        cls,
        n_uc_cube: int | Sequence[int],
        params: Union[PerovskiteSKParams, str] = CSPBBR3_NESTOKLON_2023_SP3D5S_STAR,
        *,
        pad_cells: int = 1,
        termination: str = "pb_terminated",
        block_size: Optional[int] = None,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
    ) -> "MatrixFreePerovskiteStencil":
        """Construct a finite ``{100}``-faceted perovskite nanocube stencil in vacuum.

        Matches Nestoklon (2021, 2023) ``pb_terminated`` nanocubes (e.g. ``n_uc_cube=3``
        for ``CsPbBr3`` gives ``81`` active ``BX3`` sites and exact ``Eg = 4.0885 eV``),
        as well as ``x_terminated`` and ``bx3_stoichiometric`` terminations.
        """
        card = _resolve_perovskite_params(params)
        mask = build_perovskite_nanocube_mask(
            n_uc_cube,
            pad_cells=pad_cells,
            termination=termination,
            a_ref_A=card.a0_A,
            block_size=block_size,
        )
        return cls(
            mask.repeat,
            card,
            k_frac=k_frac,
            a_ref_A=card.a0_A,
            spin=spin,
            atomic_soc=atomic_soc,
            block_size=block_size,
            morphology=f"perovskite_nanocube_{mask.termination}",
            n_spectator_a_sites=mask.n_spectator_a_sites,
            _mask_obj=mask,
        )

    @classmethod
    def from_superlattice_mask(
        cls,
        mask: Union[PerovskiteMaskResult, np.ndarray],
        params: Union[PerovskiteSKParams, str] = CSPBBR3_NESTOKLON_2023_SP3D5S_STAR,
        *,
        block_size: Optional[int] = 4,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
    ) -> "MatrixFreePerovskiteStencil":
        """Construct a perovskite nanocube/superlattice stencil from a mask (default ``block_size=4``)."""
        card = _resolve_perovskite_params(params)
        if isinstance(mask, PerovskiteMaskResult):
            return cls(
                mask.repeat,
                card,
                k_frac=k_frac,
                a_ref_A=mask.a_ref_A,
                spin=spin,
                atomic_soc=atomic_soc,
                block_size=block_size,
                morphology=mask.geometry_kind,
                n_spectator_a_sites=mask.n_spectator_a_sites,
                _mask_obj=mask,
            )
        arr = np.asarray(mask, dtype=bool)
        if arr.ndim == 4 and arr.shape[3] == 4:
            rep = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
        elif arr.ndim == 3:
            rep = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
        else:
            raise ValueError(
                f"mask must be a PerovskiteMaskResult or bool array of shape (nx,ny,nz,4)/(nx,ny,nz), got {arr.shape}."
            )
        return cls(
            rep,
            card,
            active_mask=arr,
            k_frac=k_frac,
            a_ref_A=card.a0_A,
            spin=spin,
            atomic_soc=atomic_soc,
            block_size=block_size,
            morphology="perovskite_superlattice",
        )

    # -----------------------------------------------------------------------
    # Bloch k-point management
    # -----------------------------------------------------------------------

    def _compute_bond_phases(self, k_frac: Sequence[float]) -> Tuple[Tuple[float, float, float], bool, np.ndarray]:
        k = np.asarray(k_frac, dtype=np.float64)
        if k.shape != (3,) or not np.isfinite(k).all():
            raise ValueError("k_frac must be a finite 3-vector.")
        k = np.remainder(k, 1.0)
        k_t = (float(k[0]), float(k[1]), float(k[2]))
        is_gamma = bool(np.all(np.abs(k) < 1e-15))
        phases = np.ones((3, 2), dtype=np.complex128)
        if not is_gamma:
            for ax in range(3):
                ang = math.pi * k[ax] / float(self.repeat[ax])
                p_neg = complex(math.cos(ang), -math.sin(ang))
                p_pos = complex(math.cos(ang), +math.sin(ang))
                if abs(p_neg.imag) < 1e-15:
                    p_neg = complex(round(p_neg.real) if abs(abs(p_neg.real) - 1.0) < 1e-15 else p_neg.real, 0.0)
                    p_pos = complex(p_neg.real, 0.0)
                elif abs(p_neg.real) < 1e-15:
                    p_neg = complex(0.0, round(p_neg.imag) if abs(abs(p_neg.imag) - 1.0) < 1e-15 else p_neg.imag)
                    p_pos = complex(0.0, -p_neg.imag)
                phases[ax, 0] = p_neg
                phases[ax, 1] = p_pos
        return k_t, is_gamma, np.ascontiguousarray(phases, dtype=np.complex128)

    def set_k_frac(self, k_frac: Sequence[float]) -> None:
        """Update supercell fractional Bloch wavevector ``k_frac`` and ``±a0/2`` bond phases."""
        k_t, is_gamma, phases = self._compute_bond_phases(k_frac)
        self.k_frac = k_t
        self._is_gamma = is_gamma
        self.bond_phases = phases
        if self._on_gpu and self._gpu_tables:
            cp = _import_cupy()
            for key, tbl in self._gpu_tables.items():
                cdt = cp.complex64 if key == "c64" else cp.complex128
                tbl["eff_ac"] = cp.asarray(self.bond_phases.ravel(), dtype=cdt)

    # -----------------------------------------------------------------------
    # Transparent Atom Accounting & Protocol Properties
    # -----------------------------------------------------------------------

    @property
    def has_vacuum(self) -> bool:
        return self._has_vacuum

    @property
    def xbar_actual(self) -> float:
        return 0.0

    @property
    def n_active_B(self) -> int:
        return self._n_active_B

    @property
    def n_active_X(self) -> int:
        return self._n_active_X

    @property
    def n_active_bx3_atoms(self) -> int:
        """Exact number of electronically active ``BX3`` sites in the Hamiltonian."""
        return self._n_active_bx3_atoms

    @property
    def n_active_atoms(self) -> int:
        """Alias for :attr:`n_active_bx3_atoms` matching ``MatrixFreeRocksaltStencil``."""
        return self._n_active_bx3_atoms

    @property
    def n_spectator_a_sites(self) -> int:
        """Number of spectator ``A``-site cations (e.g. ``Cs``)."""
        return self._n_spectator_a_sites

    @property
    def n_total_abx3_atoms(self) -> int:
        """Total physical ``ABX3`` atom count including spectator ``A``-sites."""
        return self._n_active_bx3_atoms + self._n_spectator_a_sites

    @property
    def box_equivalent_bx3_atoms(self) -> int:
        """Full simulation box ``BX3`` site capacity (``4 * nx * ny * nz``)."""
        return self._box_equivalent_bx3_atoms

    @property
    def box_equivalent_abx3_atoms(self) -> int:
        """Full simulation box ``ABX3`` atom capacity (``5 * nx * ny * nz``)."""
        return self._box_equivalent_abx3_atoms

    @property
    def n_active_dofs(self) -> int:
        """Active spin-orbital degrees of freedom (``local_dim * n_active_bx3_atoms``)."""
        return self.local_dim * self._n_active_bx3_atoms

    @property
    def n_occ_stoichiometric(self) -> int:
        """Exact formal valence electron count ``2 * n_active_B + 8 * n_active_X`` (26/bulk cell)."""
        return 2 * self._n_active_B + 8 * self._n_active_X

    @property
    def void_block_fraction(self) -> float:
        return float(self.n_void_blocks) / float(max(1, self.n_total_blocks))

    @property
    def cell_volume_A3(self) -> float:
        return float(self._box_n_cells) * (self.a_ref_A ** 3)

    @property
    def mask_nbytes(self) -> int:
        total = 0 if self.site_bits is None else int(self.site_bits.nbytes)
        if self.block_table is not None:
            total += int(self.block_table.nbytes)
        if self.block_coords is not None:
            total += int(self.block_coords.nbytes)
        if self.block_neighbors is not None:
            total += int(self.block_neighbors.nbytes)
        return total

    @property
    def is_on_gpu(self) -> bool:
        return self._on_gpu

    def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
        itemsize = int(_resolve_complex_dtype(dtype).itemsize)
        return int(2 * self.dimension * itemsize + self.mask_nbytes)

    def memory_report(self, dtype: Any = np.complex64) -> Dict[str, Any]:
        """Return exact memory & atom-accounting summary for 2-vector KPM / 4-vector Kubo."""
        itemsize = int(_resolve_complex_dtype(dtype).itemsize)
        vec_bytes = self.dimension * itemsize
        return {
            "grid_shape": self.grid_shape,
            "is_block_sparse": self.is_block_sparse,
            "block_size": self.block_size,
            "n_occ_blocks": self.n_occ_blocks,
            "n_total_blocks": self.n_total_blocks,
            "void_block_fraction": self.void_block_fraction,
            "box_equivalent_abx3_atoms": self.box_equivalent_abx3_atoms,
            "box_equivalent_bx3_atoms": self.box_equivalent_bx3_atoms,
            "n_active_bx3_atoms": self.n_active_bx3_atoms,
            "n_total_abx3_atoms": self.n_total_abx3_atoms,
            "n_active_dofs": self.n_active_dofs,
            "dimension": self.dimension,
            "single_vector_gib": vec_bytes / (1024.0 ** 3),
            "two_vector_kpm_gib": (2 * vec_bytes + self.mask_nbytes) / (1024.0 ** 3),
            "mask_mib": self.mask_nbytes / (1024.0 ** 2),
        }

    # -----------------------------------------------------------------------
    # Active-site masks, region packing, and vacuum zeroing
    # -----------------------------------------------------------------------

    def _state_grid_shape(self) -> Tuple[int, ...]:
        if self.is_block_sparse:
            assert self.block_size is not None
            bs = self.block_size
            return (self.n_occ_blocks, bs, bs, bs, 4, self.local_dim)
        return (*self.grid_shape, 4, self.local_dim)

    def active_atom_mask_cpu(self) -> np.ndarray:
        """Return boolean active-site mask matching the stencil state-vector atom ordering."""
        atom_shape = self._state_grid_shape()[:-1]
        if self.site_bits is None:
            return np.ones(atom_shape, dtype=bool)
        return (
            np.unpackbits(self.site_bits, bitorder="little")[: self.n_atoms]
            .astype(bool, copy=False)
            .reshape(atom_shape)
        )

    def pack_region_mask(self, full_mask: np.ndarray) -> np.ndarray:
        """Convert a full ``(nx, ny, nz, 4)`` boolean mask to stencil layout (dense or block-sparse)."""
        arr = np.asarray(full_mask, dtype=bool)
        if arr.shape != (*self.grid_shape, 4):
            raise ValueError(f"Expected full_mask shape {(*self.grid_shape, 4)}, got {arr.shape}.")
        if not self.is_block_sparse:
            return arr.copy()
        assert self.block_size is not None and self.block_coords is not None
        bs = self.block_size
        out = np.empty((self.n_occ_blocks, bs, bs, bs, 4), dtype=bool)
        for occ_id, (bx, by, bz) in enumerate(self.block_coords):
            out[occ_id] = arr[bx * bs : (bx + 1) * bs, by * bs : (by + 1) * bs, bz * bs : (bz + 1) * bs]
        return out

    def pack_state_to_block_sparse(self, vec_dense: np.ndarray) -> np.ndarray:
        """Pack a dense ``(nx, ny, nz, 4, local_dim)`` vector into compact block-sparse layout."""
        if not self.is_block_sparse:
            return np.asarray(vec_dense).reshape(self.dimension)
        assert self.block_size is not None and self.block_coords is not None
        bs = self.block_size
        vd = np.asarray(vec_dense).reshape(*self.grid_shape, 4, self.local_dim)
        out = np.empty((self.n_occ_blocks, bs, bs, bs, 4, self.local_dim), dtype=vd.dtype)
        for occ_id, (bx, by, bz) in enumerate(self.block_coords):
            out[occ_id] = vd[bx * bs : (bx + 1) * bs, by * bs : (by + 1) * bs, bz * bs : (bz + 1) * bs]
        return out.reshape(self.dimension)

    def unpack_state_from_block_sparse(self, vec_bs: np.ndarray) -> np.ndarray:
        """Unpack a compact block-sparse state vector into full ``(nx, ny, nz, 4, local_dim)`` grid."""
        if not self.is_block_sparse:
            return np.asarray(vec_bs).reshape(*self.grid_shape, 4, self.local_dim)
        assert self.block_size is not None and self.block_coords is not None
        bs = self.block_size
        vb = np.asarray(vec_bs).reshape(self.n_occ_blocks, bs, bs, bs, 4, self.local_dim)
        out = np.zeros((*self.grid_shape, 4, self.local_dim), dtype=vb.dtype)
        for occ_id, (bx, by, bz) in enumerate(self.block_coords):
            out[bx * bs : (bx + 1) * bs, by * bs : (by + 1) * bs, bz * bs : (bz + 1) * bs] = vb[occ_id]
        return out

    def surface_atom_mask_cpu(self) -> np.ndarray:
        """Return boolean mask of under-coordinated surface sites (``B`` with <6 ``X`` or ``X`` with <2 ``B``)."""
        act = self.active_atom_mask_cpu()
        if not self._has_vacuum and not self.is_block_sparse:
            return np.zeros_like(act, dtype=bool)
        if not self.is_block_sparse:
            b = act[..., 0]
            x0, x1, x2 = act[..., 1], act[..., 2], act[..., 3]
            b_full = (
                x0 & np.roll(x0, +1, axis=0)
                & x1 & np.roll(x1, +1, axis=1)
                & x2 & np.roll(x2, +1, axis=2)
            )
            surf = np.zeros_like(act, dtype=bool)
            surf[..., 0] = b & (~b_full)
            surf[..., 1] = x0 & (~(b & np.roll(b, -1, axis=0)))
            surf[..., 2] = x1 & (~(b & np.roll(b, -1, axis=1)))
            surf[..., 3] = x2 & (~(b & np.roll(b, -1, axis=2)))
            return surf
        # Block-sparse neighbor check
        b = act[..., 0]
        x0, x1, x2 = act[..., 1], act[..., 2], act[..., 3]
        x0_m = self._gather_bs_bool_face(x0, axis=0, direction=-1)
        x1_m = self._gather_bs_bool_face(x1, axis=1, direction=-1)
        x2_m = self._gather_bs_bool_face(x2, axis=2, direction=-1)
        b_p0 = self._gather_bs_bool_face(b, axis=0, direction=+1)
        b_p1 = self._gather_bs_bool_face(b, axis=1, direction=+1)
        b_p2 = self._gather_bs_bool_face(b, axis=2, direction=+1)
        surf = np.zeros_like(act, dtype=bool)
        surf[..., 0] = b & (~(x0 & x0_m & x1 & x1_m & x2 & x2_m))
        surf[..., 1] = x0 & (~(b & b_p0))
        surf[..., 2] = x1 & (~(b & b_p1))
        surf[..., 3] = x2 & (~(b & b_p2))
        return surf

    def core_atom_mask_cpu(self) -> np.ndarray:
        """Return boolean mask of fully-coordinated interior active ``BX3`` sites."""
        return self.active_atom_mask_cpu() & (~self.surface_atom_mask_cpu())

    def zero_vacuum_inplace(self, vec: Any, backend: str = "auto") -> None:
        if not self._has_vacuum:
            return
        bk = str(backend).strip().lower()
        is_numpy = isinstance(vec, np.ndarray)
        use_gpu = (not is_numpy) if bk == "auto" else (bk == "gpu")
        if bk not in ("auto", "cpu", "gpu"):
            raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpu', or 'gpu'.")

        grid_full = self._state_grid_shape()
        if vec.shape in ((self.dimension,), grid_full):
            n_batch = 1
        elif vec.ndim == 2 and vec.shape[1] == self.dimension:
            n_batch = int(vec.shape[0])
        elif vec.ndim == len(grid_full) + 1 and vec.shape[1:] == grid_full:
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
            grid, block = self._gpu_launch_dims(self.n_atoms)
            kernels["zero_vacuum"](
                grid,
                block,
                (vec, self._gpu_site_bits, np.int64(self.n_prim), np.int64(n_batch)),
            )
            return

        vac = ~self.active_atom_mask_cpu().ravel()
        if np.any(vac):
            vec.reshape(n_batch, self.n_atoms, self.local_dim)[:, vac, :] = 0

    def cuda_kernel_source(self, dtype: Any = np.complex64) -> str:
        return build_perovskite_cuda_kernel_source(
            dtype,
            n_orb=self.n_orb,
            n_spin=self.spin,
            use_mask=(self.site_bits is not None),
            use_block_sparse=self.is_block_sparse,
            block_size=1 if self.block_size is None else self.block_size,
        )

    # -----------------------------------------------------------------------
    # Rigorous O(1) Gershgorin & Block-Gershgorin Spectral Bounds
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

        # B site row (sum over up to 6 nearest X neighbors: T_ac^T)
        if self._n_active_B > 0:
            b_l1 = np.zeros(self.n_orb, dtype=np.float64)
            b_spec = 0.0
            for ax in range(3):
                for d in range(2):
                    T_T = self.hop_ac[ax, d].T
                    b_l1 += np.sum(np.abs(T_T), axis=1)
                    b_spec += float(np.linalg.norm(T_T, ord=2))
            _upd(self.onsite_b, b_l1, b_spec)

        # X_ax site row (sum over up to 2 nearest B neighbors: T_ac)
        if self._n_active_X > 0:
            for ax in range(3):
                x_l1 = np.sum(np.abs(self.hop_ac[ax, 0]), axis=1) + np.sum(np.abs(self.hop_ac[ax, 1]), axis=1)
                x_spec = float(np.linalg.norm(self.hop_ac[ax, 0], ord=2)) + float(
                    np.linalg.norm(self.hop_ac[ax, 1], ord=2)
                )
                _upd(self.onsite_x, x_l1, x_spec)

        if not math.isfinite(elem_lo):
            elem_lo, elem_hi, blk_lo, blk_hi = -1.0, 1.0, -1.0, 1.0

        e_lo_raw = max(elem_lo, blk_lo)
        e_hi_raw = min(elem_hi, blk_hi)
        center = 0.5 * (e_lo_raw + e_hi_raw)
        half_w = 0.5 * (e_hi_raw - e_lo_raw)
        half_padded = half_w * (1.0 + m_val) if half_w > 0.0 else max(m_val, 1e-6)
        return (float(center - half_padded), float(center + half_padded))

    def spectral_bounds_gershgorin(self, margin: float = 0.05) -> Tuple[float, float]:
        """Alias for :meth:`estimate_spectral_bounds`."""
        return self.estimate_spectral_bounds(margin=margin)

    # -----------------------------------------------------------------------
    # Vectorized NumPy CPU Backend (Dense + Block-Sparse, Batch, Velocity)
    # -----------------------------------------------------------------------

    def _gather_bs_bool_face(self, arr: np.ndarray, *, axis: int, direction: int) -> np.ndarray:
        """Gather neighbor boolean values shifted by ``direction`` (``-1`` or ``+1``) in block-sparse layout."""
        assert self.block_size is not None and self.block_neighbors is not None
        bs = self.block_size
        out = np.zeros_like(arr, dtype=bool)
        face = axis * 2 + (0 if direction < 0 else 1)
        nb_occ = self.block_neighbors[:, face]
        valid = nb_occ >= 0
        if direction < 0:
            if axis == 0:
                if bs > 1:
                    out[:, 1:, :, :] = arr[:, :-1, :, :]
                out[valid, 0, :, :] = arr[nb_occ[valid], bs - 1, :, :]
            elif axis == 1:
                if bs > 1:
                    out[:, :, 1:, :] = arr[:, :, :-1, :]
                out[valid, :, 0, :] = arr[nb_occ[valid], :, bs - 1, :]
            else:
                if bs > 1:
                    out[:, :, :, 1:] = arr[:, :, :, :-1]
                out[valid, :, :, 0] = arr[nb_occ[valid], :, :, bs - 1]
        else:
            if axis == 0:
                if bs > 1:
                    out[:, :-1, :, :] = arr[:, 1:, :, :]
                out[valid, bs - 1, :, :] = arr[nb_occ[valid], 0, :, :]
            elif axis == 1:
                if bs > 1:
                    out[:, :, :-1, :] = arr[:, :, 1:, :]
                out[valid, :, bs - 1, :] = arr[nb_occ[valid], :, 0, :]
            else:
                if bs > 1:
                    out[:, :, :, :-1] = arr[:, :, :, 1:]
                out[valid, :, :, bs - 1] = arr[nb_occ[valid], :, :, 0]
        return out

    def _gather_bs_state_face(self, arr: np.ndarray, *, axis: int, direction: int) -> np.ndarray:
        """Gather neighbor state vectors ``(B_batch, n_occ, BS, BS, BS, ldim)`` shifted by ``direction``."""
        assert self.block_size is not None and self.block_neighbors is not None
        bs = self.block_size
        out = np.zeros_like(arr)
        face = axis * 2 + (0 if direction < 0 else 1)
        nb_occ = self.block_neighbors[:, face]
        valid = nb_occ >= 0
        if direction < 0:
            if axis == 0:
                if bs > 1:
                    out[:, :, 1:, :, :, :] = arr[:, :, :-1, :, :, :]
                if np.any(valid):
                    out[:, valid, 0, :, :, :] = arr[:, nb_occ[valid], bs - 1, :, :, :]
            elif axis == 1:
                if bs > 1:
                    out[:, :, :, 1:, :, :] = arr[:, :, :, :-1, :, :]
                if np.any(valid):
                    out[:, valid, :, 0, :, :] = arr[:, nb_occ[valid], :, bs - 1, :, :]
            else:
                if bs > 1:
                    out[:, :, :, :, 1:, :] = arr[:, :, :, :, :-1, :]
                if np.any(valid):
                    out[:, valid, :, :, 0, :] = arr[:, nb_occ[valid], :, :, bs - 1, :]
        else:
            if axis == 0:
                if bs > 1:
                    out[:, :, :-1, :, :, :] = arr[:, :, 1:, :, :, :]
                if np.any(valid):
                    out[:, valid, bs - 1, :, :, :] = arr[:, nb_occ[valid], 0, :, :, :]
            elif axis == 1:
                if bs > 1:
                    out[:, :, :, :-1, :, :] = arr[:, :, :, 1:, :, :]
                if np.any(valid):
                    out[:, valid, :, bs - 1, :, :] = arr[:, nb_occ[valid], :, 0, :, :]
            else:
                if bs > 1:
                    out[:, :, :, :, :-1, :] = arr[:, :, :, :, 1:, :]
                if np.any(valid):
                    out[:, valid, :, :, bs - 1, :] = arr[:, nb_occ[valid], :, :, 0, :]
        return out

    def _resolve_cpu_view(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...], np.dtype]:
        arr = np.asarray(x)
        grid_full = self._state_grid_shape()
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
        grid_full = self._state_grid_shape()
        if arr.ndim == 2 and arr.shape[1] == self.dimension:
            orig_shape = arr.shape
            n_batch = int(arr.shape[0])
        elif arr.ndim == len(grid_full) + 1 and arr.shape[1:] == grid_full:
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

    def _normalize_axis(self, axis: Union[int, str]) -> int:
        if isinstance(axis, str):
            k = axis.strip().lower()
            if k in ("x", "0"):
                return 0
            if k in ("y", "1"):
                return 1
            if k in ("z", "2"):
                return 2
            raise ValueError(f"axis must be 0/1/2 or 'x'/'y'/'z', got {axis!r}.")
        ax = int(axis)
        if ax not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2; got {axis!r}.")
        return ax

    def _effective_ac_factors(self, velocity_axis: Optional[int], cdt: np.dtype) -> np.ndarray:
        """Return ``(3, 2)`` complex factors multiplying ``T_ac[ax, d_idx]`` for H or ``v_alpha``."""
        if velocity_axis is None:
            return self.bond_phases.astype(cdt, copy=False)
        ax = self._normalize_axis(velocity_axis)
        eff = np.zeros((3, 2), dtype=np.complex128)
        half_a = 0.5 * self.a_ref_A
        # X_ax -> B along -e_ax has dr = -a0/2; along +e_ax has dr = +a0/2
        eff[ax, 0] = (-1j * half_a) * self.bond_phases[ax, 0]
        eff[ax, 1] = (+1j * half_a) * self.bond_phases[ax, 1]
        return eff.astype(cdt, copy=False)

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
        is_vel = velocity_axis is not None
        eff_ac = self._effective_ac_factors(velocity_axis, cdt)
        eff_ac_conj = np.conj(eff_ac)
        active_axes = [self._normalize_axis(velocity_axis)] if is_vel else [0, 1, 2]

        # Zero vacuum inputs so inactive sites never hop into active neighbors
        if self._has_vacuum:
            act_mask = self.active_atom_mask_cpu()  # (..., 4)
            x_work = x_batch.copy()
            x_work.reshape(n_batch, self.n_atoms, ldim)[:, ~act_mask.ravel(), :] = 0
        else:
            act_mask = None
            x_work = x_batch

        y_batch = np.zeros_like(x_work)

        # 1. Onsite + atomic SOC (zero for velocity operator)
        if not is_vel:
            ons_b_T = np.ascontiguousarray(self.onsite_b.T, dtype=cdt)
            ons_x_T = np.ascontiguousarray(self.onsite_x.T, dtype=cdt)
            y_batch[..., 0, :] = x_work[..., 0, :] @ ons_b_T
            y_batch[..., 1:, :] = x_work[..., 1:, :] @ ons_x_T

        # 2. Orthogonal B <-> X_ax nearest-neighbor hoppings
        x_b = x_work[..., 0, :]
        y_b = y_batch[..., 0, :]

        for ax in active_axes:
            sub_x = 1 + ax
            x_x = x_work[..., sub_x, :]
            y_x = y_batch[..., sub_x, :]

            T0 = self._hop_ac_spin[ax, 0].astype(cdt, copy=False)
            T1 = self._hop_ac_spin[ax, 1].astype(cdt, copy=False)
            T0_T = self._hop_ac_spin_T[ax, 0].astype(cdt, copy=False)
            T1_T = self._hop_ac_spin_T[ax, 1].astype(cdt, copy=False)

            e0 = eff_ac[ax, 0]
            e1 = eff_ac[ax, 1]
            e0c = eff_ac_conj[ax, 0]
            e1c = eff_ac_conj[ax, 1]

            # (a) Same-cell pair: B(c) <-> X_ax(c) [d_idx = 0]
            y_b += (x_x @ T0) * e0c
            y_x += (x_b @ T0_T) * e0

            # (b) Inter-cell pair: B(c) <- X_ax(c - e_ax) and X_ax(c) <- B(c + e_ax) [d_idx = 1]
            if self.is_block_sparse:
                x_x_m = self._gather_bs_state_face(x_x, axis=ax, direction=-1)
                x_b_p = self._gather_bs_state_face(x_b, axis=ax, direction=+1)
            else:
                roll_ax = 1 + ax  # axis 0 is batch
                x_x_m = np.roll(x_x, shift=+1, axis=roll_ax)
                x_b_p = np.roll(x_b, shift=-1, axis=roll_ax)

            y_b += (x_x_m @ T1) * e1c
            y_x += (x_b_p @ T1_T) * e1

        # Zero vacuum rows in output
        if act_mask is not None:
            y_batch.reshape(n_batch, self.n_atoms, ldim)[:, ~act_mask.ravel(), :] = 0

        return y_batch

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        x_grid, orig_shape, cdt = self._resolve_cpu_view(x)
        return self._matvec_cpu_core(x_grid[None, ...], cdt, velocity_axis=None)[0].reshape(orig_shape)

    def matvec_batch_cpu(self, X: np.ndarray) -> np.ndarray:
        x_batch, orig_shape, cdt = self._resolve_cpu_batch_view(X)
        return self._matvec_cpu_core(x_batch, cdt, velocity_axis=None).reshape(orig_shape)

    def batched_matvec_cpu(self, X: np.ndarray) -> np.ndarray:
        """Alias for :meth:`matvec_batch_cpu`."""
        return self.matvec_batch_cpu(X)

    def velocity_matvec_cpu(
        self,
        x: np.ndarray,
        axis: Union[int, str] = 0,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        ax = self._normalize_axis(axis)
        x_grid, orig_shape, cdt = self._resolve_cpu_view(x)
        res = self._matvec_cpu_core(x_grid[None, ...], cdt, velocity_axis=ax)[0].reshape(orig_shape)
        if out is not None:
            np.copyto(out, res.astype(out.dtype, copy=False).reshape(out.shape))
            return out
        return res

    def velocity_cpu(
        self,
        x: np.ndarray,
        axis: Union[int, str] = 0,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Alias for :meth:`velocity_matvec_cpu`."""
        return self.velocity_matvec_cpu(x, axis=axis, out=out)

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

    # -----------------------------------------------------------------------
    # Exact Explicit CSR Builder (for Small-Cell Exact Parity & Eigensolves)
    # -----------------------------------------------------------------------

    def _assemble_csr(
        self,
        k_frac: Optional[Sequence[float]],
        *,
        velocity_axis: Optional[int] = None,
        active_only: bool = False,
    ) -> sp.csr_matrix:
        if k_frac is None:
            phases = self.bond_phases
        else:
            _, _, phases = self._compute_bond_phases(k_frac)

        is_vel = velocity_axis is not None
        if is_vel:
            ax_v = self._normalize_axis(velocity_axis)  # type: ignore[arg-type]
            eff_ac = np.zeros((3, 2), dtype=np.complex128)
            half_a = 0.5 * self.a_ref_A
            eff_ac[ax_v, 0] = (-1j * half_a) * phases[ax_v, 0]
            eff_ac[ax_v, 1] = (+1j * half_a) * phases[ax_v, 1]
            active_axes = [ax_v]
        else:
            eff_ac = phases
            active_axes = [0, 1, 2]

        ldim = self.local_dim
        act_flat = self.active_atom_mask_cpu().ravel()
        if active_only:
            site_map = np.full(self.n_atoms, -1, dtype=np.int64)
            act_indices = np.flatnonzero(act_flat)
            site_map[act_indices] = np.arange(len(act_indices), dtype=np.int64)
            out_dim = int(len(act_indices)) * ldim
        else:
            site_map = np.arange(self.n_atoms, dtype=np.int64)
            out_dim = self.dimension

        rows: List[np.ndarray] = []
        cols: List[np.ndarray] = []
        vals: List[np.ndarray] = []

        def _push_pairs(src_sites: np.ndarray, dst_sites: np.ndarray, blk: np.ndarray) -> None:
            if len(src_sites) == 0:
                return
            rr, cc = np.nonzero(np.abs(blk) > 1e-15)
            if len(rr) == 0:
                return
            ms = site_map[src_sites]
            md = site_map[dst_sites]
            r = (ms[:, None] * ldim + rr[None, :]).ravel()
            c = (md[:, None] * ldim + cc[None, :]).ravel()
            v = np.broadcast_to(blk[rr, cc], (len(src_sites), len(rr))).ravel().astype(np.complex128, copy=True)
            rows.append(r)
            cols.append(c)
            vals.append(v)

        # 1. Onsite blocks (skipped for velocity)
        if not is_vel:
            cell_ids = np.arange(self.n_prim, dtype=np.int64)
            b_sites = cell_ids * 4
            b_act = b_sites[act_flat[b_sites]]
            _push_pairs(b_act, b_act, self.onsite_b)
            for sub in (1, 2, 3):
                x_sites = cell_ids * 4 + sub
                x_act = x_sites[act_flat[x_sites]]
                _push_pairs(x_act, x_act, self.onsite_x)

        # 2. Compute cell_idx -> +ax neighbor cell_idx map (-1 if void)
        nx, ny, nz = self.grid_shape
        if not self.is_block_sparse:
            grid_ids = np.arange(self.n_prim, dtype=np.int64).reshape(nx, ny, nz)
            nb_p_cells = [np.roll(grid_ids, shift=-1, axis=ax).ravel() for ax in range(3)]
        else:
            assert self.block_size is not None and self.block_neighbors is not None
            bs = self.block_size
            cell_ids_bs = np.arange(self.n_prim, dtype=np.int64).reshape(self.n_occ_blocks, bs, bs, bs)
            nb_p_cells = []
            for ax in range(3):
                out_nb = np.full((self.n_occ_blocks, bs, bs, bs), -1, dtype=np.int64)
                face = ax * 2 + 1
                nb_occ = self.block_neighbors[:, face]
                valid = nb_occ >= 0
                if ax == 0:
                    if bs > 1:
                        out_nb[:, :-1, :, :] = cell_ids_bs[:, 1:, :, :]
                    if np.any(valid):
                        out_nb[valid, bs - 1, :, :] = cell_ids_bs[nb_occ[valid], 0, :, :]
                elif ax == 1:
                    if bs > 1:
                        out_nb[:, :, :-1, :] = cell_ids_bs[:, :, 1:, :]
                    if np.any(valid):
                        out_nb[valid, :, bs - 1, :] = cell_ids_bs[nb_occ[valid], :, 0, :]
                else:
                    if bs > 1:
                        out_nb[:, :, :, :-1] = cell_ids_bs[:, :, :, 1:]
                    if np.any(valid):
                        out_nb[valid, :, :, bs - 1] = cell_ids_bs[nb_occ[valid], :, :, 0]
                nb_p_cells.append(out_nb.ravel())

        cell_ids = np.arange(self.n_prim, dtype=np.int64)
        for ax in active_axes:
            sub_x = 1 + ax
            b_same = cell_ids * 4
            x_same = cell_ids * 4 + sub_x

            # Bond d_idx = 0: X_ax(c) -> B(c) (and Hermitian conjugate B(c) -> X_ax(c))
            keep0 = act_flat[x_same] & act_flat[b_same]
            blk0 = eff_ac[ax, 0] * self._hop_ac_spin[ax, 0]
            _push_pairs(x_same[keep0], b_same[keep0], blk0)
            _push_pairs(b_same[keep0], x_same[keep0], blk0.conj().T)

            # Bond d_idx = 1: X_ax(c) -> B(c + e_ax) (and Hermitian conjugate)
            c_next = nb_p_cells[ax]
            has_next = c_next >= 0
            b_next = np.where(has_next, c_next * 4, 0)
            keep1 = has_next & act_flat[x_same] & act_flat[b_next]
            blk1 = eff_ac[ax, 1] * self._hop_ac_spin[ax, 1]
            _push_pairs(x_same[keep1], b_next[keep1], blk1)
            _push_pairs(b_next[keep1], x_same[keep1], blk1.conj().T)

        if not rows:
            return sp.csr_matrix((out_dim, out_dim), dtype=np.complex128)
        mat = sp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(out_dim, out_dim),
            dtype=np.complex128,
        ).tocsr()
        mat.sum_duplicates()
        mat.eliminate_zeros()
        mat.sort_indices()
        return mat

    def to_explicit_csr(
        self,
        k_frac: Optional[Sequence[float]] = None,
        *,
        active_only: bool = False,
    ) -> sp.csr_matrix:
        """Assemble exact explicit CSR Hamiltonian ``H(k_frac)`` for small-cell parity verification."""
        return self._assemble_csr(k_frac, velocity_axis=None, active_only=active_only)

    def velocity_csr(
        self,
        axis: Union[int, str] = 0,
        k_frac: Optional[Sequence[float]] = None,
        *,
        active_only: bool = False,
    ) -> sp.csr_matrix:
        """Assemble exact explicit CSR velocity operator ``M_alpha = dH/dk_alpha = i[H, r_alpha]`` (eV*A)."""
        return self._assemble_csr(k_frac, velocity_axis=self._normalize_axis(axis), active_only=active_only)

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

    def to_gpu(self) -> "MatrixFreePerovskiteStencil":
        cp = _import_cupy()
        if not self._on_gpu:
            self._gpu_site_bits = (
                cp.asarray(self.site_bits, dtype=cp.uint8)
                if self.site_bits is not None
                else cp.zeros(1, dtype=cp.uint8)
            )
            self._gpu_block_neighbors = (
                cp.asarray(self.block_neighbors, dtype=cp.int32)
                if self.block_neighbors is not None
                else cp.zeros(1, dtype=cp.int32)
            )
            self._on_gpu = True
        return self

    def free_gpu(self) -> None:
        self._gpu_site_bits = None
        self._gpu_block_neighbors = None
        self._gpu_tables.clear()
        self._gpu_kernels.clear()
        self._on_gpu = False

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
            self._gpu_tables[key] = {
                "onsite_b": cp.asarray(self.onsite_b, dtype=cdt),
                "onsite_x": cp.asarray(self.onsite_x, dtype=cdt),
                "hop_ac": cp.asarray(self.hop_ac, dtype=rdt),
                "eff_ac": cp.asarray(self.bond_phases.ravel(), dtype=cdt),
            }

        if key not in self._gpu_kernels:
            src = self.cuda_kernel_source(dt)
            self._gpu_kernels[key] = {
                "matvec": cp.RawKernel(src, "pv_stencil_matvec"),
                "cheb": cp.RawKernel(src, "pv_stencil_cheb_step"),
                "cheb_fused": cp.RawKernel(src, "pv_stencil_cheb_step_fused"),
                "matvec_batch": cp.RawKernel(src, "pv_stencil_matvec_batch"),
                "cheb_batch": cp.RawKernel(src, "pv_stencil_cheb_step_batch"),
                "velocity": cp.RawKernel(src, "pv_stencil_velocity"),
                "zero_vacuum": cp.RawKernel(src, "pv_stencil_zero_vacuum"),
            }

        return key, self._gpu_tables[key], self._gpu_kernels[key]

    def _gpu_launch_dims(self, n_items: Optional[int] = None) -> Tuple[Tuple[int], Tuple[int]]:
        n = self.n_prim if n_items is None else int(n_items)
        block = 256
        grid = max(1, min((n + block - 1) // block, 65535 * 16))
        return (int(grid),), (int(block),)

    def matvec_gpu(self, x_gpu: Any, y_gpu: Any = None) -> Any:
        cp = _import_cupy()
        grid_full = self._state_grid_shape()
        if x_gpu.shape not in ((self.dimension,), grid_full):
            raise ValueError(f"Expected x_gpu shape ({self.dimension},) or {grid_full}, got {x_gpu.shape}.")
        x_in = cp.ascontiguousarray(x_gpu)
        _, tbl, kernels = self._ensure_gpu_dtype(x_in.dtype)
        if y_gpu is None:
            y_out = cp.empty(x_in.shape, dtype=x_in.dtype)
        else:
            if y_gpu.shape != x_in.shape or y_gpu.dtype != x_in.dtype or not y_gpu.flags.c_contiguous:
                raise ValueError("y_gpu must match x_gpu shape/dtype and be C-contiguous.")
            if int(y_gpu.data.ptr) == int(x_in.data.ptr):
                raise ValueError("x_gpu and y_gpu must not alias.")
            y_out = y_gpu

        grid, block = self._gpu_launch_dims()
        nx, ny, nz = self.grid_shape
        kernels["matvec"](
            grid,
            block,
            (
                x_in,
                y_out,
                self._gpu_site_bits,
                self._gpu_block_neighbors,
                tbl["onsite_b"],
                tbl["onsite_x"],
                tbl["hop_ac"],
                tbl["eff_ac"],
                np.int64(self.n_prim),
                np.int64(nx),
                np.int64(ny),
                np.int64(nz),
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
        grid_full = self._state_grid_shape()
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
        nx, ny, nz = self.grid_shape
        kernels["cheb"](
            grid,
            block,
            (
                v_cur_in,
                v_old_gpu,
                self._gpu_site_bits,
                self._gpu_block_neighbors,
                tbl["onsite_b"],
                tbl["onsite_x"],
                tbl["hop_ac"],
                tbl["eff_ac"],
                np.int64(self.n_prim),
                np.int64(nx),
                np.int64(ny),
                np.int64(nz),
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
        cp = _import_cupy()
        a, b = float(a_scale), float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        grid_full = self._state_grid_shape()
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
        nx, ny, nz = self.grid_shape
        kernels["cheb_fused"](
            grid,
            block,
            (
                v_cur_in,
                v_old_gpu,
                self._gpu_site_bits,
                self._gpu_block_neighbors,
                tbl["onsite_b"],
                tbl["onsite_x"],
                tbl["hop_ac"],
                tbl["eff_ac"],
                np.int64(self.n_prim),
                np.int64(nx),
                np.int64(ny),
                np.int64(nz),
                rdt(2.0 / a),
                rdt(b),
                norm2_out,
                dot_out,
            ),
        )
        return norm2_out, dot_out

    def matvec_batch_gpu(self, X_gpu: Any, out: Any = None) -> Any:
        cp = _import_cupy()
        grid_full = self._state_grid_shape()
        if X_gpu.ndim == 2 and X_gpu.shape[1] == self.dimension:
            n_batch = int(X_gpu.shape[0])
        elif X_gpu.ndim == len(grid_full) + 1 and X_gpu.shape[1:] == grid_full:
            n_batch = int(X_gpu.shape[0])
        else:
            raise ValueError(f"Expected X_gpu shape (B, {self.dimension}) or (B, *grid_full), got {X_gpu.shape}.")
        X_in = cp.ascontiguousarray(X_gpu)
        Y_out = cp.empty(X_in.shape, dtype=X_in.dtype) if out is None else out
        if out is not None:
            if out.shape != X_in.shape or out.dtype != X_in.dtype or not out.flags.c_contiguous:
                raise ValueError("out must match X_gpu shape/dtype and be C-contiguous.")
        if n_batch == 0:
            return Y_out
        if out is not None and int(out.data.ptr) == int(X_in.data.ptr):
            raise ValueError("X_gpu and out must not alias.")

        _, tbl, kernels = self._ensure_gpu_dtype(X_in.dtype)
        grid, block = self._gpu_launch_dims()
        nx, ny, nz = self.grid_shape
        kernels["matvec_batch"](
            grid,
            block,
            (
                X_in,
                Y_out,
                self._gpu_site_bits,
                self._gpu_block_neighbors,
                tbl["onsite_b"],
                tbl["onsite_x"],
                tbl["hop_ac"],
                tbl["eff_ac"],
                np.int64(self.n_prim),
                np.int64(nx),
                np.int64(ny),
                np.int64(nz),
                np.int64(n_batch),
            ),
        )
        return Y_out

    def batched_matvec_gpu(self, X_gpu: Any, out: Any = None) -> Any:
        """Alias for :meth:`matvec_batch_gpu`."""
        return self.matvec_batch_gpu(X_gpu, out=out)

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
        grid_full = self._state_grid_shape()
        if V_cur_gpu.ndim == 2 and V_cur_gpu.shape[1] == self.dimension:
            n_batch = int(V_cur_gpu.shape[0])
        elif V_cur_gpu.ndim == len(grid_full) + 1 and V_cur_gpu.shape[1:] == grid_full:
            n_batch = int(V_cur_gpu.shape[0])
        else:
            raise ValueError("Incompatible batch shape for chebyshev_step_batch_gpu.")
        if V_old_gpu.shape != V_cur_gpu.shape or V_old_gpu.dtype != V_cur_gpu.dtype or not V_old_gpu.flags.c_contiguous:
            raise ValueError("V_old_gpu must match V_cur_gpu shape/dtype and be C-contiguous.")
        if n_batch == 0:
            return
        V_cur_in = cp.ascontiguousarray(V_cur_gpu)
        if int(V_cur_in.data.ptr) == int(V_old_gpu.data.ptr):
            raise ValueError("V_cur_gpu and V_old_gpu must not alias.")

        key, tbl, kernels = self._ensure_gpu_dtype(V_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_launch_dims()
        nx, ny, nz = self.grid_shape
        kernels["cheb_batch"](
            grid,
            block,
            (
                V_cur_in,
                V_old_gpu,
                self._gpu_site_bits,
                self._gpu_block_neighbors,
                tbl["onsite_b"],
                tbl["onsite_x"],
                tbl["hop_ac"],
                tbl["eff_ac"],
                np.int64(self.n_prim),
                np.int64(nx),
                np.int64(ny),
                np.int64(nz),
                np.int64(n_batch),
                rdt(2.0 / a),
                rdt(b),
            ),
        )

    def velocity_matvec_gpu(self, x_gpu: Any, out: Any = None, axis: Union[int, str] = 0) -> Any:
        cp = _import_cupy()
        ax = self._normalize_axis(axis)
        grid_full = self._state_grid_shape()
        if x_gpu.shape not in ((self.dimension,), grid_full):
            raise ValueError(f"Expected x_gpu shape ({self.dimension},) or {grid_full}, got {x_gpu.shape}.")
        x_in = cp.ascontiguousarray(x_gpu)
        key, tbl, kernels = self._ensure_gpu_dtype(x_in.dtype)
        cdt_np = np.dtype(np.complex64) if key == "c64" else np.dtype(np.complex128)
        cdt_cp = cp.complex64 if key == "c64" else cp.complex128
        y_out = cp.empty(x_in.shape, dtype=x_in.dtype) if out is None else out
        if out is not None:
            if out.shape != x_in.shape or out.dtype != x_in.dtype or not out.flags.c_contiguous:
                raise ValueError("out must match x_gpu shape/dtype and be C-contiguous.")
            if int(out.data.ptr) == int(x_in.data.ptr):
                raise ValueError("x_gpu and out must not alias.")

        eff_vel_gpu = cp.asarray(self._effective_ac_factors(ax, cdt_np).ravel(), dtype=cdt_cp)
        grid, block = self._gpu_launch_dims()
        nx, ny, nz = self.grid_shape
        kernels["velocity"](
            grid,
            block,
            (
                x_in,
                y_out,
                self._gpu_site_bits,
                self._gpu_block_neighbors,
                tbl["onsite_b"],
                tbl["onsite_x"],
                tbl["hop_ac"],
                eff_vel_gpu,
                np.int64(self.n_prim),
                np.int64(nx),
                np.int64(ny),
                np.int64(nz),
                np.int32(ax),
            ),
        )
        return y_out

    def velocity_gpu(self, x_gpu: Any, out: Any = None, axis: Union[int, str] = 0) -> Any:
        """Alias for :meth:`velocity_matvec_gpu`."""
        return self.velocity_matvec_gpu(x_gpu, out=out, axis=axis)


__all__ = [
    "PV_SUB_B",
    "PV_SUB_XX",
    "PV_SUB_XY",
    "PV_SUB_XZ",
    "PV_AXES",
    "build_perovskite_cuda_kernel_source",
    "MatrixFreePerovskiteStencil",
]
