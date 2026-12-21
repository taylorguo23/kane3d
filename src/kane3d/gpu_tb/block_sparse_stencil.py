"""FlashAttention-style 8x8x8 block-sparse void-skipping zincblende CUDA stencil
with quantized ``int8`` Harrison bond-strain modulation (from Keating VFF
relaxation or analytic continuum Eshelby core-shell strain) and SRAM-tiled
Chebyshev kernels.

Architecture
------------
Partitions the 2-atom primitive-FCC zincblende grid ``grid_shape = (N1, N2, N0) =
(2*nx, 2*ny, nz)`` into ``B x B x B`` macro-blocks (``B = 8`` whenever
``8 | N1, N2, N0``, i.e. ``512`` primitive cells = ``1,024`` atoms per block;
auto-selects ``B = gcd(8, N1, N2, N0)`` for smaller boxes):

1. **Zero-VRAM void skipping**:
   - Compact ``int32`` ``block_table`` of shape ``(NB1, NB2, NB0)`` assigns dense
     indices ``0 .. n_occ_blocks - 1`` to occupied macro-blocks (containing at
     least one non-vacuum crystal atom) and ``-1`` to vacuum/ligand void blocks.
   - State vectors allocate **strictly** ``dimension = n_occ_blocks * B^3 * 2 *
     local_dim`` elements — zero VRAM allocated for empty void blocks and zero
     CUDA warps launched on empty void blocks.
   - Compact per-occupied-block 2-bit site codes (``anion_codes_blk``,
     ``cation_codes_blk``) skip void blocks as well.
   - On realistic 45%–55% void CQD supercrystals, cuts VRAM by ``>= 35%–50%``,
     fitting ``>150M–220M`` box-equivalent atoms in 2-vector KPM and ``>100M``
     box-equivalent atoms in 4-vector Kubo on a single 22.5 GiB L4 GPU.

2. **Quantized ``int8`` Harrison bond-strain table (4 bytes / occupied cell)**:
   - Optional ``bond_strain_q`` of shape ``(n_occ_blocks, B^3, 4)`` (``int8``)
     and scalar ``strain_scale_max`` (default ``0.25``).
   - Every unique nearest-neighbor zincblende bond is owned by its anion cell
     ``(blk, local)`` and tetrahedral bond index ``b in {0, 1, 2, 3}`` with
     effective hopping multiplier
     ``1.0 + (bond_strain_q[blk, local, b] / 127.0) * strain_scale_max``,
     populated either from atomistic Keating VFF relaxation
     (``quantize_vff_bond_strains``) or from analytic continuum isotropic
     Lamé-Eshelby core-shell elasticity (``build_analytic_radial_strain_q``).
   - Both endpoints (anion row at ``idx_an`` and neighbor cation row at
     ``idx_cat = idx_an + dp_b``) read the **exact same** ``bond_strain_q``
     entry, structurally guaranteeing Hermiticity (``<1e-15``) and Kramers
     degeneracy (``<1e-14``) for arbitrary strain fields.

3. **FlashAttention-style SRAM-tiled Chebyshev kernel (``zb_bs_cheb_step_sram``)**:
   - Stages each occupied ``B^3`` block's active sublattice orbitals into
     on-chip ``__shared__`` memory (full single-sublattice ``B^3`` tile when
     ``<= 44 KiB``, e.g. ``40 KiB`` for ``B=8, sp3s*+SOC, c64``; automatic
     2-plane sliding-slab SRAM tile ``<= 40 KiB`` for ``c128`` or
     ``sp3d5s*+SOC``), serving ~80% of all tetrahedral neighbor gathers directly
     from SRAM while resolving 1-cell halo neighbors via a 64-byte cached
     octant ``block_table`` lookup that immediately skips ``-1`` void blocks.

4. **Drop-in ``MatrixFreeStencilProtocol`` compatibility**:
   - Plugs directly into ``compute_kpm_dos``, ``estimate_spectral_bounds_lanczos``,
     ``solve_chebfd``, ``compute_kubo_optical_conductivity``, and ``kubo_hutchpp``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.sparse.linalg import LinearOperator

from kane3d.gpu_tb.qd_geometries import (
    QDMaskResult,
    _unpack_2bit_p1_range,
)
from kane3d.gpu_tb.stencil_cuda import (
    ANION_ALPHA,
    CATION_ALPHA,
    PRIMITIVE_BOND_DIRS,
    PRIMITIVE_BOND_DU,
    PRIMITIVE_BOND_OFFSETS,
    SITE_CORE,
    SITE_SHELL,
    SITE_SURFACE,
    SITE_VACUUM,
    ZB_BOND_SIGNS,
    MatrixFreeZincblendeStencil,
    _import_cupy,
    _sanitize_2bit_packed,
    _sp3_hybrid_projector,
    count_2bit_codes,
    pack_2bit,
    unpack_2bit,
)
from kane3d.hamiltonians.atomistic_sk import (
    FCC_SUBLATTICE_HALF_INT,
    HALASZ_BALENTS_2012_SP3S_STAR,
    REFERENCE_A_ANGSTROM,
    AtomisticSKModel,
    AtomisticSupercell,
    ZincblendeSKParams,
    _hopping_orbital_block,
    _normalize_repeat,
    atomic_onsite_soc_block,
    get_sk_preset,
)

_SQRT3: float = math.sqrt(3.0)
_SRAM_FULL_LIMIT_BYTES: int = 45_056  # 44 KiB static shared-memory budget per block


# ---------------------------------------------------------------------------
# Block-size & geometry helpers
# ---------------------------------------------------------------------------

def resolve_block_size(
    grid_shape: Tuple[int, int, int],
    block_size: Optional[int] = None,
) -> int:
    """Resolve macro-block edge length ``B`` dividing ``(N1, N2, N0)``.

    When ``block_size is None``, returns ``gcd(8, N1, N2, N0)`` — yielding exact
    ``B = 8`` whenever ``8 | N1, N2, N0`` (e.g. ``n = 8, 16, 32, 64, 128, 256``),
    ``B = 4`` for ``n = 4``, ``B = 2`` for ``n = 6``, and ``B = 1`` for odd ``nz``.
    """
    n1, n2, n0 = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
    if min(n1, n2, n0) < 1:
        raise ValueError(f"grid_shape entries must be >= 1, got {grid_shape}.")
    if block_size is None:
        return math.gcd(8, math.gcd(n1, math.gcd(n2, n0)))
    b_val = int(block_size)
    if b_val < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}.")
    if (n1 % b_val != 0) or (n2 % b_val != 0) or (n0 % b_val != 0):
        raise ValueError(
            f"block_size={b_val} must evenly divide grid_shape={(n1, n2, n0)}."
        )
    return b_val


def _pack_2bit_into_blocks(
    anion_codes: np.ndarray,
    cation_codes: np.ndarray,
    grid_shape: Tuple[int, int, int],
    block_size: int,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Tuple[int, int, int, int],
    Tuple[int, int, int, int],
    int,
]:
    """Slab-by-slab ``O(B * N2 * N0)``-RAM compaction of dense 2-bit masks into blocks.

    Returns
    -------
    block_table : (NB1, NB2, NB0) int32
        Dense occupied block index ``0 .. n_occ_blocks - 1`` or ``-1`` for voids.
    block_coords : (n_occ_blocks, 3) int32
        Block coordinates ``(b1, b2, b0)`` for each occupied block.
    anion_codes_blk : 1D uint8
        Little-endian packed 2-bit anion codes over ``n_occ_blocks * B^3`` cells.
    cation_codes_blk : 1D uint8
        Little-endian packed 2-bit cation codes over ``n_occ_blocks * B^3`` cells.
    anion_counts, cation_counts : (c0, c1, c2, c3)
        Exact code counts across the full box (``c0`` includes skipped void blocks).
    n_intra_block_vac : int
        Number of vacuum atom sites residing inside partially-filled occupied blocks.
    """
    n1, n2, n0 = grid_shape
    b = int(block_size)
    nb1, nb2, nb0 = n1 // b, n2 // b, n0 // b
    b3 = b * b * b
    byte_aligned = (b3 & 3) == 0

    block_table = np.full((nb1, nb2, nb0), -1, dtype=np.int32)
    coords_chunks = []
    an_code_chunks = []
    cat_code_chunks = []

    an_counts = np.zeros(4, dtype=np.int64)
    cat_counts = np.zeros(4, dtype=np.int64)
    n_intra_vac = 0
    blk_cursor = 0

    for b1 in range(nb1):
        p1_s = b1 * b
        p1_e = p1_s + b
        an_sl = _unpack_2bit_p1_range(anion_codes, grid_shape, p1_s, p1_e)
        cat_sl = _unpack_2bit_p1_range(cation_codes, grid_shape, p1_s, p1_e)

        # Reshape (B, NB2, B, NB0, B) -> (NB2, NB0, B, B, B) -> (NB2, NB0, B^3)
        an_blk = (
            an_sl.reshape(b, nb2, b, nb0, b)
            .transpose(1, 3, 0, 2, 4)
            .reshape(nb2, nb0, b3)
        )
        cat_blk = (
            cat_sl.reshape(b, nb2, b, nb0, b)
            .transpose(1, 3, 0, 2, 4)
            .reshape(nb2, nb0, b3)
        )

        occ = np.any((an_blk != SITE_VACUUM) | (cat_blk != SITE_VACUUM), axis=2)
        n_occ_slab = int(np.count_nonzero(occ))
        n_void_slab = (nb2 * nb0) - n_occ_slab

        if n_void_slab > 0:
            an_counts[0] += np.int64(n_void_slab) * np.int64(b3)
            cat_counts[0] += np.int64(n_void_slab) * np.int64(b3)

        if n_occ_slab == 0:
            continue

        b2_idx, b0_idx = np.nonzero(occ)
        block_table[b1, b2_idx, b0_idx] = np.arange(
            blk_cursor, blk_cursor + n_occ_slab, dtype=np.int32
        )
        blk_cursor += n_occ_slab

        c_slab = np.empty((n_occ_slab, 3), dtype=np.int32)
        c_slab[:, 0] = b1
        c_slab[:, 1] = b2_idx.astype(np.int32)
        c_slab[:, 2] = b0_idx.astype(np.int32)
        coords_chunks.append(c_slab)

        an_occ = np.ascontiguousarray(an_blk[b2_idx, b0_idx], dtype=np.uint8)
        cat_occ = np.ascontiguousarray(cat_blk[b2_idx, b0_idx], dtype=np.uint8)

        an_bc = np.bincount(an_occ.ravel(), minlength=4)
        cat_bc = np.bincount(cat_occ.ravel(), minlength=4)
        an_counts += an_bc[:4]
        cat_counts += cat_bc[:4]
        n_intra_vac += int(an_bc[0] + cat_bc[0])

        if byte_aligned:
            an_code_chunks.append(pack_2bit(an_occ))
            cat_code_chunks.append(pack_2bit(cat_occ))
        else:
            an_code_chunks.append(an_occ.ravel())
            cat_code_chunks.append(cat_occ.ravel())

    if blk_cursor == 0:
        raise ValueError(
            "Cannot construct BlockSparseZincblendeStencil from an all-vacuum mask "
            "(zero occupied crystal blocks)."
        )

    block_coords = np.ascontiguousarray(np.concatenate(coords_chunks, axis=0), dtype=np.int32)
    if byte_aligned:
        anion_codes_blk = np.ascontiguousarray(np.concatenate(an_code_chunks, axis=0), dtype=np.uint8)
        cation_codes_blk = np.ascontiguousarray(np.concatenate(cat_code_chunks, axis=0), dtype=np.uint8)
    else:
        anion_codes_blk = pack_2bit(np.concatenate(an_code_chunks, axis=0))
        cation_codes_blk = pack_2bit(np.concatenate(cat_code_chunks, axis=0))

    return (
        block_table,
        block_coords,
        anion_codes_blk,
        cation_codes_blk,
        (int(an_counts[0]), int(an_counts[1]), int(an_counts[2]), int(an_counts[3])),
        (int(cat_counts[0]), int(cat_counts[1]), int(cat_counts[2]), int(cat_counts[3])),
        int(n_intra_vac),
    )


def _compact_dense_strain_grid(
    strain_grid: np.ndarray,
    block_coords: np.ndarray,
    block_size: int,
) -> np.ndarray:
    """Extract ``(n_occ_blocks, B^3, 4)`` int8 strain table from dense ``(N1, N2, N0, 4)``."""
    b = int(block_size)
    n_occ = int(block_coords.shape[0])
    out = np.empty((n_occ, b * b * b, 4), dtype=np.int8)
    for blk in range(n_occ):
        b1, b2, b0 = (int(block_coords[blk, 0]), int(block_coords[blk, 1]), int(block_coords[blk, 2]))
        sub = strain_grid[
            b1 * b : (b1 + 1) * b,
            b2 * b : (b2 + 1) * b,
            b0 * b : (b0 + 1) * b,
            :,
        ]
        out[blk] = sub.reshape(b * b * b, 4)
    return np.ascontiguousarray(out, dtype=np.int8)


# ---------------------------------------------------------------------------
# 64-bit-indexed Block-Sparse + int8 Strain + SRAM-Tiled CUDA C++ Kernel Suite
# ---------------------------------------------------------------------------

_CUDA_BLOCK_SPARSE_TEMPLATE = r"""
#define N_ORB {n_orb}
#define N_SPIN {n_spin}
#define LOCAL_DIM ({n_orb} * {n_spin})
#define IDX_S {idx_s}
#define IDX_PX {idx_px}
#define IDX_PY {idx_py}
#define IDX_PZ {idx_pz}
#define BS {block_size}
#define BS2 ({block_size} * {block_size})
#define BS3 ({block_size} * {block_size} * {block_size})
#define HAS_STRAIN {has_strain}
#define SRAM_TILE_FULL {sram_tile_full}

typedef {real_t} Real;
typedef {cplx_t} Cplx;

static __device__ __forceinline__ Cplx make_cplx(Real r, Real i) {{
    return {make_cplx}(r, i);
}}

static __device__ __forceinline__ int read_site_code2(
    const unsigned char* __restrict__ codes,
    long long cell_idx
) {{
    return (int)((codes[cell_idx >> 2] >> ((cell_idx & 3LL) << 1)) & 3u);
}}

static __device__ __forceinline__ Real decode_bond_strain_mult(
    const signed char* __restrict__ bond_strain_q,
    long long an_cell_idx,
    int b,
    Real strain_scale_max
) {{
#if HAS_STRAIN
    const signed char q = bond_strain_q[an_cell_idx * 4LL + (long long)b];
    return (Real)1.0 + ((Real)q / (Real)127.0) * strain_scale_max;
#else
    (void)bond_strain_q; (void)an_cell_idx; (void)b; (void)strain_scale_max;
    return (Real)1.0;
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

// Resolve block-sparse neighbor cell index (-1 if neighbor block is void).
// For anion->cation (sign = -1): dp_b = (0,0,0), (0,-1,-1), (-1,0,-1), (-1,-1,-1).
// For cation->anion (sign = +1): -dp_b = (0,0,0), (0,+1,+1), (+1,0,+1), (+1,+1,+1).
static __device__ __forceinline__ long long lookup_bs_neighbor_cell(
    const int* __restrict__ block_table,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const long long blk,
    const long long b1,
    const long long b2,
    const long long b0,
    const int l1,
    const int l2,
    const int l0,
    const int step1,
    const int step2,
    const int step0
) {{
    long long nb_b1 = b1;
    long long nb_b2 = b2;
    long long nb_b0 = b0;
    int nb_l1 = l1;
    int nb_l2 = l2;
    int nb_l0 = l0;
    int cross = 0;

    if (step1 < 0) {{
        if (l1 == 0) {{ nb_b1 = (b1 == 0LL) ? (NB1 - 1LL) : (b1 - 1LL); nb_l1 = BS - 1; cross = 1; }}
        else {{ nb_l1 = l1 - 1; }}
    }} else if (step1 > 0) {{
        if (l1 + 1 == BS) {{ nb_b1 = (b1 + 1LL == NB1) ? 0LL : (b1 + 1LL); nb_l1 = 0; cross = 1; }}
        else {{ nb_l1 = l1 + 1; }}
    }}

    if (step2 < 0) {{
        if (l2 == 0) {{ nb_b2 = (b2 == 0LL) ? (NB2 - 1LL) : (b2 - 1LL); nb_l2 = BS - 1; cross = 1; }}
        else {{ nb_l2 = l2 - 1; }}
    }} else if (step2 > 0) {{
        if (l2 + 1 == BS) {{ nb_b2 = (b2 + 1LL == NB2) ? 0LL : (b2 + 1LL); nb_l2 = 0; cross = 1; }}
        else {{ nb_l2 = l2 + 1; }}
    }}

    if (step0 < 0) {{
        if (l0 == 0) {{ nb_b0 = (b0 == 0LL) ? (NB0 - 1LL) : (b0 - 1LL); nb_l0 = BS - 1; cross = 1; }}
        else {{ nb_l0 = l0 - 1; }}
    }} else if (step0 > 0) {{
        if (l0 + 1 == BS) {{ nb_b0 = (b0 + 1LL == NB0) ? 0LL : (b0 + 1LL); nb_l0 = 0; cross = 1; }}
        else {{ nb_l0 = l0 + 1; }}
    }}

    const long long nb_blk = cross
        ? (long long)block_table[(nb_b1 * NB2 + nb_b2) * NB0 + nb_b0]
        : blk;
    if (nb_blk < 0LL) {{
        return -1LL;
    }}
    return nb_blk * (long long)BS3 + (long long)((nb_l1 * BS + nb_l2) * BS + nb_l0);
}}

// =========================================================================
// 1. BLOCK-SPARSE MATVEC / CHEBYSHEV / FUSED CHEBYSHEV (ZERO VOID WARPS)
// =========================================================================

template <bool DO_CHEB, bool DO_FUSED>
static __device__ __forceinline__ void zb_bs_stencil_body(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real strain_scale_max,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    const long long n_occ_prim = n_occ_blocks * (long long)BS3;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;

    const Cplx phis[4] = {{bond_phases[0], bond_phases[1], bond_phases[2], bond_phases[3]}};
    const int dp1_b[4] = {{0, 0, -1, -1}};
    const int dp2_b[4] = {{0, -1, 0, -1}};
    const int dp0_b[4] = {{0, -1, -1, -1}};
    const int sx_b[4] = {{+1, +1, -1, -1}};
    const int sy_b[4] = {{+1, -1, +1, -1}};
    const int sz_b[4] = {{+1, -1, -1, +1}};
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    double local_n2 = 0.0;
    double local_dot = 0.0;

    for (long long cell_idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         cell_idx < n_occ_prim;
         cell_idx += stride) {{
        const int an_code = read_site_code2(anion_codes_blk, cell_idx);
        const int cat_code = read_site_code2(cation_codes_blk, cell_idx);
        const long long an_off = cell_idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;

        if (an_code == 0 && cat_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[an_off + (long long)m] = zero_c;
                y[cat_off + (long long)m] = zero_c;
            }}
            continue;
        }}

        const long long blk = cell_idx / (long long)BS3;
        const int local = (int)(cell_idx - blk * (long long)BS3);
        const int l1 = local / BS2;
        const int lrem = local - l1 * BS2;
        const int l2 = lrem / BS;
        const int l0 = lrem - l2 * BS;

        const long long b1 = (long long)block_coords[blk * 3LL + 0LL];
        const long long b2 = (long long)block_coords[blk * 3LL + 1LL];
        const long long b0 = (long long)block_coords[blk * 3LL + 2LL];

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
                const long long nb_cell = (b == 0)
                    ? cell_idx
                    : lookup_bs_neighbor_cell(
                        block_table, NB1, NB2, NB0, blk, b1, b2, b0, l1, l2, l0,
                        dp1_b[b], dp2_b[b], dp0_b[b]
                    );
                const int nb_code = (nb_cell < 0LL)
                    ? 0
                    : ((b == 0) ? cat_code : read_site_code2(cation_codes_blk, nb_cell));
                if (nb_code == 0) {{
                    if (pass_an_eV != (Real)0.0) {{
                        apply_sp3_passivation_bond(
                            acc_r, acc_i, x_an_self, pass_an_eV, sx_b[b], sy_b[b], sz_b[b]
                        );
                    }}
                    continue;
                }}
                const Real* hop_b = hop_tbl + (((an_code - 1) * 3 + (nb_code - 1)) * 4 + b) * (N_ORB * N_ORB);
                const Real sm = decode_bond_strain_mult(bond_strain_q, cell_idx, b, strain_scale_max);
                const Real pr = phis[b].x * sm;
                const Real pi = phis[b].y * sm;
                if (b == 0) {{
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = x_cat_self[k];
                        x_nb[k].x = pr * v.x - pi * v.y;
                        x_nb[k].y = pr * v.y + pi * v.x;
                    }}
                }} else {{
                    const long long nb_cat_off = nb_cell * cell_stride + (long long)LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = x[nb_cat_off + (long long)k];
                        x_nb[k].x = pr * v.x - pi * v.y;
                        x_nb[k].y = pr * v.y + pi * v.x;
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
                const long long nb_cell = (b == 0)
                    ? cell_idx
                    : lookup_bs_neighbor_cell(
                        block_table, NB1, NB2, NB0, blk, b1, b2, b0, l1, l2, l0,
                        -dp1_b[b], -dp2_b[b], -dp0_b[b]
                    );
                const int nb_code = (nb_cell < 0LL)
                    ? 0
                    : ((b == 0) ? an_code : read_site_code2(anion_codes_blk, nb_cell));
                if (nb_code == 0) {{
                    if (pass_cat_eV != (Real)0.0) {{
                        apply_sp3_passivation_bond(
                            acc_r, acc_i, x_cat_self, pass_cat_eV, -sx_b[b], -sy_b[b], -sz_b[b]
                        );
                    }}
                    continue;
                }}
                const Real* hop_b = hop_tbl + (((nb_code - 1) * 3 + (cat_code - 1)) * 4 + b) * (N_ORB * N_ORB);
                // Exact Hermitian partner: read bond strain owned by neighbor anion cell nb_cell!
                const Real sm = decode_bond_strain_mult(bond_strain_q, nb_cell, b, strain_scale_max);
                const Real pr = phis[b].x * sm;
                const Real pi = phis[b].y * sm;
                if (b == 0) {{
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = x_an_self[k];
                        x_nb[k].x = pr * v.x + pi * v.y;
                        x_nb[k].y = pr * v.y - pi * v.x;
                    }}
                }} else {{
                    const long long nb_an_off = nb_cell * cell_stride;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = x[nb_an_off + (long long)k];
                        x_nb[k].x = pr * v.x + pi * v.y;
                        x_nb[k].y = pr * v.y - pi * v.x;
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

extern "C" __global__ void zb_bs_matvec(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real strain_scale_max
) {{
    zb_bs_stencil_body<false, false>(
        x, y, block_table, block_coords, anion_codes_blk, cation_codes_blk, bond_strain_q,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        n_occ_blocks, NB1, NB2, NB0, pass_an_eV, pass_cat_eV, strain_scale_max,
        (Real)0.0, (Real)0.0, nullptr, nullptr
    );
}}

extern "C" __global__ void zb_bs_cheb_step(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real strain_scale_max,
    const Real two_over_a,
    const Real b_shift
) {{
    zb_bs_stencil_body<true, false>(
        v_cur, v_old, block_table, block_coords, anion_codes_blk, cation_codes_blk, bond_strain_q,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        n_occ_blocks, NB1, NB2, NB0, pass_an_eV, pass_cat_eV, strain_scale_max,
        two_over_a, b_shift, nullptr, nullptr
    );
}}

extern "C" __global__ void zb_bs_cheb_step_fused(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real strain_scale_max,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    zb_bs_stencil_body<true, true>(
        v_cur, v_old, block_table, block_coords, anion_codes_blk, cation_codes_blk, bond_strain_q,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        n_occ_blocks, NB1, NB2, NB0, pass_an_eV, pass_cat_eV, strain_scale_max,
        two_over_a, b_shift, norm2_dev, dot_dev
    );
}}

// =========================================================================
// 2. FLASHATTENTION-STYLE SRAM-TILED CHEBYSHEV KERNEL (zb_bs_cheb_step_sram)
// =========================================================================

template <bool DO_FUSED>
static __device__ __forceinline__ void zb_bs_cheb_sram_body(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real strain_scale_max,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const Cplx phis[4] = {{bond_phases[0], bond_phases[1], bond_phases[2], bond_phases[3]}};
    const int dp1_b[4] = {{0, 0, -1, -1}};
    const int dp2_b[4] = {{0, -1, 0, -1}};
    const int dp0_b[4] = {{0, -1, -1, -1}};
    const int sx_b[4] = {{+1, +1, -1, -1}};
    const int sy_b[4] = {{+1, -1, +1, -1}};
    const int sz_b[4] = {{+1, -1, -1, +1}};
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    // 64-byte octant neighbor-block LUT cached once per occupied block
    __shared__ int nb_m_blk[8];
    __shared__ int nb_p_blk[8];

#if SRAM_TILE_FULL
    // Full single-sublattice B^3 tile (<= 44 KiB; 40 KiB for B=8, sp3s*+SOC, c64)
    __shared__ Cplx smem_tile[BS3 * LOCAL_DIM];
    __shared__ unsigned char smem_code[BS3];
#if HAS_STRAIN
    __shared__ signed char smem_strain[BS3 * 4];
#endif
#else
    // 2-plane sliding-slab SRAM tile (<= 40 KiB even for B=8, sp3d5s*+SOC, c128!)
    __shared__ Cplx smem_plane[2 * BS2 * LOCAL_DIM];
    __shared__ unsigned char smem_code_plane[2 * BS2];
#if HAS_STRAIN
    __shared__ signed char smem_strain_plane[2 * BS2 * 4];
#endif
#endif

    double local_n2 = 0.0;
    double local_dot = 0.0;

    for (long long blk = (long long)blockIdx.x;
         blk < n_occ_blocks;
         blk += (long long)gridDim.x) {{
        const long long blk_cell_base = blk * (long long)BS3;

        if (threadIdx.x == 0u) {{
            const long long b1 = (long long)block_coords[blk * 3LL + 0LL];
            const long long b2 = (long long)block_coords[blk * 3LL + 1LL];
            const long long b0 = (long long)block_coords[blk * 3LL + 2LL];

            const long long b1_m = (b1 == 0LL) ? (NB1 - 1LL) : (b1 - 1LL);
            const long long b2_m = (b2 == 0LL) ? (NB2 - 1LL) : (b2 - 1LL);
            const long long b0_m = (b0 == 0LL) ? (NB0 - 1LL) : (b0 - 1LL);

            const long long b1_p = (b1 + 1LL == NB1) ? 0LL : (b1 + 1LL);
            const long long b2_p = (b2 + 1LL == NB2) ? 0LL : (b2 + 1LL);
            const long long b0_p = (b0 + 1LL == NB0) ? 0LL : (b0 + 1LL);

            for (int oct = 0; oct < 8; ++oct) {{
                const long long m1 = (oct & 4) ? b1_m : b1;
                const long long m2 = (oct & 2) ? b2_m : b2;
                const long long m0 = (oct & 1) ? b0_m : b0;
                nb_m_blk[oct] = block_table[(m1 * NB2 + m2) * NB0 + m0];

                const long long p1 = (oct & 4) ? b1_p : b1;
                const long long p2 = (oct & 2) ? b2_p : b2;
                const long long p0 = (oct & 1) ? b0_p : b0;
                nb_p_blk[oct] = block_table[(p1 * NB2 + p2) * NB0 + p0];
            }}
        }}
        __syncthreads();

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_self[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

#if SRAM_TILE_FULL
        // ---------- PHASE 1: stage x_cat into SRAM -> compute all ANION rows ----------
        for (int local = (int)threadIdx.x; local < BS3; local += (int)blockDim.x) {{
            const long long cell_idx = blk_cell_base + (long long)local;
            const int cc = read_site_code2(cation_codes_blk, cell_idx);
            smem_code[local] = (unsigned char)cc;
            if (cc != 0) {{
                const long long cat_off = cell_idx * cell_stride + (long long)LOCAL_DIM;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    smem_tile[local * LOCAL_DIM + k] = v_cur[cat_off + (long long)k];
                }}
            }}
        }}
        __syncthreads();

        for (int local = (int)threadIdx.x; local < BS3; local += (int)blockDim.x) {{
            const long long cell_idx = blk_cell_base + (long long)local;
            const long long an_off = cell_idx * cell_stride;
            const int an_code = read_site_code2(anion_codes_blk, cell_idx);
            if (an_code == 0) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    v_old[an_off + (long long)m] = zero_c;
                }}
                continue;
            }}

            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) {{
                x_self[k] = v_cur[an_off + (long long)k];
            }}

            const Cplx* ons_a = onsite_an_tbl + (an_code - 1) * (LOCAL_DIM * LOCAL_DIM);
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                Real sr = (Real)0.0;
                Real si = (Real)0.0;
                const int row_base = m * LOCAL_DIM;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx h = ons_a[row_base + k];
                    const Cplx v = x_self[k];
                    sr += h.x * v.x - h.y * v.y;
                    si += h.x * v.y + h.y * v.x;
                }}
                acc_r[m] = sr;
                acc_i[m] = si;
            }}

            const int l1 = local / BS2;
            const int lrem = local - l1 * BS2;
            const int l2 = lrem / BS;
            const int l0 = lrem - l2 * BS;

            for (int b = 0; b < 4; ++b) {{
                const int d1 = (dp1_b[b] != 0 && l1 == 0) ? 1 : 0;
                const int d2 = (dp2_b[b] != 0 && l2 == 0) ? 1 : 0;
                const int d0 = (dp0_b[b] != 0 && l0 == 0) ? 1 : 0;
                const int oct = (d1 << 2) | (d2 << 1) | d0;

                const int nb_l1 = (dp1_b[b] != 0) ? (d1 ? (BS - 1) : (l1 - 1)) : l1;
                const int nb_l2 = (dp2_b[b] != 0) ? (d2 ? (BS - 1) : (l2 - 1)) : l2;
                const int nb_l0 = (dp0_b[b] != 0) ? (d0 ? (BS - 1) : (l0 - 1)) : l0;
                const int nb_local = (nb_l1 * BS + nb_l2) * BS + nb_l0;

                int nb_code = 0;
                long long nb_cell = -1LL;
                if (oct == 0) {{
                    nb_code = (int)smem_code[nb_local];
                }} else {{
                    const int nb_blk = nb_m_blk[oct];
                    if (nb_blk >= 0) {{
                        nb_cell = (long long)nb_blk * (long long)BS3 + (long long)nb_local;
                        nb_code = read_site_code2(cation_codes_blk, nb_cell);
                    }}
                }}

                if (nb_code == 0) {{
                    if (pass_an_eV != (Real)0.0) {{
                        apply_sp3_passivation_bond(
                            acc_r, acc_i, x_self, pass_an_eV, sx_b[b], sy_b[b], sz_b[b]
                        );
                    }}
                    continue;
                }}

                const Real* hop_b = hop_tbl + (((an_code - 1) * 3 + (nb_code - 1)) * 4 + b) * (N_ORB * N_ORB);
                const Real sm = decode_bond_strain_mult(bond_strain_q, cell_idx, b, strain_scale_max);
                const Real pr = phis[b].x * sm;
                const Real pi = phis[b].y * sm;
                if (oct == 0) {{
                    const int sm_off = nb_local * LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = smem_tile[sm_off + k];
                        x_nb[k].x = pr * v.x - pi * v.y;
                        x_nb[k].y = pr * v.y + pi * v.x;
                    }}
                }} else {{
                    const long long nb_cat_off = nb_cell * cell_stride + (long long)LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = v_cur[nb_cat_off + (long long)k];
                        x_nb[k].x = pr * v.x - pi * v.y;
                        x_nb[k].y = pr * v.y + pi * v.x;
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
                const Cplx old_v = v_old[an_off + (long long)m];
                const Real hr = acc_r[m] - b_shift * x_self[m].x;
                const Real hi = acc_i[m] - b_shift * x_self[m].y;
                const Real nr = two_over_a * hr - old_v.x;
                const Real ni = two_over_a * hi - old_v.y;
                v_old[an_off + (long long)m] = make_cplx(nr, ni);
                if (DO_FUSED) {{
                    const double xr = (double)x_self[m].x;
                    const double xi = (double)x_self[m].y;
                    local_n2 += xr * xr + xi * xi;
                    local_dot += (double)nr * xr + (double)ni * xi;
                }}
            }}
        }}
        __syncthreads();

        // ---------- PHASE 2: stage x_an (+ strain) into SRAM -> compute all CATION rows ----------
        for (int local = (int)threadIdx.x; local < BS3; local += (int)blockDim.x) {{
            const long long cell_idx = blk_cell_base + (long long)local;
            const int ac = read_site_code2(anion_codes_blk, cell_idx);
            smem_code[local] = (unsigned char)ac;
            if (ac != 0) {{
                const long long an_off = cell_idx * cell_stride;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    smem_tile[local * LOCAL_DIM + k] = v_cur[an_off + (long long)k];
                }}
#if HAS_STRAIN
                #pragma unroll
                for (int b = 0; b < 4; ++b) {{
                    smem_strain[local * 4 + b] = bond_strain_q[cell_idx * 4LL + (long long)b];
                }}
#endif
            }}
        }}
        __syncthreads();

        for (int local = (int)threadIdx.x; local < BS3; local += (int)blockDim.x) {{
            const long long cell_idx = blk_cell_base + (long long)local;
            const long long cat_off = cell_idx * cell_stride + (long long)LOCAL_DIM;
            const int cat_code = read_site_code2(cation_codes_blk, cell_idx);
            if (cat_code == 0) {{
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    v_old[cat_off + (long long)m] = zero_c;
                }}
                continue;
            }}

            #pragma unroll
            for (int k = 0; k < LOCAL_DIM; ++k) {{
                x_self[k] = v_cur[cat_off + (long long)k];
            }}

            const Cplx* ons_c = onsite_cat_tbl + (cat_code - 1) * (LOCAL_DIM * LOCAL_DIM);
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                Real sr = (Real)0.0;
                Real si = (Real)0.0;
                const int row_base = m * LOCAL_DIM;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx h = ons_c[row_base + k];
                    const Cplx v = x_self[k];
                    sr += h.x * v.x - h.y * v.y;
                    si += h.x * v.y + h.y * v.x;
                }}
                acc_r[m] = sr;
                acc_i[m] = si;
            }}

            const int l1 = local / BS2;
            const int lrem = local - l1 * BS2;
            const int l2 = lrem / BS;
            const int l0 = lrem - l2 * BS;

            for (int b = 0; b < 4; ++b) {{
                const int d1 = (dp1_b[b] != 0 && (l1 + 1 == BS)) ? 1 : 0;
                const int d2 = (dp2_b[b] != 0 && (l2 + 1 == BS)) ? 1 : 0;
                const int d0 = (dp0_b[b] != 0 && (l0 + 1 == BS)) ? 1 : 0;
                const int oct = (d1 << 2) | (d2 << 1) | d0;

                const int nb_l1 = (dp1_b[b] != 0) ? (d1 ? 0 : (l1 + 1)) : l1;
                const int nb_l2 = (dp2_b[b] != 0) ? (d2 ? 0 : (l2 + 1)) : l2;
                const int nb_l0 = (dp0_b[b] != 0) ? (d0 ? 0 : (l0 + 1)) : l0;
                const int nb_local = (nb_l1 * BS + nb_l2) * BS + nb_l0;

                int nb_code = 0;
                long long nb_cell = -1LL;
                if (oct == 0) {{
                    nb_code = (int)smem_code[nb_local];
                }} else {{
                    const int nb_blk = nb_p_blk[oct];
                    if (nb_blk >= 0) {{
                        nb_cell = (long long)nb_blk * (long long)BS3 + (long long)nb_local;
                        nb_code = read_site_code2(anion_codes_blk, nb_cell);
                    }}
                }}

                if (nb_code == 0) {{
                    if (pass_cat_eV != (Real)0.0) {{
                        apply_sp3_passivation_bond(
                            acc_r, acc_i, x_self, pass_cat_eV, -sx_b[b], -sy_b[b], -sz_b[b]
                        );
                    }}
                    continue;
                }}

                const Real* hop_b = hop_tbl + (((nb_code - 1) * 3 + (cat_code - 1)) * 4 + b) * (N_ORB * N_ORB);
#if HAS_STRAIN
                const Real sm = (oct == 0)
                    ? ((Real)1.0 + ((Real)smem_strain[nb_local * 4 + b] / (Real)127.0) * strain_scale_max)
                    : decode_bond_strain_mult(bond_strain_q, nb_cell, b, strain_scale_max);
#else
                const Real sm = (Real)1.0;
#endif
                const Real pr = phis[b].x * sm;
                const Real pi = phis[b].y * sm;
                if (oct == 0) {{
                    const int sm_off = nb_local * LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = smem_tile[sm_off + k];
                        x_nb[k].x = pr * v.x + pi * v.y;
                        x_nb[k].y = pr * v.y - pi * v.x;
                    }}
                }} else {{
                    const long long nb_an_off = nb_cell * cell_stride;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx v = v_cur[nb_an_off + (long long)k];
                        x_nb[k].x = pr * v.x + pi * v.y;
                        x_nb[k].y = pr * v.y - pi * v.x;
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
                const Cplx old_v = v_old[cat_off + (long long)m];
                const Real hr = acc_r[m] - b_shift * x_self[m].x;
                const Real hi = acc_i[m] - b_shift * x_self[m].y;
                const Real nr = two_over_a * hr - old_v.x;
                const Real ni = two_over_a * hi - old_v.y;
                v_old[cat_off + (long long)m] = make_cplx(nr, ni);
                if (DO_FUSED) {{
                    const double xr = (double)x_self[m].x;
                    const double xi = (double)x_self[m].y;
                    local_n2 += xr * xr + xi * xi;
                    local_dot += (double)nr * xr + (double)ni * xi;
                }}
            }}
        }}
        __syncthreads();
#else
        // ---------- SLIDING 2-PLANE SRAM TILE (<= 40 KiB for c128 / sp3d5s*) ----------
        // Phase 1 (ANION): forward sweep l1 = 0 .. BS-1 (uses planes l1 and l1-1)
        for (int l1 = 0; l1 < BS; ++l1) {{
            const int cur_slot = l1 & 1;
            const int slot_c_base = cur_slot * BS2;
            const int slot_v_base = slot_c_base * LOCAL_DIM;

            for (int p = (int)threadIdx.x; p < BS2; p += (int)blockDim.x) {{
                const int local = l1 * BS2 + p;
                const long long cell_idx = blk_cell_base + (long long)local;
                const int cc = read_site_code2(cation_codes_blk, cell_idx);
                smem_code_plane[slot_c_base + p] = (unsigned char)cc;
                if (cc != 0) {{
                    const long long cat_off = cell_idx * cell_stride + (long long)LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        smem_plane[slot_v_base + p * LOCAL_DIM + k] = v_cur[cat_off + (long long)k];
                    }}
                }}
            }}
            __syncthreads();

            for (int p = (int)threadIdx.x; p < BS2; p += (int)blockDim.x) {{
                const int l2 = p / BS;
                const int l0 = p - l2 * BS;
                const int local = l1 * BS2 + p;
                const long long cell_idx = blk_cell_base + (long long)local;
                const long long an_off = cell_idx * cell_stride;
                const int an_code = read_site_code2(anion_codes_blk, cell_idx);
                if (an_code == 0) {{
                    #pragma unroll
                    for (int m = 0; m < LOCAL_DIM; ++m) {{
                        v_old[an_off + (long long)m] = zero_c;
                    }}
                    continue;
                }}

                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    x_self[k] = v_cur[an_off + (long long)k];
                }}

                const Cplx* ons_a = onsite_an_tbl + (an_code - 1) * (LOCAL_DIM * LOCAL_DIM);
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    Real sr = (Real)0.0;
                    Real si = (Real)0.0;
                    const int row_base = m * LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx h = ons_a[row_base + k];
                        const Cplx v = x_self[k];
                        sr += h.x * v.x - h.y * v.y;
                        si += h.x * v.y + h.y * v.x;
                    }}
                    acc_r[m] = sr;
                    acc_i[m] = si;
                }}

                for (int b = 0; b < 4; ++b) {{
                    const int d1 = (dp1_b[b] != 0 && l1 == 0) ? 1 : 0;
                    const int d2 = (dp2_b[b] != 0 && l2 == 0) ? 1 : 0;
                    const int d0 = (dp0_b[b] != 0 && l0 == 0) ? 1 : 0;
                    const int oct = (d1 << 2) | (d2 << 1) | d0;

                    const int nb_l1 = (dp1_b[b] != 0) ? (d1 ? (BS - 1) : (l1 - 1)) : l1;
                    const int nb_l2 = (dp2_b[b] != 0) ? (d2 ? (BS - 1) : (l2 - 1)) : l2;
                    const int nb_l0 = (dp0_b[b] != 0) ? (d0 ? (BS - 1) : (l0 - 1)) : l0;
                    const int nb_p = nb_l2 * BS + nb_l0;
                    const int nb_slot = nb_l1 & 1;

                    int nb_code = 0;
                    long long nb_cell = -1LL;
                    if (oct == 0) {{
                        nb_code = (int)smem_code_plane[nb_slot * BS2 + nb_p];
                    }} else {{
                        const int nb_blk = nb_m_blk[oct];
                        if (nb_blk >= 0) {{
                            const int nb_local = nb_l1 * BS2 + nb_p;
                            nb_cell = (long long)nb_blk * (long long)BS3 + (long long)nb_local;
                            nb_code = read_site_code2(cation_codes_blk, nb_cell);
                        }}
                    }}

                    if (nb_code == 0) {{
                        if (pass_an_eV != (Real)0.0) {{
                            apply_sp3_passivation_bond(
                                acc_r, acc_i, x_self, pass_an_eV, sx_b[b], sy_b[b], sz_b[b]
                            );
                        }}
                        continue;
                    }}

                    const Real* hop_b = hop_tbl + (((an_code - 1) * 3 + (nb_code - 1)) * 4 + b) * (N_ORB * N_ORB);
                    const Real sm = decode_bond_strain_mult(bond_strain_q, cell_idx, b, strain_scale_max);
                    const Real pr = phis[b].x * sm;
                    const Real pi = phis[b].y * sm;
                    if (oct == 0) {{
                        const int sm_off = (nb_slot * BS2 + nb_p) * LOCAL_DIM;
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = smem_plane[sm_off + k];
                            x_nb[k].x = pr * v.x - pi * v.y;
                            x_nb[k].y = pr * v.y + pi * v.x;
                        }}
                    }} else {{
                        const long long nb_cat_off = nb_cell * cell_stride + (long long)LOCAL_DIM;
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = v_cur[nb_cat_off + (long long)k];
                            x_nb[k].x = pr * v.x - pi * v.y;
                            x_nb[k].y = pr * v.y + pi * v.x;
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
                    const Cplx old_v = v_old[an_off + (long long)m];
                    const Real hr = acc_r[m] - b_shift * x_self[m].x;
                    const Real hi = acc_i[m] - b_shift * x_self[m].y;
                    const Real nr = two_over_a * hr - old_v.x;
                    const Real ni = two_over_a * hi - old_v.y;
                    v_old[an_off + (long long)m] = make_cplx(nr, ni);
                    if (DO_FUSED) {{
                        const double xr = (double)x_self[m].x;
                        const double xi = (double)x_self[m].y;
                        local_n2 += xr * xr + xi * xi;
                        local_dot += (double)nr * xr + (double)ni * xi;
                    }}
                }}
            }}
            __syncthreads();
        }}

        // Phase 2 (CATION): reverse sweep l1 = BS-1 .. 0 (uses planes l1 and l1+1)
        for (int l1 = BS - 1; l1 >= 0; --l1) {{
            const int cur_slot = l1 & 1;
            const int slot_c_base = cur_slot * BS2;
            const int slot_v_base = slot_c_base * LOCAL_DIM;

            for (int p = (int)threadIdx.x; p < BS2; p += (int)blockDim.x) {{
                const int local = l1 * BS2 + p;
                const long long cell_idx = blk_cell_base + (long long)local;
                const int ac = read_site_code2(anion_codes_blk, cell_idx);
                smem_code_plane[slot_c_base + p] = (unsigned char)ac;
                if (ac != 0) {{
                    const long long an_off = cell_idx * cell_stride;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        smem_plane[slot_v_base + p * LOCAL_DIM + k] = v_cur[an_off + (long long)k];
                    }}
#if HAS_STRAIN
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {{
                        smem_strain_plane[(slot_c_base + p) * 4 + b] =
                            bond_strain_q[cell_idx * 4LL + (long long)b];
                    }}
#endif
                }}
            }}
            __syncthreads();

            for (int p = (int)threadIdx.x; p < BS2; p += (int)blockDim.x) {{
                const int l2 = p / BS;
                const int l0 = p - l2 * BS;
                const int local = l1 * BS2 + p;
                const long long cell_idx = blk_cell_base + (long long)local;
                const long long cat_off = cell_idx * cell_stride + (long long)LOCAL_DIM;
                const int cat_code = read_site_code2(cation_codes_blk, cell_idx);
                if (cat_code == 0) {{
                    #pragma unroll
                    for (int m = 0; m < LOCAL_DIM; ++m) {{
                        v_old[cat_off + (long long)m] = zero_c;
                    }}
                    continue;
                }}

                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    x_self[k] = v_cur[cat_off + (long long)k];
                }}

                const Cplx* ons_c = onsite_cat_tbl + (cat_code - 1) * (LOCAL_DIM * LOCAL_DIM);
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    Real sr = (Real)0.0;
                    Real si = (Real)0.0;
                    const int row_base = m * LOCAL_DIM;
                    #pragma unroll
                    for (int k = 0; k < LOCAL_DIM; ++k) {{
                        const Cplx h = ons_c[row_base + k];
                        const Cplx v = x_self[k];
                        sr += h.x * v.x - h.y * v.y;
                        si += h.x * v.y + h.y * v.x;
                    }}
                    acc_r[m] = sr;
                    acc_i[m] = si;
                }}

                for (int b = 0; b < 4; ++b) {{
                    const int d1 = (dp1_b[b] != 0 && (l1 + 1 == BS)) ? 1 : 0;
                    const int d2 = (dp2_b[b] != 0 && (l2 + 1 == BS)) ? 1 : 0;
                    const int d0 = (dp0_b[b] != 0 && (l0 + 1 == BS)) ? 1 : 0;
                    const int oct = (d1 << 2) | (d2 << 1) | d0;

                    const int nb_l1 = (dp1_b[b] != 0) ? (d1 ? 0 : (l1 + 1)) : l1;
                    const int nb_l2 = (dp2_b[b] != 0) ? (d2 ? 0 : (l2 + 1)) : l2;
                    const int nb_l0 = (dp0_b[b] != 0) ? (d0 ? 0 : (l0 + 1)) : l0;
                    const int nb_p = nb_l2 * BS + nb_l0;
                    const int nb_slot = nb_l1 & 1;

                    int nb_code = 0;
                    long long nb_cell = -1LL;
                    if (oct == 0) {{
                        nb_code = (int)smem_code_plane[nb_slot * BS2 + nb_p];
                    }} else {{
                        const int nb_blk = nb_p_blk[oct];
                        if (nb_blk >= 0) {{
                            const int nb_local = nb_l1 * BS2 + nb_p;
                            nb_cell = (long long)nb_blk * (long long)BS3 + (long long)nb_local;
                            nb_code = read_site_code2(anion_codes_blk, nb_cell);
                        }}
                    }}

                    if (nb_code == 0) {{
                        if (pass_cat_eV != (Real)0.0) {{
                            apply_sp3_passivation_bond(
                                acc_r, acc_i, x_self, pass_cat_eV, -sx_b[b], -sy_b[b], -sz_b[b]
                            );
                        }}
                        continue;
                    }}

                    const Real* hop_b = hop_tbl + (((nb_code - 1) * 3 + (cat_code - 1)) * 4 + b) * (N_ORB * N_ORB);
#if HAS_STRAIN
                    const Real sm = (oct == 0)
                        ? ((Real)1.0 + ((Real)smem_strain_plane[(nb_slot * BS2 + nb_p) * 4 + b] / (Real)127.0) * strain_scale_max)
                        : decode_bond_strain_mult(bond_strain_q, nb_cell, b, strain_scale_max);
#else
                    const Real sm = (Real)1.0;
#endif
                    const Real pr = phis[b].x * sm;
                    const Real pi = phis[b].y * sm;
                    if (oct == 0) {{
                        const int sm_off = (nb_slot * BS2 + nb_p) * LOCAL_DIM;
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = smem_plane[sm_off + k];
                            x_nb[k].x = pr * v.x + pi * v.y;
                            x_nb[k].y = pr * v.y - pi * v.x;
                        }}
                    }} else {{
                        const long long nb_an_off = nb_cell * cell_stride;
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = v_cur[nb_an_off + (long long)k];
                            x_nb[k].x = pr * v.x + pi * v.y;
                            x_nb[k].y = pr * v.y - pi * v.x;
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
                    const Cplx old_v = v_old[cat_off + (long long)m];
                    const Real hr = acc_r[m] - b_shift * x_self[m].x;
                    const Real hi = acc_i[m] - b_shift * x_self[m].y;
                    const Real nr = two_over_a * hr - old_v.x;
                    const Real ni = two_over_a * hi - old_v.y;
                    v_old[cat_off + (long long)m] = make_cplx(nr, ni);
                    if (DO_FUSED) {{
                        const double xr = (double)x_self[m].x;
                        const double xi = (double)x_self[m].y;
                        local_n2 += xr * xr + xi * xi;
                        local_dot += (double)nr * xr + (double)ni * xi;
                    }}
                }}
            }}
            __syncthreads();
        }}
#endif
    }}

    if (DO_FUSED) {{
        block_reduce_add_pair_f64(local_n2, local_dot, norm2_dev, dot_dev);
    }} else {{
        (void)local_n2; (void)local_dot; (void)norm2_dev; (void)dot_dev;
    }}
}}

extern "C" __global__ void zb_bs_cheb_step_sram(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real strain_scale_max,
    const Real two_over_a,
    const Real b_shift
) {{
    zb_bs_cheb_sram_body<false>(
        v_cur, v_old, block_table, block_coords, anion_codes_blk, cation_codes_blk, bond_strain_q,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        n_occ_blocks, NB1, NB2, NB0, pass_an_eV, pass_cat_eV, strain_scale_max,
        two_over_a, b_shift, nullptr, nullptr
    );
}}

extern "C" __global__ void zb_bs_cheb_step_sram_fused(
    const Cplx* __restrict__ v_cur,
    Cplx* __restrict__ v_old,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real strain_scale_max,
    const Real two_over_a,
    const Real b_shift,
    double* __restrict__ norm2_dev,
    double* __restrict__ dot_dev
) {{
    zb_bs_cheb_sram_body<true>(
        v_cur, v_old, block_table, block_coords, anion_codes_blk, cation_codes_blk, bond_strain_q,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        n_occ_blocks, NB1, NB2, NB0, pass_an_eV, pass_cat_eV, strain_scale_max,
        two_over_a, b_shift, norm2_dev, dot_dev
    );
}}

// =========================================================================
// 3. BATCHED BLOCK-SPARSE spMMVM (ChebFD & Hutch++)
// =========================================================================

template <bool DO_CHEB>
static __device__ __forceinline__ void zb_bs_batch_body(
    const Cplx* __restrict__ X,
    Cplx* __restrict__ Y,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const long long B_vec,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real strain_scale_max,
    const Real two_over_a,
    const Real b_shift
) {{
    const long long n_occ_prim = n_occ_blocks * (long long)BS3;
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long vec_stride = n_occ_prim * cell_stride;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;

    const Cplx phis[4] = {{bond_phases[0], bond_phases[1], bond_phases[2], bond_phases[3]}};
    const int dp1_b[4] = {{0, 0, -1, -1}};
    const int dp2_b[4] = {{0, -1, 0, -1}};
    const int dp0_b[4] = {{0, -1, -1, -1}};
    const int sx_b[4] = {{+1, +1, -1, -1}};
    const int sy_b[4] = {{+1, -1, +1, -1}};
    const int sz_b[4] = {{+1, -1, -1, +1}};
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    for (long long cell_idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         cell_idx < n_occ_prim;
         cell_idx += stride) {{
        const int an_code = read_site_code2(anion_codes_blk, cell_idx);
        const int cat_code = read_site_code2(cation_codes_blk, cell_idx);
        const long long an_cell_off = cell_idx * cell_stride;
        const long long cat_cell_off = an_cell_off + (long long)LOCAL_DIM;

        if (an_code == 0 && cat_code == 0) {{
            for (long long bv = 0; bv < B_vec; ++bv) {{
                Cplx* y = Y + bv * vec_stride;
                #pragma unroll
                for (int m = 0; m < LOCAL_DIM; ++m) {{
                    y[an_cell_off + (long long)m] = zero_c;
                    y[cat_cell_off + (long long)m] = zero_c;
                }}
            }}
            continue;
        }}

        // Amortize ALL block-table lookups, 2-bit masks, and int8 strains across B_vec!
        const long long blk = cell_idx / (long long)BS3;
        const int local = (int)(cell_idx - blk * (long long)BS3);
        const int l1 = local / BS2;
        const int lrem = local - l1 * BS2;
        const int l2 = lrem / BS;
        const int l0 = lrem - l2 * BS;

        const long long b1 = (long long)block_coords[blk * 3LL + 0LL];
        const long long b2 = (long long)block_coords[blk * 3LL + 1LL];
        const long long b0 = (long long)block_coords[blk * 3LL + 2LL];

        long long an_nb[4];
        long long cat_nb[4];
        int an_nb_code[4];
        int cat_nb_code[4];
        Real an_sm[4];
        Real cat_sm[4];

        an_nb[0] = cell_idx;
        an_nb_code[0] = cat_code;
        an_sm[0] = (an_code != 0 && cat_code != 0)
            ? decode_bond_strain_mult(bond_strain_q, cell_idx, 0, strain_scale_max)
            : (Real)1.0;

        cat_nb[0] = cell_idx;
        cat_nb_code[0] = an_code;
        cat_sm[0] = an_sm[0];

        for (int b = 1; b < 4; ++b) {{
            if (an_code != 0) {{
                const long long nb_c = lookup_bs_neighbor_cell(
                    block_table, NB1, NB2, NB0, blk, b1, b2, b0, l1, l2, l0,
                    dp1_b[b], dp2_b[b], dp0_b[b]
                );
                an_nb[b] = nb_c;
                an_nb_code[b] = (nb_c < 0LL) ? 0 : read_site_code2(cation_codes_blk, nb_c);
                an_sm[b] = (an_nb_code[b] != 0)
                    ? decode_bond_strain_mult(bond_strain_q, cell_idx, b, strain_scale_max)
                    : (Real)1.0;
            }} else {{
                an_nb[b] = -1LL;
                an_nb_code[b] = 0;
                an_sm[b] = (Real)1.0;
            }}

            if (cat_code != 0) {{
                const long long nb_a = lookup_bs_neighbor_cell(
                    block_table, NB1, NB2, NB0, blk, b1, b2, b0, l1, l2, l0,
                    -dp1_b[b], -dp2_b[b], -dp0_b[b]
                );
                cat_nb[b] = nb_a;
                cat_nb_code[b] = (nb_a < 0LL) ? 0 : read_site_code2(anion_codes_blk, nb_a);
                cat_sm[b] = (cat_nb_code[b] != 0)
                    ? decode_bond_strain_mult(bond_strain_q, nb_a, b, strain_scale_max)
                    : (Real)1.0;
            }} else {{
                cat_nb[b] = -1LL;
                cat_nb_code[b] = 0;
                cat_sm[b] = (Real)1.0;
            }}
        }}

        const Cplx* ons_a = (an_code != 0) ? (onsite_an_tbl + (an_code - 1) * (LOCAL_DIM * LOCAL_DIM)) : nullptr;
        const Cplx* ons_c = (cat_code != 0) ? (onsite_cat_tbl + (cat_code - 1) * (LOCAL_DIM * LOCAL_DIM)) : nullptr;

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_an_self[LOCAL_DIM];
        Cplx x_cat_self[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        for (long long bv = 0; bv < B_vec; ++bv) {{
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

            // ANION row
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
                    const Real pr = phis[b].x * an_sm[b];
                    const Real pi = phis[b].y * an_sm[b];
                    if (b == 0) {{
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = x_cat_self[k];
                            x_nb[k].x = pr * v.x - pi * v.y;
                            x_nb[k].y = pr * v.y + pi * v.x;
                        }}
                    }} else {{
                        const long long nb_cat_off = an_nb[b] * cell_stride + (long long)LOCAL_DIM;
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = x[nb_cat_off + (long long)k];
                            x_nb[k].x = pr * v.x - pi * v.y;
                            x_nb[k].y = pr * v.y + pi * v.x;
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

            // CATION row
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
                    const Real pr = phis[b].x * cat_sm[b];
                    const Real pi = phis[b].y * cat_sm[b];
                    if (b == 0) {{
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = x_an_self[k];
                            x_nb[k].x = pr * v.x + pi * v.y;
                            x_nb[k].y = pr * v.y - pi * v.x;
                        }}
                    }} else {{
                        const long long nb_an_off = cat_nb[b] * cell_stride;
                        #pragma unroll
                        for (int k = 0; k < LOCAL_DIM; ++k) {{
                            const Cplx v = x[nb_an_off + (long long)k];
                            x_nb[k].x = pr * v.x + pi * v.y;
                            x_nb[k].y = pr * v.y - pi * v.x;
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

extern "C" __global__ void zb_bs_matvec_batch(
    const Cplx* __restrict__ X,
    Cplx* __restrict__ Y,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const long long B_vec,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real strain_scale_max
) {{
    zb_bs_batch_body<false>(
        X, Y, block_table, block_coords, anion_codes_blk, cation_codes_blk, bond_strain_q,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        n_occ_blocks, NB1, NB2, NB0, B_vec, pass_an_eV, pass_cat_eV, strain_scale_max,
        (Real)0.0, (Real)0.0
    );
}}

extern "C" __global__ void zb_bs_cheb_step_batch(
    const Cplx* __restrict__ V_cur,
    Cplx* __restrict__ V_old,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Cplx* __restrict__ onsite_an_tbl,
    const Cplx* __restrict__ onsite_cat_tbl,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const long long B_vec,
    const Real pass_an_eV,
    const Real pass_cat_eV,
    const Real strain_scale_max,
    const Real two_over_a,
    const Real b_shift
) {{
    zb_bs_batch_body<true>(
        V_cur, V_old, block_table, block_coords, anion_codes_blk, cation_codes_blk, bond_strain_q,
        onsite_an_tbl, onsite_cat_tbl, hop_tbl, bond_phases,
        n_occ_blocks, NB1, NB2, NB0, B_vec, pass_an_eV, pass_cat_eV, strain_scale_max,
        two_over_a, b_shift
    );
}}

// =========================================================================
// 4. EXACT HERMITIAN VELOCITY OPERATOR v_alpha = i [H, r_alpha] + int8 STRAIN
// =========================================================================

extern "C" __global__ void zb_bs_velocity(
    const Cplx* __restrict__ x,
    Cplx* __restrict__ y,
    const int* __restrict__ block_table,
    const int* __restrict__ block_coords,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const signed char* __restrict__ bond_strain_q,
    const Real* __restrict__ hop_tbl,
    const Cplx* __restrict__ bond_phases,
    const long long n_occ_blocks,
    const long long NB1,
    const long long NB2,
    const long long NB0,
    const int axis,
    const Real a_ref_A,
    const Real strain_scale_max
) {{
    const long long n_occ_prim = n_occ_blocks * (long long)BS3;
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
    const int dp1_b[4] = {{0, 0, -1, -1}};
    const int dp2_b[4] = {{0, -1, 0, -1}};
    const int dp0_b[4] = {{0, -1, -1, -1}};
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    for (long long cell_idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         cell_idx < n_occ_prim;
         cell_idx += stride) {{
        const int an_code = read_site_code2(anion_codes_blk, cell_idx);
        const int cat_code = read_site_code2(cation_codes_blk, cell_idx);
        const long long an_off = cell_idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;

        if (an_code == 0 && cat_code == 0) {{
            #pragma unroll
            for (int m = 0; m < LOCAL_DIM; ++m) {{
                y[an_off + (long long)m] = zero_c;
                y[cat_off + (long long)m] = zero_c;
            }}
            continue;
        }}

        const long long blk = cell_idx / (long long)BS3;
        const int local = (int)(cell_idx - blk * (long long)BS3);
        const int l1 = local / BS2;
        const int lrem = local - l1 * BS2;
        const int l2 = lrem / BS;
        const int l0 = lrem - l2 * BS;

        const long long b1 = (long long)block_coords[blk * 3LL + 0LL];
        const long long b2 = (long long)block_coords[blk * 3LL + 1LL];
        const long long b0 = (long long)block_coords[blk * 3LL + 2LL];

        Real acc_r[LOCAL_DIM];
        Real acc_i[LOCAL_DIM];
        Cplx x_nb[LOCAL_DIM];

        // ANION row (onsite strictly zero)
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
                const long long nb_cell = (b == 0)
                    ? cell_idx
                    : lookup_bs_neighbor_cell(
                        block_table, NB1, NB2, NB0, blk, b1, b2, b0, l1, l2, l0,
                        dp1_b[b], dp2_b[b], dp0_b[b]
                    );
                const int nb_code = (nb_cell < 0LL)
                    ? 0
                    : ((b == 0) ? cat_code : read_site_code2(cation_codes_blk, nb_cell));
                if (nb_code == 0) continue;

                const Real* hop_b = hop_tbl + (((an_code - 1) * 3 + (nb_code - 1)) * 4 + b) * (N_ORB * N_ORB);
                const long long nb_cat_off = nb_cell * cell_stride + (long long)LOCAL_DIM;
                const Real sm = decode_bond_strain_mult(bond_strain_q, cell_idx, b, strain_scale_max);
                const Real pr = eff_phis[b].x * sm;
                const Real pi = eff_phis[b].y * sm;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx v = x[nb_cat_off + (long long)k];
                    x_nb[k].x = pr * v.x - pi * v.y;
                    x_nb[k].y = pr * v.y + pi * v.x;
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

        // CATION row (onsite strictly zero)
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
                const long long nb_cell = (b == 0)
                    ? cell_idx
                    : lookup_bs_neighbor_cell(
                        block_table, NB1, NB2, NB0, blk, b1, b2, b0, l1, l2, l0,
                        -dp1_b[b], -dp2_b[b], -dp0_b[b]
                    );
                const int nb_code = (nb_cell < 0LL)
                    ? 0
                    : ((b == 0) ? an_code : read_site_code2(anion_codes_blk, nb_cell));
                if (nb_code == 0) continue;

                const Real* hop_b = hop_tbl + (((nb_code - 1) * 3 + (cat_code - 1)) * 4 + b) * (N_ORB * N_ORB);
                const long long nb_an_off = nb_cell * cell_stride;
                const Real sm = decode_bond_strain_mult(bond_strain_q, nb_cell, b, strain_scale_max);
                const Real pr = eff_phis[b].x * sm;
                const Real pi = eff_phis[b].y * sm;
                #pragma unroll
                for (int k = 0; k < LOCAL_DIM; ++k) {{
                    const Cplx v = x[nb_an_off + (long long)k];
                    x_nb[k].x = pr * v.x + pi * v.y;
                    x_nb[k].y = pr * v.y - pi * v.x;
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

// =========================================================================
// 5. INTRA-BLOCK VACUUM ZEROING KERNEL
// =========================================================================

extern "C" __global__ void zb_bs_zero_vacuum(
    Cplx* __restrict__ X,
    const unsigned char* __restrict__ anion_codes_blk,
    const unsigned char* __restrict__ cation_codes_blk,
    const long long n_occ_prim,
    const long long B_vec
) {{
    const long long cell_stride = 2LL * (long long)LOCAL_DIM;
    const long long vec_stride = n_occ_prim * cell_stride;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const Cplx zero_c = make_cplx((Real)0.0, (Real)0.0);

    for (long long cell_idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         cell_idx < n_occ_prim;
         cell_idx += stride) {{
        const int an_code = read_site_code2(anion_codes_blk, cell_idx);
        const int cat_code = read_site_code2(cation_codes_blk, cell_idx);
        if (an_code != 0 && cat_code != 0) continue;
        const long long an_off = cell_idx * cell_stride;
        const long long cat_off = an_off + (long long)LOCAL_DIM;
        for (long long bv = 0; bv < B_vec; ++bv) {{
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


def build_block_sparse_cuda_source(
    dtype: Any = np.complex64,
    *,
    block_size: int = 8,
    n_orb: int = 5,
    n_spin: int = 2,
    has_strain: bool = False,
    sram_tile_full: Optional[bool] = None,
    idx_s: Optional[int] = None,
    idx_px: Optional[int] = None,
    idx_py: Optional[int] = None,
    idx_pz: Optional[int] = None,
) -> str:
    """Render the 64-bit-indexed block-sparse + int8 strain + SRAM-tiled CUDA C++ kernel source."""
    dt = np.dtype(dtype)
    if dt == np.dtype(np.complex64):
        real_t, cplx_t, make_cplx = "float", "float2", "make_float2"
    elif dt == np.dtype(np.complex128):
        real_t, cplx_t, make_cplx = "double", "double2", "make_double2"
    else:
        raise ValueError(
            f"Unsupported CUDA kernel dtype {dtype!r}; expected complex64 or complex128."
        )
    bs = int(block_size)
    no = int(n_orb)
    ns = int(n_spin)
    if bs < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}.")
    if no < 1 or ns not in (1, 2):
        raise ValueError(
            f"Invalid (n_orb={n_orb}, n_spin={n_spin}); require n_orb >= 1 and n_spin in (1, 2)."
        )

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

    local_dim = no * ns
    full_smem_bytes = (bs ** 3) * local_dim * dt.itemsize + (bs ** 3) * (5 if has_strain else 1)
    use_full = (full_smem_bytes <= _SRAM_FULL_LIMIT_BYTES) if sram_tile_full is None else bool(sram_tile_full)

    return _CUDA_BLOCK_SPARSE_TEMPLATE.format(
        n_orb=no,
        n_spin=ns,
        idx_s=is_,
        idx_px=ipx,
        idx_py=ipy,
        idx_pz=ipz,
        block_size=bs,
        has_strain=1 if has_strain else 0,
        sram_tile_full=1 if use_full else 0,
        real_t=real_t,
        cplx_t=cplx_t,
        make_cplx=make_cplx,
    )


# ---------------------------------------------------------------------------
# BlockSparseZincblendeStencil
# ---------------------------------------------------------------------------

class BlockSparseZincblendeStencil:
    """8x8x8 block-sparse void-skipping zincblende stencil with optional ``int8`` bond strain.

    Drop-in ``MatrixFreeStencilProtocol`` replacement for ``MatrixFreeZincblendeStencil``
    that allocates state vectors ONLY for occupied ``B x B x B`` macro-blocks
    (``dimension = n_occ_blocks * B^3 * 2 * local_dim``), skipping empty vacuum/ligand
    void blocks completely in both VRAM and CUDA warp launches.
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
        morphology: str = "block_sparse_qd",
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
        bond_strain_q: Optional[np.ndarray] = None,
        strain_scale_max: float = 0.25,
        use_sram_kernel: bool = False,
        _anion_code_counts: Optional[Tuple[int, int, int, int]] = None,
        _cation_code_counts: Optional[Tuple[int, int, int, int]] = None,
        _n_intra_block_vac: Optional[int] = None,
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
        self.box_n_prim: int = int(2 * nx) * int(2 * ny) * int(nz)
        self.box_equivalent_atoms: int = 2 * self.box_n_prim

        bs = resolve_block_size(self.grid_shape, block_size)
        self.block_size: int = bs
        self.block_cells: int = bs * bs * bs
        nb1, nb2, nb0 = self.grid_shape[0] // bs, self.grid_shape[1] // bs, self.grid_shape[2] // bs
        self.block_grid_shape: Tuple[int, int, int] = (nb1, nb2, nb0)
        self.n_total_blocks: int = nb1 * nb2 * nb0

        bt = np.ascontiguousarray(block_table, dtype=np.int32)
        if bt.shape != self.block_grid_shape:
            raise ValueError(
                f"block_table shape {bt.shape} != block_grid_shape {self.block_grid_shape}."
            )
        bc = np.ascontiguousarray(block_coords, dtype=np.int32)
        if bc.ndim != 2 or bc.shape[1] != 3:
            raise ValueError(f"block_coords must have shape (n_occ_blocks, 3), got {bc.shape}.")
        n_occ = int(bc.shape[0])
        if n_occ < 1 or n_occ > self.n_total_blocks:
            raise ValueError(
                f"n_occ_blocks={n_occ} out of valid range [1, {self.n_total_blocks}]."
            )

        self.block_table: np.ndarray = bt
        self.block_coords: np.ndarray = bc
        self.n_occ_blocks: int = n_occ
        self.n_void_blocks: int = self.n_total_blocks - n_occ

        # Compact occupied-block dimensions (zero VRAM allocated for void blocks!)
        self.n_prim: int = n_occ * self.block_cells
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
        self.use_sram_kernel: bool = bool(use_sram_kernel)

        all_anions = tuple(params.anions) if params.anions is not None else (params.anion,)
        self.core_anion: str = all_anions[0] if core_anion is None else str(core_anion)
        self.barrier_anion: str = (
            (all_anions[1] if len(all_anions) > 1 else all_anions[0])
            if barrier_anion is None
            else str(barrier_anion)
        )
        if self.core_anion not in all_anions:
            raise ValueError(
                f"core_anion={self.core_anion!r} not in params anions={all_anions}."
            )
        if self.barrier_anion not in all_anions:
            raise ValueError(
                f"barrier_anion={self.barrier_anion!r} not in params anions={all_anions}."
            )
        self.anion: str = self.core_anion
        self.core_cation: str = params.cations[0] if core_cation is None else str(core_cation)
        self.barrier_cation: str = (
            (params.cations[1] if len(params.cations) > 1 else params.cations[0])
            if barrier_cation is None
            else str(barrier_cation)
        )
        if self.core_cation not in params.cations:
            raise ValueError(
                f"core_cation={self.core_cation!r} not in params.cations={params.cations}."
            )
        if self.barrier_cation not in params.cations:
            raise ValueError(
                f"barrier_cation={self.barrier_cation!r} not in params.cations={params.cations}."
            )

        self._idx_s: int = self.orbitals.index("s") if "s" in self.orbitals else -1
        self._idx_px: int = self.orbitals.index("px") if "px" in self.orbitals else -1
        self._idx_py: int = self.orbitals.index("py") if "py" in self.orbitals else -1
        self._idx_pz: int = self.orbitals.index("pz") if "pz" in self.orbitals else -1

        self.anion_codes_blk: np.ndarray = _sanitize_2bit_packed(
            anion_codes_blk, self.n_prim, "anion_codes_blk"
        )
        self.cation_codes_blk: np.ndarray = _sanitize_2bit_packed(
            cation_codes_blk, self.n_prim, "cation_codes_blk"
        )

        # Compute exact code counts across full box and intra-block vacuum count
        if _anion_code_counts is not None and _cation_code_counts is not None and _n_intra_block_vac is not None:
            self._anion_code_counts = tuple(int(v) for v in _anion_code_counts)  # type: ignore[assignment]
            self._cation_code_counts = tuple(int(v) for v in _cation_code_counts)  # type: ignore[assignment]
            self._n_intra_block_vac = int(_n_intra_block_vac)
        else:
            a0_occ, a1, a2, a3 = count_2bit_codes(self.anion_codes_blk, self.n_prim)
            c0_occ, c1, c2, c3 = count_2bit_codes(self.cation_codes_blk, self.n_prim)
            void_cells = self.n_void_blocks * self.block_cells
            self._anion_code_counts = (a0_occ + void_cells, a1, a2, a3)
            self._cation_code_counts = (c0_occ + void_cells, c1, c2, c3)
            self._n_intra_block_vac = a0_occ + c0_occ

        n_vac_an, _, n_shell_an, _ = self._anion_code_counts
        n_vac_cat, _, n_shell_cat, n_surf_cat = self._cation_code_counts
        self._n_active_atoms: int = self.box_equivalent_atoms - (n_vac_an + n_vac_cat)
        self._has_vacuum: bool = (n_vac_an + n_vac_cat) > 0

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
        self._n_barrier_cations: int = int(
            n_shell_cat + (n_surf_cat if self._surface_is_shell else 0)
        )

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

        if (self.passivation_anion_shift_eV != 0.0 or self.passivation_cation_shift_eV != 0.0) and (
            min(self._idx_s, self._idx_px, self._idx_py, self._idx_pz) < 0
        ):
            raise ValueError(
                "Non-zero missing-bond sp3 passivation_shift_eV requires s, px, py, pz in orbitals; "
                f"got orbitals={self.orbitals}."
            )

        # Quantized int8 per-bond strain table (optional)
        self.bond_strain_q: Optional[np.ndarray] = None
        self.strain_scale_max: float = 0.25
        self._set_bond_strain_internal(bond_strain_q, strain_scale_max)

        # Exact onsite + atomic SOC blocks (local_dim, local_dim) complex128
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

        # Exact real spin-diagonal bond hopping tables for all 4 species pairs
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
                        params,
                        el_a,
                        el_c,
                        dv,
                        dist_A,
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
                raise ValueError(
                    f"onsite_anion_wall must have shape {(self.local_dim, self.local_dim)}."
                )
            if float(np.max(np.abs(ons_an_wall - ons_an_wall.conj().T))) > 1e-12:
                raise ValueError("onsite_anion_wall must be Hermitian.")

        if onsite_anion_surface is None:
            ons_an_surf = (ons_an_wall if self._surface_is_shell else self.onsite_anion) + (
                self.surface_anion_shift_eV * eye_loc
            )
        else:
            ons_an_surf = np.ascontiguousarray(onsite_anion_surface, dtype=np.complex128)
            if ons_an_surf.shape != (self.local_dim, self.local_dim):
                raise ValueError(
                    f"onsite_anion_surface must have shape {(self.local_dim, self.local_dim)}."
                )
            if float(np.max(np.abs(ons_an_surf - ons_an_surf.conj().T))) > 1e-12:
                raise ValueError("onsite_anion_surface must be Hermitian.")

        if onsite_cation_surface is None:
            ons_cat_surf = (self.onsite_wall if self._surface_is_shell else self.onsite_core) + (
                self.surface_cation_shift_eV * eye_loc
            )
        else:
            ons_cat_surf = np.ascontiguousarray(onsite_cation_surface, dtype=np.complex128)
            if ons_cat_surf.shape != (self.local_dim, self.local_dim):
                raise ValueError(
                    f"onsite_cation_surface must have shape {(self.local_dim, self.local_dim)}."
                )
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

        # Spin-expanded real hopping blocks for vectorized CPU BLAS matvecs
        spin_eye = np.eye(self.spin, dtype=np.float64)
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

        if min(self._idx_s, self._idx_px, self._idx_py, self._idx_pz) >= 0:
            self._sp3_proj_an_unit: Optional[np.ndarray] = np.ascontiguousarray(
                np.stack(
                    [
                        _sp3_hybrid_projector(
                            self.orbitals,
                            self.spin,
                            int(ZB_BOND_SIGNS[b, 0]),
                            int(ZB_BOND_SIGNS[b, 1]),
                            int(ZB_BOND_SIGNS[b, 2]),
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
                            self.orbitals,
                            self.spin,
                            -int(ZB_BOND_SIGNS[b, 0]),
                            -int(ZB_BOND_SIGNS[b, 1]),
                            -int(ZB_BOND_SIGNS[b, 2]),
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

        # Lazy CPU neighbor-gather cache (only materialized when CPU matvec is called)
        self._cpu_nb_cache: Optional[Dict[str, Any]] = None
        # Lazy CSR mapping cache
        self._csr_map_cache: Dict[Tuple[int, Tuple[float, float, float]], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}

        # Lazy GPU state
        self._on_gpu: bool = False
        self._gpu_block_table: Any = None
        self._gpu_block_coords: Any = None
        self._gpu_anion_codes_blk: Any = None
        self._gpu_cation_codes_blk: Any = None
        self._gpu_bond_strain_q: Any = None
        self._gpu_dummy_strain: Any = None
        self._gpu_tables: Dict[str, Dict[str, Any]] = {}
        self._gpu_kernels: Dict[Tuple[str, bool], Dict[str, Any]] = {}

        self.k_frac: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._is_gamma: bool = True
        self.bond_phases: np.ndarray = np.ones(4, dtype=np.complex128)
        self.set_k_frac(k_frac)

    def _set_bond_strain_internal(
        self,
        bond_strain_q: Optional[np.ndarray],
        strain_scale_max: float,
    ) -> None:
        smax = float(strain_scale_max)
        if not (math.isfinite(smax) and smax >= 0.0):
            raise ValueError(f"strain_scale_max must be finite and >= 0, got {strain_scale_max!r}.")
        self.strain_scale_max = smax

        if bond_strain_q is None:
            self.bond_strain_q = None
            return

        arr = np.asarray(bond_strain_q)
        if arr.dtype != np.dtype(np.int8):
            raise TypeError(f"bond_strain_q must have dtype int8, got {arr.dtype}.")
        expected_blk = (self.n_occ_blocks, self.block_cells, 4)
        expected_dense = (*self.grid_shape, 4)
        if arr.shape == expected_blk:
            self.bond_strain_q = np.ascontiguousarray(arr, dtype=np.int8)
        elif arr.shape == (self.n_prim, 4):
            self.bond_strain_q = np.ascontiguousarray(arr.reshape(expected_blk), dtype=np.int8)
        elif arr.shape == expected_dense:
            self.bond_strain_q = _compact_dense_strain_grid(arr, self.block_coords, self.block_size)
        else:
            raise ValueError(
                f"bond_strain_q must have shape {expected_blk}, {(self.n_prim, 4)}, "
                f"or dense {expected_dense}; got {arr.shape}."
            )

    def set_bond_strain(
        self,
        bond_strain_q: Optional[np.ndarray],
        strain_scale_max: float = 0.25,
    ) -> None:
        """Attach or replace the quantized ``int8`` per-bond Harrison strain table."""
        self._set_bond_strain_internal(bond_strain_q, strain_scale_max)
        if self._on_gpu:
            cp = _import_cupy()
            if self.bond_strain_q is not None:
                self._gpu_bond_strain_q = cp.asarray(self.bond_strain_q, dtype=cp.int8)
            else:
                self._gpu_bond_strain_q = None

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
        block_size: Optional[int] = None,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        a_ref_A: float = REFERENCE_A_ANGSTROM,
        spin: bool = True,
        atomic_soc: Optional[bool] = None,
        use_harrison_scaling: bool = False,
        core_cation: Optional[str] = None,
        barrier_cation: Optional[str] = None,
        core_anion: Optional[str] = None,
        barrier_anion: Optional[str] = None,
        morphology: str = "block_sparse_2bit",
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
        bond_strain_q: Optional[np.ndarray] = None,
        strain_scale_max: float = 0.25,
        use_sram_kernel: bool = False,
    ) -> "BlockSparseZincblendeStencil":
        """Build an ``8x8x8`` (or auto-``B``) block-sparse void-skipping stencil from packed 2-bit masks."""
        p = get_sk_preset(params) if isinstance(params, str) else params
        if not isinstance(p, ZincblendeSKParams):
            raise TypeError("params must be a ZincblendeSKParams instance or preset name.")
        rep_arr = _normalize_repeat(repeat)
        nx, ny, nz = int(rep_arr[0]), int(rep_arr[1]), int(rep_arr[2])
        if (nx % nz != 0) or (ny % nz != 0):
            raise ValueError(
                f"Primitive-FCC stencil requires nz dividing nx and ny; got repeat={(nx, ny, nz)}."
            )
        grid_shape = (2 * nx, 2 * ny, nz)
        n_prim_box = grid_shape[0] * grid_shape[1] * grid_shape[2]
        an_clean = _sanitize_2bit_packed(anion_codes, n_prim_box, "anion_codes")
        cat_clean = _sanitize_2bit_packed(cation_codes, n_prim_box, "cation_codes")

        bs = resolve_block_size(grid_shape, block_size)
        (
            block_table,
            block_coords,
            an_blk,
            cat_blk,
            an_counts,
            cat_counts,
            n_intra_vac,
        ) = _pack_2bit_into_blocks(an_clean, cat_clean, grid_shape, bs)

        return cls(
            (nx, ny, nz),
            bs,
            block_table,
            block_coords,
            an_blk,
            cat_blk,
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
            bond_strain_q=bond_strain_q,
            strain_scale_max=strain_scale_max,
            use_sram_kernel=use_sram_kernel,
            _anion_code_counts=an_counts,
            _cation_code_counts=cat_counts,
            _n_intra_block_vac=n_intra_vac,
        )

    @classmethod
    def from_qd_mask(
        cls,
        qd_mask: QDMaskResult,
        params: ZincblendeSKParams | str = HALASZ_BALENTS_2012_SP3S_STAR,
        *,
        block_size: Optional[int] = None,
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
        bond_strain_q: Optional[np.ndarray] = None,
        strain_scale_max: float = 0.25,
        use_sram_kernel: bool = False,
    ) -> "BlockSparseZincblendeStencil":
        """Build a ``BlockSparseZincblendeStencil`` directly from a ``QDMaskResult``."""
        if not isinstance(qd_mask, QDMaskResult):
            raise TypeError(f"qd_mask must be a QDMaskResult, got {type(qd_mask).__name__}.")
        if qd_mask.lattice != "zincblende":
            raise ValueError(
                f"BlockSparseZincblendeStencil requires lattice='zincblende', got {qd_mask.lattice!r}."
            )
        eff_surf_mat = qd_mask.surface_material if str(surface_material).strip().lower() == "auto" else surface_material
        return cls.from_2bit_masks(
            qd_mask.repeat,
            qd_mask.anion_codes,
            qd_mask.cation_codes,
            params=params,
            block_size=block_size,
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
            bond_strain_q=bond_strain_q,
            strain_scale_max=strain_scale_max,
            use_sram_kernel=use_sram_kernel,
        )

    @classmethod
    def from_dense_stencil(
        cls,
        dense: MatrixFreeZincblendeStencil,
        *,
        block_size: Optional[int] = None,
        bond_strain_q: Optional[np.ndarray] = None,
        strain_scale_max: float = 0.25,
        use_sram_kernel: bool = False,
    ) -> "BlockSparseZincblendeStencil":
        """Convert a dense ``MatrixFreeZincblendeStencil`` (1-bit or 2-bit) into block-sparse form."""
        if not isinstance(dense, MatrixFreeZincblendeStencil):
            raise TypeError(
                f"dense must be a MatrixFreeZincblendeStencil, got {type(dense).__name__}."
            )
        if dense.is_2bit:
            assert dense.anion_codes is not None and dense.cation_codes is not None
            an_codes = dense.anion_codes
            cat_codes = dense.cation_codes
        else:
            an_codes = pack_2bit(np.full(dense.n_prim, SITE_CORE, dtype=np.uint8))
            cat_wall = dense.unpack_cation_mask().ravel()
            cat_codes = pack_2bit(np.where(cat_wall, np.uint8(SITE_SHELL), np.uint8(SITE_CORE)))
        return cls.from_2bit_masks(
            dense.repeat,
            an_codes,
            cat_codes,
            params=dense.params,
            block_size=block_size,
            k_frac=dense.k_frac,
            a_ref_A=dense.a_ref_A,
            spin=(dense.spin == 2),
            atomic_soc=dense.atomic_soc,
            use_harrison_scaling=dense.use_harrison_scaling,
            core_cation=dense.core_cation,
            barrier_cation=dense.barrier_cation,
            core_anion=dense.core_anion,
            barrier_anion=dense.barrier_anion,
            morphology=dense.morphology,
            nominal_dimensions_A=dense.nominal_dimensions_A,
            passivation_shift_eV=dense.passivation_shift_eV,
            passivation_anion_shift_eV=dense.passivation_anion_shift_eV,
            passivation_cation_shift_eV=dense.passivation_cation_shift_eV,
            surface_anion_shift_eV=dense.surface_anion_shift_eV,
            surface_cation_shift_eV=dense.surface_cation_shift_eV,
            surface_material="shell" if dense._surface_is_shell else "core",
            onsite_anion_wall=dense.onsite_anion_wall,
            onsite_anion_surface=dense.onsite_anion_surface,
            onsite_cation_surface=dense.onsite_cation_surface,
            hop_surface=dense.hop_surface if dense._custom_hop_surface else None,
            bond_strain_q=bond_strain_q,
            strain_scale_max=strain_scale_max,
            use_sram_kernel=use_sram_kernel,
        )

    @classmethod
    def from_supercell(
        cls,
        model: AtomisticSKModel,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        block_size: Optional[int] = None,
        bond_strain_q: Optional[np.ndarray] = None,
        strain_scale_max: float = 0.25,
        use_sram_kernel: bool = False,
    ) -> "BlockSparseZincblendeStencil":
        """Build a block-sparse stencil matching an ``AtomisticSKModel`` (optionally with VFF strain)."""
        dense = MatrixFreeZincblendeStencil.from_supercell(model, k_frac=k_frac)
        return cls.from_dense_stencil(
            dense,
            block_size=block_size,
            bond_strain_q=bond_strain_q,
            strain_scale_max=strain_scale_max,
            use_sram_kernel=use_sram_kernel,
        )

    # -----------------------------------------------------------------------
    # k-point / Bloch phases
    # -----------------------------------------------------------------------

    def set_k_frac(self, k_frac: Sequence[float]) -> None:
        """Update fractional supercell Bloch wavevector ``k_frac`` and exact primitive-gauge phases."""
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

        if self._on_gpu and self._gpu_tables:
            cp = _import_cupy()
            for key, tbl in self._gpu_tables.items():
                cdt = cp.complex64 if key == "c64" else cp.complex128
                tbl["bond_phases"] = cp.asarray(self.bond_phases, dtype=cdt)

    # -----------------------------------------------------------------------
    # Dense <-> Block-Sparse & CSR vector conversions
    # -----------------------------------------------------------------------

    def pack_dense_vector(self, x_dense: np.ndarray) -> np.ndarray:
        """Gather a dense primitive-FCC vector ``(*grid_shape, 2, local_dim)`` or flat ``(box_dim,)``
        into compact block-sparse flat form ``(dimension,)``."""
        arr = np.asarray(x_dense)
        box_dim = self.box_equivalent_atoms * self.local_dim
        dense_grid_shape = (*self.grid_shape, 2, self.local_dim)
        if arr.shape == (box_dim,):
            g = arr.reshape(dense_grid_shape)
        elif arr.shape == dense_grid_shape:
            g = arr
        else:
            raise ValueError(
                f"Expected dense shape ({box_dim},) or {dense_grid_shape}, got {arr.shape}."
            )
        b = self.block_size
        out = np.empty((self.n_occ_blocks, self.block_cells, 2, self.local_dim), dtype=arr.dtype)
        for blk in range(self.n_occ_blocks):
            b1, b2, b0 = (
                int(self.block_coords[blk, 0]),
                int(self.block_coords[blk, 1]),
                int(self.block_coords[blk, 2]),
            )
            sub = g[
                b1 * b : (b1 + 1) * b,
                b2 * b : (b2 + 1) * b,
                b0 * b : (b0 + 1) * b,
                :,
                :,
            ]
            out[blk] = sub.reshape(self.block_cells, 2, self.local_dim)
        return np.ascontiguousarray(out.reshape(self.dimension))

    def unpack_to_dense_vector(self, x_bs: np.ndarray, *, grid: bool = False) -> np.ndarray:
        """Scatter a compact block-sparse vector back into dense ``(*grid_shape, 2, local_dim)``
        (void blocks filled with exact zeros)."""
        arr = np.asarray(x_bs)
        if arr.size != self.dimension:
            raise ValueError(
                f"Expected block-sparse vector of size {self.dimension}, got shape {arr.shape}."
            )
        blk_view = arr.reshape(self.n_occ_blocks, self.block_size, self.block_size, self.block_size, 2, self.local_dim)
        b = self.block_size
        dense = np.zeros((*self.grid_shape, 2, self.local_dim), dtype=arr.dtype)
        for blk in range(self.n_occ_blocks):
            b1, b2, b0 = (
                int(self.block_coords[blk, 0]),
                int(self.block_coords[blk, 1]),
                int(self.block_coords[blk, 2]),
            )
            dense[
                b1 * b : (b1 + 1) * b,
                b2 * b : (b2 + 1) * b,
                b0 * b : (b0 + 1) * b,
                :,
                :,
            ] = blk_view[blk]
        return np.ascontiguousarray(dense) if grid else np.ascontiguousarray(dense.reshape(-1))

    def pack_dense_atom_mask(self, mask_dense: np.ndarray) -> np.ndarray:
        """Compact a dense ``(*grid_shape, 2)`` or ``(box_equivalent_atoms,)`` mask to ``(n_atoms,)``."""
        arr = np.asarray(mask_dense)
        if arr.shape == (self.box_equivalent_atoms,):
            g = arr.reshape(*self.grid_shape, 2)
        elif arr.shape == (*self.grid_shape, 2):
            g = arr
        else:
            raise ValueError(
                f"Expected dense atom mask shape ({self.box_equivalent_atoms},) or "
                f"{(*self.grid_shape, 2)}, got {arr.shape}."
            )
        b = self.block_size
        out = np.empty((self.n_occ_blocks, self.block_cells, 2), dtype=arr.dtype)
        for blk in range(self.n_occ_blocks):
            b1, b2, b0 = (
                int(self.block_coords[blk, 0]),
                int(self.block_coords[blk, 1]),
                int(self.block_coords[blk, 2]),
            )
            out[blk] = g[
                b1 * b : (b1 + 1) * b,
                b2 * b : (b2 + 1) * b,
                b0 * b : (b0 + 1) * b,
                :,
            ].reshape(self.block_cells, 2)
        return np.ascontiguousarray(out.reshape(self.n_atoms))

    def _get_csr_mapping(
        self, model: AtomisticSKModel
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        if not isinstance(model, AtomisticSKModel):
            raise TypeError("model must be an AtomisticSKModel instance.")
        if tuple(int(r) for r in model.geometry.repeat) != self.repeat:
            raise ValueError(
                f"Repeat mismatch: model has {tuple(int(r) for r in model.geometry.repeat)}, "
                f"stencil has {self.repeat}."
            )
        is_vac_csr = bool(model._has_vacuum)
        expected_atoms = self.n_active_atoms if is_vac_csr else self.box_equivalent_atoms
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
        b = self.block_size
        if is_vac_csr:
            act = model.active_atom_indices
            c = g.cell_index[act].astype(np.int64)
            bi = g.basis_index[act].astype(np.int64)
        else:
            c = g.cell_index.astype(np.int64)
            bi = g.basis_index.astype(np.int64)
        s = bi % 4
        alpha = bi // 4
        u = 2 * c + FCC_SUBLATTICE_HALF_INT[s]
        p1 = np.mod(u[:, 0], 2 * nx)
        p2 = np.mod(u[:, 1], 2 * ny)
        p0 = np.mod((u[:, 0] + u[:, 1] + u[:, 2]) // 2, nz)

        blk = self.block_table[p1 // b, p2 // b, p0 // b]
        valid = blk >= 0
        if is_vac_csr and not np.all(valid):
            raise ValueError(
                "Active CSR atom mapped into a skipped void macro-block in BlockSparseZincblendeStencil."
            )
        local = ((p1 % b) * b + (p2 % b)) * b + (p0 % b)
        bs_atom_idx = (blk[valid].astype(np.int64) * self.block_cells + local[valid]) * 2 + alpha[valid]
        csr_atom_idx = np.flatnonzero(valid).astype(np.int64)

        if self._is_gamma:
            phase_fwd: Optional[np.ndarray] = None
        else:
            kx, ky, kz = self.k_frac
            uv = u[valid]
            angle = -(2.0 * np.pi) * (
                kx * uv[:, 0] / (2.0 * nx)
                + ky * uv[:, 1] / (2.0 * ny)
                + kz * uv[:, 2] / (2.0 * nz)
            )
            phase_fwd = np.exp(1j * angle).astype(np.complex128)

        if len(self._csr_map_cache) >= 8:
            self._csr_map_cache.clear()
        self._csr_map_cache[cache_key] = (bs_atom_idx, csr_atom_idx, phase_fwd)
        return bs_atom_idx, csr_atom_idx, phase_fwd

    def from_csr_vector(self, model: AtomisticSKModel, x_csr: np.ndarray) -> np.ndarray:
        """Transform a vector from ``AtomisticSKModel`` CSR basis into compact block-sparse gauge."""
        bs_idx, csr_idx, phase_fwd = self._get_csr_mapping(model)
        arr = np.asarray(x_csr)
        is_c64 = arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32))
        out_dtype = np.complex64 if is_c64 else np.complex128
        if arr.shape != (model.dimension,):
            raise ValueError(f"Expected 1D vector of length {model.dimension}, got {arr.shape}.")
        x_atoms = arr.astype(out_dtype, copy=False).reshape(model.n_atoms, self.local_dim)
        out = np.zeros((self.n_atoms, self.local_dim), dtype=out_dtype)
        gathered = x_atoms[csr_idx]
        if phase_fwd is not None:
            gathered = gathered * phase_fwd.astype(out_dtype, copy=False)[:, None]
        out[bs_idx] = gathered
        return np.ascontiguousarray(out.reshape(self.dimension))

    def to_csr_vector(self, model: AtomisticSKModel, x_bs: np.ndarray) -> np.ndarray:
        """Transform a compact block-sparse gauge vector back to ``AtomisticSKModel`` CSR basis."""
        bs_idx, csr_idx, phase_fwd = self._get_csr_mapping(model)
        arr = np.asarray(x_bs)
        is_c64 = arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32))
        out_dtype = np.complex64 if is_c64 else np.complex128
        if arr.size != self.dimension:
            raise ValueError(f"Expected block-sparse vector of size {self.dimension}, got {arr.shape}.")
        x_atoms = arr.astype(out_dtype, copy=False).reshape(self.n_atoms, self.local_dim)
        gathered = x_atoms[bs_idx]
        if phase_fwd is not None:
            gathered = gathered * phase_fwd.conj().astype(out_dtype, copy=False)[:, None]
        out = np.zeros((model.n_atoms, self.local_dim), dtype=out_dtype)
        out[csr_idx] = gathered
        return np.ascontiguousarray(out.reshape(model.dimension))

    # -----------------------------------------------------------------------
    # Introspection, protocol properties & exact memory_report()
    # -----------------------------------------------------------------------

    @property
    def is_2bit(self) -> bool:
        return True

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
        return self._has_vacuum

    @property
    def has_strain(self) -> bool:
        return self.bond_strain_q is not None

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
    def n_core_cations(self) -> int:
        n_act_cat = self.box_n_prim - self._cation_code_counts[0]
        return n_act_cat - self._n_barrier_cations

    @property
    def xbar_actual(self) -> float:
        n_act_cat = self.box_n_prim - self._cation_code_counts[0]
        if n_act_cat <= 0:
            return 0.0
        return float(self._n_barrier_cations) / float(n_act_cat)

    @property
    def mask_nbytes(self) -> int:
        total = (
            int(self.block_table.nbytes)
            + int(self.block_coords.nbytes)
            + int(self.anion_codes_blk.nbytes)
            + int(self.cation_codes_blk.nbytes)
        )
        if self.bond_strain_q is not None:
            total += int(self.bond_strain_q.nbytes)
        return total

    @property
    def is_on_gpu(self) -> bool:
        return self._on_gpu

    def vca_composition(self) -> Dict[str, float]:
        if self.core_cation == self.barrier_cation:
            return {self.core_cation: 1.0}
        xb = self.xbar_actual
        return {self.core_cation: 1.0 - xb, self.barrier_cation: xb}

    def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
        """Minimum streaming memory traffic (bytes) per block-sparse ``y = H @ x`` matvec."""
        itemsize = int(np.dtype(dtype).itemsize)
        return int(2 * self.dimension * itemsize + self.mask_nbytes)

    def memory_report(self, dtype: Any = np.complex64) -> Dict[str, Any]:
        """Return exact void-skipping VRAM & memory savings report."""
        dt = np.dtype(dtype)
        itemsize = int(dt.itemsize)
        gib = float(1024 ** 3)

        void_frac = float(self.n_void_blocks) / float(self.n_total_blocks)
        active_frac = float(self.n_active_atoms) / float(self.box_equivalent_atoms)

        dense_dim = self.box_equivalent_atoms * self.local_dim
        single_vec_bytes = self.dimension * itemsize
        dense_single_vec_bytes = dense_dim * itemsize

        meta_bytes = self.mask_nbytes
        dense_meta_bytes = 2 * ((self.box_n_prim + 3) // 4)

        two_vec_bytes = 2 * single_vec_bytes + meta_bytes
        four_vec_bytes = 4 * single_vec_bytes + meta_bytes
        dense_two_vec_bytes = 2 * dense_single_vec_bytes + dense_meta_bytes
        dense_four_vec_bytes = 4 * dense_single_vec_bytes + dense_meta_bytes

        vram_saving_pct = 100.0 * (1.0 - float(two_vec_bytes) / float(max(1, dense_two_vec_bytes)))

        return {
            "dtype": str(dt),
            "block_size": self.block_size,
            "block_grid_shape": self.block_grid_shape,
            "n_total_blocks": self.n_total_blocks,
            "n_occ_blocks": self.n_occ_blocks,
            "n_void_blocks": self.n_void_blocks,
            "void_block_fraction": void_frac,
            "active_atom_fraction": active_frac,
            "box_equivalent_atoms": self.box_equivalent_atoms,
            "n_atoms": self.n_atoms,
            "n_active_atoms": self.n_active_atoms,
            "dimension": self.dimension,
            "dense_dimension": dense_dim,
            "metadata_bytes": meta_bytes,
            "strain_table_bytes": int(self.bond_strain_q.nbytes) if self.bond_strain_q is not None else 0,
            "two_vec_vram_gib": float(two_vec_bytes) / gib,
            "four_vec_vram_gib": float(four_vec_bytes) / gib,
            "dense_two_vec_vram_gib": float(dense_two_vec_bytes) / gib,
            "dense_four_vec_vram_gib": float(dense_four_vec_bytes) / gib,
            "vram_saving_pct": vram_saving_pct,
        }

    def active_atom_mask_cpu(self) -> np.ndarray:
        """Return compact ``(n_occ_blocks, B^3, 2)`` boolean mask (size ``n_atoms``)."""
        if self._n_intra_block_vac == 0:
            return np.ones((self.n_occ_blocks, self.block_cells, 2), dtype=bool)
        an_c = unpack_2bit(self.anion_codes_blk, self.n_prim)
        cat_c = unpack_2bit(self.cation_codes_blk, self.n_prim)
        out = np.empty((self.n_prim, 2), dtype=bool)
        out[:, 0] = an_c != SITE_VACUUM
        out[:, 1] = cat_c != SITE_VACUUM
        return out.reshape(self.n_occ_blocks, self.block_cells, 2)

    def zero_vacuum_inplace(self, vec: Any, backend: str = "auto") -> None:
        """Zero all intra-block vacuum DOFs in-place on CPU or GPU."""
        if self._n_intra_block_vac == 0:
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

        blk_shape = (self.n_occ_blocks, self.block_cells, 2, self.local_dim)
        blk_3d_shape = (
            self.n_occ_blocks,
            self.block_size,
            self.block_size,
            self.block_size,
            2,
            self.local_dim,
        )
        if vec.shape in ((self.dimension,), blk_shape, blk_3d_shape):
            n_batch = 1
        elif vec.ndim == 2 and vec.shape[1] == self.dimension:
            n_batch = int(vec.shape[0])
        elif vec.ndim == 5 and vec.shape[1:] == blk_shape:
            n_batch = int(vec.shape[0])
        else:
            raise ValueError(
                f"Expected vec shape ({self.dimension},), {blk_shape}, or (B, {self.dimension}), "
                f"got {vec.shape}."
            )
        if n_batch == 0:
            return

        if use_gpu:
            if not vec.flags.c_contiguous:
                raise ValueError("vec must be C-contiguous for GPU zero_vacuum_inplace.")
            _, _, kernels = self._ensure_gpu_dtype(vec.dtype)
            grid, block = self._gpu_cell_launch_dims()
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
        if np.any(vac):
            v_view = vec.reshape(n_batch, self.n_atoms, self.local_dim)
            v_view[:, vac, :] = 0

    def cuda_kernel_source(
        self,
        dtype: Any = np.complex64,
        *,
        has_strain: Optional[bool] = None,
        sram_tile_full: Optional[bool] = None,
    ) -> str:
        """Render the 64-bit-indexed block-sparse CUDA C++ kernel source for this stencil."""
        hs = self.has_strain if has_strain is None else bool(has_strain)
        return build_block_sparse_cuda_source(
            dtype,
            block_size=self.block_size,
            n_orb=self.n_orb,
            n_spin=self.spin,
            has_strain=hs,
            sram_tile_full=sram_tile_full,
            idx_s=self._idx_s,
            idx_px=self._idx_px,
            idx_py=self._idx_py,
            idx_pz=self._idx_pz,
        )

    # -----------------------------------------------------------------------
    # Rigorous Analytic Gershgorin / Block-Gershgorin Spectral Bounds
    # -----------------------------------------------------------------------

    def estimate_spectral_bounds(self, margin: float = 0.05) -> Tuple[float, float]:
        """Return rigorous O(1) lower/upper spectral bounds ``(e_min, e_max)`` on ``H``.

        Accounts rigorously for 2-bit vacuum truncation, bipolar ``sp3`` missing-bond
        passivation shifts, AND the maximum ``int8`` bond-strain hopping multiplier!
        """
        m_val = float(margin)
        if not (math.isfinite(m_val) and m_val >= 0.0):
            raise ValueError(f"margin must be finite and >= 0, got {margin!r}.")

        if self.bond_strain_q is not None and self.strain_scale_max > 0.0:
            q_min = float(np.min(self.bond_strain_q))
            q_max = float(np.max(self.bond_strain_q))
            max_strain_mult = max(
                abs(1.0 + (q_min / 127.0) * self.strain_scale_max),
                abs(1.0 + (q_max / 127.0) * self.strain_scale_max),
            )
        else:
            max_strain_mult = 1.0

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

        if self._n_intra_block_vac > 0:
            elem_lo = min(elem_lo, 0.0)
            elem_hi = max(elem_hi, 0.0)
            blk_lo = min(blk_lo, 0.0)
            blk_hi = max(blk_hi, 0.0)

        active_cat_codes = [c for c in (1, 2, 3) if self._cation_code_counts[c] > 0]
        active_an_codes = [c for c in (1, 2, 3) if self._anion_code_counts[c] > 0]
        mask_list = list(range(16)) if self._has_vacuum else [0]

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
                            l1_row += max_strain_mult * an_per_b_l1[b]
                            spec_rad += max_strain_mult * an_per_b_spec[b]
                _update_elem(ons, l1_row)
                _update_blk(ons, spec_rad)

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
                            l1_row += max_strain_mult * cat_b_l1[b]
                            spec_rad += max_strain_mult * cat_b_spec[b]
                _update_elem(ons, l1_row)
                _update_blk(ons, spec_rad)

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
    # Fast Vectorized Block-Sparse NumPy CPU Reference Backend
    # -----------------------------------------------------------------------

    def _ensure_cpu_cache(self) -> Dict[str, Any]:
        """Lazily build vectorized occupied-cell neighbor gather tables for CPU matvec."""
        if self._cpu_nb_cache is not None:
            return self._cpu_nb_cache

        b = self.block_size
        bs3 = self.block_cells
        n_occ = self.n_occ_blocks
        n_occ_prim = self.n_prim
        nb1, nb2, nb0 = self.block_grid_shape

        an_c = unpack_2bit(self.anion_codes_blk, n_occ_prim)
        cat_c = unpack_2bit(self.cation_codes_blk, n_occ_prim)

        # Global primitive coordinates (p1, p2, p0) for every occupied cell
        loc_idx = np.arange(bs3, dtype=np.int32)
        l1 = (loc_idx // (b * b))[None, :]
        l2 = ((loc_idx // b) % b)[None, :]
        l0 = (loc_idx % b)[None, :]

        p1 = (self.block_coords[:, 0:1] * b + l1).ravel()
        p2 = (self.block_coords[:, 1:2] * b + l2).ravel()
        p0 = (self.block_coords[:, 2:3] * b + l0).ravel()
        n1, n2, n0 = self.grid_shape

        an_nb_cell = []
        an_nb_cat_code = []
        cat_nb_cell = []
        cat_nb_an_code = []

        self_idx = np.arange(n_occ_prim, dtype=np.int32)

        for bond in range(4):
            dp1, dp2, dp0 = (int(v) for v in PRIMITIVE_BOND_OFFSETS[bond])
            if dp1 == 0 and dp2 == 0 and dp0 == 0:
                an_nb_cell.append(self_idx)
                an_nb_cat_code.append(cat_c)
                cat_nb_cell.append(self_idx)
                cat_nb_an_code.append(an_c)
                continue

            # Anion -> Cation (+dp)
            np1 = np.mod(p1 + dp1, n1)
            np2 = np.mod(p2 + dp2, n2)
            np0 = np.mod(p0 + dp0, n0)
            nb_blk = self.block_table[np1 // b, np2 // b, np0 // b]
            nb_loc = ((np1 % b) * b + (np2 % b)) * b + (np0 % b)
            valid = nb_blk >= 0
            cell = np.full(n_occ_prim, -1, dtype=np.int32)
            cell[valid] = (nb_blk[valid] * bs3 + nb_loc[valid]).astype(np.int32)
            nb_code = np.zeros(n_occ_prim, dtype=np.uint8)
            nb_code[valid] = cat_c[cell[valid]]
            an_nb_cell.append(cell)
            an_nb_cat_code.append(nb_code)

            # Cation -> Anion (-dp)
            cp1 = np.mod(p1 - dp1, n1)
            cp2 = np.mod(p2 - dp2, n2)
            cp0 = np.mod(p0 - dp0, n0)
            cnb_blk = self.block_table[cp1 // b, cp2 // b, cp0 // b]
            cnb_loc = ((cp1 % b) * b + (cp2 % b)) * b + (cp0 % b)
            cvalid = cnb_blk >= 0
            ccell = np.full(n_occ_prim, -1, dtype=np.int32)
            ccell[cvalid] = (cnb_blk[cvalid] * bs3 + cnb_loc[cvalid]).astype(np.int32)
            cnb_code = np.zeros(n_occ_prim, dtype=np.uint8)
            cnb_code[cvalid] = an_c[ccell[cvalid]]
            cat_nb_cell.append(ccell)
            cat_nb_an_code.append(cnb_code)

        self._cpu_nb_cache = {
            "an_c": an_c,
            "cat_c": cat_c,
            "an_active": an_c != SITE_VACUUM,
            "cat_active": cat_c != SITE_VACUUM,
            "an_masks": [an_c == c for c in (1, 2, 3)],
            "cat_masks": [cat_c == c for c in (1, 2, 3)],
            "an_nb_cell": an_nb_cell,
            "an_nb_cat_code": an_nb_cat_code,
            "cat_nb_cell": cat_nb_cell,
            "cat_nb_an_code": cat_nb_an_code,
        }
        return self._cpu_nb_cache

    def _resolve_cpu_view(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...], np.dtype]:
        arr = np.asarray(x)
        blk_shape = (self.n_occ_blocks, self.block_cells, 2, self.local_dim)
        blk_3d = (self.n_occ_blocks, self.block_size, self.block_size, self.block_size, 2, self.local_dim)
        if arr.shape == (self.dimension,):
            orig_shape = (self.dimension,)
        elif arr.shape == blk_shape:
            orig_shape = blk_shape
        elif arr.shape == blk_3d:
            orig_shape = blk_3d
        else:
            raise ValueError(
                f"Expected input shape ({self.dimension},), {blk_shape}, or {blk_3d}, got {arr.shape}."
            )
        if arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32)):
            work_dtype = np.dtype(np.complex64)
        else:
            work_dtype = np.dtype(np.complex128)
        view = arr.astype(work_dtype, copy=False).reshape(self.n_prim, 2, self.local_dim)
        return view, orig_shape, work_dtype

    def _resolve_cpu_batch_view(self, X: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...], np.dtype]:
        arr = np.asarray(X)
        blk_shape = (self.n_occ_blocks, self.block_cells, 2, self.local_dim)
        if arr.ndim == 2 and arr.shape[1] == self.dimension:
            orig_shape = arr.shape
            n_batch = int(arr.shape[0])
        elif arr.ndim == 5 and arr.shape[1:] == blk_shape:
            orig_shape = arr.shape
            n_batch = int(arr.shape[0])
        else:
            raise ValueError(
                f"Expected batch shape (B, {self.dimension}) or (B, *blk_shape), got {arr.shape}."
            )
        if arr.dtype in (np.dtype(np.complex64), np.dtype(np.float32)):
            work_dtype = np.dtype(np.complex64)
        else:
            work_dtype = np.dtype(np.complex128)
        view = arr.astype(work_dtype, copy=False).reshape(n_batch, self.n_prim, 2, self.local_dim)
        return view, orig_shape, work_dtype

    def _matvec_cpu_core(
        self,
        x_batch: np.ndarray,
        cdt: np.dtype,
        *,
        velocity_axis: Optional[int] = None,
    ) -> np.ndarray:
        """Vectorized block-sparse NumPy engine on ``(B_vec, n_occ_prim, 2, local_dim)``."""
        n_batch = int(x_batch.shape[0])
        if n_batch == 0:
            return np.empty_like(x_batch)

        cache = self._ensure_cpu_cache()
        rdt = np.float32 if cdt == np.dtype(np.complex64) else np.float64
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

        x_an = x_batch[:, :, 0, :]
        x_cat = x_batch[:, :, 1, :]
        y_batch = np.zeros_like(x_batch)
        y_an = y_batch[:, :, 0, :]
        y_cat = y_batch[:, :, 1, :]

        an_active = cache["an_active"]
        cat_active = cache["cat_active"]
        an_masks = cache["an_masks"]
        cat_masks = cache["cat_masks"]
        an_has = [bool(self._anion_code_counts[c] > 0) for c in (1, 2, 3)]
        cat_has = [bool(self._cation_code_counts[c] > 0) for c in (1, 2, 3)]

        # 1. Onsite + atomic SOC (strictly zero for velocity operator)
        if not is_vel:
            for ci in range(3):
                if an_has[ci]:
                    ons_T = np.ascontiguousarray(self._onsite_an_tbl[ci].T, dtype=cdt)
                    y_an[:, an_masks[ci], :] = x_an[:, an_masks[ci], :] @ ons_T
                if cat_has[ci]:
                    ons_T = np.ascontiguousarray(self._onsite_cat_tbl[ci].T, dtype=cdt)
                    y_cat[:, cat_masks[ci], :] = x_cat[:, cat_masks[ci], :] @ ons_T

        strain_flat = (
            self.bond_strain_q.reshape(self.n_prim, 4)
            if self.bond_strain_q is not None
            else None
        )
        smax_r = rdt(self.strain_scale_max)
        inv127_r = rdt(1.0 / 127.0)
        one_r = rdt(1.0)

        # 2. Four tetrahedral nearest-neighbor bonds + int8 strain + sp3 passivation
        for b in range(4):
            ep = eff_phases[b]
            ep_conj = np.conj(ep)
            an_nb_cell = cache["an_nb_cell"][b]
            an_nb_cc = cache["an_nb_cat_code"][b]
            cat_nb_cell = cache["cat_nb_cell"][b]
            cat_nb_ac = cache["cat_nb_an_code"][b]

            if strain_flat is not None:
                s_mult = one_r + (strain_flat[:, b].astype(rdt) * inv127_r) * smax_r
            else:
                s_mult = None

            # (a) ANION row (exact 2-anion x 2-cation pair table)
            for ai in range(3):
                if not an_has[ai]:
                    continue
                for ci in range(3):
                    if not cat_has[ci]:
                        continue
                    sel = an_masks[ai] & (an_nb_cc == (ci + 1))
                    if not np.any(sel):
                        continue
                    nb_idx = an_nb_cell[sel]
                    T_T = self._hop_tbl_spin_T[ai][ci][b].astype(cdt, copy=False)
                    contrib = x_cat[:, nb_idx, :] @ T_T
                    if apply_phase:
                        contrib *= ep
                    if s_mult is not None:
                        contrib *= s_mult[sel][None, :, None]
                    y_an[:, sel, :] += contrib

            if (not is_vel) and self.passivation_anion_shift_eV != 0.0 and self._has_vacuum:
                miss_an = an_active & (an_nb_cc == SITE_VACUUM)
                if np.any(miss_an):
                    assert self._sp3_proj_an_unit is not None
                    P_an = (self.passivation_anion_shift_eV * self._sp3_proj_an_unit[b]).astype(
                        cdt, copy=False
                    )
                    y_an[:, miss_an, :] += x_an[:, miss_an, :] @ P_an

            # (b) CATION row (exact 2-anion x 2-cation pair table)
            for ci in range(3):
                if not cat_has[ci]:
                    continue
                for ai in range(3):
                    if not an_has[ai]:
                        continue
                    sel = cat_masks[ci] & (cat_nb_ac == (ai + 1))
                    if not np.any(sel):
                        continue
                    nb_idx = cat_nb_cell[sel]
                    T = self._hop_tbl_spin[ai][ci][b].astype(cdt, copy=False)
                    contrib = x_an[:, nb_idx, :] @ T
                    if apply_phase:
                        contrib *= ep_conj
                    if s_mult is not None:
                        # Exact Hermitian partner: strain owned by neighbor anion nb_idx!
                        contrib *= s_mult[nb_idx][None, :, None]
                    y_cat[:, sel, :] += contrib

            if (not is_vel) and self.passivation_cation_shift_eV != 0.0 and self._has_vacuum:
                miss_cat = cat_active & (cat_nb_ac == SITE_VACUUM)
                if np.any(miss_cat):
                    assert self._sp3_proj_cat_unit is not None
                    P_cat = (self.passivation_cation_shift_eV * self._sp3_proj_cat_unit[b]).astype(
                        cdt, copy=False
                    )
                    y_cat[:, miss_cat, :] += x_cat[:, miss_cat, :] @ P_cat

        return y_batch

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        """Apply ``y = H @ x`` on compact block-sparse state vectors."""
        x_view, orig_shape, cdt = self._resolve_cpu_view(x)
        y_batch = self._matvec_cpu_core(x_view[None, ...], cdt, velocity_axis=None)
        return y_batch[0].reshape(orig_shape)

    def matvec_batch_cpu(self, X: np.ndarray) -> np.ndarray:
        """Apply batched ``Y[b] = H @ X[b]`` for ``(B_vec, dimension)`` arrays."""
        x_batch, orig_shape, cdt = self._resolve_cpu_batch_view(X)
        y_batch = self._matvec_cpu_core(x_batch, cdt, velocity_axis=None)
        return y_batch.reshape(orig_shape)

    def velocity_matvec_cpu(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """Apply exact Hermitian velocity operator ``v_axis |x> = i [H, r_axis] |x>`` (``eV·Å``)."""
        x_view, orig_shape, cdt = self._resolve_cpu_view(x)
        y_batch = self._matvec_cpu_core(x_view[None, ...], cdt, velocity_axis=axis)
        return y_batch[0].reshape(orig_shape)

    def chebyshev_step_cpu(
        self,
        v_cur: np.ndarray,
        v_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> None:
        """In-place Chebyshev step ``v_old[:] = (2/a_scale) * (H - b_shift*I) v_cur - v_old``."""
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
        if self._n_intra_block_vac > 0:
            self.zero_vacuum_inplace(v_old, backend="cpu")

    def chebyshev_step_fused_cpu(
        self,
        v_cur: np.ndarray,
        v_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> Tuple[float, float]:
        """In-place Chebyshev step returning exact ``float64`` ``(norm2, dot)`` KPM reductions."""
        self.chebyshev_step_cpu(v_cur, v_old, a_scale, b_shift)
        vc = v_cur.reshape(self.n_atoms, self.local_dim)
        vn = v_old.reshape(self.n_atoms, self.local_dim)
        if self._n_intra_block_vac > 0:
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
        """In-place batched Chebyshev step on ``(B_vec, dimension)`` arrays."""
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
        if self._n_intra_block_vac > 0:
            self.zero_vacuum_inplace(V_old, backend="cpu")

    def as_linear_operator(self, *, dtype: Any = np.complex128) -> LinearOperator:
        """Wrap the CPU block-sparse stencil as a ``scipy.sparse.linalg.LinearOperator``."""
        dt = np.dtype(dtype)
        return LinearOperator(
            (self.dimension, self.dimension),
            matvec=lambda v: self.matvec_cpu(np.asarray(v, dtype=dt)),
            rmatvec=lambda v: self.matvec_cpu(np.asarray(v, dtype=dt)),
            dtype=dt,
        )

    # -----------------------------------------------------------------------
    # Lazy CuPy GPU Backend (Zero Void Warps, SRAM-Tiled Chebyshev, int8 Strain)
    # -----------------------------------------------------------------------

    def to_gpu(self) -> "BlockSparseZincblendeStencil":
        """Upload compact block-sparse tables, 2-bit masks, and optional int8 strain to GPU."""
        cp = _import_cupy()
        if not self._on_gpu:
            self._gpu_block_table = cp.asarray(self.block_table, dtype=cp.int32)
            self._gpu_block_coords = cp.asarray(self.block_coords, dtype=cp.int32)
            self._gpu_anion_codes_blk = cp.asarray(self.anion_codes_blk, dtype=cp.uint8)
            self._gpu_cation_codes_blk = cp.asarray(self.cation_codes_blk, dtype=cp.uint8)
            self._gpu_dummy_strain = cp.zeros(1, dtype=cp.int8)
            self._gpu_bond_strain_q = (
                cp.asarray(self.bond_strain_q, dtype=cp.int8)
                if self.bond_strain_q is not None
                else None
            )
            self._on_gpu = True
        return self

    def free_gpu(self) -> None:
        """Release all GPU buffers and compiled kernel references."""
        self._gpu_block_table = None
        self._gpu_block_coords = None
        self._gpu_anion_codes_blk = None
        self._gpu_cation_codes_blk = None
        self._gpu_bond_strain_q = None
        self._gpu_dummy_strain = None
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
                "bond_phases": cp.asarray(self.bond_phases, dtype=cdt),
                "onsite_an_tbl": cp.asarray(self._onsite_an_tbl, dtype=cdt),
                "onsite_cat_tbl": cp.asarray(self._onsite_cat_tbl, dtype=cdt),
                "hop_tbl": cp.asarray(self._hop_tbl, dtype=rdt),
            }

        hs = self.has_strain
        kkey = (key, hs)
        if kkey not in self._gpu_kernels:
            src = self.cuda_kernel_source(dt, has_strain=hs)
            self._gpu_kernels[kkey] = {
                "matvec": cp.RawKernel(src, "zb_bs_matvec"),
                "cheb": cp.RawKernel(src, "zb_bs_cheb_step"),
                "cheb_fused": cp.RawKernel(src, "zb_bs_cheb_step_fused"),
                "cheb_sram": cp.RawKernel(src, "zb_bs_cheb_step_sram"),
                "cheb_sram_fused": cp.RawKernel(src, "zb_bs_cheb_step_sram_fused"),
                "matvec_batch": cp.RawKernel(src, "zb_bs_matvec_batch"),
                "cheb_batch": cp.RawKernel(src, "zb_bs_cheb_step_batch"),
                "velocity": cp.RawKernel(src, "zb_bs_velocity"),
                "zero_vacuum": cp.RawKernel(src, "zb_bs_zero_vacuum"),
            }

        return key, self._gpu_tables[key], self._gpu_kernels[kkey]

    def _gpu_strain_arg(self) -> Any:
        return self._gpu_bond_strain_q if self._gpu_bond_strain_q is not None else self._gpu_dummy_strain

    def _gpu_cell_launch_dims(self) -> Tuple[Tuple[int], Tuple[int]]:
        """Launch dims over ONLY occupied cells (zero warps on void blocks!)."""
        block = 256
        grid = max(1, min((self.n_prim + block - 1) // block, 65535 * 16))
        return (int(grid),), (int(block),)

    def _gpu_sram_launch_dims(self, dtype: Any) -> Tuple[Tuple[int], Tuple[int]]:
        """1 CUDA block per occupied macro-block for ``zb_bs_cheb_step_sram``."""
        dt = np.dtype(dtype)
        full_smem = self.block_cells * self.local_dim * dt.itemsize + self.block_cells * (5 if self.has_strain else 1)
        if full_smem <= _SRAM_FULL_LIMIT_BYTES:
            block = min(256, max(32, self.block_cells))
            if self.block_cells < 32:
                block = max(1, self.block_cells)
        else:
            b2 = self.block_size * self.block_size
            block = min(256, max(32, b2)) if b2 >= 32 else max(1, b2)
        grid = max(1, min(self.n_occ_blocks, 65535 * 16))
        return (int(grid),), (int(block),)

    def _validate_gpu_single_shape(self, arr: Any, name: str) -> None:
        blk_shape = (self.n_occ_blocks, self.block_cells, 2, self.local_dim)
        blk_3d = (self.n_occ_blocks, self.block_size, self.block_size, self.block_size, 2, self.local_dim)
        if arr.shape not in ((self.dimension,), blk_shape, blk_3d):
            raise ValueError(
                f"Expected {name} shape ({self.dimension},) or {blk_shape}, got {arr.shape}."
            )

    def matvec_gpu(self, x_gpu: Any, y_gpu: Any = None) -> Any:
        """Apply block-sparse ``y_gpu = H @ x_gpu`` on GPU (zero void warps)."""
        cp = _import_cupy()
        self._validate_gpu_single_shape(x_gpu, "x_gpu")
        x_in = cp.ascontiguousarray(x_gpu)
        key, tbl, kernels = self._ensure_gpu_dtype(x_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64

        if y_gpu is None:
            y_out = cp.empty(x_in.shape, dtype=x_in.dtype)
        else:
            if y_gpu.shape != x_in.shape or y_gpu.dtype != x_in.dtype:
                raise ValueError("y_gpu must match x_gpu shape and dtype.")
            if not y_gpu.flags.c_contiguous:
                raise ValueError("y_gpu must be C-contiguous.")
            if int(y_gpu.data.ptr) == int(x_in.data.ptr):
                raise ValueError("x_gpu and y_gpu must not alias in matvec_gpu.")
            y_out = y_gpu

        grid, block = self._gpu_cell_launch_dims()
        nb1, nb2, nb0 = self.block_grid_shape
        kernels["matvec"](
            grid,
            block,
            (
                x_in,
                y_out,
                self._gpu_block_table,
                self._gpu_block_coords,
                self._gpu_anion_codes_blk,
                self._gpu_cation_codes_blk,
                self._gpu_strain_arg(),
                tbl["onsite_an_tbl"],
                tbl["onsite_cat_tbl"],
                tbl["hop_tbl"],
                tbl["bond_phases"],
                np.int64(self.n_occ_blocks),
                np.int64(nb1),
                np.int64(nb2),
                np.int64(nb0),
                rdt(self.passivation_anion_shift_eV),
                rdt(self.passivation_cation_shift_eV),
                rdt(self.strain_scale_max),
            ),
        )
        return y_out

    def chebyshev_step_gpu(
        self,
        v_cur_gpu: Any,
        v_old_gpu: Any,
        a_scale: float,
        b_shift: float,
        *,
        use_sram: Optional[bool] = None,
    ) -> None:
        """In-place block-sparse GPU Chebyshev step (standard or SRAM-tiled)."""
        cp = _import_cupy()
        a = float(a_scale)
        b = float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        self._validate_gpu_single_shape(v_cur_gpu, "v_cur_gpu")
        if v_old_gpu.shape != v_cur_gpu.shape or v_old_gpu.dtype != v_cur_gpu.dtype:
            raise ValueError("v_cur_gpu and v_old_gpu must share identical shape and dtype.")
        if not v_old_gpu.flags.c_contiguous:
            raise ValueError("v_old_gpu must be C-contiguous for in-place chebyshev_step_gpu.")
        v_cur_in = cp.ascontiguousarray(v_cur_gpu)
        if int(v_cur_in.data.ptr) == int(v_old_gpu.data.ptr):
            raise ValueError("v_cur_gpu and v_old_gpu must not alias in memory.")

        key, tbl, kernels = self._ensure_gpu_dtype(v_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        sram_flag = self.use_sram_kernel if use_sram is None else bool(use_sram)
        nb1, nb2, nb0 = self.block_grid_shape

        if sram_flag:
            grid, block = self._gpu_sram_launch_dims(v_cur_in.dtype)
            k = kernels["cheb_sram"]
        else:
            grid, block = self._gpu_cell_launch_dims()
            k = kernels["cheb"]

        k(
            grid,
            block,
            (
                v_cur_in,
                v_old_gpu,
                self._gpu_block_table,
                self._gpu_block_coords,
                self._gpu_anion_codes_blk,
                self._gpu_cation_codes_blk,
                self._gpu_strain_arg(),
                tbl["onsite_an_tbl"],
                tbl["onsite_cat_tbl"],
                tbl["hop_tbl"],
                tbl["bond_phases"],
                np.int64(self.n_occ_blocks),
                np.int64(nb1),
                np.int64(nb2),
                np.int64(nb0),
                rdt(self.passivation_anion_shift_eV),
                rdt(self.passivation_cation_shift_eV),
                rdt(self.strain_scale_max),
                rdt(2.0 / a),
                rdt(b),
            ),
        )

    def chebyshev_step_sram_gpu(
        self,
        v_cur_gpu: Any,
        v_old_gpu: Any,
        a_scale: float,
        b_shift: float,
    ) -> None:
        """Execute FlashAttention-style SRAM-tiled ``zb_bs_cheb_step_sram`` on GPU."""
        self.chebyshev_step_gpu(v_cur_gpu, v_old_gpu, a_scale, b_shift, use_sram=True)

    def chebyshev_step_fused_gpu(
        self,
        v_cur_gpu: Any,
        v_old_gpu: Any,
        a_scale: float,
        b_shift: float,
        norm2_dev: Any = None,
        dot_dev: Any = None,
        *,
        use_sram: Optional[bool] = None,
    ) -> Tuple[Any, Any]:
        """Fused in-place GPU Chebyshev step + ``float64`` warp/block-reduced ``(norm2, dot)``."""
        cp = _import_cupy()
        a = float(a_scale)
        b = float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        self._validate_gpu_single_shape(v_cur_gpu, "v_cur_gpu")
        if v_old_gpu.shape != v_cur_gpu.shape or v_old_gpu.dtype != v_cur_gpu.dtype:
            raise ValueError("v_cur_gpu and v_old_gpu must share identical shape and dtype.")
        if not v_old_gpu.flags.c_contiguous:
            raise ValueError("v_old_gpu must be C-contiguous.")
        v_cur_in = cp.ascontiguousarray(v_cur_gpu)
        if int(v_cur_in.data.ptr) == int(v_old_gpu.data.ptr):
            raise ValueError("v_cur_gpu and v_old_gpu must not alias in memory.")

        if norm2_dev is None:
            norm2_out = cp.zeros(1, dtype=cp.float64)
        else:
            if norm2_dev.dtype != cp.float64 or norm2_dev.size < 1:
                raise ValueError("norm2_dev must be a float64 device array with >= 1 element.")
            norm2_out = norm2_dev
            norm2_out.fill(0.0)

        if dot_dev is None:
            dot_out = cp.zeros(1, dtype=cp.float64)
        else:
            if dot_dev.dtype != cp.float64 or dot_dev.size < 1:
                raise ValueError("dot_dev must be a float64 device array with >= 1 element.")
            dot_out = dot_dev
            dot_out.fill(0.0)

        key, tbl, kernels = self._ensure_gpu_dtype(v_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        sram_flag = self.use_sram_kernel if use_sram is None else bool(use_sram)
        nb1, nb2, nb0 = self.block_grid_shape

        if sram_flag:
            grid, block = self._gpu_sram_launch_dims(v_cur_in.dtype)
            k = kernels["cheb_sram_fused"]
        else:
            grid, block = self._gpu_cell_launch_dims()
            k = kernels["cheb_fused"]

        k(
            grid,
            block,
            (
                v_cur_in,
                v_old_gpu,
                self._gpu_block_table,
                self._gpu_block_coords,
                self._gpu_anion_codes_blk,
                self._gpu_cation_codes_blk,
                self._gpu_strain_arg(),
                tbl["onsite_an_tbl"],
                tbl["onsite_cat_tbl"],
                tbl["hop_tbl"],
                tbl["bond_phases"],
                np.int64(self.n_occ_blocks),
                np.int64(nb1),
                np.int64(nb2),
                np.int64(nb0),
                rdt(self.passivation_anion_shift_eV),
                rdt(self.passivation_cation_shift_eV),
                rdt(self.strain_scale_max),
                rdt(2.0 / a),
                rdt(b),
                norm2_out,
                dot_out,
            ),
        )
        return norm2_out, dot_out

    def matvec_batch_gpu(self, X_gpu: Any, out: Any = None) -> Any:
        """Apply batched ``Y[b] = H @ X[b]`` on GPU for ``(B_vec, dimension)`` arrays."""
        cp = _import_cupy()
        blk_shape = (self.n_occ_blocks, self.block_cells, 2, self.local_dim)
        if X_gpu.ndim == 2 and X_gpu.shape[1] == self.dimension:
            n_batch = int(X_gpu.shape[0])
        elif X_gpu.ndim == 5 and X_gpu.shape[1:] == blk_shape:
            n_batch = int(X_gpu.shape[0])
        else:
            raise ValueError(
                f"Expected X_gpu shape (B, {self.dimension}) or (B, *blk_shape), got {X_gpu.shape}."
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
        grid, block = self._gpu_cell_launch_dims()
        nb1, nb2, nb0 = self.block_grid_shape
        kernels["matvec_batch"](
            grid,
            block,
            (
                X_in,
                Y_out,
                self._gpu_block_table,
                self._gpu_block_coords,
                self._gpu_anion_codes_blk,
                self._gpu_cation_codes_blk,
                self._gpu_strain_arg(),
                tbl["onsite_an_tbl"],
                tbl["onsite_cat_tbl"],
                tbl["hop_tbl"],
                tbl["bond_phases"],
                np.int64(self.n_occ_blocks),
                np.int64(nb1),
                np.int64(nb2),
                np.int64(nb0),
                np.int64(n_batch),
                rdt(self.passivation_anion_shift_eV),
                rdt(self.passivation_cation_shift_eV),
                rdt(self.strain_scale_max),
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
        """In-place batched GPU Chebyshev step amortizing block-table/mask/strain across ``B_vec``."""
        cp = _import_cupy()
        a = float(a_scale)
        b = float(b_shift)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
            raise ValueError(f"Invalid Chebyshev scaling (a_scale={a_scale}, b_shift={b_shift}).")
        blk_shape = (self.n_occ_blocks, self.block_cells, 2, self.local_dim)
        if V_cur_gpu.ndim == 2 and V_cur_gpu.shape[1] == self.dimension:
            n_batch = int(V_cur_gpu.shape[0])
        elif V_cur_gpu.ndim == 5 and V_cur_gpu.shape[1:] == blk_shape:
            n_batch = int(V_cur_gpu.shape[0])
        else:
            raise ValueError(
                f"Expected V_cur_gpu shape (B, {self.dimension}) or (B, *blk_shape), got {V_cur_gpu.shape}."
            )
        if V_old_gpu.shape != V_cur_gpu.shape or V_old_gpu.dtype != V_cur_gpu.dtype:
            raise ValueError("V_cur_gpu and V_old_gpu must share identical shape and dtype.")
        if not V_old_gpu.flags.c_contiguous:
            raise ValueError("V_old_gpu must be C-contiguous.")
        V_cur_in = cp.ascontiguousarray(V_cur_gpu)
        if int(V_cur_in.data.ptr) == int(V_old_gpu.data.ptr):
            raise ValueError("V_cur_gpu and V_old_gpu must not alias in memory.")
        if n_batch == 0:
            return

        key, tbl, kernels = self._ensure_gpu_dtype(V_cur_in.dtype)
        rdt = np.float32 if key == "c64" else np.float64
        grid, block = self._gpu_cell_launch_dims()
        nb1, nb2, nb0 = self.block_grid_shape
        kernels["cheb_batch"](
            grid,
            block,
            (
                V_cur_in,
                V_old_gpu,
                self._gpu_block_table,
                self._gpu_block_coords,
                self._gpu_anion_codes_blk,
                self._gpu_cation_codes_blk,
                self._gpu_strain_arg(),
                tbl["onsite_an_tbl"],
                tbl["onsite_cat_tbl"],
                tbl["hop_tbl"],
                tbl["bond_phases"],
                np.int64(self.n_occ_blocks),
                np.int64(nb1),
                np.int64(nb2),
                np.int64(nb0),
                np.int64(n_batch),
                rdt(self.passivation_anion_shift_eV),
                rdt(self.passivation_cation_shift_eV),
                rdt(self.strain_scale_max),
                rdt(2.0 / a),
                rdt(b),
            ),
        )

    def velocity_matvec_gpu(self, x_gpu: Any, out: Any = None, axis: int = 0) -> Any:
        """Apply exact Hermitian velocity operator ``v_axis |x> = i [H, r_axis] |x>`` on GPU."""
        cp = _import_cupy()
        ax = int(axis)
        if ax not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2; got {axis!r}.")
        self._validate_gpu_single_shape(x_gpu, "x_gpu")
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

        grid, block = self._gpu_cell_launch_dims()
        nb1, nb2, nb0 = self.block_grid_shape
        kernels["velocity"](
            grid,
            block,
            (
                x_in,
                y_out,
                self._gpu_block_table,
                self._gpu_block_coords,
                self._gpu_anion_codes_blk,
                self._gpu_cation_codes_blk,
                self._gpu_strain_arg(),
                tbl["hop_tbl"],
                tbl["bond_phases"],
                np.int64(self.n_occ_blocks),
                np.int64(nb1),
                np.int64(nb2),
                np.int64(nb0),
                np.int32(ax),
                rdt(self.a_ref_A),
                rdt(self.strain_scale_max),
            ),
        )
        return y_out


# ---------------------------------------------------------------------------
# Quantized int8 Harrison Bond-Strain Builders (Keating VFF & Continuum Eshelby)
# ---------------------------------------------------------------------------

def _resolve_scalar_harrison_eta(
    params: ZincblendeSKParams,
    cation: str,
    eta_override: Optional[float],
) -> float:
    if eta_override is not None:
        val = float(eta_override)
        if not math.isfinite(val):
            raise ValueError(f"eta must be finite, got {eta_override!r}.")
        return val
    if params.harrison_eta is not None and cation in params.harrison_eta:
        vals = [float(v) for v in params.harrison_eta[cation].values()]
        return float(np.mean(vals)) if vals else 2.0
    return 2.0


def quantize_vff_bond_strains(
    supercell: AtomisticSupercell,
    vff_result: Mapping[str, Any],
    stencil_or_repeat: Union[BlockSparseZincblendeStencil, MatrixFreeZincblendeStencil, int, Sequence[int]],
    *,
    params: Optional[ZincblendeSKParams] = None,
    eta: Optional[float] = None,
    strain_scale_max: Optional[float] = None,
    use_harrison_scaling: Optional[bool] = None,
    d0_source: str = "params",
    return_diagnostics: bool = False,
) -> Union[Tuple[np.ndarray, float], Tuple[np.ndarray, float, Dict[str, Any]]]:
    """Quantize real Keating VFF bond lengths into a Hermitian ``int8`` Harrison strain table.

    Extracts every unique anion -> cation nearest-neighbor bond ``(i_an, j_cat)``
    from ``vff_result`` (output of ``keating_vff_relax(supercell)``), maps it to
    primitive-FCC anion coordinates ``(p1, p2, p0)`` and tetrahedral bond index
    ``b in {0, 1, 2, 3}``, evaluates the exact Harrison radial hopping multiplier:

    - When ``use_harrison_scaling=False`` (stencil baseline has unscaled SK integrals):
      ``mult_ij = (d0_pair / d_rel_ij)^eta``
    - When ``use_harrison_scaling=True`` (stencil baseline already scaled to ``d_ref``):
      ``mult_ij = (d_ref / d_rel_ij)^eta``

    and quantizes ``delta_ij = mult_ij - 1.0`` into ``int8`` ``[-127, +127]`` via
    ``q = round(clip(delta / strain_scale_max, -1, 1) * 127)``.

    Because each undirected physical bond ``{i_an, j_cat}`` maps bijectively to a
    single ``(p1_an, p2_an, p0_an, b)`` entry read identically by both anion and
    cation stencil rows, exact Hermiticity (``<1e-15``) and Kramers symmetry
    (``<1e-14``) are guaranteed by construction.

    Parameters
    ----------
    supercell : AtomisticSupercell
        Unrelaxed zincblende supercell passed to ``keating_vff_relax``.
    vff_result : mapping
        Result dictionary from ``keating_vff_relax(supercell)``.
    stencil_or_repeat : BlockSparseZincblendeStencil, MatrixFreeZincblendeStencil, int, or 3-tuple
        If a ``BlockSparseZincblendeStencil`` is passed, returns compacted
        ``bond_strain_q`` of shape ``(n_occ_blocks, B^3, 4)``. Otherwise returns
        dense ``(N1, N2, N0, 4)`` ``int8`` array ready to pass to
        ``BlockSparseZincblendeStencil.from_2bit_masks(..., bond_strain_q=...)``.
    params : ZincblendeSKParams, optional
        Parameter card providing equilibrium ``d0`` and Harrison ``eta``.
    eta : float, optional
        Override scalar Harrison exponent (defaults to ``params.harrison_eta`` or ``2.0``).
    strain_scale_max : float, optional
        Full-scale ``|mult - 1|`` corresponding to ``|q| = 127``. When ``None``
        (recommended), auto-selects ``max(1e-6, 1.02 * max_abs_delta)`` so the
        entire ``int8`` dynamic range is utilized (``<0.4%`` quantization error
        even for small 0.3% HgTe/CdTe mismatch!).
    use_harrison_scaling : bool, optional
        Whether the target stencil's baseline hopping already includes ``(d0 / d_ref)^eta``.
    d0_source : {'params', 'vff'}, default 'params'
        Reference equilibrium bond length source (``'params'`` matches ``AtomisticSKModel``).
    return_diagnostics : bool, default False
        If True, returns ``(bond_strain_q, eff_scale_max, diagnostics_dict)``.
    """
    if not isinstance(supercell, AtomisticSupercell):
        raise TypeError(f"supercell must be an AtomisticSupercell, got {type(supercell).__name__}.")

    target_bs: Optional[BlockSparseZincblendeStencil] = None
    if isinstance(stencil_or_repeat, BlockSparseZincblendeStencil):
        target_bs = stencil_or_repeat
        repeat = target_bs.repeat
        p_card = target_bs.params if params is None else params
        eff_use_harr = target_bs.use_harrison_scaling if use_harrison_scaling is None else bool(use_harrison_scaling)
        a_ref = target_bs.a_ref_A
    elif isinstance(stencil_or_repeat, MatrixFreeZincblendeStencil):
        repeat = stencil_or_repeat.repeat
        p_card = stencil_or_repeat.params if params is None else params
        eff_use_harr = (
            stencil_or_repeat.use_harrison_scaling
            if use_harrison_scaling is None
            else bool(use_harrison_scaling)
        )
        a_ref = stencil_or_repeat.a_ref_A
    else:
        rep_arr = _normalize_repeat(stencil_or_repeat)
        repeat = (int(rep_arr[0]), int(rep_arr[1]), int(rep_arr[2]))
        p_card = HALASZ_BALENTS_2012_SP3S_STAR if params is None else params
        eff_use_harr = False if use_harrison_scaling is None else bool(use_harrison_scaling)
        a_ref = float(supercell.reference_vectors_A[0, 0])

    if tuple(int(r) for r in supercell.repeat) != repeat:
        raise ValueError(
            f"supercell.repeat={tuple(int(r) for r in supercell.repeat)} != target repeat={repeat}."
        )
    nx, ny, nz = repeat
    if (nx % nz != 0) or (ny % nz != 0):
        raise ValueError(f"Primitive-FCC layout requires nz dividing nx and ny; got repeat={repeat}.")
    n1, n2, n0 = 2 * nx, 2 * ny, nz

    bonds = np.asarray(vff_result["bonds"], dtype=np.int64)
    d_rel = np.asarray(vff_result["bond_lengths_A"], dtype=np.float64)
    vff_d0 = np.asarray(vff_result["bond_d0_A"], dtype=np.float64)
    coords_init = np.asarray(vff_result["coords_init_A"], dtype=np.float64)
    if bonds.ndim != 2 or bonds.shape[1] != 2 or len(bonds) != len(d_rel):
        raise ValueError("Invalid vff_result['bonds'] / 'bond_lengths_A' shapes.")

    # Map every supercell atom to primitive-FCC (p1, p2, p0) and sublattice alpha (0=anion, 1=cation)
    c_idx = supercell.cell_index.astype(np.int64)
    b_idx = supercell.basis_index.astype(np.int64)
    s_idx = b_idx % 4
    alpha = b_idx // 4
    u = 2 * c_idx + FCC_SUBLATTICE_HALF_INT[s_idx]
    p1_all = np.mod(u[:, 0], n1)
    p2_all = np.mod(u[:, 1], n2)
    p0_all = np.mod((u[:, 0] + u[:, 1] + u[:, 2]) // 2, n0)

    A = np.asarray(supercell.vectors_A, dtype=np.float64)
    A_inv = np.linalg.inv(A)
    d_ref = _SQRT3 * 0.25 * a_ref

    # Orient every undirected bond strictly anion -> cation
    bi = bonds[:, 0]
    bj = bonds[:, 1]
    swap = alpha[bi] == 1
    i_an = np.where(swap, bj, bi)
    j_cat = np.where(swap, bi, bj)
    if not (np.all(alpha[i_an] == 0) and np.all(alpha[j_cat] == 1)):
        raise ValueError("All VFF bonds must connect one zincblende anion and one cation.")

    # Resolve tetrahedral bond index b in {0, 1, 2, 3} from unrelaxed minimum-image vector
    dr_init = coords_init[j_cat] - coords_init[i_an]
    df_init = dr_init @ A_inv
    df_init -= np.rint(df_init)
    dv_init = df_init @ A
    dots = dv_init @ PRIMITIVE_BOND_DIRS.T  # (N_bonds, 4)
    b_bond = np.argmax(dots, axis=1).astype(np.int64)

    # Verify exact primitive-FCC offset topology match for every bond (Hermitian pairing proof!)
    an_p1, an_p2, an_p0 = p1_all[i_an], p2_all[i_an], p0_all[i_an]
    cat_p1, cat_p2, cat_p0 = p1_all[j_cat], p2_all[j_cat], p0_all[j_cat]
    exp_p1 = np.mod(an_p1 + PRIMITIVE_BOND_OFFSETS[b_bond, 0], n1)
    exp_p2 = np.mod(an_p2 + PRIMITIVE_BOND_OFFSETS[b_bond, 1], n2)
    exp_p0 = np.mod(an_p0 + PRIMITIVE_BOND_OFFSETS[b_bond, 2], n0)
    if not (
        np.array_equal(exp_p1, cat_p1)
        and np.array_equal(exp_p2, cat_p2)
        and np.array_equal(exp_p0, cat_p0)
    ):
        raise ValueError(
            "Bond topology mismatch between AtomisticSupercell VFF bonds and primitive-FCC stencil offsets."
        )

    # Compute exact Harrison radial hopping delta = mult - 1.0 per bond
    species_arr = supercell.species
    cat_codes = supercell.species_codes[j_cat]
    an_codes = supercell.species_codes[i_an]
    d0_src = str(d0_source).strip().lower()
    if d0_src not in ("params", "vff"):
        raise ValueError(f"d0_source must be 'params' or 'vff', got {d0_source!r}.")

    delta_bonds = np.empty(len(bonds), dtype=np.float64)
    for sc in np.unique(cat_codes):
        el_cat = str(species_arr[int(sc)])
        sel_c = cat_codes == sc
        eta_c = _resolve_scalar_harrison_eta(p_card, el_cat, eta)
        if eff_use_harr:
            # Stencil baseline already scaled by (d0 / d_ref)^eta -> incremental ratio is (d_ref / d_rel)^eta
            delta_bonds[sel_c] = (d_ref / d_rel[sel_c]) ** eta_c - 1.0
        elif d0_src == "vff":
            delta_bonds[sel_c] = (vff_d0[sel_c] / d_rel[sel_c]) ** eta_c - 1.0
        else:
            # Exact AtomisticSKModel reference bond length per (anion, cation) pair
            for sa in np.unique(an_codes[sel_c]):
                el_an = str(species_arr[int(sa)])
                sel = sel_c & (an_codes == sa)
                d0_pair = p_card.reference_bond_length_pair_A(el_an, el_cat)
                delta_bonds[sel] = (d0_pair / d_rel[sel]) ** eta_c - 1.0

    # Scatter onto dense (N1, N2, N0, 4) float64 grid and verify exact 1-to-1 coverage
    visited = np.zeros((n1, n2, n0, 4), dtype=np.int32)
    np.add.at(visited, (an_p1, an_p2, an_p0, b_bond), 1)
    if not np.all(visited == 1):
        raise ValueError(
            f"Expected every primitive anion bond visited exactly once; "
            f"min={int(visited.min())}, max={int(visited.max())}."
        )

    delta_grid = np.zeros((n1, n2, n0, 4), dtype=np.float64)
    delta_grid[an_p1, an_p2, an_p0, b_bond] = delta_bonds

    max_abs_delta = float(np.max(np.abs(delta_bonds))) if delta_bonds.size else 0.0
    if strain_scale_max is None:
        eff_scale = max(1e-6, max_abs_delta * 1.02) if max_abs_delta > 0.0 else 0.25
    else:
        eff_scale = float(strain_scale_max)
        if not (math.isfinite(eff_scale) and eff_scale > 0.0):
            raise ValueError(f"strain_scale_max must be finite and > 0, got {strain_scale_max!r}.")

    scaled = np.clip(delta_grid / eff_scale, -1.0, 1.0)
    q_grid = np.rint(scaled * 127.0).astype(np.int8)
    clipped_count = int(np.count_nonzero(np.abs(delta_bonds) > eff_scale))

    dequant_grid = (q_grid.astype(np.float64) / 127.0) * eff_scale
    max_quant_err = float(np.max(np.abs(dequant_grid - delta_grid)))
    rms_quant_err = float(np.sqrt(np.mean((dequant_grid - delta_grid) ** 2)))

    if target_bs is not None:
        q_out = _compact_dense_strain_grid(q_grid, target_bs.block_coords, target_bs.block_size)
        # Zero bonds touching vacuum sites inside occupied blocks cleanly
        if target_bs.has_vacuum:
            cache = target_bs._ensure_cpu_cache()
            an_act = cache["an_active"]
            q_flat = q_out.reshape(target_bs.n_prim, 4)
            for b in range(4):
                inactive_bond = (~an_act) | (cache["an_nb_cat_code"][b] == SITE_VACUUM)
                q_flat[inactive_bond, b] = 0
    else:
        q_out = np.ascontiguousarray(q_grid, dtype=np.int8)

    if return_diagnostics:
        diag = {
            "n_bonds": int(len(bonds)),
            "max_abs_delta": max_abs_delta,
            "strain_scale_max": eff_scale,
            "max_quantization_err": max_quant_err,
            "rms_quantization_err": rms_quant_err,
            "clipped_bonds": clipped_count,
            "hermitian_symmetric_by_construction": True,
        }
        return q_out, eff_scale, diag
    return q_out, eff_scale


def eshelby_spherical_core_shell_strain(
    r: np.ndarray | float,
    r_core: np.ndarray | float,
    r_out: Optional[np.ndarray | float],
    mismatch_eps: float,
    *,
    poisson_ratio: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact closed-form isotropic continuum Lamé-Eshelby core-shell strains.

    Solves the linear isotropic elasticity boundary-value problem for a spherical
    core of unstrained radius ``R = r_core`` coherently bonded to a concentric
    spherical shell of unstrained inner radius ``R * (1 + f_mis)`` and outer
    radius ``R_out = r_out`` (where ``f_mis = (a_shell - a_core) / a_core``,
    assuming equal elastic constants ``(E, nu)`` in core and shell):

    - Core (``r <= R``): uniform hydrostatic strain
      ``eps_core = +[2 (1 - 2 nu) / (3 (1 - nu))] * (1 - phi) * f_mis``
    - Shell (``R < r <= R_out``): radial and tangential principal strains
      ``eps_rr(r) = A_s + [2 (1 + nu) / (3 (1 - nu))] * f_mis * (R / r)^3``
      ``eps_tt(r) = A_s - [(1 + nu) / (3 (1 - nu))] * f_mis * (R / r)^3``
      with traction-free outer boundary hydrostatic offset
      ``A_s = -[2 (1 - 2 nu) / (3 (1 - nu))] * phi * f_mis``,
      where ``phi = (R / R_out)^3`` for a finite free-standing shell
      (``r_out`` finite) and ``phi = 0`` for an infinite matrix
      (``r_out is None`` or ``inf``).

    Satisfies exact radial stress continuity ``sigma_rr(R^+) == sigma_rr(R^-)``,
    exact traction-free outer boundary ``sigma_rr(R_out) == 0``, exact coherent
    interface displacement matching ``u_core(R) - u_shell(R) == f_mis * R``,
    and continuous zero-strain limit ``eps_core -> 0`` as ``R_out -> R+``.

    Note: This is an analytic isotropic continuum elasticity model (not an
    atomistic Keating VFF relaxation; use ``keating_vff_relax`` +
    ``quantize_vff_bond_strains`` for atomistic VFF bond strains).

    Returns ``(eps_core, eps_rr_shell, eps_tt_shell)`` broadcast to ``r``'s shape.
    """
    nu = float(poisson_ratio)
    f_mis = float(mismatch_eps)
    if not (math.isfinite(nu) and -1.0 < nu < 0.5):
        raise ValueError(f"poisson_ratio must lie in (-1, 0.5), got {poisson_ratio!r}.")
    if not math.isfinite(f_mis):
        raise ValueError(f"mismatch_eps must be finite, got {mismatch_eps!r}.")

    r_arr = np.asarray(r, dtype=np.float64)
    rc_arr = np.asarray(r_core, dtype=np.float64)
    r_safe = np.maximum(r_arr, 1e-12)

    if r_out is None:
        phi = np.zeros_like(rc_arr, dtype=np.float64)
    else:
        ro_arr = np.asarray(r_out, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.maximum(ro_arr, rc_arr)
            ratio_co = np.where(denom > 0.0, np.clip(rc_arr / np.where(denom > 0.0, denom, 1.0), 0.0, 1.0), 0.0)
            phi = np.where(np.isfinite(ro_arr), ratio_co ** 3, 0.0)

    c_hydro = (2.0 * (1.0 - 2.0 * nu)) / (3.0 * (1.0 - nu))
    c_dev = (1.0 + nu) / (3.0 * (1.0 - nu))

    eps_core = np.broadcast_to(c_hydro * (1.0 - phi) * f_mis, np.broadcast_shapes(r_arr.shape, rc_arr.shape, np.shape(phi))).copy()
    a_shell = -c_hydro * phi * f_mis
    ratio3 = np.clip((rc_arr / r_safe) ** 3, 0.0, 1.0)
    eps_rr_shell = a_shell + 2.0 * c_dev * f_mis * ratio3
    eps_tt_shell = a_shell - 1.0 * c_dev * f_mis * ratio3
    return eps_core, eps_rr_shell, eps_tt_shell


def analytic_eshelby_core_shell_strain(
    r_A: np.ndarray | float,
    *,
    r_core_A: np.ndarray | float,
    r_out_A: Optional[np.ndarray | float],
    mismatch_eps: float,
    poisson_ratio: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keyword-explicit alias for ``eshelby_spherical_core_shell_strain`` (in Angstroms)."""
    return eshelby_spherical_core_shell_strain(
        r_A, r_core_A, r_out_A, mismatch_eps, poisson_ratio=poisson_ratio
    )


def build_analytic_radial_strain_q(
    stencil: BlockSparseZincblendeStencil,
    *,
    qd_mask: Optional[QDMaskResult] = None,
    mismatch_eps: Optional[float] = None,
    poisson_ratio: float = 0.35,
    neck_strain_eps: float = 0.0,
    eta: float = 2.0,
    strain_scale_max: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Generate an analytic continuum isotropic Lamé-Eshelby radial ``int8`` bond-strain table at ``O(n_occ)`` scale.

    This builder evaluates the closed-form isotropic continuum Lamé-Eshelby
    core-shell strain field (it does **not** run atomistic Keating VFF relaxation;
    for real Keating VFF bond-length relaxation use ``keating_vff_relax`` +
    ``quantize_vff_bond_strains``). Runs strictly block-by-block over occupied
    blocks in ``O(B^3)`` working RAM, scaling cleanly to ``10^8``-atom void-carved
    CQD supercrystals:

    - When ``qd_mask`` is supplied (``single_qd``, ``qdsl``, or ``disordered_supercrystal``):
      - For bare free-standing vacuum QDs/QDSLs (``shell_thickness_A <= 0`` and
        ``vacuum_pores=True``), lattice-mismatch core/shell strain is identically
        ``0.0`` (applying only optional ``neck_strain_eps`` in neck throats).
      - For finite core-shell QDs (``shell_thickness_A > 0`` and ``vacuum_pores=True``),
        evaluates the exact finite-shell Lamé-Eshelby solution with traction-free
        outer boundary ``sigma_rr(R_out) = 0`` and radial stress continuity
        ``sigma_rr(R^+) = sigma_rr(R^-)``, converging continuously to zero core
        strain as ``shell_thickness_A -> 0+``.
      - For matrix-embedded superlattices (``vacuum_pores=False``), evaluates the
        exact infinite-matrix Eshelby inclusion limit (``phi = 0``).
      - Projects principal radial/tangential strains onto each tetrahedral bond
        direction ``u_b``: ``eps_b = eps_rr * cos^2(theta) + eps_tt * sin^2(theta)``.
    - When ``qd_mask`` is ``None``, derives coherent compositional bond mismatch directly
      from the compact 2-bit core/shell codes inside occupied blocks (zero for
      homogeneous single-phase crystals).
    - Converts bond strain ``eps_b`` into Harrison hopping shift
      ``delta_b = (1 + eps_b)^(-eta) - 1`` and quantizes into ``(n_occ_blocks, B^3, 4)``
      ``int8`` (strictly Hermitian by construction).
    """
    if not isinstance(stencil, BlockSparseZincblendeStencil):
        raise TypeError(
            f"stencil must be a BlockSparseZincblendeStencil, got {type(stencil).__name__}."
        )
    eta_f = float(eta)
    nu = float(poisson_ratio)
    if not (math.isfinite(eta_f) and math.isfinite(nu) and -1.0 < nu < 0.5):
        raise ValueError(f"Invalid eta={eta} or poisson_ratio={poisson_ratio}.")

    if mismatch_eps is None:
        d0_core = stencil.params.reference_bond_length_pair_A(stencil.core_anion, stencil.core_cation)
        d0_shell = stencil.params.reference_bond_length_pair_A(stencil.barrier_anion, stencil.barrier_cation)
        f_mis = (d0_shell - d0_core) / d0_core
    else:
        f_mis = float(mismatch_eps)
    neck_eps = float(neck_strain_eps)

    bs = stencil.block_size
    bs3 = stencil.block_cells
    n_occ = stencil.n_occ_blocks
    nx, ny, nz = stencil.repeat
    a = stencil.a_ref_A
    Lx, Ly, Lz = nx * a, ny * a, nz * a
    mod_z = 2 * nz

    # Precompute local coordinates inside a B x B x B block
    loc_idx = np.arange(bs3, dtype=np.int32)
    l1_loc = loc_idx // (bs * bs)
    l2_loc = (loc_idx // bs) % bs
    l0_loc = loc_idx % bs

    # Project radial unit vector onto the 4 tetrahedral unit bond directions
    u_bonds = PRIMITIVE_BOND_DIRS  # (4, 3)

    # Unpack compact 2-bit codes for occupied blocks only
    an_codes = unpack_2bit(stencil.anion_codes_blk, stencil.n_prim).reshape(n_occ, bs3)
    cat_codes = unpack_2bit(stencil.cation_codes_blk, stencil.n_prim).reshape(n_occ, bs3)

    use_analytic_geom = qd_mask is not None and qd_mask.geometry_kind in (
        "single_qd",
        "qdsl",
        "disordered_supercrystal",
    )
    n_core_sites = int(stencil._anion_code_counts[1] + stencil._cation_code_counts[1])
    n_shell_sites = int(
        stencil._anion_code_counts[2]
        + stencil._cation_code_counts[2]
        + (stencil._anion_code_counts[3] + stencil._cation_code_counts[3] if stencil._surface_is_shell else 0)
    )
    has_two_phase_codes = bool(n_core_sites > 0 and n_shell_sites > 0)

    def _compute_block_delta(blk: int) -> np.ndarray:
        """Compute (B^3, 4) float64 Harrison delta for occupied block ``blk``."""
        b1, b2, b0 = (
            int(stencil.block_coords[blk, 0]),
            int(stencil.block_coords[blk, 1]),
            int(stencil.block_coords[blk, 2]),
        )
        an_b = an_codes[blk]
        if not np.any(an_b != SITE_VACUUM):
            return np.zeros((bs3, 4), dtype=np.float64)

        if not use_analytic_geom:
            # Composition-driven coherent bond mismatch (strictly O(B^3))
            if not has_two_phase_codes or f_mis == 0.0:
                return np.zeros((bs3, 4), dtype=np.float64)
            eps_blk = np.zeros((bs3, 4), dtype=np.float64)
            cat_b = cat_codes[blk]
            is_sh = (cat_b == SITE_SHELL) | ((cat_b == SITE_SURFACE) & stencil._surface_is_shell)
            # Local coherent relaxation: shell compressed by -0.5*f_mis, core stretched by +0.5*f_mis
            eps_val = np.where(is_sh, -0.5 * f_mis, +0.5 * f_mis)
            eps_blk[:, :] = eps_val[:, None]
            eps_blk[an_b == SITE_VACUUM, :] = 0.0
            return np.power(np.clip(1.0 + eps_blk, 0.25, 4.0), -eta_f) - 1.0

        assert qd_mask is not None
        meta = qd_mask.metadata
        t_shell = float(meta.get("shell_thickness_A", 0.0))
        is_vacuum_pored = bool(meta.get("vacuum_pores", True))
        has_mismatch_shell = (t_shell > 0.0) or (not is_vacuum_pored)

        # Fast exact zero path for bare free-standing homogeneous QDs without neck strain
        if (not has_mismatch_shell) and neck_eps == 0.0:
            return np.zeros((bs3, 4), dtype=np.float64)

        p1 = b1 * bs + l1_loc
        p2 = b2 * bs + l2_loc
        p0 = b0 * bs + l0_loc
        uz = np.mod(2 * p0 - p1 - p2, mod_z)

        # Anion Cartesian coordinates (bs3, 3) in [0, L)
        ax = 0.5 * a * p1.astype(np.float64)
        ay = 0.5 * a * p2.astype(np.float64)
        az = 0.5 * a * uz.astype(np.float64)

        # Evaluate at bond midpoint r_mid = r_an + (a/8)*(sx, sy, sz) -> (bs3, 4, 3)
        mid_shift = (0.125 * a) * ZB_BOND_SIGNS.astype(np.float64)  # (4, 3)
        mx = np.mod(ax[:, None] + mid_shift[None, :, 0], Lx)
        my = np.mod(ay[:, None] + mid_shift[None, :, 1], Ly)
        mz = np.mod(az[:, None] + mid_shift[None, :, 2], Lz)

        if qd_mask.geometry_kind in ("single_qd", "qdsl"):
            dx = mx - 0.5 * Lx
            dx -= np.round(dx / Lx) * Lx
            dy = my - 0.5 * Ly
            dy -= np.round(dy / Ly) * Ly
            dz = mz - 0.5 * Lz
            dz -= np.round(dz / Lz) * Lz
            r_core: Any = float(meta.get("core_radius_A", 15.0))
        else:
            # Disordered multi-dot supercrystal: local supercrystal cell (ix, iy, iz)
            gdx, gdy, gdz = meta["n_dots_grid"]
            Px, Py, Pz = Lx / gdx, Ly / gdy, Lz / gdz
            ix = np.floor(mx / Px).astype(np.int32) % gdx
            iy = np.floor(my / Py).astype(np.int32) % gdy
            iz = np.floor(mz / Pz).astype(np.int32) % gdz
            dx = mx - (ix + 0.5) * Px
            dy = my - (iy + 0.5) * Py
            dz = mz - (iz + 0.5) * Pz
            r_core = meta["dot_radii_A"][ix, iy, iz]

        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        in_core = r <= r_core

        if has_mismatch_shell and f_mis != 0.0:
            r_safe = np.maximum(r, 1e-6)
            # Direction cosine cos_theta = r_hat . u_b for each bond b in 0..3
            cos_th = (
                dx * u_bonds[None, :, 0]
                + dy * u_bonds[None, :, 1]
                + dz * u_bonds[None, :, 2]
            ) / r_safe
            cos2 = cos_th * cos_th

            # Finite free-standing shell when vacuum_pores=True (sigma_rr(R_out)=0),
            # infinite matrix inclusion when vacuum_pores=False (R_out -> inf, phi=0).
            r_out: Any = (r_core + t_shell) if is_vacuum_pored else None
            eps_core_val, eps_rr, eps_tt = eshelby_spherical_core_shell_strain(
                r_safe, r_core, r_out, f_mis, poisson_ratio=nu
            )
            eps_shell = eps_rr * cos2 + eps_tt * (1.0 - cos2)
            eps_b = np.where(in_core, eps_core_val, eps_shell)
        else:
            eps_b = np.zeros((bs3, 4), dtype=np.float64)

        # Optional neck-throat localized strain (outside dot core)
        if neck_eps != 0.0:
            r_neck = float(meta.get("neck_radius_A", 0.0))
            if r_neck > 0.0:
                d_axis = np.minimum(
                    np.minimum(np.sqrt(dy * dy + dz * dz), np.sqrt(dx * dx + dz * dz)),
                    np.sqrt(dx * dx + dy * dy),
                )
                in_neck = (~in_core) & (d_axis <= r_neck + t_shell + 1.0)
                eps_b = np.where(in_neck, eps_b + neck_eps, eps_b)

        eps_b[an_b == SITE_VACUUM, :] = 0.0
        return np.power(np.clip(1.0 + eps_b, 0.25, 4.0), -eta_f) - 1.0

    q_out = np.empty((n_occ, bs3, 4), dtype=np.int8)

    if strain_scale_max is not None:
        eff_scale = float(strain_scale_max)
        if not (math.isfinite(eff_scale) and eff_scale > 0.0):
            raise ValueError(f"strain_scale_max must be finite and > 0, got {strain_scale_max!r}.")
        for blk in range(n_occ):
            d_blk = _compute_block_delta(blk)
            q_out[blk] = np.rint(np.clip(d_blk / eff_scale, -1.0, 1.0) * 127.0).astype(np.int8)
    else:
        # Two-pass streaming max-finder to keep working RAM O(B^3) even at 10^8 atoms!
        max_abs = 0.0
        for blk in range(n_occ):
            d_blk = _compute_block_delta(blk)
            m_blk = float(np.max(np.abs(d_blk)))
            if m_blk > max_abs:
                max_abs = m_blk
        eff_scale = max(1e-6, max_abs * 1.02) if max_abs > 0.0 else 0.25
        for blk in range(n_occ):
            d_blk = _compute_block_delta(blk)
            q_out[blk] = np.rint(np.clip(d_blk / eff_scale, -1.0, 1.0) * 127.0).astype(np.int8)

    return np.ascontiguousarray(q_out, dtype=np.int8), eff_scale


__all__ = [
    "resolve_block_size",
    "build_block_sparse_cuda_source",
    "BlockSparseZincblendeStencil",
    "quantize_vff_bond_strains",
    "eshelby_spherical_core_shell_strain",
    "analytic_eshelby_core_shell_strain",
    "build_analytic_radial_strain_q",
]
