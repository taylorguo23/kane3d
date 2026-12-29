"""Rocksalt compact neighbour maps, Cartesian CSR, symmetry and CUDA regression tests."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy import sparse

from kane3d.gpu_tb.block_sparse_rocksalt_stencil import (
    BlockSparseRocksaltStencil,
    build_block_sparse_rocksalt_cuda_source,
)
from kane3d.gpu_tb.kubo_optical_gpu import compute_kubo_optical_conductivity
from kane3d.gpu_tb.qd_geometries import (
    atom_positions_A,
    build_disordered_cqd_supercrystal_mask,
    build_single_qd_mask,
)
from kane3d.gpu_tb.stencil_cuda import pack_2bit
from kane3d.gpu_tb.stencil_rocksalt_cuda import (
    PBS_CDS_SP3_SOC_MODEL,
    RS_NN_DIRS,
    RS_NNN_DU,
    MatrixFreeRocksaltStencil,
    _sk_block_from_channel_dict,
)
from kane3d.hamiltonians.materials_library import get_material_card

try:
    import cupy as cp  # type: ignore[import-not-found]
    HAS_GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    cp = None
    HAS_GPU = False


requires_gpu = pytest.mark.skipif(not HAS_GPU, reason="CUDA device unavailable")
backends = pytest.mark.parametrize("backend", ["cpu", pytest.param("gpu", marks=requires_gpu)])


def _relative(actual, reference):
    return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


def _cells(s):
    local = np.indices((s.block_size,) * 3).reshape(3, -1).T
    return (s.block_coords[:, None, :] * s.block_size + local).reshape(-1, 3)


def _isolated_dot(material):
    # Integer Cartesian coordinates in a/2 units; the occupied cube is many
    # lattice spacings away from every seam. Its exterior includes both types
    # of missing bond: a skipped block and an allocated but empty atom.
    n = 8
    r = atom_positions_A(n, a_ref_A=2.0, lattice="rocksalt").astype(int) - n
    inside = np.max(np.abs(r), axis=-1) <= 1
    if material == "PbS":
        params = get_material_card("PbS")
        codes = np.where(np.any(r != 0, axis=-1), 3, 1)
    else:
        params = PBS_CDS_SP3_SOC_MODEL
        codes = 2 + r[..., 0]  # deliberately mix core, shell and surface layers
    codes = np.where(inside, codes, 0)
    s = BlockSparseRocksaltStencil.from_2bit_masks(
        n, pack_2bit(codes[..., 0]), pack_2bit(codes[..., 1]), params, block_size=4,
        surface_material="core" if material == "PbS" else material,
        passivation_anion_shift_eV=-3.5, passivation_cation_shift_eV=2.75,
        surface_anion_shift_eV=0.125, surface_cation_shift_eV=-0.25,
    )
    indices = tuple(_cells(s).T)
    return s, r[indices].reshape(-1, 3), codes[indices].ravel()


def _cartesian_csr(s, r, codes, shell_surface):
    """Assemble each physical edge once; no stencil matvec, neighbour or phase tables."""
    active = np.flatnonzero(codes)
    sites = {tuple(r[i]): i for i in active}
    allocated = set(map(tuple, r))
    missing = set()
    eye = np.eye(s.spin)
    rows, cols, data = [], [], []

    def add(i, j, block):
        a, b = np.nonzero(block)
        rows.append(i * s.local_dim + a)
        cols.append(j * s.local_dim + b)
        data.append(block[a, b])

    def element(i):
        if i % 2 == 0:
            return s.anion
        shell = codes[i] == 2 or (codes[i] == 3 and shell_surface)
        return s.barrier_cation if shell else s.core_cation

    def bond(i, j, du, hopping):
        # The Bloch gauge uses primitive-cell origins, not atomic positions.
        angle = np.pi * np.dot(s.k_frac, du / s.repeat)
        block = np.exp(1j * angle) * np.kron(hopping, eye)
        add(i, j, block)
        add(j, i, block.conj().T)

    onsite = {s.core_cation: s.onsite_core, s.barrier_cation: s.onsite_wall, s.anion: s.onsite_anion}
    for i in active:
        site = onsite[element(i)].copy()
        if codes[i] == 3:
            shift = s.surface_anion_shift_eV if i % 2 == 0 else s.surface_cation_shift_eV
            site += shift * np.eye(s.local_dim)
        for axis, sign in product(range(3), (-1, 1)):
            dr = np.eye(3, dtype=int)[axis] * sign
            target = tuple(r[i] + dr)
            j = sites.get(target)
            if j is None:
                missing.add((i % 2, target in allocated))
                hybrid = np.zeros(s.n_orb)
                hybrid[s.orbitals.index("s")] = 1
                hybrid[s.orbitals.index(("px", "py", "pz")[axis])] = sign
                shift = s.passivation_anion_shift_eV if i % 2 == 0 else s.passivation_cation_shift_eV
                site += 0.5 * shift * np.kron(np.outer(hybrid, hybrid), eye)
            elif i % 2 == 0:
                hop = _sk_block_from_channel_dict(s.orbitals, s.params.sk[element(j)], dr)
                bond(i, j, dr + (1, 0, 0), hop)
        add(i, i, site)
        if s.has_nnn:
            for j in active[active > i]:
                dr = r[j] - r[i]
                if dr @ dr == 2:
                    pair = [_sk_block_from_channel_dict(s.orbitals, s.params.nnn_sk[element(t)], dr / np.sqrt(2))
                            for t in (i, j)]
                    bond(i, j, dr, 0.5 * (pair[0] + pair[1]))
    assert missing == set(product((0, 1), (False, True)))
    return sparse.csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(s.dimension,) * 2
    )


def _time_reversal_apply(vec: np.ndarray, local_dim: int) -> np.ndarray:
    """Apply spin-1/2 time-reversal T = (I_orb x (-i sigma_y)) K to a complex vector."""
    arr = vec.reshape(-1, local_dim // 2, 2)
    out = np.empty_like(arr)
    out[..., 0] = -np.conj(arr[..., 1])
    out[..., 1] = np.conj(arr[..., 0])
    return out.reshape(vec.shape)


@backends
@pytest.mark.parametrize("material", ["PbS", "core", "shell"])
def test_isolated_cartesian_csr_commutator_and_kramers(backend, material, record_property):
    s, r, codes = _isolated_dot(material)
    assert s.has_nnn == (material != "PbS")
    assert s.local_dim == (20 if material == "PbS" else 8)
    assert s.n_void_blocks > 0 and s.n_active_atoms < s.n_atoms
    active = np.repeat(codes != 0, s.local_dim)
    np.testing.assert_array_equal(s.active_atom_mask_cpu().ravel(), codes != 0)
    rng = np.random.default_rng(138)
    x, y = rng.normal(size=(2, s.dimension)) + 1j * rng.normal(size=(2, s.dimension))
    x[~active] = y[~active] = 0

    def apply(v, axis=None):
        if backend == "gpu":
            d = cp.asarray(v)
            return (s.matvec_gpu(d) if axis is None else s.velocity_matvec_gpu(d, axis=axis)).get()
        return s.matvec_cpu(v) if axis is None else s.velocity_matvec_cpu(v, axis)

    def time_reverse(v):
        return _time_reversal_apply(v, s.local_dim)

    # Actual Gamma matrix on active DOFs, including SOC and passivation.
    dofs = np.flatnonzero(active)
    h = np.empty((len(dofs), len(dofs)), complex)
    for start in range(0, len(dofs), 32):
        chunk = dofs[start:start + 32]
        basis = np.zeros((len(chunk), s.dimension), complex)
        basis[np.arange(len(chunk)), chunk] = 1
        cols = s.matvec_batch_cpu(basis) if backend == "cpu" else s.matvec_batch_gpu(cp.asarray(basis)).get()
        assert not np.any(cols[:, ~active])
        h[:, start:start + len(chunk)] = cols[:, active].T
    herm = _relative(h, h.conj().T)
    assert herm <= 1e-15
    eig = np.linalg.eigvalsh(h)
    split = float(np.max(eig[1::2] - eig[::2]))
    record_property("pair_split_eV", split)
    record_property("pair_split_relative", split / np.max(abs(eig)))
    assert split <= 1e-14 * np.max(abs(eig))
    np.testing.assert_array_equal(time_reverse(time_reverse(x)), -x)

    for k in ((0., 0., 0.), (0.17, 0.23, 0.31)):
        s.set_k_frac(k)  # also exercise the cached GPU phase tables
        ref = _cartesian_csr(s, r, codes, material == "shell")
        assert (ref - ref.getH()).nnz == 0
        label = "k" if any(k) else "gamma"
        if not any(k):
            matrix_error = _relative(h, ref[active][:, active].toarray())
            record_property("matrix", matrix_error)
            assert matrix_error <= 1e-15
        hx = apply(x)
        outputs = [hx]
        for axis in range(3):
            # No minimum-image operation: positions are single-valued on this dot.
            u = np.repeat(r[:, axis], s.local_dim)
            R = sparse.diags(u * (s.a_ref_A / 2), format="csr")
            comm = 1j * (ref @ R - R @ ref)
            vx = apply(x, axis)
            outputs.append(vx)
            error = _relative(vx, comm @ x)
            record_property(f"{label}_v{axis}_csr", error)
            assert error <= 1e-15
            # Factor a/2 out of the two matvecs to avoid rounding the onsite
            # terms independently before they cancel in the commutator.
            direct = _relative(vx, 0.5j * s.a_ref_A * (apply(u * x) - u * hx))
            record_property(f"{label}_v{axis}_direct", direct)
            assert direct <= 1e-15
        h_error = _relative(hx, ref @ x)
        record_property(f"{label}_H_csr", h_error)
        assert h_error <= 1e-15
        for axis, op_x in zip((None, 0, 1, 2), outputs):
            delta = np.vdot(y, op_x) - np.vdot(apply(y, axis), x)
            herm = max(herm, float(abs(delta) / (np.linalg.norm(y) * np.linalg.norm(op_x))))
        # -k is stored modulo reciprocal lattice vectors. Restore the change
        # of primitive-cell gauge on BOTH sublattices before comparing T.
        s.set_k_frac(-np.asarray(k))
        G = np.add(k, s.k_frac)
        gauge = np.repeat(np.exp(-1j * np.pi * (r[1::2] / s.repeat @ G)), 2 * s.local_dim)
        tx = gauge * time_reverse(x)
        for axis, op_x in zip((None, 0, 1, 2), outputs):
            parity = 1 if axis is None else -1
            err = _relative(apply(tx, axis), parity * gauge * time_reverse(op_x))
            record_property(f"{label}_TR_{axis}", err)
            assert err <= 1e-15
    record_property("hermiticity", herm)
    assert herm <= 1e-15


@pytest.mark.parametrize("b,n", [(1, 1), (1, 3), (2, 4), (4, 8), (8, 16)])
@pytest.mark.parametrize("nnn", [False, True])
def test_all_compact_neighbours(b, n, nnn):
    # Include the degenerate N1=2, N0=1 torus and an anisotropic grid with
    # internal and external block boundaries on all axes. Check every cell.
    repeat = (n if n == 1 else 2 * n, n, n)
    mask = np.ones((2 * repeat[0], 2 * repeat[1], n), np.uint8)
    if n > 1:
        mask[b:2*b, b:2*b, :b] = 0
    packed = pack_2bit(mask)
    s = BlockSparseRocksaltStencil.from_2bit_masks(repeat, packed, packed, block_size=b, include_nnn=nnn)
    p = _cells(s)
    index = np.full(mask.shape, -1, np.int64)
    index[tuple(p.T)] = np.arange(len(p))
    np.testing.assert_array_equal(index >= 0, mask != 0)
    assert {0, 1, mask.shape[0] - 2, mask.shape[0] - 1} <= set(p[:, 0])
    # Derive dp from the FCC coordinates rather than copying CUDA offsets.
    nn = RS_NN_DIRS.astype(int) + (1, 0, 0)
    du = np.vstack([nn, -nn, RS_NNN_DU])
    dp = du.copy()
    dp[:, 2] = du.sum(axis=1) // 2
    expected = np.stack([index[tuple(((p + d) % mask.shape).T)] for d in dp])
    cache = s._ensure_cpu_cache()
    np.testing.assert_array_equal(cache["an_nb"], expected[:6])
    np.testing.assert_array_equal(cache["cat_nb"], expected[6:12])
    if nnn:
        np.testing.assert_array_equal(cache["nnn_nb"], expected[12:])
    else:
        assert cache["nnn_nb"] is None
        expected[12:] = -99
    if HAS_GPU:
        # Expose the production device helper without changing its behaviour.
        probe = cp.RawKernel(s.cuda_kernel_source() + r"""
        extern "C" __global__ void neighbours(const int* table, const int* coords,
                long long n, long long n1, long long n2, long long n0, long long b, long long* out) {
            long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            long long *row = out + 24*i;
            rs_bs_compute_neighbors(i, table, coords, n1,n2,n0, n1/b,n2/b,n0/b, b, row,row+6,row+12);
        }
        """, "neighbours")
        out = cp.full((s.n_prim, 24), -99, cp.int64)
        dims = tuple(map(np.int64, (s.n_prim, *s.grid_shape, b)))
        probe(((s.n_prim + 127) // 128,), (128,), (cp.asarray(s.block_table), cp.asarray(s.block_coords), *dims, out))
        np.testing.assert_array_equal(out.get().T, expected)


@requires_gpu
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_n320_device_offsets(dtype):
    # Exercise real device indexing at both integer limits without allocating
    # a 39/78 GiB vector. Only the full B=4 block table needs to be resident.
    n, b = 320, 4
    grid = (2*n, 2*n, n)
    blocks = tuple(d // b for d in grid)
    n_cells = int(np.prod(grid))
    width = 2 * 20
    cells = np.array([0, 2**31 // width, 2**31 // width + 1, 2**32 // width + 1, n_cells - 1])
    q = np.array(np.unravel_index(cells // b**3, blocks)).T * b
    q += np.array(np.unravel_index(cells % b**3, (b,)*3)).T
    source = build_block_sparse_rocksalt_cuda_source(dtype, n_orb=10, n_spin=2)
    probe = cp.RawKernel(source + r"""
    extern "C" __global__ void offsets(const int* table, const long long* q, long long* out,
            long long n1, long long n2, long long n0, long long b, long long count) {
        int i = threadIdx.x;
        long long id = rs_bs_lookup(table, q[3*i], q[3*i+1], q[3*i+2], n1,n2,n0, b,b*b*b);
        long long last = rs_bs_offset(id) + 2*LOCAL_DIM - 1;
        out[2*i] = last;
        out[2*i+1] = 2 * rs_bs_offset(count) + last;
    }
    """, "offsets")
    table = cp.arange(np.prod(blocks), dtype=cp.int32)
    out = cp.empty((len(cells), 2), cp.int64)
    args = tuple(map(np.int64, (*blocks, b, n_cells)))
    probe((1,), (len(cells),), (table, cp.asarray(q, dtype=cp.int64, order="C"), out, *args))
    last = (cells + 1) * width - 1
    np.testing.assert_array_equal(out.get(), np.column_stack((last, 2 * n_cells * width + last)))


@backends
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("material", ["PbS", "shell"])
def test_batch_fused_and_vacuum(backend, dtype, material, record_property):
    s, r, codes = _isolated_dot(material)
    s.set_k_frac((0.11, -0.29, 0.37))
    ref = _cartesian_csr(s, r, codes, material == "shell")
    active = np.repeat(codes != 0, s.local_dim)
    rng = np.random.default_rng(2012)
    shape = (2, 3, s.dimension)
    x, old = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    # Do not pre-zero either operand: only active sites enter the recurrence
    # and both fp64 reductions. Use the exact input precision for the oracle.
    a, b = 44.0, 2.5
    hx = (ref @ x.T).T
    expected = (2 / a) * (hx - b * x.astype(complex)) - old
    expected[:, ~active] = 0
    projected = x.copy()
    projected[:, ~active] = 0
    if backend == "gpu":
        cur, prev = cp.asarray(x), cp.asarray(old)
        guard = cp.full(x.size + 2, 123 - 5j, dtype=dtype)
        out = guard[1:-1].reshape(x.shape)
        assert s.matvec_batch_gpu(cur, out) is out
        result = out.get()
        s.chebyshev_step_batch_gpu(cur, prev, a, b)
        step = prev.get()
        single = cp.asarray(old[0])
        s.chebyshev_step_gpu(cur[0], single, a, b)
        fused = cp.asarray(old[0])
        stats = cp.full(4, 123., dtype=cp.float64)
        s.chebyshev_step_fused_gpu(cur[0], fused, a, b, stats[:1], stats[2:3])
        norm2, dot = stats[::2].get()
        np.testing.assert_array_equal(stats[1::2].get(), 123.)
        np.testing.assert_array_equal(single.get(), fused.get())
        fused = fused.get()
        np.testing.assert_array_equal(cur.get(), x)
        out[:] = cur
        s.zero_vacuum_inplace(out)
        np.testing.assert_array_equal(out.get(), projected)
        np.testing.assert_array_equal(guard[[0, -1]].get(), 123 - 5j)
        empty = cur[:0]
        assert s.matvec_batch_gpu(empty).shape == empty.shape
        s.chebyshev_step_batch_gpu(empty, empty.copy(), a, b)
    else:
        result = s.matvec_batch_cpu(x)
        step = old.copy()
        s.chebyshev_step_batch_cpu(x, step, a, b)
        fused = old[0].copy()
        norm2, dot = s.chebyshev_step_fused_cpu(x[0], fused, a, b)
        out = x.copy()
        s.zero_vacuum_inplace(out)
        np.testing.assert_array_equal(out, projected)
    tol = 1e-15 if dtype == np.complex128 else 1e-6
    for name, actual, target in (("batch_H", result, hx), ("batch_step", step, expected),
                                 ("fused_step", fused, expected[0])):
        err = _relative(actual, target)
        record_property(name, err)
        assert err <= tol
        assert not np.any(actual[..., ~active])
    current = projected[0].astype(complex)
    nxt = fused.astype(complex)
    norm_err = abs(norm2 - np.vdot(current, current).real) / np.vdot(current, current).real
    dot_err = abs(dot - np.vdot(current, nxt).real) / (np.linalg.norm(current) * np.linalg.norm(nxt))
    record_property("norm", norm_err)
    record_property("dot_scaled", dot_err)
    assert max(norm_err, dot_err) <= 1e-14


@requires_gpu
def test_reject_unsafe_device_buffers_before_launch():
    s, _, _ = _isolated_dot("PbS")
    d = s.dimension
    base = cp.ones(2 * d + 1, dtype=cp.complex128)
    batch = base[:-1].reshape(2, d)
    overlapping = base[1:].reshape(2, d)
    x, old = batch
    stat = cp.ones(1, dtype=cp.float64)
    for invalid in (overlapping, batch, batch[:1], batch.astype(cp.complex64), batch[:, ::-1]):
        with pytest.raises(ValueError):
            s.matvec_batch_gpu(batch, invalid)
        with pytest.raises(ValueError):
            s.chebyshev_step_batch_gpu(batch, invalid, 3., 1.)
    with pytest.raises(ValueError):
        s.matvec_gpu(x, overlapping[0])
    with pytest.raises(ValueError):
        s.velocity_matvec_gpu(x, old[:-1])
    with pytest.raises(ValueError):
        s.chebyshev_step_gpu(x[:-1], old[:-1], 3., 1.)
    with pytest.raises(ValueError):
        s.zero_vacuum_inplace(x[::-1])
    for invalid in (stat[:0], stat.astype(cp.float32), stat, old.view(cp.float64)[:1]):
        with pytest.raises(ValueError):
            s.chebyshev_step_fused_gpu(x, old, 3., 1., stat, invalid)
    np.testing.assert_array_equal(stat.get(), 1.)
    np.testing.assert_array_equal(base.get(), 1.)


def test_reject_invalid_geometry_and_hamiltonian_inputs():
    s, _, _ = _isolated_dot("shell")
    table, coords = s.block_table.astype(np.int64), s.block_coords.copy()
    masks = (s.anion_codes_blk, s.cation_codes_blk)
    table[tuple(coords[0])] = 2**32  # would silently narrow to zero
    with pytest.raises(ValueError, match="inverse"):
        BlockSparseRocksaltStencil(s.repeat, 4, table, coords, *masks)
    coords[0, 0] = -1
    with pytest.raises(ValueError, match="outside"):
        BlockSparseRocksaltStencil(s.repeat, 4, s.block_table, coords, *masks)
    args = (s.repeat, 4, s.block_table, s.block_coords, *masks)
    bad = s.onsite_core.copy()
    bad[0, 1] += 1j
    with pytest.raises(ValueError, match="Hermitian"):
        BlockSparseRocksaltStencil(*args, onsite_cation_surface=bad)
    near = s.onsite_core + 1e-13j * np.eye(s.local_dim)
    rounded = BlockSparseRocksaltStencil(*args, onsite_cation_surface=near)
    np.testing.assert_array_equal(rounded.onsite_cation_surface, s.onsite_core)
    with pytest.raises(ValueError, match="finite"):
        BlockSparseRocksaltStencil(*args, passivation_cation_shift_eV=np.nan)
    with pytest.raises(ValueError, match="real"):
        BlockSparseRocksaltStencil(*args, hop_surface=1j * s.hop_core)
    with pytest.raises(ValueError, match="orbital indices"):
        build_block_sparse_rocksalt_cuda_source(n_orb=4, idx_s=0, idx_px=1, idx_py=2, idx_pz=4)
    x = np.zeros(s.dimension, dtype=complex)
    with pytest.raises(ValueError, match="alias"):
        s.chebyshev_step_fused_cpu(x, x, 2., 0.)
    with pytest.raises(ValueError, match="scaling"):
        s.chebyshev_step_cpu(x, x.copy(), 0., 0.)


@pytest.mark.parametrize("block_size", [1, 2, 4, 8])
def test_rocksalt_block_sparse_lent_nnn_cpu_and_gpu_parity(block_size: int) -> None:
    """Core-shell porous PbS/CdS (6-NN + 12-NNN, non-Gamma k) matches dense stencil to <= 1e-15."""
    n = max(4, block_size)
    qd = build_single_qd_mask(
        n=n,
        core_diameter_nm=1.4,
        shell_thickness_nm=0.3,
        a_ref_A=5.936,
        shape="sphere",
        lattice="rocksalt",
    )
    # Move the dot onto the p1 seam so the +/-2 hops carry nonzero amplitudes.
    # One p1 slab is exactly (2*n)*n/4 bytes for these even repeats.
    shift_bytes = n * (2 * n) * n // 4
    dense = MatrixFreeRocksaltStencil.from_2bit_masks(
        qd.repeat,
        np.roll(qd.anion_codes, shift_bytes),
        np.roll(qd.cation_codes, shift_bytes),
        PBS_CDS_SP3_SOC_MODEL,
        k_frac=(0.17, -0.23, 0.31),
        include_nnn=True,
    )
    bs = BlockSparseRocksaltStencil.from_dense_stencil(dense, block_size=block_size)
    assert bs.block_size == block_size
    assert bs.n_occ_blocks < bs.n_total_blocks or block_size == n

    rng = np.random.default_rng(20261229 + block_size)
    x_dense = (rng.standard_normal(dense.dimension) + 1j * rng.standard_normal(dense.dimension)).astype(np.complex128)
    dense.zero_vacuum_inplace(x_dense, backend="cpu")
    x_bs = bs.pack_dense_vector(x_dense)

    y_dense = dense.matvec_cpu(x_dense)
    y_bs_cpu = bs.matvec_cpu(x_bs)
    ref_bs = bs.pack_dense_vector(y_dense)
    rel_cpu = float(np.linalg.norm(y_bs_cpu - ref_bs) / np.linalg.norm(ref_bs))
    assert rel_cpu <= 1.0e-15, f"CPU H parity failed (B={block_size}): {rel_cpu:.3e}"

    # Velocity parity along all 3 Cartesian axes
    for ax in (0, 1, 2):
        v_dense = dense.velocity_matvec_cpu(x_dense, axis=ax)
        v_bs_cpu = bs.velocity_matvec_cpu(x_bs, axis=ax)
        v_ref = bs.pack_dense_vector(v_dense)
        rel_v = float(np.linalg.norm(v_bs_cpu - v_ref) / np.linalg.norm(v_ref))
        assert rel_v <= 1.0e-15, f"CPU v_{ax} parity failed (B={block_size}): {rel_v:.3e}"

    if HAS_GPU:
        assert cp is not None
        x_gpu = cp.asarray(x_bs, dtype=cp.complex128)
        y_gpu = bs.matvec_gpu(x_gpu).get()
        rel_gpu = float(np.linalg.norm(y_gpu - ref_bs) / np.linalg.norm(ref_bs))
        assert rel_gpu <= 1.0e-15, f"GPU c128 H parity failed (B={block_size}): {rel_gpu:.3e}"

        for ax in (0, 1, 2):
            v_gpu = bs.velocity_matvec_gpu(x_gpu, axis=ax).get()
            v_ref = bs.pack_dense_vector(dense.velocity_matvec_cpu(x_dense, axis=ax))
            rel_vg = float(np.linalg.norm(v_gpu - v_ref) / np.linalg.norm(v_ref))
            assert rel_vg <= 1.0e-15, f"GPU c128 v_{ax} parity failed (B={block_size}): {rel_vg:.3e}"

        # Fused Chebyshev step GPU check
        e_lo, e_hi = bs.estimate_spectral_bounds()
        a_s = 0.5 * (e_hi - e_lo)
        b_s = 0.5 * (e_hi + e_lo)
        v_old = (rng.standard_normal(bs.dimension) + 1j * rng.standard_normal(bs.dimension)).astype(np.complex128)
        bs.zero_vacuum_inplace(v_old, backend="cpu")
        v_old_cpu = v_old.copy()
        n2_cpu, dot_cpu = bs.chebyshev_step_fused_cpu(x_bs, v_old_cpu, a_s, b_s)
        v_old_gpu = cp.asarray(v_old, dtype=cp.complex128)
        n2_gpu, dot_gpu = bs.chebyshev_step_fused_gpu(x_gpu, v_old_gpu, a_s, b_s)
        assert float(np.linalg.norm(v_old_gpu.get() - v_old_cpu) / np.linalg.norm(v_old_cpu)) <= 1.0e-14
        assert abs(float(n2_gpu.get()[0]) - n2_cpu) / max(abs(n2_cpu), 1.0) <= 1.0e-14
        assert abs(float(dot_gpu.get()[0]) - dot_cpu) / max(abs(dot_cpu), 1.0) <= 1.0e-14
        bs.free_gpu()


def test_pbs_sp3d5s_star_b4_dense_parity_symmetry_kubo_and_vram() -> None:
    """Gate G-U2: Poddubny PbS sp3d5s*+SOC (20 orb) B=4 parity <= 1e-15, Kramers <= 1e-14, VRAM savings."""
    pbs_card = get_material_card("PbS")
    pbs_params = pbs_card.to_gpu_stencil_params()
    # Dense-stencil comparison (n=4, B=4 -> 8x8x4 primitive cells)
    qd_small = build_single_qd_mask(
        n=4,
        core_diameter_nm=1.4,
        shell_thickness_nm=0.0,
        a_ref_A=float(pbs_card.a0_A),
        shape="sphere",
        lattice="rocksalt",
    )
    dense_s = MatrixFreeRocksaltStencil.from_2bit_masks(
        qd_small.repeat,
        qd_small.anion_codes,
        qd_small.cation_codes,
        pbs_params,
        k_frac=(0.0, 0.0, 0.0),
        include_nnn=False,
    )
    bs_s = BlockSparseRocksaltStencil.from_dense_stencil(dense_s, block_size=4)
    assert bs_s.local_dim == 20

    rng = np.random.default_rng(77)
    u_d = (rng.standard_normal(dense_s.dimension) + 1j * rng.standard_normal(dense_s.dimension)).astype(np.complex128)
    v_d = (rng.standard_normal(dense_s.dimension) + 1j * rng.standard_normal(dense_s.dimension)).astype(np.complex128)
    dense_s.zero_vacuum_inplace(u_d, backend="cpu")
    dense_s.zero_vacuum_inplace(v_d, backend="cpu")
    u_bs = bs_s.pack_dense_vector(u_d)
    v_bs = bs_s.pack_dense_vector(v_d)

    # Exact parity vs dense
    hv_ref = bs_s.pack_dense_vector(dense_s.matvec_cpu(v_d))
    hv_cpu = bs_s.matvec_cpu(v_bs)
    assert float(np.linalg.norm(hv_cpu - hv_ref) / np.linalg.norm(hv_ref)) <= 1.0e-15

    # Hermiticity of H and v_alpha
    hu_cpu = bs_s.matvec_cpu(u_bs)
    herm_err = abs(np.vdot(u_bs, hv_cpu) - np.vdot(hu_cpu, v_bs)) / (np.linalg.norm(u_bs) * np.linalg.norm(hv_cpu))
    assert herm_err <= 1.0e-15

    for ax in (0, 1, 2):
        va_u = bs_s.velocity_matvec_cpu(u_bs, axis=ax)
        va_v = bs_s.velocity_matvec_cpu(v_bs, axis=ax)
        v_herm = abs(np.vdot(u_bs, va_v) - np.vdot(va_u, v_bs)) / (np.linalg.norm(u_bs) * np.linalg.norm(va_v))
        assert v_herm <= 1.0e-15

    # Time-reversal / Kramers invariance at Gamma: T H T^-1 = H
    tv = _time_reversal_apply(v_bs, bs_s.local_dim)
    htv = bs_s.matvec_cpu(tv)
    thv = _time_reversal_apply(hv_cpu, bs_s.local_dim)
    kramers_err = float(np.linalg.norm(htv - thv) / np.linalg.norm(hv_cpu))
    assert kramers_err <= 1.0e-14, f"Kramers TR err {kramers_err:.3e}"

    if HAS_GPU:
        assert cp is not None
        v_gpu = cp.asarray(v_bs, dtype=cp.complex128)
        hv_gpu = bs_s.matvec_gpu(v_gpu).get()
        assert float(np.linalg.norm(hv_gpu - hv_ref) / np.linalg.norm(hv_ref)) <= 1.0e-15

        # Kubo smoke test on GPU (c128) at Poddubny PbS mid-gap EF = +0.145 eV
        omega = np.linspace(0.2, 2.5, 40)
        k_bs = compute_kubo_optical_conductivity(
            bs_s, axis="x", fermi_eV=0.145, temperature_K=300.0,
            omega_eV=omega, broadening_eV=0.08, n_random=8, seed=42,
            dtype=np.complex128, backend="gpu",
        )
        assert np.all(np.isfinite(k_bs.sigma_re_S_m))
        assert float(np.max(k_bs.sigma_re_S_m)) > 0.0
        dense_s.free_gpu()
        bs_s.free_gpu()

    # Realistic porous disordered PbS supercrystal (n=32 -> 64x64x32, 2x2x2 dots of 7.801 nm at 9.5 nm pitch)
    qd_por = build_disordered_cqd_supercrystal_mask(
        n=32,
        n_dots_per_axis=2,
        core_diameter_nm=7.801,
        shell_thickness_nm=0.0,
        neck_diameter_nm=2.0,
        polydispersity_sigma=0.05,
        neck_prob=0.85,
        vacuum_pores=True,
        a_ref_A=float(pbs_card.a0_A),
        lattice="rocksalt",
        seed=42,
    )
    bs_por_b4 = BlockSparseRocksaltStencil.from_qd_mask(qd_por, pbs_card, block_size=4, include_nnn=False)
    rep_b4 = bs_por_b4.memory_report(dtype=np.complex64)
    assert rep_b4["vram_savings_fraction"] >= 0.35, f"B=4 VRAM savings too low: {rep_b4['vram_savings_fraction']:.2%}"
    bs_por_b2 = BlockSparseRocksaltStencil.from_qd_mask(qd_por, pbs_card, block_size=2, include_nnn=False)
    rep_b2 = bs_por_b2.memory_report(dtype=np.complex64)
    assert rep_b2["vram_savings_fraction"] >= 0.50, f"B=2 VRAM savings too low: {rep_b2['vram_savings_fraction']:.2%}"
    if HAS_GPU:
        assert cp is not None
        x_p = cp.ones(bs_por_b4.dimension, dtype=cp.complex64)
        bs_por_b4.zero_vacuum_inplace(x_p, backend="gpu")
        y_p = bs_por_b4.matvec_gpu(x_p)
        assert bool(cp.all(cp.isfinite(y_p)).get())
        bs_por_b4.free_gpu()
        bs_por_b2.free_gpu()
