"""Small native CUDA checks against the uncompressed rocksalt CPU operator."""

import numpy as np
import pytest

from kane3d.gpu_tb.block_sparse_rocksalt_stencil import BlockSparseRocksaltStencil
from kane3d.gpu_tb.stencil_cuda import pack_2bit
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil


@pytest.fixture(scope="module")
def cp():
    cupy = pytest.importorskip("cupy")

    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError as exc:
        if exc.status != 100:  # cudaErrorNoDevice
            raise
        count = 0
    if count == 0:
        pytest.skip("No CUDA device")
    return cupy


def _operators(include_nnn):
    anion = np.ones((8, 16, 4), dtype=np.uint8)
    cation = anion.copy()
    anion[:4, 4:8] = cation[:4, 4:8] = 0
    anion[4, 7, 2] = cation[7, 8, 3] = 0
    anion[1, 3, 0] = cation[1, 3, 0] = 0
    anion[5, :, 1] = cation[3, 8:, 2] = 2
    anion[7, 15, 3] = cation[0, 0, 0] = 3
    dense = MatrixFreeRocksaltStencil.from_2bit_masks(
        (4, 8, 4), pack_2bit(anion), pack_2bit(cation),
        include_nnn=include_nnn, k_frac=(0.11, 0.31, 0.21),
        passivation_anion_shift_eV=0.23, passivation_cation_shift_eV=-0.17,
        surface_anion_shift_eV=0.05, surface_cation_shift_eV=0.1,
        surface_material="shell",
    )
    op = BlockSparseRocksaltStencil.from_dense_stencil(dense, block_size=4)
    assert op.has_nnn == include_nnn
    assert (op.n_void_blocks, op.n_prim, op.n_active_atoms) == (1, 448, 892)
    return dense, op


@pytest.mark.parametrize("include_nnn", [False, True])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_rocksalt_native_cuda(cp, include_nnn, dtype, record_testsuite_property):
    dense, op = _operators(include_nnn)
    case = f"{dtype.__name__}_nnn_{include_nnn}"
    tol = 1.2e-5 if dtype == np.complex64 else 3e-13

    def check(name, actual, expected, tolerance=tol):
        actual = cp.asnumpy(actual)
        record_testsuite_property(f"{case}_{name}_max_abs", float(np.max(abs(actual - expected))))
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance,
                                   equal_nan=False, err_msg=name)

    # Quantize inputs once, then evaluate the CPU reference in double precision.
    rng = np.random.default_rng(9348)
    shape = (4, op.dimension)
    raw = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    active = np.repeat(op.active_atom_mask_cpu().ravel(), op.local_dim)
    projected = raw.astype(np.complex128)
    projected[:, ~active] = 0
    raw[:, ~active] = np.nan
    cur, old = projected[:2], projected[2:]
    cur_gpu, old_gpu = cp.asarray(raw[:2]), cp.asarray(raw[2:])
    x = np.stack([op.unpack_to_dense_vector(row) for row in cur])
    hx = np.stack([op.pack_dense_vector(dense.matvec_cpu(row)) for row in x])
    check("matvec", op.matvec_gpu(cur_gpu[0]), hx[0])
    check("matvec_batch", op.matvec_batch_gpu(cur_gpu), hx)
    for axis in range(3):
        velocity = op.pack_dense_vector(dense.velocity_matvec_cpu(x[0], axis))
        check(f"velocity_{axis}", op.velocity_matvec_gpu(cur_gpu[0], axis=axis), velocity)

    a, b = 24.0, 0.15
    expected = 2 * (hx - b * cur) / a - old
    single = old_gpu[0].copy()
    op.chebyshev_step_gpu(cur_gpu[0], single, a, b)
    check("cheb", single, expected[0])
    batch = old_gpu.copy()
    op.chebyshev_step_batch_gpu(cur_gpu, batch, a, b)
    check("cheb_batch", batch, expected)
    fused = old_gpu[0].copy()
    norm, dot = op.chebyshev_step_fused_gpu(cur_gpu[0], fused, a, b)
    check("cheb_fused", fused, expected[0])
    check("norm", norm, [np.vdot(cur[0], cur[0]).real], tolerance=3e-13)
    check("dot", dot, [np.vdot(cur[0], expected[0]).real])

    op.zero_vacuum_inplace(cur_gpu, backend="gpu")
    check("projection", cur_gpu, cur, tolerance=0)
    # Changing k after the first launches must update cached device phase tables.
    op.set_k_frac((0, 0, 0))
    dense.set_k_frac((0, 0, 0))
    check("gamma", op.matvec_gpu(cur_gpu[0]), op.pack_dense_vector(dense.matvec_cpu(x[0])))
