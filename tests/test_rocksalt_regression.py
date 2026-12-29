"""Small CPU references for the compact rocksalt stencil. No GPU is required."""

import numpy as np
import pytest

from kane3d import gpu_tb
from kane3d.gpu_tb import block_sparse_rocksalt_stencil as compact
from kane3d.gpu_tb.stencil_cuda import pack_2bit
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil


@pytest.mark.parametrize("name", [
    "BlockSparseRocksaltStencil",
    "resolve_rocksalt_block_size",
    "build_block_sparse_rocksalt_cuda_source",
])
def test_public_rocksalt_symbols_resolve_to_their_module(name):
    assert getattr(gpu_tb, name) is getattr(compact, name)


def _operators(include_nnn=True):
    anion = np.ones((4, 4, 2), dtype=np.uint8)
    cation = anion.copy()
    anion[:2, :2] = cation[:2, :2] = 0  # One entire block is absent.
    anion[2, 1, 1] = cation[3, 2, 1] = 0  # Two partial vacancies.
    anion[3, :, 0] = 2
    cation[2, :, 1] = 2
    anion[1, 2, 0] = cation[0, 2, 1] = 3
    dense = MatrixFreeRocksaltStencil.from_2bit_masks(
        (2, 2, 2), pack_2bit(anion), pack_2bit(cation), include_nnn=include_nnn,
        k_frac=(0.13, 0.31, 0.19), passivation_anion_shift_eV=0.23,
        passivation_cation_shift_eV=-0.17, surface_anion_shift_eV=0.05,
        surface_cation_shift_eV=0.1,
    )
    sparse = compact.BlockSparseRocksaltStencil.from_dense_stencil(dense, block_size=2)
    assert (sparse.box_equivalent_atoms, sparse.n_atoms, sparse.n_active_atoms) == (64, 48, 46)
    return dense, sparse


def _vectors(n):
    rng = np.random.default_rng(9348)
    return rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))


@pytest.mark.parametrize("include_nnn", [False, True])
def test_compaction_preserves_hamiltonian_and_velocity(include_nnn):
    dense, sparse = _operators(include_nnn)
    x, y = _vectors(dense.dimension)
    u, v = map(sparse.pack_dense_vector, (x, y))
    hu, hv = sparse.matvec_batch_cpu(np.stack([u, v]))
    for trial, result in [(x, hu), (y, hv)]:
        np.testing.assert_allclose(sparse.unpack_to_dense_vector(result),
                                   dense.matvec_cpu(trial), atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(np.vdot(v, hu), np.vdot(hv, u), atol=5e-12, rtol=2e-13)
    for axis in range(3):
        velocity = sparse.velocity_matvec_cpu(u, axis)
        np.testing.assert_allclose(sparse.unpack_to_dense_vector(velocity),
                                   dense.velocity_matvec_cpu(x, axis), atol=2e-13, rtol=2e-13)


def test_velocity_matches_bloch_derivative_with_intra_cell_displacement():
    """The Bloch phase excludes the anion basis displacement along x."""
    _, op = _operators()
    x, _ = _vectors(op.dimension)
    k = np.array(op.k_frac)
    hx = op.matvec_cpu(x)
    for axis in range(3):
        step = 1.0e-5
        dk = step * np.eye(3)[axis]
        op.set_k_frac(k + dk)
        plus = op.matvec_cpu(x)
        op.set_k_frac(k - dk)
        minus = op.matvec_cpu(x)
        op.set_k_frac(k)
        derivative = (plus - minus) * op.a_ref_A * op.repeat[axis] / (4 * np.pi * step)
        if axis == 0:
            offset = np.zeros((op.n_prim, 2, op.local_dim))
            offset[:, 0] = op.a_ref_A / 2
            r = offset.ravel()
            derivative += 1j * (op.matvec_cpu(r * x) - r * hx)
        np.testing.assert_allclose(op.velocity_matvec_cpu(x, axis), derivative,
                                   rtol=2e-8, atol=2e-8)


def test_fused_step_ignores_nan_vacancies_and_matches_projected_recurrence():
    _, op = _operators()
    cur, old = _vectors(op.dimension)
    active = np.repeat(op.active_atom_mask_cpu().ravel(), op.local_dim)
    cur[~active] = old[~active] = 0.
    expected = 2 * (op.matvec_cpu(cur) - 0.15 * cur) / 24.0 - old
    norm = np.vdot(cur, cur).real
    dot = np.vdot(cur, expected).real
    cur[~active] = old[~active] = np.nan
    actual = op.chebyshev_step_fused_cpu(cur, old, a_scale=24., b_shift=0.15)
    np.testing.assert_allclose(old, expected, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(actual, [norm, dot], rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize("bad_size", [7, 9, 32])
@pytest.mark.parametrize("side", [0, 1])
def test_compact_masks_require_exact_packed_lengths(bad_size, side):
    masks = [np.ones(8, dtype=np.uint8) for _ in range(2)]
    masks[side] = np.ones(bad_size, dtype=np.uint8)
    with pytest.raises(ValueError, match="length"):
        compact.BlockSparseRocksaltStencil.from_2bit_masks((2, 2, 2), *masks, block_size=2)
