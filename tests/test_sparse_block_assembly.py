"""Sparse assembly against direct block arithmetic, including exact velocity callbacks."""
import numpy as np
import pytest

from kane3d.multiscale import (
    EquivariantLoRADimerSurrogate,
    WannierPatchSuperlattice,
    build_synthetic_quaternion_dimer_dataset,
)
from kane3d.multiscale.wannier_patch import _assemble_bsr_to_csr


@pytest.fixture(scope="module")
def model():
    data = build_synthetic_quaternion_dimer_dataset(n_samples=24, n_modes=8, include_velocity=True, seed=7)
    result = EquivariantLoRADimerSurrogate(n_modes=8, lora_rank=2, poly_degree=2)
    result.fit(data, prepopulate_cache=True)
    return result


def _cached_velocities(model, features):
    return model.core_bank.lookup_batch(
        features[:, :3], model._eval_core_lora_batch, need_velocity=True
    )[1]


@pytest.mark.parametrize("add_adjoint", [False, True])
@pytest.mark.parametrize("pairs", [[], [(2, 0), (2, 1)], [(1, 0), (0, 1), (2, 0), (2, 0), (1, 1)]])
def test_block_placement_and_multiplicity(pairs, add_adjoint):
    """Directed, reverse, parallel and self-loop contributions, with a zero diagonal."""
    rng = np.random.default_rng(611)
    n, m = 3, 4
    src, dst = np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T
    shape = (n + len(pairs), m, m)
    blocks = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).transpose(0, 2, 1)
    blocks[0] = 0
    saved = blocks.copy()
    result = _assemble_bsr_to_csr(n, m, blocks[:n], src, dst, blocks[n:], add_hermitian_conjugate=add_adjoint)
    ref = np.zeros((n, m, n, m), complex)
    support = set()
    for i in range(n):
        ref[i, :, i] = blocks[i]
        support.add((i, i))
    for (i, j), block in zip(pairs, blocks[n:]):
        ref[i, :, j] += block
        support.add((i, j))
    if add_adjoint:
        for (i, j), block in zip(pairs, blocks[n:]):
            ref[j, :, i] += block.T.conj()
            support.add((j, i))
    assert result.has_canonical_format
    assert result.nnz == len(support) * m * m
    np.testing.assert_array_equal(result.toarray(), ref.reshape(n*m, n*m))
    np.testing.assert_array_equal(blocks, saved)


@pytest.mark.parametrize("implicit", [False, True])
def test_omitted_exact_velocity_is_zero(model, monkeypatch, implicit):
    """Mark fresh empty complex buffers so stale data cannot accidentally pass."""
    old = np.empty

    def poison(*args, **kwargs):
        a = old(*args, **kwargs)
        if a.dtype == np.complex128 and a.shape[-2:] == (8, 8):
            a.fill(np.nan)
        return a

    def exact(p, q, neck):
        zero = np.zeros((len(p), 8, 8), complex)
        return zero, zero, zero, None, None, None

    shape = (1, 2, 2)
    edges = WannierPatchSuperlattice.build_grid_edges(shape)
    f = np.zeros((4, 5))
    cores = _cached_velocities(model, f)
    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", poison)
        result = model.assemble_superlattice_csr(
            f, grid_shape=shape, edges=None if implicit else edges, use_cache=True,
            exact_dimer_evaluator=exact, defect_edge_mask=np.ones(len(edges[0]), dtype=bool),
        )
    assert result.routing_stats.n_edge_exact_routed == 4
    for ax, matrix in enumerate(result.velocity_csr):
        ref = np.zeros((4, 8, 4, 8), complex)
        for i in range(4):
            ref[i, :, i] = cores[ax, i]
        np.testing.assert_array_equal(matrix.toarray(), ref.reshape(32, 32))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_3d_grid_longitudinal_excess_follows_the_bond(model, axis):
    """On a single directed bond, its onsite and hopping increments use the same axis."""
    f = np.zeros((2, 5))
    shape = tuple(2 if i == axis else 1 for i in range(3))
    odd = np.diag([1, -1] * 4)
    vel = np.zeros((3, 1, 8, 8), complex)
    vel[0, 0] = odd

    def exact(p, q, neck):
        zero = np.zeros((1, 8, 8), complex)
        return zero, zero, zero, vel, 2 * vel, 1j * np.eye(8)[None, None] * np.array([1, 0, 0])[:, None, None, None]

    cores = _cached_velocities(model, f)
    result = model.assemble_superlattice_csr(
        f, grid_shape=shape, use_cache=True, exact_dimer_evaluator=exact, defect_edge_mask=[True],
    )
    for ax, matrix in enumerate(result.velocity_csr):
        ref = np.zeros((16, 16), complex)
        ref[:8, :8], ref[8:, 8:] = cores[ax]
        if ax == axis:
            ref[:8, :8] += odd
            ref[8:, 8:] += 2 * odd
            ref[:8, 8:] = 1j * np.eye(8)
            ref[8:, :8] = -1j * np.eye(8)
        np.testing.assert_allclose(matrix.toarray(), ref, atol=1e-15, rtol=0)


@pytest.mark.parametrize("cached,velocities,defect", [
    (False, False, False), (True, True, False), (True, True, True), (False, True, True),
])
def test_tiled_predictions_keep_order_and_cache(model, monkeypatch, cached, velocities, defect):
    """Force several partial tiles and nonconsecutive scatter destinations."""
    from kane3d.multiscale import lora_dimer_tb as impl

    f = np.random.default_rng(420).normal(scale=0.002, size=(14, 5))
    src = np.array([1, 8, 4, 6, 3, 1, 5, 7, 9, 0, 2, 13, 9, 7, 5, 10])
    dst = np.array([2, 3, 5, 8, 4, 6, 7, 8, 2, 5, 3, 10, 4, 3, 4, 12])
    calls = []

    def exact(p, q, neck):
        calls.append(len(p))
        h = np.broadcast_to(np.eye(8), (len(p), 8, 8)).copy()
        v = np.stack([1j * h, 2j * h, -3j * h], axis=0)
        return h, -h, 0.125 * h, None, None, v

    kw = dict(use_cache=cached, compute_velocity=velocities, edges=(src, dst, None))
    if defect:
        kw.update(exact_dimer_evaluator=exact, defect_edge_mask=(np.arange(len(src)) % 3 == 1))
    baseline = model.assemble_superlattice_csr(f, **kw)
    assert bool(calls) == defect
    if defect:
        assert calls == [baseline.routing_stats.n_edge_exact_routed]
    baseline_matrices = (baseline.H_csr, *(baseline.velocity_csr or ()))
    monkeypatch.setattr(impl, "_DIMER_BATCH_BYTES", 3 * 8 * 8 * 16)
    for _ in range(2):
        trial = model.assemble_superlattice_csr(f, **kw)
        if defect:
            assert calls[-1] == calls[0]
        current = (trial.H_csr, *(trial.velocity_csr or ()))
        assert len(baseline_matrices) == len(current) == (4 if velocities else 1)
        for ref, mat in zip(baseline_matrices, current):
            assert mat.has_canonical_format
            np.testing.assert_array_equal(mat.indptr, ref.indptr)
            np.testing.assert_array_equal(mat.indices, ref.indices)
            np.testing.assert_allclose(mat.data, ref.data, atol=1e-13, rtol=0)
    if defect:
        assert len(calls) == 3
