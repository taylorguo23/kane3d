"""Targeted regression tests for FEAST windows, FFT parity and memory accounting.

Covers:
1. Defect #4A: Empty-window FEAST ghost-state bug in ``solve_matrixfree_fft_vca_feast``
   (``200_cage`` ``n=6``, empty ``e_window=(0.0, 0.30)`` must return 0 states with
   ``window_certified=True``; populated windows must still converge with
   ``window_certified=True``).
2. Defect #6A: ``PlaneWaveKane8(..., force_fft=True)`` bit-exact ``<1e-14 eV`` parity
   against ``kane3d.jax_backend.kane8_jax`` on ``200_cage`` ``M=4`` (dense, MF-FFT,
   and ``GpuMFFFTKane8Operator``), while default ``force_fft=False`` preserves analytic
   Fourier coefficients.
3. Defect #6B: Exact ``M=7`` (``n_pw=1,419``, ``dim=11,352``) and ``M=8``
   (``n_pw=2,109``, ``dim=16,872``) plane-wave basis dimensions and matching
   ``pw_mffft_gpu.py`` module docstring.
4. Defect #5: Exact pruned nearest-neighbor CSR memory accounting in
   ``benchmarks/bench_100m_gpu.py`` (19.8 nnz/row ``sp3s*+SOC``, 36.8 nnz/row
   ``sp3d5s*+SOC``, int32 vs mandatory int64 indices at ``nnz >= 2**31``), yielding
   ``435.9 GB`` (``406.0 GiB``) in ``c64`` and ``648.5 GB`` (``604.0 GiB``) in ``c128``
   at ``n=256`` (not the 7.39x inflated ``3,221 GB``).
5. Defect #4B & #6C: Cleaned ``benchmarks/bench_vca_and_mffft_gpu.py`` docstrings and
   ``--bench-dense-m7`` CLI flag support.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from kane3d.geometry.fields import generate_composition_field
from kane3d.gpu_tb.fft_vca_gpu import solve_matrixfree_fft_vca_feast
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
from kane3d.hamiltonians.atomistic_sk import (
    HALASZ_BALENTS_2012_SP3S_STAR,
    AtomisticSKModel,
    get_sk_preset,
)
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
from kane3d.materials.database import get_material_pair
from kane3d.schema.spec import GeometrySpec
from kane3d.solvers import pw_mffft_gpu
from kane3d.solvers.pw_mffft_gpu import GpuMFFFTKane8Operator

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_benchmark_module(filename: str, mod_name: str):
    path = REPO_ROOT / "benchmarks" / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Defect #4A: Empty-window FEAST ghost-state bug vs populated window
# ---------------------------------------------------------------------------


@pytest.mark.loop2
def test_feast_empty_window_n6_no_ghost_states_and_populated_converges() -> None:
    """Empty (0.0, 0.30) window on n=6 200_cage certifies 0 states; populated window converges."""
    st6 = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=6, xbar=0.25)

    # Empty mid-gap window: previously leaked a ghost state with res ~ 0.33-0.52 eV, cert=False
    res_empty = solve_matrixfree_fft_vca_feast(
        st6,
        k_frac=(0.0, 0.0, 0.0),
        e_window=(0.0, 0.30),
        subspace_dim=4,
        contour_points=4,
        max_iters=3,
        gmres_tol=1e-4,
        residual_tol=1e-5,
        max_gmres_iter=40,
        use_gpu=False,
    )
    assert len(res_empty.energies) == 0, f"Ghost states leaked: E={res_empty.energies}, res={res_empty.residuals}"
    assert res_empty.eigenvectors.shape == (st6.dimension, 0)
    assert len(res_empty.residuals) == 0
    assert res_empty.window_certified is True, f"Empty window not certified: {res_empty.solver_info}"
    assert res_empty.solver_info["max_proj_norm"] < 0.05
    # Must early-exit on iteration 2 once empty-window projector norm is confirmed
    assert res_empty.solver_info["feast_iters"] == 2

    # Even with max_iters=1, ghost-residual filter must reject leakage mixtures
    res_empty_1 = solve_matrixfree_fft_vca_feast(
        st6,
        k_frac=(0.0, 0.0, 0.0),
        e_window=(0.0, 0.30),
        subspace_dim=4,
        contour_points=4,
        max_iters=1,
        gmres_tol=1e-4,
        residual_tol=1e-5,
        max_gmres_iter=40,
        use_gpu=False,
    )
    assert len(res_empty_1.energies) == 0
    assert res_empty_1.window_certified is True

    # Populated window on the SAME n=6 supercell (-0.15, 0.0) contains 6 exact valence states
    res_pop = solve_matrixfree_fft_vca_feast(
        st6,
        k_frac=(0.0, 0.0, 0.0),
        e_window=(-0.15, 0.0),
        subspace_dim=10,
        contour_points=6,
        max_iters=3,
        gmres_tol=1e-6,
        residual_tol=1e-5,
        max_gmres_iter=60,
        use_gpu=False,
    )
    assert res_pop.window_certified is True, f"Populated window failed certification: {res_pop.solver_info}"
    assert len(res_pop.energies) == 6
    assert res_pop.max_residual_eV <= 1e-5
    assert res_pop.solver_info["max_proj_norm"] > 0.5
    kr = res_pop.solver_info["kramers_max_splitting_eV"]
    assert kr is not None and kr < 1e-7


# ---------------------------------------------------------------------------
# 2. Defect #6A: PlaneWaveKane8(force_fft=True) vs kane8_jax parity (<1e-14 eV)
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_pw_kane8_force_fft_matches_jax_bit_exact_on_200_cage_m4() -> None:
    """PlaneWaveKane8(..., force_fft=True) matches kane8_jax to <1e-14 eV on 200_cage M=4."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from kane3d.jax_backend.kane8_jax import build_kane8_pw_matrix_jax, solve_k_path_jax_vmap

    core, wall = get_material_pair("hgte_cdte_novik_2005")
    comp = generate_composition_field(
        GeometrySpec(morphology="200_cage", a_nm=14.0, xbar=0.25, w_inter_nm=0.6, grid_n=48)
    )
    k_frac = (0.0, 0.0, 0.0)

    # Default force_fft=False preserves backwards-compatible analytic Fourier coeffs
    model_ana = PlaneWaveKane8(
        comp,
        core,
        wall,
        M=4,
        ordering="burt_foreman",
        include_strain=True,
        strain_mode="eshelby_3d",
    )
    assert model_ana.force_fft is False

    # force_fft=True matches kane8_jax to machine precision in dense, MF-FFT, and GpuMFFFTKane8Operator
    model_fft = PlaneWaveKane8(
        comp,
        core,
        wall,
        M=4,
        ordering="burt_foreman",
        include_strain=True,
        strain_mode="eshelby_3d",
        force_fft=True,
    )
    assert model_fft.force_fft is True

    H_ana = model_ana.build_matrix(k_frac)
    H_fft = model_fft.build_matrix(k_frac)
    H_jax = np.asarray(
        build_kane8_pw_matrix_jax(
            jnp.asarray(comp.field_x),
            k_frac=k_frac,
            a_nm=comp.a_nm,
            core_mat=core,
            wall_mat=wall,
            n_vecs=model_fft.n_vecs,
            ordering="burt_foreman",
            include_strain=True,
            strain_mode="eshelby_3d",
        )
    )

    # Confirm analytic vs discrete-FFT difference is the known ~4.95e-4 eV
    diff_ana = float(np.max(np.abs(H_ana - H_jax)))
    assert diff_ana > 1e-4

    # Confirm force_fft=True eliminates the discrepancy to < 1e-14 eV
    diff_fft = float(np.max(np.abs(H_fft - H_jax)))
    assert diff_fft < 1e-14, f"force_fft=True dense H mismatch vs JAX: {diff_fft:.3e} eV"

    # Confirm matrix-free 3D-FFT matvec and GpuMFFFTKane8Operator also match H_jax to < 1e-13 eV
    rng = np.random.default_rng(2026)
    v = rng.normal(size=model_fft.dim) + 1j * rng.normal(size=model_fft.dim)
    v /= np.linalg.norm(v)
    ref_hv = H_jax @ v

    mv_pw = model_fft.matvec_mffft(k_frac, v)
    assert float(np.max(np.abs(mv_pw - ref_hv))) < 1e-13

    op_gpu_cpu = GpuMFFFTKane8Operator(model_fft, k_frac, backend="cpu", dtype="c128")
    mv_op = op_gpu_cpu.matvec(v)
    assert float(np.max(np.abs(mv_op - ref_hv))) < 1e-13

    # Confirm full spectrum & band-gap parity on M=3 (fast) using solve_k_path_jax_vmap
    model_fft_m3 = PlaneWaveKane8(
        comp,
        core,
        wall,
        M=3,
        ordering="burt_foreman",
        include_strain=True,
        strain_mode="eshelby_3d",
        force_fft=True,
    )
    evals_pw = np.linalg.eigvalsh(model_fft_m3.build_matrix(k_frac))
    evals_jax, _ = solve_k_path_jax_vmap(
        jnp.asarray(comp.field_x),
        np.array([k_frac], dtype=np.float64),
        comp.a_nm,
        core,
        wall,
        model_fft_m3.n_vecs,
        ordering="burt_foreman",
        include_strain=True,
        strain_mode="eshelby_3d",
        precision="c128",
    )
    eig_diff = float(np.max(np.abs(evals_pw - np.asarray(evals_jax[0]))))
    assert eig_diff < 1e-13, f"M=3 eigenvalue mismatch vs JAX: {eig_diff:.3e} eV"


# ---------------------------------------------------------------------------
# 3. Defect #6B: Exact M=7 and M=8 plane-wave dims & pw_mffft_gpu.py docstring
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_pw_basis_dims_m7_m8_and_pw_mffft_docstring() -> None:
    """M=7 has dim=11,352 (n_pw=1,419) and M=8 has dim=16,872 (n_pw=2,109); docstring matches."""
    core, wall = get_material_pair("hgte_cdte_novik_2005")
    comp = generate_composition_field(
        GeometrySpec(morphology="200_cage", a_nm=14.0, xbar=0.25, w_inter_nm=0.6, grid_n=16)
    )
    m7 = PlaneWaveKane8(comp, core, wall, M=7, include_strain=False)
    m8 = PlaneWaveKane8(comp, core, wall, M=8, include_strain=False)

    assert m7.n_pw == 1419
    assert m7.dim == 11352
    assert m8.n_pw == 2109
    assert m8.dim == 16872

    doc = pw_mffft_gpu.__doc__ or ""
    assert "11,352" in doc
    assert "16,872" in doc
    assert "11,832" not in doc
    assert "17,224" not in doc


# ---------------------------------------------------------------------------
# 4. Defect #5: Exact CSR memory accounting in benchmarks/bench_100m_gpu.py
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_bench_100m_exact_csr_memory_accounting() -> None:
    """Exact CSR memory formula matches pruned nnz/row and Table 1 at n=256 (not 3,221 GB)."""
    bench_100m = _load_benchmark_module("bench_100m_gpu.py", "bench_100m_gpu_test")

    # Verify pruned nnz/row directly against live AtomisticSKModel at n=4
    m10 = AtomisticSKModel.from_morphology("200_cage", n=4, params=HALASZ_BALENTS_2012_SP3S_STAR, xbar=0.25)
    h10 = m10.hamiltonian((0.0, 0.0, 0.0), sparse=True)
    assert h10.nnz / m10.dimension == pytest.approx(19.8, rel=0.0, abs=1e-12)

    m20 = AtomisticSKModel.from_morphology(
        "200_cage", n=4, params=get_sk_preset("jancu_style_sp3d5s_star"), xbar=0.25
    )
    h20 = m20.hamiltonian((0.0, 0.0, 0.0), sparse=True)
    assert h20.nnz / m20.dimension == pytest.approx(36.8, rel=0.0, abs=1e-12)

    # Verify int32 (< 2**31 nnz) vs mandatory int64 (>= 2**31 nnz) threshold
    mem_n64 = bench_100m.estimate_exact_csr_memory(10 * 8 * 64**3, local_dim=10)
    assert mem_n64["index_bytes"] == 4
    mem_n128 = bench_100m.estimate_exact_csr_memory(10 * 8 * 128**3, local_dim=10)
    assert mem_n128["index_bytes"] == 8

    # Verify exact Table 1 figures at n=256 (134.2M atoms, dim=1.342B)
    dim_256 = 10 * 8 * 256**3
    mem_256 = bench_100m.estimate_exact_csr_memory(dim_256, local_dim=10)
    assert mem_256["nnz_per_row"] == 19.8
    assert mem_256["index_bytes"] == 8
    assert mem_256["est_csr_c64_gb"] == pytest.approx(435.939, abs=0.05)
    assert mem_256["est_csr_c64_gib"] == pytest.approx(406.0, abs=0.05)
    assert mem_256["est_csr_c128_gb"] == pytest.approx(648.540, abs=0.05)
    assert mem_256["est_csr_c128_gib"] == pytest.approx(604.0, abs=0.05)
    assert mem_256["est_csr_c64_gb"] < 500.0  # Regression guard against 7.39x inflated 3,221 GB

    # Verify sp3d5s*+SOC (local_dim=20) uses 36.8 nnz/row
    mem_256_d = bench_100m.estimate_exact_csr_memory(20 * 8 * 256**3, local_dim=20)
    assert mem_256_d["nnz_per_row"] == 36.8
    assert mem_256_d["index_bytes"] == 8

    # Source guard: no leftover hardcoded 200*12 inflation
    src = (REPO_ROOT / "benchmarks" / "bench_100m_gpu.py").read_text(encoding="utf-8")
    assert "200.0 * 12.0" not in src


# ---------------------------------------------------------------------------
# 5. Defect #4B & #6C: Stale docstrings & --bench-dense-m7 CLI flag
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_bench_vca_and_mffft_docstring_and_dense_m7_flag() -> None:
    """bench_vca_and_mffft_gpu.py has accurate docstrings, exact CSR accounting, and --bench-dense-m7."""
    bench_b = _load_benchmark_module("bench_vca_and_mffft_gpu.py", "bench_vca_mffft_test")
    doc = bench_b.__doc__ or ""

    assert "beating CSR GPU 36.86s" not in doc
    assert "n=36" not in doc
    assert "n=96" not in doc
    assert "--bench-dense-m7" in doc

    args_default = bench_b.parse_args([])
    assert args_default.bench_dense_m7 is False
    assert args_default.only_dense_m7 is False

    args_dense = bench_b.parse_args(["--bench-dense-m7", "--only-dense-m7", "--dense-m7-runs", "5"])
    assert args_dense.bench_dense_m7 is True
    assert args_dense.only_dense_m7 is True
    assert args_dense.dense_m7_runs == 5
    assert callable(bench_b.run_dense_m7_jax_gpu)

    src = (REPO_ROOT / "benchmarks" / "bench_vca_and_mffft_gpu.py").read_text(encoding="utf-8")
    assert "200 * 12" not in src
