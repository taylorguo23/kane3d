"""Comprehensive verification suite for zero-inv_k On-the-Fly FFT-VCA & matrix-free solvers.

Tests:
1. Exact parity (< 1e-12 in complex128) of ``OnTheFlyFFTVcaPreconditioner.apply_cpu``
   against ``FFTVcaPreconditioner`` across n=2, 3, morphologies (200_cage, 110_edge),
   Gamma and non-Gamma k_frac=(0.15, 0.25, 0.35), sp3s*+SOC and sp3d5s*+SOC,
   real and complex shifts, zero-copy adjoint_view(), power=2, refactor(),
   non-cubic repeats (4, 4, 2), and singular shift regularization.
2. Zero-inv_k memory scaling at n=256 (134,217,728 atoms; >2.68B DOFs in sp3d5s*):
   ``precond_memory_bytes < 65,536`` (< 64 KiB) and ``refactor(shift)`` < 1 ms.
3. Exact matrix-free Shift-Invert eigensolver parity (``solve_matrixfree_fft_vca``
   vs ``solve_atomistic_vca_k`` to < 1e-8 eV, max_residual < 1e-8 eV, Kramers
   splitting < 1e-10 eV) using BOTH ``AtomisticSKModel`` and
   ``MatrixFreeZincblendeStencil`` (Gamma + non-Gamma, GMRES(m=8..12), c64_precond).
4. Certified matrix-free Polizzi Gauss-Legendre FEAST (``solve_matrixfree_fft_vca_feast``)
   matching exact dense spectrum inside window with ``window_certified=True``,
   ``avg_refactor_ms < 1.0``, and zero-copy ``adjoint_view()``.
5. Full C++ compilation & CTA-emulated execution of BOTH CUDA C++ ``RawKernel``
   variants (``"register"`` and ``"shared"``) verifying 64-bit indexing, warning-free
   compilation, and < 1e-12 numerical parity against ``FFTVcaPreconditioner`` for
   sp3s*+SOC and sp3d5s*+SOC, primal and adjoint, c128 and c64, and singular q-points.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import fft as sp_fft

from kane3d.gpu_tb.fft_vca_gpu import (
    OnTheFlyFFTVcaPreconditioner,
    build_primitive_fcc_gauge_map,
    get_schur_cuda_source,
    right_preconditioned_gmres,
    solve_matrixfree_fft_vca,
    solve_matrixfree_fft_vca_feast,
)
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
from kane3d.hamiltonians.atomistic_sk import (
    HALASZ_BALENTS_2012_SP3S_STAR,
    HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE,
    AtomisticSKModel,
)
from kane3d.solvers.fft_vca import (
    AtomisticSolveResult,
    FFTVcaPreconditioner,
    solve_atomistic_vca_k,
)


# ===========================================================================
# 1. Exact <1e-12 parity: OnTheFlyFFTVcaPreconditioner.apply_cpu vs FFTVcaPreconditioner
# ===========================================================================

@pytest.mark.loop1
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("morphology", ["200_cage", "110_edge"])
@pytest.mark.parametrize("k_frac", [(0.0, 0.0, 0.0), (0.15, 0.25, 0.35)])
@pytest.mark.parametrize(
    "params",
    [HALASZ_BALENTS_2012_SP3S_STAR, HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE],
    ids=["sp3s_star_soc", "sp3d5s_star_soc"],
)
@pytest.mark.parametrize("shift", [0.05 + 0.0j, -0.15 + 0.18j], ids=["real_shift", "complex_shift"])
def test_on_the_fly_precond_matches_fft_vca_exact(
    n: int,
    morphology: str,
    k_frac: tuple,
    params,
    shift: complex,
) -> None:
    """OnTheFlyFFTVcaPreconditioner.apply_cpu matches FFTVcaPreconditioner to < 1e-12 (c128)."""
    model = AtomisticSKModel.from_morphology(morphology, n=n, params=params)
    prec_ref = FFTVcaPreconditioner(
        model, k_frac=k_frac, shift=shift, block_mode="primitive_fcc", c64_precond=False
    )
    prec_otf = OnTheFlyFFTVcaPreconditioner(model, k_frac=k_frac, shift=shift, c64_precond=False)

    # Confirm zero _inv_k and zero _atom_perm storage
    assert not hasattr(prec_otf, "_inv_k")
    assert not hasattr(prec_otf, "_atom_perm")
    assert prec_otf.precond_memory_bytes < 65_536

    gmap = build_primitive_fcc_gauge_map(model, k_frac)
    rng = np.random.default_rng(100 + n)
    v_model = rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)
    v_model /= np.linalg.norm(v_model)

    y_ref_model = prec_ref.apply(v_model)

    # Apply OnTheFlyFFTVcaPreconditioner in native 5D primitive-FCC shape
    u_native = gmap.to_primitive_fcc(v_model)
    assert u_native.shape == prec_otf.wavefunction_shape
    y_otf_native = prec_otf.apply_cpu(u_native)
    assert y_otf_native.shape == prec_otf.wavefunction_shape
    y_otf_model = gmap.to_model_order(y_otf_native)

    rel_err = float(np.linalg.norm(y_otf_model - y_ref_model) / np.linalg.norm(y_ref_model))
    assert rel_err < 1e-12, (
        f"n={n}, morph={morphology}, k={k_frac}, basis={params.basis}, shift={shift}: "
        f"rel_err={rel_err:.3e}"
    )

    # Verify exact resolvent identity (H_VCA - z I) P_otf(z) u = u directly in native layout
    hu = prec_otf.apply_H_vca_cpu(y_otf_native) - shift * y_otf_native
    id_err = float(np.linalg.norm(hu - u_native) / np.linalg.norm(u_native))
    assert id_err < 1e-12, f"Direct VCA resolvent identity err={id_err:.3e}"

    # Verify zero-copy adjoint_view() matches FFTVcaPreconditioner.adjoint_view() to < 1e-12
    if shift.imag != 0.0:
        prec_otf_adj = prec_otf.adjoint_view()
        prec_ref_adj = prec_ref.adjoint_view()
        assert prec_otf_adj.precond_memory_bytes == 0
        assert prec_otf_adj.memory_bytes == 0
        y_adj_otf = gmap.to_model_order(prec_otf_adj.apply_cpu(u_native))
        y_adj_ref = prec_ref_adj.apply(v_model)
        adj_err = float(np.linalg.norm(y_adj_otf - y_adj_ref) / np.linalg.norm(y_adj_ref))
        assert adj_err < 1e-12, f"adjoint_view rel_err={adj_err:.3e}"


@pytest.mark.loop1
def test_on_the_fly_refactor_power2_noncubic_and_singular_regularization() -> None:
    """Verify <1 ms refactor(), power=2, non-cubic repeat (4,4,2), c64_precond, and singular handling."""
    # 1. Non-cubic repeat (4, 4, 2) where nz divides nx and ny
    model_nc = AtomisticSKModel.from_morphology("200_cage", n=(4, 4, 2), params=HALASZ_BALENTS_2012_SP3S_STAR)
    k_frac = (0.15, 0.25, 0.35)
    z1 = -0.10 + 0.12j
    z2 = 0.22 - 0.08j
    gmap = build_primitive_fcc_gauge_map(model_nc, k_frac)

    rng = np.random.default_rng(7)
    v = rng.normal(size=model_nc.dimension) + 1j * rng.normal(size=model_nc.dimension)
    v /= np.linalg.norm(v)
    u = gmap.to_primitive_fcc(v)

    prec_otf = OnTheFlyFFTVcaPreconditioner(model_nc, k_frac=k_frac, shift=z1)
    prec_ref = FFTVcaPreconditioner(model_nc, k_frac=k_frac, shift=z1, block_mode="primitive_fcc")
    err1 = float(np.linalg.norm(gmap.to_model_order(prec_otf.apply_cpu(u)) - prec_ref.apply(v)))
    assert err1 < 1e-12

    # 2. Fast refactor(z2) in < 1 ms and exact parity
    t_refs = []
    for _ in range(5):
        t0 = time.perf_counter()
        prec_otf.refactor(z2, power=1)
        t_refs.append((time.perf_counter() - t0) * 1e3)
    assert min(t_refs) < 1.0, f"refactor() took {min(t_refs):.3f} ms (>= 1 ms)"
    prec_ref.refactor(z2, power=1)
    err2 = float(np.linalg.norm(gmap.to_model_order(prec_otf.apply_cpu(u)) - prec_ref.apply(v)))
    assert err2 < 1e-12

    # 3. power=2 parity
    prec_otf.refactor(z2, power=2)
    prec_ref.refactor(z2, power=2)
    err_p2 = float(np.linalg.norm(gmap.to_model_order(prec_otf.apply_cpu(u)) - prec_ref.apply(v)))
    assert err_p2 < 1e-12

    # 4. c64_precond mode gives ~float32 precision (< 1e-4) while preserving input shape
    prec_c64 = OnTheFlyFFTVcaPreconditioner(model_nc, k_frac=k_frac, shift=z2, c64_precond=True)
    prec_ref.refactor(z2, power=1)
    y_c64 = gmap.to_model_order(prec_c64.apply_cpu(u))
    y_ref = prec_ref.apply(v)
    err_c64 = float(np.linalg.norm(y_c64 - y_ref) / np.linalg.norm(y_ref))
    assert err_c64 < 1e-4, f"c64_precond rel_err={err_c64:.3e}"

    # 5. Singular shift handling: exact atomic anion eigenvalue AND exact bulk HgTe Gamma_8=0
    model_bulk = AtomisticSKModel.from_morphology("bulk", n=2, bulk_cation="Hg", params=HALASZ_BALENTS_2012_SP3S_STAR)
    prec_sing_q = OnTheFlyFFTVcaPreconditioner(model_bulk, k_frac=(0.0, 0.0, 0.0), shift=0.0 + 0.0j)
    v_b = rng.normal(size=prec_sing_q.wavefunction_shape) + 1j * rng.normal(size=prec_sing_q.wavefunction_shape)
    y_b = prec_sing_q.apply_cpu(v_b)
    assert np.isfinite(y_b).all()

    # Exact anion eigenvalue shift (Te s-level = -9.75 eV) triggers safe anion regularization
    prec_sing_an = OnTheFlyFFTVcaPreconditioner(model_bulk, k_frac=(0.0, 0.0, 0.0), shift=-9.75 + 0.0j)
    assert prec_sing_an._anion_regularized is True
    y_an = prec_sing_an.apply_cpu(v_b)
    assert np.isfinite(y_an).all()


# ===========================================================================
# 2. Zero-inv_k memory scaling at n = 256 (134.2M atoms) < 64 KiB + < 1 ms refactor
# ===========================================================================

@pytest.mark.loop1
@pytest.mark.parametrize(
    "params,expected_dim",
    [
        (HALASZ_BALENTS_2012_SP3S_STAR, 134_217_728 * 10),
        (HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, 134_217_728 * 20),
    ],
    ids=["n256_sp3s_star_soc", "n256_sp3d5s_star_soc"],
)
def test_n256_zero_inv_k_memory_under_64kib(params, expected_dim: int) -> None:
    """At n = 256 (134.2M atoms), precond_memory_bytes < 64 KiB and refactor < 1 ms."""
    prec = OnTheFlyFFTVcaPreconditioner.from_vca_spec(
        repeat=256,
        params=params,
        xbar=0.25,
        k_frac=(0.15, 0.25, 0.35),
        shift=-0.10 + 0.05j,
        use_gpu=False,
    )
    assert prec.n_atoms == 134_217_728
    assert prec.dimension == expected_dim
    assert prec.grid_shape == (512, 512, 256)
    assert prec.wavefunction_shape == (512, 512, 256, 2, prec.local_dim)
    assert prec.precond_memory_bytes < 65_536, (
        f"Expected < 65536 bytes at n=256, got {prec.precond_memory_bytes} bytes"
    )
    assert prec.adjoint_view().precond_memory_bytes == 0

    # Measure refactor() latency (median over 10 shifts must be < 1 ms!)
    times_ms = []
    for j in range(10):
        t0 = time.perf_counter()
        prec.refactor(complex(-0.2 + 0.04 * j, 0.05 * (j + 1)))
        times_ms.append((time.perf_counter() - t0) * 1e3)
    med_ms = float(np.median(times_ms))
    assert med_ms < 1.0, f"n=256 {params.basis} refactor median={med_ms:.3f} ms (>= 1 ms)"


# ===========================================================================
# 3. Matrix-Free Shift-Invert Eigensolver parity vs solve_atomistic_vca_k
# ===========================================================================

@pytest.mark.loop2
@pytest.mark.parametrize("k_frac", [(0.0, 0.0, 0.0), (0.15, 0.25, 0.35)], ids=["gamma", "non_gamma"])
def test_solve_matrixfree_fft_vca_matches_reference_n3(k_frac: tuple) -> None:
    """solve_matrixfree_fft_vca matches solve_atomistic_vca_k to < 1e-8 eV on n=3 200_cage."""
    model = AtomisticSKModel.from_morphology("200_cage", n=3, params=HALASZ_BALENTS_2012_SP3S_STAR)
    stencil = MatrixFreeZincblendeStencil.from_supercell(model, k_frac=k_frac)
    H_csr = model.hamiltonian(k_frac, sparse=True)

    num_bands = 12
    ref = solve_atomistic_vca_k(
        model,
        k_frac=k_frac,
        num_bands=num_bands,
        sigma=0.0,
        tol=1e-10,
        gmres_tol=1e-10,
        block_mode="primitive_fcc",
    )

    # 1. Solve via AtomisticSKModel adapter
    res_model = solve_matrixfree_fft_vca(
        model,
        k_frac=k_frac,
        num_bands=num_bands,
        sigma=0.0,
        tol=1e-9,
        gmres_tol=1e-9,
        gmres_restart=10,
        host_pinned_arnoldi=True,
        use_gpu=False,
    )
    assert isinstance(res_model, AtomisticSolveResult)
    assert res_model.solver_info["precond_memory_bytes"] < 65_536
    diff_model = float(np.max(np.abs(res_model.energies - ref.energies)))
    assert diff_model < 1e-8, f"model k={k_frac}: max|E_mf - E_ref| = {diff_model:.3e} eV"
    assert res_model.max_residual_eV < 1e-8, f"max_res = {res_model.max_residual_eV:.3e} eV"

    # Direct verification against original sparse CSR H(k)
    csr_res = np.linalg.norm(
        H_csr @ res_model.eigenvectors - res_model.eigenvectors * res_model.energies[None, :],
        axis=0,
    )
    assert float(np.max(csr_res)) < 1e-8
    gram_err = float(np.max(np.abs(res_model.eigenvectors.conj().T @ res_model.eigenvectors - np.eye(num_bands))))
    assert gram_err < 1e-12

    # 2. Solve directly via bit-packed MatrixFreeZincblendeStencil (zero CSR!)
    res_stencil = solve_matrixfree_fft_vca(
        stencil,
        k_frac=k_frac,
        num_bands=num_bands,
        sigma=0.0,
        tol=1e-9,
        gmres_tol=1e-9,
        gmres_restart=8,
        c64_precond=True,
        host_pinned_arnoldi=True,
        use_gpu=False,
    )
    assert res_stencil.solver_info["precond_memory_bytes"] < 65_536
    diff_stencil = float(np.max(np.abs(res_stencil.energies - ref.energies)))
    assert diff_stencil < 1e-8, f"stencil k={k_frac}: max|E_mf - E_ref| = {diff_stencil:.3e} eV"
    assert res_stencil.max_residual_eV < 1e-8

    # Direct original-H residual check on MatrixFreeZincblendeStencil eigenvectors
    for j in range(num_bands):
        hv = stencil.matvec_cpu(res_stencil.eigenvectors[:, j])
        r_j = float(np.linalg.norm(hv - res_stencil.energies[j] * res_stencil.eigenvectors[:, j]))
        assert r_j < 1e-8

    # Kramers doublet check at Gamma (TRIM point): must be < 1e-10 eV
    if k_frac == (0.0, 0.0, 0.0):
        kr_m = res_model.solver_info["kramers_max_splitting_eV"]
        kr_s = res_stencil.solver_info["kramers_max_splitting_eV"]
        assert kr_m is not None and kr_m < 1e-10, f"model Kramers splitting = {kr_m:.3e} eV"
        assert kr_s is not None and kr_s < 1e-10, f"stencil Kramers splitting = {kr_s:.3e} eV"


# ===========================================================================
# 4. Certified Matrix-Free Polizzi Gauss-Legendre FEAST
# ===========================================================================

@pytest.mark.loop2
def test_solve_matrixfree_fft_vca_feast_n3_certified() -> None:
    """solve_matrixfree_fft_vca_feast certifies exact n=3 200_cage window with <1 ms refactors."""
    model = AtomisticSKModel.from_morphology("200_cage", n=3, params=HALASZ_BALENTS_2012_SP3S_STAR)
    stencil = MatrixFreeZincblendeStencil.from_supercell(model, k_frac=(0.0, 0.0, 0.0))
    H_dense = model.hamiltonian((0.0, 0.0, 0.0), sparse=False)
    evals_exact = np.linalg.eigvalsh(H_dense)

    e_win = (-0.50, 0.50)
    exact_in = evals_exact[(evals_exact >= e_win[0]) & (evals_exact <= e_win[1])]
    assert len(exact_in) >= 4

    res = solve_matrixfree_fft_vca_feast(
        stencil,
        k_frac=(0.0, 0.0, 0.0),
        e_window=e_win,
        subspace_dim=max(16, len(exact_in) + 8),
        contour_points=8,
        max_iters=3,
        gmres_tol=1e-6,
        residual_tol=1e-5,
        gmres_restart=12,
        use_gpu=False,
    )
    assert res.window_certified is True
    assert res.solver_info["precond_memory_bytes"] < 65_536
    assert res.solver_info["avg_refactor_ms"] < 1.0
    assert res.solver_info["conjugate_pair_reuse"] is True
    assert len(res.energies) == len(exact_in)
    max_err = float(np.max(np.abs(res.energies - exact_in)))
    assert max_err < 1e-5, f"FEAST max eigenvalue err = {max_err:.3e} eV"
    assert res.max_residual_eV < 1e-5
    kr = res.solver_info["kramers_max_splitting_eV"]
    assert kr is not None and kr < 1e-6


# ===========================================================================
# 5. Direct C++ Compilation & CTA-Emulated Verification of BOTH CUDA RawKernels
# ===========================================================================

_CPP_CUDA_HARNESS = r"""
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

struct dim3_emu { int x; };
static thread_local dim3_emu threadIdx;
static thread_local dim3_emu blockIdx;
static dim3_emu blockDim;

struct Barrier {
    std::mutex mtx;
    std::condition_variable cv;
    int total;
    int count;
    int gen;
    explicit Barrier(int n) : total(n), count(0), gen(0) {}
    void wait() {
        std::unique_lock<std::mutex> lk(mtx);
        int g = gen;
        if (++count == total) {
            gen++;
            count = 0;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return g != gen; });
        }
    }
};

static Barrier* g_barrier = nullptr;
static inline void __syncthreads() {
    if (g_barrier) g_barrier->wait();
}

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__ __restrict__

// --- BEGIN GENERATED CUDA KERNEL SOURCE ---
__CUDA_SOURCE__
// --- END GENERATED CUDA KERNEL SOURCE ---

extern "C" void run_emulated_grid(
    int grid_x,
    int tpb,
    cplx_t* fg,
    const real_t* T_vca,
    const cplx_t* A_a,
    const cplx_t* D_c_sh,
    int N1,
    int N2,
    int N0,
    double kx,
    double ky,
    double kz,
    double inv_nx,
    double inv_ny,
    double inv_nz,
    double reg_imag,
    int use_adjoint
) {
    blockDim.x = tpb;
    for (int bx = 0; bx < grid_x; ++bx) {
        Barrier bar(tpb);
        g_barrier = &bar;
        std::vector<std::thread> threads;
        threads.reserve(tpb);
        for (int tx = 0; tx < tpb; ++tx) {
            threads.emplace_back([&, bx, tx]() {
                blockIdx.x = bx;
                threadIdx.x = tx;
                __KERNEL_NAME__(
                    fg, T_vca, A_a, D_c_sh,
                    N1, N2, N0, kx, ky, kz,
                    inv_nx, inv_ny, inv_nz, reg_imag, use_adjoint
                );
            });
        }
        for (auto& th : threads) th.join();
        g_barrier = nullptr;
    }
}
"""


def _run_cuda_kernel_via_gpp(
    prec: OnTheFlyFFTVcaPreconditioner,
    fg_in: np.ndarray,
    *,
    kernel_variant: str,
    is_double: bool,
    use_adjoint: bool = False,
) -> np.ndarray:
    """Compile the exact CUDA C++ kernel source with g++ and execute with true CTA barrier threads."""
    gpp = shutil.which("g++")
    if gpp is None:
        pytest.skip("g++ not available to emulate CUDA C++ RawKernel on CPU")

    src, kname, meta = get_schur_cuda_source(
        prec.n_orb, prec.n_spin, is_double=is_double, kernel_variant=kernel_variant
    )
    # Verify 64-bit indexing is present in the CUDA C++ source
    assert "long long" in src

    cpp_code = _CPP_CUDA_HARNESS.replace("__CUDA_SOURCE__", src).replace("__KERNEL_NAME__", kname)
    with tempfile.TemporaryDirectory() as td:
        cpp_path = Path(td) / "kernel_emu.cpp"
        so_path = Path(td) / "kernel_emu.so"
        cpp_path.write_text(cpp_code, encoding="utf-8")
        cmd = [
            gpp, "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread",
            "-Wall", "-Wextra", "-Wno-unused-function",
            str(cpp_path), "-o", str(so_path), "-lm",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"g++ compile failed:\n{proc.stderr}"
        assert proc.stderr.strip() == "", f"g++ warnings:\n{proc.stderr}"

        lib = ctypes.CDLL(str(so_path))
        lib.run_emulated_grid.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int,
        ]
        lib.run_emulated_grid.restype = None

        ctype = np.complex128 if is_double else np.complex64
        rtype = np.float64 if is_double else np.float32
        fg_buf = np.ascontiguousarray(fg_in, dtype=ctype).copy()
        T_buf = np.ascontiguousarray(prec._T_vca, dtype=rtype)
        Aa_buf = np.ascontiguousarray(prec._A_a, dtype=ctype)
        Dc_buf = np.ascontiguousarray(prec._D_c_shifted, dtype=ctype)

        N1, N2, N0 = prec.grid_shape
        nx, ny, nz = prec._repeat
        kx, ky, kz = prec.k_frac
        n_q = N1 * N2 * N0
        qpb = int(meta["q_per_block"])
        tpb = int(meta["threads_per_block"])
        grid_x = (n_q + qpb - 1) // qpb

        lib.run_emulated_grid(
            grid_x, tpb,
            fg_buf.ctypes.data, T_buf.ctypes.data, Aa_buf.ctypes.data, Dc_buf.ctypes.data,
            N1, N2, N0, kx, ky, kz,
            1.0 / nx, 1.0 / ny, 1.0 / nz,
            prec.reg_imag, 1 if use_adjoint else 0,
        )
        return fg_buf


@pytest.mark.loop1
@pytest.mark.parametrize("kernel_variant", ["register", "shared"])
@pytest.mark.parametrize(
    "params",
    [HALASZ_BALENTS_2012_SP3S_STAR, HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE],
    ids=["sp3s_star_soc", "sp3d5s_star_soc"],
)
@pytest.mark.parametrize("is_double", [True, False], ids=["c128", "c64"])
def test_cuda_rawkernel_variants_exact_parity_via_cpp_cta_emulator(
    kernel_variant: str,
    params,
    is_double: bool,
) -> None:
    """Both CUDA C++ RawKernel variants ('register' & 'shared') compile warning-free & match FFTVcaPreconditioner."""
    k_frac = (0.15, 0.25, 0.35)
    shift = -0.15 + 0.18j
    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=params)
    prec_ref = FFTVcaPreconditioner(model, k_frac=k_frac, shift=shift, block_mode="primitive_fcc")
    prec_otf = OnTheFlyFFTVcaPreconditioner(
        model, k_frac=k_frac, shift=shift, kernel_variant=kernel_variant
    )
    gmap = build_primitive_fcc_gauge_map(model, k_frac)

    rng = np.random.default_rng(314)
    v = rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)
    v /= np.linalg.norm(v)
    u = gmap.to_primitive_fcc(v)

    # Primal solve: FFT -> CUDA C++ kernel -> IFFT
    fg = sp_fft.fftn(u, axes=(0, 1, 2))
    yg = _run_cuda_kernel_via_gpp(
        prec_otf, fg, kernel_variant=kernel_variant, is_double=is_double, use_adjoint=False
    )
    y_cuda_model = gmap.to_model_order(sp_fft.ifftn(yg.astype(np.complex128), axes=(0, 1, 2)))
    y_ref_model = prec_ref.apply(v)
    rel_err = float(np.linalg.norm(y_cuda_model - y_ref_model) / np.linalg.norm(y_ref_model))
    tol = 1e-12 if is_double else 1e-4
    assert rel_err < tol, f"{kernel_variant} {params.basis} double={is_double}: rel_err={rel_err:.3e}"

    # Adjoint solve (use_adjoint=1)
    yg_adj = _run_cuda_kernel_via_gpp(
        prec_otf, fg, kernel_variant=kernel_variant, is_double=is_double, use_adjoint=True
    )
    y_adj_cuda = gmap.to_model_order(sp_fft.ifftn(yg_adj.astype(np.complex128), axes=(0, 1, 2)))
    y_adj_ref = prec_ref.adjoint_view().apply(v)
    adj_err = float(np.linalg.norm(y_adj_cuda - y_adj_ref) / np.linalg.norm(y_adj_ref))
    assert adj_err < tol, f"{kernel_variant} adjoint {params.basis} double={is_double}: err={adj_err:.3e}"


@pytest.mark.loop1
@pytest.mark.parametrize("kernel_variant", ["register", "shared"])
def test_cuda_rawkernel_singular_q_fallback(kernel_variant: str) -> None:
    """Both CUDA C++ kernels handle exact singular q-points (bulk HgTe Gamma_8=0) cleanly without NaN."""
    model_bulk = AtomisticSKModel.from_morphology("bulk", n=2, bulk_cation="Hg", params=HALASZ_BALENTS_2012_SP3S_STAR)
    prec = OnTheFlyFFTVcaPreconditioner(
        model_bulk, k_frac=(0.0, 0.0, 0.0), shift=0.0 + 0.0j, kernel_variant=kernel_variant
    )
    rng = np.random.default_rng(99)
    fg = rng.normal(size=prec.wavefunction_shape) + 1j * rng.normal(size=prec.wavefunction_shape)
    yg = _run_cuda_kernel_via_gpp(prec, fg, kernel_variant=kernel_variant, is_double=True, use_adjoint=False)
    assert np.isfinite(yg).all()
    # Non-singular q-point (1, 0, 0) must still match apply_cpu Fourier Schur to < 1e-12
    fg_cpu = fg.copy()
    prec._apply_fourier_schur_cpu(fg_cpu, use_adjoint=False)
    err_ns = float(np.linalg.norm(yg[1, 0, 0] - fg_cpu[1, 0, 0]) / np.linalg.norm(fg_cpu[1, 0, 0]))
    assert err_ns < 1e-12, f"Non-singular q err in singular-grid run: {err_ns:.3e}"


@pytest.mark.loop1
def test_right_preconditioned_gmres_standalone() -> None:
    """Verify right_preconditioned_gmres converges accurately with warm-start and small restart m=6."""
    model = AtomisticSKModel.from_morphology("200_cage", n=3, params=HALASZ_BALENTS_2012_SP3S_STAR)
    stencil = MatrixFreeZincblendeStencil.from_supercell(model, k_frac=(0.15, 0.25, 0.35))
    prec = OnTheFlyFFTVcaPreconditioner(stencil, k_frac=(0.15, 0.25, 0.35), shift=0.0)

    rng = np.random.default_rng(55)
    rhs = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    rhs /= np.linalg.norm(rhs)

    sol, n_it, rel_res, ok = right_preconditioned_gmres(
        stencil.matvec_cpu,
        prec.apply_cpu,
        rhs,
        rtol=1e-10,
        restart=6,
        maxiter=80,
    )
    assert ok is True
    assert n_it < 30
    true_res = float(np.linalg.norm(stencil.matvec_cpu(sol) - rhs) / np.linalg.norm(rhs))
    assert true_res < 1e-9
    assert abs(true_res - rel_res) < 1e-11
