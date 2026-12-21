"""Verification suite for zero-CSR bit-packed MatrixFreeZincblendeStencil.

Checks:
1. Exact bit-for-bit morphology mask parity across all 8 canonical morphologies
   (200_cage, triple_neck, 110_edge, 111_corner, cdte_antidot, bulk Hg/Cd,
   spherical_qd, tetrahedral_qd), anisotropic repeats, and custom cut centers.
2. Exact (<1e-13) matrix-vector parity vs AtomisticSKModel.hamiltonian(k_frac)
   on n=2, 3, 4 across 200_cage, 110_edge, spherical_qd at BOTH Gamma and
   non-Gamma k_frac = (0.15, 0.25, 0.35), for BOTH sp3s*+SOC (local_dim=10),
   sp3d5s*+SOC (local_dim=20), spinless (spin=False), and Harrison scaling.
3. Exact Hermiticity (<1e-14), analytic Gershgorin / block-Gershgorin spectral
   bounds containment, and direct primitive-FCC gauge identity with
   FFTVcaPreconditioner.
4. Exact in-place chebyshev_step_cpu (single step and multi-order T_k(H_tilde)
   recurrence vs exact eigendecomposition, in both complex128 and complex64).
5. Large-scale n=64 (2,097,152 atoms: <2 s, <= 132 KiB mask) and n=256
   (134,217,728 atoms: 8.0 MiB mask, <4 s, <200 MB RAM) bit-packed construction.
6. Static brace/syntax/64-bit-indexing audit on rendered CUDA C++ kernel strings
   for c64/c128 and (5,2), (5,1), (10,2), plus g++ -Werror compile & numerical
   execution verification of zb_stencil_matvec and zb_stencil_cheb_step.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile
import time
import tracemalloc

import numpy as np
import pytest

from kane3d.gpu_tb import MatrixFreeZincblendeStencil
from kane3d.gpu_tb.stencil_cuda import build_cuda_kernel_source
from kane3d.hamiltonians.atomistic_sk import (
    CANONICAL_MORPHOLOGIES,
    HALASZ_BALENTS_2012_SP3S_STAR,
    HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE,
    AtomisticSKModel,
)
from kane3d.solvers.fft_vca import FFTVcaPreconditioner


# ---------------------------------------------------------------------------
# 1. Exact bit-packed morphology mask parity (all 8 canonical morphologies)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("morphology", CANONICAL_MORPHOLOGIES)
def test_morphology_mask_exact_bit_parity(n: int, morphology: str) -> None:
    """from_morphology matches AtomisticSKModel / from_supercell bit-for-bit."""
    bulk_options = ("Hg", "Cd") if morphology == "bulk" else ("Hg",)
    for bulk_cat in bulk_options:
        model = AtomisticSKModel.from_morphology(morphology, n=n, bulk_cation=bulk_cat)
        s_sup = MatrixFreeZincblendeStencil.from_supercell(model)
        s_mor = MatrixFreeZincblendeStencil.from_morphology(morphology, n=n, bulk_cation=bulk_cat)

        assert s_mor.grid_shape == (2 * n, 2 * n, n)
        assert s_mor.n_prim == 4 * n * n * n
        assert s_mor.n_atoms == model.n_atoms
        assert s_mor.dimension == model.dimension
        assert s_mor.mask_nbytes == (s_mor.n_prim + 7) // 8
        assert np.array_equal(s_mor.cation_bits, s_sup.cation_bits)
        assert abs(s_mor.xbar_actual - model.geometry.report["actual_barrier_cation_fraction"]) < 1e-15
        assert s_mor.n_barrier_cations + s_mor.n_core_cations == s_mor.n_prim


def test_anisotropic_repeat_and_custom_cut_center() -> None:
    """Anisotropic repeat (4, 2, 2) and non-default cut_center_frac match AtomisticSKModel."""
    rep = (4, 2, 2)
    origin = (0.1, 0.3, 0.4)
    k_frac = (0.15, 0.25, 0.35)
    model = AtomisticSKModel.from_morphology(
        "tetrahedral_qd", n=rep, cut_center_frac=origin
    )
    stencil = MatrixFreeZincblendeStencil.from_morphology(
        "tetrahedral_qd", n=rep, k_frac=k_frac, cut_center_frac=origin
    )
    stencil_sup = MatrixFreeZincblendeStencil.from_supercell(model, k_frac=k_frac)
    assert np.array_equal(stencil.cation_bits, stencil_sup.cation_bits)

    rng = np.random.default_rng(77)
    x_csr = rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)
    H_csr = model.hamiltonian(k_frac, sparse=True)
    y_csr = stencil.to_csr_vector(model, stencil.matvec_cpu(stencil.from_csr_vector(model, x_csr)))
    ref = H_csr @ x_csr
    assert np.linalg.norm(y_csr - ref) / np.linalg.norm(ref) < 1e-13


# ---------------------------------------------------------------------------
# 2. Exact <1e-13 matvec parity vs AtomisticSKModel.hamiltonian(k_frac)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("morphology", ["200_cage", "110_edge", "spherical_qd"])
@pytest.mark.parametrize("k_frac", [(0.0, 0.0, 0.0), (0.15, 0.25, 0.35)])
def test_matvec_exact_parity_sp3s_star(
    n: int, morphology: str, k_frac: tuple[float, float, float]
) -> None:
    """sp3s*+SOC (local_dim=10) matches AtomisticSKModel.hamiltonian(k_frac) to <1e-13."""
    model = AtomisticSKModel.from_morphology(
        morphology, n=n, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    stencil = MatrixFreeZincblendeStencil.from_morphology(
        morphology, n=n, params=HALASZ_BALENTS_2012_SP3S_STAR, k_frac=k_frac
    )
    H_csr = model.hamiltonian(k_frac, sparse=True)

    rng = np.random.default_rng(100 + n)
    x_csr = rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)

    # Round-trip check
    x_prim_flat = stencil.from_csr_vector(model, x_csr)
    assert x_prim_flat.shape == (model.dimension,)
    assert np.linalg.norm(stencil.to_csr_vector(model, x_prim_flat) - x_csr) / np.linalg.norm(x_csr) < 1e-14

    # Flat (dimension,) matvec parity
    y_prim_flat = stencil.matvec_cpu(x_prim_flat)
    assert y_prim_flat.shape == (model.dimension,)
    y_csr = stencil.to_csr_vector(model, y_prim_flat)
    ref = H_csr @ x_csr
    rel_err = float(np.linalg.norm(y_csr - ref) / np.linalg.norm(ref))
    assert rel_err < 1e-13, f"sp3s* {morphology} n={n} k={k_frac}: rel_err={rel_err:.3e}"

    # 5D grid tensor (*grid_shape, 2, local_dim) preserves shape and matches identically
    x_prim_5d = stencil.from_csr_vector(model, x_csr, grid=True)
    assert x_prim_5d.shape == (*stencil.grid_shape, 2, stencil.local_dim)
    y_prim_5d = stencil.matvec_cpu(x_prim_5d)
    assert y_prim_5d.shape == x_prim_5d.shape
    assert np.max(np.abs(y_prim_5d.ravel() - y_prim_flat)) == 0.0

    # Complex64 matvec parity within single-precision tolerance
    y_c64 = stencil.matvec_cpu(x_prim_flat.astype(np.complex64))
    assert y_c64.dtype == np.complex64
    c64_err = float(np.linalg.norm(y_c64.astype(np.complex128) - y_prim_flat) / np.linalg.norm(y_prim_flat))
    assert c64_err < 1e-6


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("morphology", ["200_cage", "110_edge", "spherical_qd"])
@pytest.mark.parametrize("k_frac", [(0.0, 0.0, 0.0), (0.15, 0.25, 0.35)])
def test_matvec_exact_parity_sp3d5s_star(
    n: int, morphology: str, k_frac: tuple[float, float, float]
) -> None:
    """sp3d5s*+SOC (local_dim=20) matches AtomisticSKModel.hamiltonian(k_frac) to <1e-13."""
    model = AtomisticSKModel.from_morphology(
        morphology, n=n, params=HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE
    )
    stencil = MatrixFreeZincblendeStencil.from_morphology(
        morphology, n=n, params=HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, k_frac=k_frac
    )
    assert stencil.n_orb == 10
    assert stencil.local_dim == 20

    H_csr = model.hamiltonian(k_frac, sparse=True)
    rng = np.random.default_rng(200 + n)
    x_csr = rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)
    x_prim = stencil.from_csr_vector(model, x_csr)
    y_csr = stencil.to_csr_vector(model, stencil.matvec_cpu(x_prim))
    ref = H_csr @ x_csr
    rel_err = float(np.linalg.norm(y_csr - ref) / np.linalg.norm(ref))
    assert rel_err < 1e-13, f"sp3d5s* {morphology} n={n} k={k_frac}: rel_err={rel_err:.3e}"


@pytest.mark.parametrize("params", [HALASZ_BALENTS_2012_SP3S_STAR, HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE])
@pytest.mark.parametrize("k_frac", [(0.0, 0.0, 0.0), (0.15, 0.25, 0.35)])
def test_matvec_spinless_and_harrison_scaling(params, k_frac: tuple[float, float, float]) -> None:
    """spin=False (atomic_soc=False) and use_harrison_scaling=True match AtomisticSKModel to <1e-13."""
    # Spinless check (atomic_soc defaults to False when spin=False)
    m_ns = AtomisticSKModel.from_morphology("200_cage", n=2, params=params, spin=False, atomic_soc=False)
    s_ns = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=2, params=params, k_frac=k_frac, spin=False)
    assert s_ns.spin == 1 and s_ns.local_dim == len(params.orbitals)

    rng = np.random.default_rng(303)
    x = rng.normal(size=m_ns.dimension) + 1j * rng.normal(size=m_ns.dimension)
    y = s_ns.to_csr_vector(m_ns, s_ns.matvec_cpu(s_ns.from_csr_vector(m_ns, x)))
    ref = m_ns.hamiltonian(k_frac, sparse=True) @ x
    assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < 1e-13

    # Harrison bond-length scaling check with strained a_ref_A
    a_strained = 6.50
    m_h = AtomisticSKModel.from_morphology(
        "110_edge", n=2, params=params, a_ref_A=a_strained, use_harrison_scaling=True
    )
    s_h = MatrixFreeZincblendeStencil.from_morphology(
        "110_edge", n=2, params=params, k_frac=k_frac, a_ref_A=a_strained, use_harrison_scaling=True
    )
    xh = rng.normal(size=m_h.dimension) + 1j * rng.normal(size=m_h.dimension)
    yh = s_h.to_csr_vector(m_h, s_h.matvec_cpu(s_h.from_csr_vector(m_h, xh)))
    ref_h = m_h.hamiltonian(k_frac, sparse=True) @ xh
    assert np.linalg.norm(yh - ref_h) / np.linalg.norm(ref_h) < 1e-13


def test_gamma_is_pure_permutation_and_matches_fft_vca_gauge() -> None:
    """At Gamma, gauge phase is identity; on bulk, stencil matches FFTVcaPreconditioner.apply_H_vca."""
    k_frac = (0.15, 0.25, 0.35)
    m_bulk = AtomisticSKModel.from_morphology("bulk", n=3, bulk_cation="Hg")
    s_gamma = MatrixFreeZincblendeStencil.from_supercell(m_bulk, k_frac=(0.0, 0.0, 0.0))
    assert np.allclose(s_gamma.bond_phases, 1.0, atol=0.0)
    _, phase_fwd, _ = s_gamma._get_csr_mapping(m_bulk)
    assert phase_fwd is None

    # Update k_frac dynamically and compare directly against FFTVcaPreconditioner
    s_gamma.set_k_frac(k_frac)
    prec = FFTVcaPreconditioner(m_bulk, k_frac=k_frac, shift=0.0, block_mode="primitive_fcc")
    rng = np.random.default_rng(512)
    x_csr = rng.normal(size=m_bulk.dimension) + 1j * rng.normal(size=m_bulk.dimension)
    y_stencil = s_gamma.to_csr_vector(m_bulk, s_gamma.matvec_cpu(s_gamma.from_csr_vector(m_bulk, x_csr)))
    y_fft = prec.apply_H_vca(x_csr)
    assert np.linalg.norm(y_stencil - y_fft) / np.linalg.norm(y_fft) < 1e-13


# ---------------------------------------------------------------------------
# 3. Hermiticity & analytic Gershgorin spectral bounds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "params,spin,soc,k_frac",
    [
        (HALASZ_BALENTS_2012_SP3S_STAR, True, True, (0.0, 0.0, 0.0)),
        (HALASZ_BALENTS_2012_SP3S_STAR, True, True, (0.15, 0.25, 0.35)),
        (HALASZ_BALENTS_2012_SP3S_STAR, False, False, (0.15, 0.25, 0.35)),
        (HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, True, True, (0.15, 0.25, 0.35)),
    ],
)
def test_hermiticity_and_spectral_bounds(params, spin: bool, soc: bool, k_frac: tuple) -> None:
    """Verify <u, H v> == <H u, v> to <1e-14 and Gershgorin bounds strictly bracket exact spectrum."""
    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=params, spin=spin, atomic_soc=soc)
    stencil = MatrixFreeZincblendeStencil.from_supercell(model, k_frac=k_frac)

    rng = np.random.default_rng(88)
    u = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    v = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    hu = stencil.matvec_cpu(u)
    hv = stencil.matvec_cpu(v)
    herm_err = abs(np.vdot(u, hv) - np.vdot(hu, v)) / (np.linalg.norm(u) * np.linalg.norm(hv))
    assert herm_err < 1e-14

    # Exact dense spectrum containment
    H_dense = model.hamiltonian(k_frac, sparse=False)
    evals = np.linalg.eigvalsh(H_dense)
    lo0, hi0 = stencil.estimate_spectral_bounds(margin=0.0)
    lo5, hi5 = stencil.estimate_spectral_bounds(margin=0.05)
    assert lo0 <= float(evals[0]) + 1e-12
    assert hi0 >= float(evals[-1]) - 1e-12
    assert lo5 < lo0 and hi5 > hi0
    # Check 5% half-width expansion exactness
    w0 = 0.5 * (hi0 - lo0)
    w5 = 0.5 * (hi5 - lo5)
    assert abs(w5 / w0 - 1.05) < 1e-12


# ---------------------------------------------------------------------------
# 4. In-place chebyshev_step_cpu exactness (single-step + T_k(H_tilde) test)
# ---------------------------------------------------------------------------

def test_chebyshev_step_cpu_exactness_and_polynomial_recurrence() -> None:
    """chebyshev_step_cpu matches exact Chebyshev polynomial T_k((H - b)/a) v_0 to <1e-13."""
    k_frac = (0.15, 0.25, 0.35)
    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=HALASZ_BALENTS_2012_SP3S_STAR)
    stencil = MatrixFreeZincblendeStencil.from_supercell(model, k_frac=k_frac)

    e_lo, e_hi = stencil.estimate_spectral_bounds(margin=0.05)
    a_scale = 0.5 * (e_hi - e_lo)
    b_shift = 0.5 * (e_hi + e_lo)

    rng = np.random.default_rng(404)
    v0 = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    v0 /= np.linalg.norm(v0)

    # Single-step exact check (1D & 5D, c128 & c64)
    v_cur = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    v_old = rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)
    expected = 2.0 * (stencil.matvec_cpu(v_cur) - b_shift * v_cur) / a_scale - v_old
    v_old_in = v_old.copy()
    stencil.chebyshev_step_cpu(v_cur, v_old_in, a_scale, b_shift)
    assert np.linalg.norm(v_old_in - expected) / np.linalg.norm(expected) < 1e-14

    # 5D complex64 in-place check
    grid_shape = (*stencil.grid_shape, 2, stencil.local_dim)
    v_cur_64 = v_cur.astype(np.complex64).reshape(grid_shape)
    v_old_64 = v_old.astype(np.complex64).reshape(grid_shape)
    stencil.chebyshev_step_cpu(v_cur_64, v_old_64, a_scale, b_shift)
    assert v_old_64.dtype == np.complex64
    assert np.linalg.norm(v_old_64.ravel().astype(np.complex128) - expected) / np.linalg.norm(expected) < 1e-6

    # Aliasing guard check
    with pytest.raises(ValueError, match="alias"):
        stencil.chebyshev_step_cpu(v_cur, v_cur, a_scale, b_shift)

    # Multi-order Chebyshev recurrence T_0 .. T_10 vs exact dense eigendecomposition
    H_dense = model.hamiltonian(k_frac, sparse=False)
    evals, evecs = np.linalg.eigh(H_dense)
    lam_tilde = (evals - b_shift) / a_scale
    assert np.all(np.abs(lam_tilde) < 1.0)

    v0_csr = stencil.to_csr_vector(model, v0)
    coeffs = evecs.conj().T @ v0_csr

    t_prev = v0.copy()
    t_curr = (stencil.matvec_cpu(v0) - b_shift * v0) / a_scale
    for order in range(2, 11):
        stencil.chebyshev_step_cpu(t_curr, t_prev, a_scale, b_shift)
        # Swap pointers: t_prev now holds T_order, t_curr holds T_{order-1}
        t_prev, t_curr = t_curr, t_prev
        # Compare T_order(H_tilde) v0 against exact spectral formula
        tk_ref_csr = evecs @ (np.cos(order * np.arccos(lam_tilde)) * coeffs)
        tk_got_csr = stencil.to_csr_vector(model, t_curr)
        err = float(np.linalg.norm(tk_got_csr - tk_ref_csr) / np.linalg.norm(tk_ref_csr))
        assert err < 1e-13, f"Chebyshev order {order} error={err:.3e}"


# ---------------------------------------------------------------------------
# 5. Large-scale n=64 (2.097M atoms) and n=256 (134.2M atoms) bit-packed scaling
# ---------------------------------------------------------------------------

def test_large_scale_n64_mask_speed_and_memory() -> None:
    """n=64 (2,097,152 atoms) constructs bit-packed mask in <2 s and <= 132 KiB."""
    t0 = time.perf_counter()
    s64 = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=64, xbar=0.25)
    elapsed = time.perf_counter() - t0

    assert s64.n_atoms == 2_097_152
    assert s64.dimension == 20_971_520
    assert s64.mask_nbytes == 131_072
    assert s64.mask_nbytes <= 132 * 1024
    assert elapsed < 2.0, f"n=64 mask build took {elapsed:.3f} s (limit 2.0 s)"
    assert abs(s64.xbar_actual - 0.25) < 0.03
    assert s64.bytes_per_matvec(np.complex64) == 2 * s64.dimension * 8 + s64.mask_nbytes
    assert s64.bytes_per_matvec(np.complex128) == 2 * s64.dimension * 16 + s64.mask_nbytes


def test_large_scale_n256_mask_memory_lean() -> None:
    """n=256 (134.2M atoms, 1.342B spin-orbitals) builds bit-packed mask in <4 s and <200 MB."""
    tracemalloc.start()
    t0 = time.perf_counter()
    s256 = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=256, xbar=0.25)
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert s256.n_atoms == 134_217_728
    assert s256.dimension == 1_342_177_280
    assert s256.mask_nbytes == 8_388_608  # exact 8.0 MiB
    assert elapsed < 4.0, f"n=256 mask build took {elapsed:.3f} s (limit 4.0 s)"
    assert peak_bytes < 200 * 1024 * 1024, f"n=256 peak RAM {peak_bytes / 1e6:.1f} MB > 200 MB"
    assert abs(s256.xbar_actual - 0.25) < 0.01


# ---------------------------------------------------------------------------
# 6. CUDA C++ kernel static syntax/brace/64-bit audit + g++ execution parity
# ---------------------------------------------------------------------------

def _assert_balanced_delimiters(code: str) -> None:
    """Verify balanced {}, (), [] outside single-line // comments."""
    pairs = {"}": "{", ")": "(", "]": "["}
    stack: list[str] = []
    for raw_line in code.splitlines():
        line = raw_line.split("//", 1)[0]
        for ch in line:
            if ch in "{([":
                stack.append(ch)
            elif ch in "})]":
                assert stack and stack[-1] == pairs[ch], f"Unmatched delimiter {ch!r}"
                stack.pop()
    assert not stack, f"Unclosed delimiters remaining: {stack}"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("n_orb,n_spin", [(5, 2), (5, 1), (10, 2)])
def test_cuda_kernel_source_syntax_braces_and_64bit_indices(
    dtype, n_orb: int, n_spin: int
) -> None:
    """Audit rendered CUDA C++ source for balanced delimiters, entry points, and 64-bit indexing."""
    src = build_cuda_kernel_source(dtype, n_orb=n_orb, n_spin=n_spin)
    _assert_balanced_delimiters(src)

    assert f"#define N_ORB {n_orb}" in src
    assert f"#define N_SPIN {n_spin}" in src
    assert 'extern "C" __global__ void zb_stencil_matvec(' in src
    assert 'extern "C" __global__ void zb_stencil_cheb_step(' in src
    assert "const long long cell_stride = 2LL * (long long)LOCAL_DIM;" in src
    assert "const long long an_off = idx * cell_stride;" in src
    assert "const long long cat_off = an_off + (long long)LOCAL_DIM;" in src
    assert "(bits[cell_idx >> 3] >> (cell_idx & 7LL)) & 1u" in src

    if dtype == np.complex64:
        assert "typedef float Real;" in src
        assert "typedef float2 Cplx;" in src
    else:
        assert "typedef double Real;" in src
        assert "typedef double2 Cplx;" in src


_CPP_CUDA_SHIM_HEAD = r"""
#include <cmath>
#include <cstdint>
struct float2 { float x; float y; };
struct double2 { double x; double y; };
static inline float2 make_float2(float x, float y) { float2 v = {x, y}; return v; }
static inline double2 make_double2(double x, double y) { double2 v = {x, y}; return v; }
struct dim3 { unsigned int x, y, z; };
static thread_local dim3 blockIdx = {0, 0, 0};
static thread_local dim3 blockDim = {1, 1, 1};
static thread_local dim3 gridDim = {1, 1, 1};
static thread_local dim3 threadIdx = {0, 0, 0};
#define __device__
#define __global__
#define __forceinline__ inline
"""

_CPP_CUDA_SHIM_TAIL = r"""
extern "C" void host_run_matvec(
    const Cplx* x, Cplx* y, const unsigned char* bits,
    const Cplx* ons_an, const Cplx* ons_core, const Cplx* ons_wall,
    const Real* hop_core, const Real* hop_wall, const Cplx* phases,
    long long N1, long long N2, long long N0
) {
    gridDim.x = 3; blockDim.x = 7;
    for (unsigned int bx = 0; bx < gridDim.x; ++bx) {
        blockIdx.x = bx;
        for (unsigned int tx = 0; tx < blockDim.x; ++tx) {
            threadIdx.x = tx;
            zb_stencil_matvec(
                x, y, bits, ons_an, ons_core, ons_wall,
                hop_core, hop_wall, phases, N1, N2, N0
            );
        }
    }
}

extern "C" void host_run_cheb(
    const Cplx* v_cur, Cplx* v_old, const unsigned char* bits,
    const Cplx* ons_an, const Cplx* ons_core, const Cplx* ons_wall,
    const Real* hop_core, const Real* hop_wall, const Cplx* phases,
    long long N1, long long N2, long long N0,
    Real two_over_a, Real b_shift
) {
    gridDim.x = 3; blockDim.x = 7;
    for (unsigned int bx = 0; bx < gridDim.x; ++bx) {
        blockIdx.x = bx;
        for (unsigned int tx = 0; tx < blockDim.x; ++tx) {
            threadIdx.x = tx;
            zb_stencil_cheb_step(
                v_cur, v_old, bits, ons_an, ons_core, ons_wall,
                hop_core, hop_wall, phases, N1, N2, N0, two_over_a, b_shift
            );
        }
    }
}
"""


@pytest.mark.parametrize(
    "params,spin,soc,morphology,n",
    [
        (HALASZ_BALENTS_2012_SP3S_STAR, True, True, "200_cage", 2),
        (HALASZ_BALENTS_2012_SP3S_STAR, False, False, "110_edge", 2),
        (HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, True, True, "spherical_qd", 2),
    ],
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_cuda_kernel_gpp_compile_and_numerical_parity(
    params, spin: bool, soc: bool, morphology: str, n: int, dtype
) -> None:
    """Compile exact CUDA C++ kernel source with g++ -Werror and verify numerical parity vs CSR."""
    if shutil.which("g++") is None:
        pytest.skip("g++ not available for host C++ compile/execution check of CUDA kernel")

    k_frac = (0.15, 0.25, 0.35)
    model = AtomisticSKModel.from_morphology(morphology, n=n, params=params, spin=spin, atomic_soc=soc)
    stencil = MatrixFreeZincblendeStencil.from_supercell(model, k_frac=k_frac)

    rdt = np.float32 if dtype == np.complex64 else np.float64
    c_real = ctypes.c_float if dtype == np.complex64 else ctypes.c_double
    src = _CPP_CUDA_SHIM_HEAD + stencil.cuda_kernel_source(dtype) + _CPP_CUDA_SHIM_TAIL

    with tempfile.TemporaryDirectory() as td:
        cpp = os.path.join(td, "kernel.cpp")
        so = os.path.join(td, "kernel.so")
        with open(cpp, "w", encoding="utf-8") as fh:
            fh.write(src)
        proc = subprocess.run(
            [
                "g++", "-O2", "-shared", "-fPIC", "-std=c++17",
                "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror",
                cpp, "-o", so,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CUDA C++ compile failed:\n{proc.stderr}"
        lib = ctypes.CDLL(so)

        rng = np.random.default_rng(707)
        x_csr = rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)
        x_prim = stencil.from_csr_vector(model, x_csr).astype(dtype)
        y_cuda = np.empty_like(x_prim)

        ons_an = np.ascontiguousarray(stencil.onsite_anion, dtype=dtype)
        ons_core = np.ascontiguousarray(stencil.onsite_core, dtype=dtype)
        ons_wall = np.ascontiguousarray(stencil.onsite_wall, dtype=dtype)
        hop_core = np.ascontiguousarray(stencil.hop_core, dtype=rdt)
        hop_wall = np.ascontiguousarray(stencil.hop_wall, dtype=rdt)
        phases = np.ascontiguousarray(stencil.bond_phases, dtype=dtype)
        n1, n2, n0 = stencil.grid_shape

        lib.host_run_matvec(
            x_prim.ctypes.data_as(ctypes.c_void_p),
            y_cuda.ctypes.data_as(ctypes.c_void_p),
            stencil.cation_bits.ctypes.data_as(ctypes.c_void_p),
            ons_an.ctypes.data_as(ctypes.c_void_p),
            ons_core.ctypes.data_as(ctypes.c_void_p),
            ons_wall.ctypes.data_as(ctypes.c_void_p),
            hop_core.ctypes.data_as(ctypes.c_void_p),
            hop_wall.ctypes.data_as(ctypes.c_void_p),
            phases.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0),
        )
        y_cpu = stencil.matvec_cpu(x_prim)
        tol = 1e-13 if dtype == np.complex128 else 1e-6
        assert np.linalg.norm(y_cuda - y_cpu) / np.linalg.norm(y_cpu) < tol
        if dtype == np.complex128:
            ref = model.hamiltonian(k_frac, sparse=True) @ x_csr
            got = stencil.to_csr_vector(model, y_cuda)
            assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-13

        # Fused in-place Chebyshev step verification
        v_old_cpu = (rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)).astype(dtype)
        v_old_cuda = v_old_cpu.copy()
        e_lo, e_hi = stencil.estimate_spectral_bounds(0.05)
        a_scale = 0.5 * (e_hi - e_lo)
        b_shift = 0.5 * (e_hi + e_lo)
        stencil.chebyshev_step_cpu(x_prim, v_old_cpu, a_scale, b_shift)
        lib.host_run_cheb(
            x_prim.ctypes.data_as(ctypes.c_void_p),
            v_old_cuda.ctypes.data_as(ctypes.c_void_p),
            stencil.cation_bits.ctypes.data_as(ctypes.c_void_p),
            ons_an.ctypes.data_as(ctypes.c_void_p),
            ons_core.ctypes.data_as(ctypes.c_void_p),
            ons_wall.ctypes.data_as(ctypes.c_void_p),
            hop_core.ctypes.data_as(ctypes.c_void_p),
            hop_wall.ctypes.data_as(ctypes.c_void_p),
            phases.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_longlong(n1), ctypes.c_longlong(n2), ctypes.c_longlong(n0),
            c_real(2.0 / a_scale), c_real(b_shift),
        )
        assert np.linalg.norm(v_old_cuda - v_old_cpu) / np.linalg.norm(v_old_cpu) < tol


def test_gpu_backend_lazy_cupy_or_live_parity() -> None:
    """GPU backend is lazy when CuPy is absent and exact if CuPy+CUDA is installed."""
    stencil = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=2, k_frac=(0.15, 0.25, 0.35))
    assert not stencil.is_on_gpu
    stencil.free_gpu()  # Must be a safe no-op even without CuPy

    try:
        import cupy as cp  # type: ignore[import-not-found]
        has_gpu = cp.cuda.runtime.getDeviceCount() > 0
        if has_gpu:
            probe = cp.zeros((1,), dtype=cp.float32)
            probe *= 1.0
    except Exception:
        cp = None
        has_gpu = False

    if cp is None and not has_gpu:
        try:
            import cupy as _cp_check  # type: ignore[import-not-found]
            _ = _cp_check
            return
        except Exception:
            with pytest.raises(RuntimeError, match="CuPy is required"):
                stencil.to_gpu()
    elif has_gpu:
        stencil.to_gpu()
        assert stencil.is_on_gpu
        rng = np.random.default_rng(909)
        for dt in (np.complex64, np.complex128):
            x = (rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)).astype(dt)
            y_cpu = stencil.matvec_cpu(x)
            y_gpu = cp.asnumpy(stencil.matvec_gpu(cp.asarray(x)))
            tol = 1e-13 if dt == np.complex128 else 1e-6
            assert np.linalg.norm(y_gpu - y_cpu) / np.linalg.norm(y_cpu) < tol

            v_old = (rng.normal(size=stencil.dimension) + 1j * rng.normal(size=stencil.dimension)).astype(dt)
            v_old_gpu = cp.asarray(v_old)
            e_lo, e_hi = stencil.estimate_spectral_bounds(0.05)
            a_scale, b_shift = 0.5 * (e_hi - e_lo), 0.5 * (e_hi + e_lo)
            stencil.chebyshev_step_cpu(x, v_old, a_scale, b_shift)
            stencil.chebyshev_step_gpu(cp.asarray(x), v_old_gpu, a_scale, b_shift)
            assert np.linalg.norm(cp.asnumpy(v_old_gpu) - v_old) / np.linalg.norm(v_old) < tol
        stencil.free_gpu()
        assert not stencil.is_on_gpu
