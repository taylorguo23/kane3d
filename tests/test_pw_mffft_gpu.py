"""Verification suite for GPU/CPU Matrix-Free 3D-FFT 8-band Kane eigensolvers.

Covers:
1. GpuMFFFTKane8Operator matvec & batched matmat (both chunk=1 and chunk>1 paths) vs
   explicit dense PlaneWaveKane8.build_matrix(k_frac) to < 1e-12 eV on both 200_cage
   and non-centrosymmetric tetrahedral_qd with ordering="burt_foreman",
   include_strain=True, include_bia=True, P_core != P_wall, at Gamma and
   non-Gamma k_frac = (0.2, 0.3, 0.1).
2. Exact O(N_pw) bulk-block preconditioner apply_precond(V, z) and Hermitian conjugate
   symmetry reuse P(z*) == P(z)^H, plus native CGS2 right-preconditioned restarted
   GMRES verification.
3. solve_pw_mffft_gpu_k (c128 and mixed-precision c64 + c128 Ritz polish) vs dense
   solve_pw_dense_k on 14 nm 200_cage (M=3, strained Burt-Foreman): eigenvalue error
   < 1e-7 eV, max_residual < 1e-7 eV, max_kramers_eV < 1e-10 eV, and Loop-2 high-k
   outer-shell diagnostics.
4. solve_pw_mffft_feast_gpu_k certified Polizzi complex-contour FEAST recovering all
   exact eigenvalues inside [-0.06, +0.20] eV matching dense eigh to < 1e-7 eV, plus
   certified empty mid-gap window handling.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy import linalg as sp_linalg

from kane3d.geometry.fields import generate_composition_field
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
from kane3d.materials.database import CDTE_NOVIK_2005, HGTE_NOVIK_2005
from kane3d.schema.spec import GeometrySpec
from kane3d.solvers.pw_mffft_gpu import (
    GpuMFFFTKane8Operator,
    MFFFTGpuResult,
    _gmres_right_precond_xp,
    _try_import_cupy,
    solve_pw_mffft_feast_gpu_k,
    solve_pw_mffft_gpu_k,
)
from kane3d.solvers.pw_solvers import solve_pw_dense_k


@pytest.fixture(scope="module")
def strained_cage_m3() -> PlaneWaveKane8:
    """14 nm {100} 200_cage, M=3, strained Burt-Foreman (shared across solver tests)."""
    cf = generate_composition_field(
        GeometrySpec(morphology="200_cage", a_nm=14.0, xbar=0.25, w_inter_nm=0.6, grid_n=32)
    )
    return PlaneWaveKane8(
        cf,
        HGTE_NOVIK_2005,
        CDTE_NOVIK_2005,
        M=3,
        ordering="burt_foreman",
        include_strain=True,
        strain_mode="eshelby_3d",
    )


# ---------------------------------------------------------------------------
# 1. Exact matvec & batched matmat parity (< 1e-12 eV) for cage & tetrahedron
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("morph", ["200_cage", "tetrahedral_qd"])
@pytest.mark.parametrize("k_frac", [(0.0, 0.0, 0.0), (0.2, 0.3, 0.1)])
def test_operator_matvec_and_matmat_match_dense_burt_foreman_strain_bia(
    morph: str, k_frac: tuple[float, float, float]
) -> None:
    """Verify < 1e-12 eV parity vs explicit build_matrix with Burt-Foreman + strain + BIA."""
    # Distinct Kane P (ep_eV=21.0 vs 18.8) exercises asymmetric Burt-Foreman S-P coupling too
    wall_mat = replace(CDTE_NOVIK_2005, ep_eV=21.0)
    kwargs = dict(morphology=morph, a_nm=14.0, xbar=0.25, w_inter_nm=0.6, grid_n=24)
    if morph == "tetrahedral_qd":
        kwargs["qd_radius_nm"] = 4.0
    cf = generate_composition_field(GeometrySpec(**kwargs))

    model = PlaneWaveKane8(
        cf,
        HGTE_NOVIK_2005,
        wall_mat,
        M=3,
        ordering="burt_foreman",
        include_strain=True,
        strain_mode="eshelby_3d",
        include_bia=True,
    )
    H_dense = model.build_matrix(k_frac)
    assert float(np.max(np.abs(H_dense - H_dense.conj().T))) < 1e-13

    rng = np.random.default_rng(1234 if morph == "200_cage" else 5678)
    v = rng.normal(size=model.dim) + 1j * rng.normal(size=model.dim)
    v /= np.linalg.norm(v)
    V = rng.normal(size=(model.dim, 6)) + 1j * rng.normal(size=(model.dim, 6))
    V /= np.linalg.norm(V, axis=0, keepdims=True)

    ref_1d = H_dense @ v
    ref_2d = H_dense @ V

    # Test both batch_chunk=1 (CPU cache-optimal path) and batch_chunk=4 (GPU batched chunk path)
    for chunk in (1, 4):
        op = GpuMFFFTKane8Operator(
            model,
            k_frac=k_frac,
            backend="cpu",
            dtype="c128",
            batch_chunk=chunk,
        )
        assert op.backend == "cpu"
        assert op.dtype == "c128"
        assert op.has_strain is True

        got_1d = op.matvec(v)
        max_abs_1d = float(np.max(np.abs(got_1d - ref_1d)))
        rel_1d = float(np.linalg.norm(got_1d - ref_1d) / np.linalg.norm(ref_1d))
        assert max_abs_1d < 1e-12, f"{morph} k={k_frac} chunk={chunk} 1D max_abs={max_abs_1d:.3e}"
        assert rel_1d < 1e-12, f"{morph} k={k_frac} chunk={chunk} 1D rel={rel_1d:.3e}"

        got_2d = op.matmat(V)
        max_abs_2d = float(np.max(np.abs(got_2d - ref_2d)))
        rel_2d = float(np.linalg.norm(got_2d - ref_2d) / np.linalg.norm(ref_2d))
        assert max_abs_2d < 1e-12, f"{morph} k={k_frac} chunk={chunk} 2D max_abs={max_abs_2d:.3e}"
        assert rel_2d < 1e-12, f"{morph} k={k_frac} chunk={chunk} 2D rel={rel_2d:.3e}"
        assert op.matvec_count == 1 + V.shape[1]


# ---------------------------------------------------------------------------
# 2. Bulk-block preconditioner, conjugate reuse, native GMRES, backend checks
# ---------------------------------------------------------------------------


def test_preconditioner_conjugate_reuse_and_native_gmres(strained_cage_m3: PlaneWaveKane8) -> None:
    """Verify O(N_pw) bulk preconditioner exactness, P(z*) == P(z)^H, and native CGS2 GMRES."""
    k_frac = (0.15, -0.2, 0.05)
    op = GpuMFFFTKane8Operator(strained_cage_m3, k_frac=k_frac, backend="cpu", dtype="c128")
    rng = np.random.default_rng(99)

    v = rng.normal(size=op.dim) + 1j * rng.normal(size=op.dim)
    V = rng.normal(size=(op.dim, 5)) + 1j * rng.normal(size=(op.dim, 5))

    z_plus = 0.07 + 0.065j
    z_minus = np.conj(z_plus)

    # Exactness against dense 8x8 block diagonal solve
    eye8 = np.eye(8, dtype=np.complex128)[None, :, :]
    expected_inv = np.linalg.inv(op.H_mean - z_plus * eye8)
    ref_v = (expected_inv @ v.reshape(op.n_pw, 8, 1)).reshape(op.dim)
    ref_V = (expected_inv @ V.reshape(op.n_pw, 8, 5)).reshape(op.dim, 5)

    got_v = op.apply_precond(v, z_plus)
    got_V = op.apply_precond(V, z_plus)
    assert float(np.max(np.abs(got_v - ref_v))) < 1e-13
    assert float(np.max(np.abs(got_V - ref_V))) < 1e-13

    # Hermitian conjugate symmetry reuse: P(z*) == P(z)^H
    blk_plus = op.get_precond_blocks(z_plus)
    blk_minus = op.get_precond_blocks(z_minus)
    assert float(np.max(np.abs(blk_minus - blk_plus.conj().swapaxes(-1, -2)))) < 1e-14

    # Verify native CGS2 right-preconditioned restarted GMRES (exact GPU GMRES algorithm)
    H_dense = strained_cage_m3.build_matrix(k_frac)
    sigma = 0.02 + 0.0j
    ref_sol = sp_linalg.solve(H_dense - sigma * np.eye(op.dim), v)

    sol_xp, iters_xp, rel_res = _gmres_right_precond_xp(
        lambda x: op.matvec(x) - sigma * x,
        lambda x: op.apply_precond(x, sigma),
        v,
        xp=np,
        rtol=1e-11,
        restart=25,
        max_iters=120,
    )
    sol_err = float(np.linalg.norm(sol_xp - ref_sol) / np.linalg.norm(ref_sol))
    assert sol_err < 1e-10, f"Native CGS2 GMRES error {sol_err:.3e}"
    assert rel_res < 1e-10
    assert iters_xp > 0

    # Backend resolution checks
    cp_mod, _ = _try_import_cupy()
    op_auto = GpuMFFFTKane8Operator(strained_cage_m3, k_frac=k_frac, backend="auto", dtype="c64")
    if cp_mod is None:
        assert op_auto.backend == "cpu"
        assert op_auto.peak_vram_mb() == 0.0
        with pytest.raises(RuntimeError, match="cupy"):
            GpuMFFFTKane8Operator(strained_cage_m3, k_frac=k_frac, backend="cupy")
    else:
        assert op_auto.backend == "cupy"
        assert op_auto.peak_vram_mb() > 0.0


# ---------------------------------------------------------------------------
# 3. Shift-Invert solve_pw_mffft_gpu_k vs dense solve_pw_dense_k (< 1e-7 eV)
# ---------------------------------------------------------------------------


def test_solve_pw_mffft_gpu_k_matches_dense_strained_cage(
    strained_cage_m3: PlaneWaveKane8,
) -> None:
    """Verify Shift-Invert MF-FFT matches dense eigh (<1e-7 eV), res <1e-7, Kramers <1e-10."""
    k_frac = (0.0, 0.0, 0.0)
    r_dense = solve_pw_dense_k(
        strained_cage_m3,
        k_frac=k_frac,
        num_bands=16,
        sigma=0.02,
        e_window=(-0.25, 0.35),
        precision="c128",
    )

    res = solve_pw_mffft_gpu_k(
        strained_cage_m3,
        k_frac=k_frac,
        num_bands=16,
        sigma=0.02,
        backend="cpu",
        dtype="c128",
        tol=1e-8,
    )
    assert isinstance(res, MFFFTGpuResult)
    assert res.backend == "cpu"
    assert res.energies.shape == (16,)
    assert res.eigenvectors.shape == (strained_cage_m3.dim, 16)
    assert res.residuals.shape == (16,)
    assert res.solve_s > 0.0
    assert res.avg_gmres_iters > 0.0
    assert res.matvec_count > 0
    assert res.peak_vram_mb == 0.0

    eig_err = float(np.max(np.abs(res.energies - r_dense.energies)))
    assert eig_err < 1e-7, f"SI c128 eigenvalue mismatch vs dense: {eig_err:.3e} eV"
    assert res.max_residual < 1e-7, f"SI c128 max_residual = {res.max_residual:.3e} eV"
    assert res.max_kramers_eV < 1e-10, f"SI c128 Kramers split = {res.max_kramers_eV:.3e} eV"
    assert abs(res.max_outer_shell_weight - r_dense.high_k_weight) < 1e-4

    # Verify eigenvector orthonormality
    gram_err = float(np.max(np.abs(res.eigenvectors.conj().T @ res.eigenvectors - np.eye(16))))
    assert gram_err < 1e-12

    # Mixed-precision path: c64 FFT matvec + c128 Rayleigh-Ritz polish
    res_c64 = solve_pw_mffft_gpu_k(
        strained_cage_m3,
        k_frac=k_frac,
        num_bands=16,
        sigma=0.02,
        backend="cpu",
        dtype="c64",
        tol=1e-5,
    )
    eig_err_c64 = float(np.max(np.abs(res_c64.energies - r_dense.energies)))
    assert eig_err_c64 < 1e-7, f"SI c64+Ritz128 eigenvalue mismatch: {eig_err_c64:.3e} eV"
    assert res_c64.max_kramers_eV < 1e-10


# ---------------------------------------------------------------------------
# 4. Certified Polizzi FEAST solve_pw_mffft_feast_gpu_k (< 1e-7 eV)
# ---------------------------------------------------------------------------


def test_solve_pw_mffft_feast_gpu_k_matches_dense_window(
    strained_cage_m3: PlaneWaveKane8,
) -> None:
    """Verify Polizzi FEAST recovers exact eigenvalues inside [-0.06, +0.20] eV (< 1e-7 eV)."""
    k_frac = (0.0, 0.0, 0.0)
    win = (-0.06, 0.20)
    H_dense = strained_cage_m3.build_matrix(k_frac)
    all_eigs = np.linalg.eigvalsh(H_dense)
    ref_in_win = all_eigs[(all_eigs >= win[0]) & (all_eigs <= win[1])]
    assert len(ref_in_win) > 0

    res = solve_pw_mffft_feast_gpu_k(
        strained_cage_m3,
        k_frac=k_frac,
        e_window=win,
        subspace_dim=max(28, len(ref_in_win) + 10),
        contour_points=8,
        max_iters=6,
        backend="cpu",
        dtype="c128",
        tol=1e-6,
    )
    assert isinstance(res, MFFFTGpuResult)
    assert res.backend == "cpu"
    assert res.window_certified is True, f"FEAST window not certified: {res.solver_info}"
    assert res.state_count == len(ref_in_win), (
        f"FEAST state_count={res.state_count} != dense reference {len(ref_in_win)}"
    )

    feast_err = float(np.max(np.abs(res.energies - ref_in_win)))
    assert feast_err < 1e-7, f"FEAST max eigenvalue error vs dense eigh = {feast_err:.3e} eV"
    assert res.max_residual < 1e-5, f"FEAST max_residual = {res.max_residual:.3e} eV"
    assert res.max_kramers_eV < 1e-10, f"FEAST Kramers split = {res.max_kramers_eV:.3e} eV"
    assert res.solver_info["conjugate_precond_halving"] is True
    assert res.solver_info["upper_poles"] == 4

    # Verify certified empty window strictly inside the band gap [0.02, 0.10] eV
    gap_win = (0.02, 0.10)
    assert int(np.sum((all_eigs >= gap_win[0]) & (all_eigs <= gap_win[1]))) == 0
    res_empty = solve_pw_mffft_feast_gpu_k(
        strained_cage_m3,
        k_frac=k_frac,
        e_window=gap_win,
        subspace_dim=8,
        contour_points=8,
        max_iters=2,
        backend="cpu",
        dtype="c128",
        tol=1e-5,
    )
    assert res_empty.state_count == 0
    assert res_empty.window_certified is True
