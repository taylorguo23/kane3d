"""Comprehensive verification suite for atomistic Slater-Koster + FFT-VCA solvers.

Tests:
1. Exact regression parity vs TB_GUI v8.3 CompactAtomicModel (<1e-14 eV) on
   n=3 and n=5 {100} cage at Gamma and non-Gamma k=(0.25, 0.125, 0.5), plus
   all 5 canonical morphologies at n=4.
2. Exact FFT-VCA identity (H_VCA(k) - z I) P_VCA(z) v = v to <1e-14 at Gamma
   and non-Gamma k=(0.25, 0.125, 0.5) in BOTH conventional and primitive_fcc
   block modes (plus adjoint_view and sp3d5s*).
3. Exact solve parity on n=5 (1,000 atoms, 10,000-dim): FFT-VCA GMRES+ARPACK
   matches direct sparse LU (splu) to <1e-8 eV with residuals <1e-8 eV and
   <25 avg GMRES iterations (for both c128 and c64 preconditioner factors).
4. Certified complex-contour FEAST on n=3 (216 atoms) and n=5 (1,000 atoms):
   recovers all exact eigenvalues inside the energy window to <1e-5 eV with
   window_certified=True.
5. Large-scale n=10 (8,000 atoms, 80,000-dim) single FFT-VCA GMRES solve
   converges in <30 iterations, with primitive_fcc using 4x less preconditioner
   RAM than conventional mode.
6. sp3d5s* + p/d-shell SOC: Hermiticity (<1e-14), Kramers degeneracy (<1e-14),
   bulk zincblende Td cubic symmetry, bulk Eg/Delta_SO diagnostics, Harrison
   bond-length scaling, and strict None != 0 provenance enforcement.
7. Spawn-safe multi-core parallel k-path solver parity and spherical/tetrahedral
   QD + bulk morphologies.
"""
from __future__ import annotations

from copy import deepcopy
import sys

import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator, eigsh, gmres, splu

from kane3d.hamiltonians.atomistic_sk import (
    HALASZ_BALENTS_2012_SP3S_STAR,
    HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE,
    AtomisticSKModel,
    ZincblendeSKParams,
    atomic_onsite_soc_block,
    build_zincblende_supercell,
    bulk_gamma_diagnostics,
    bulk_primitive_hamiltonian,
    orbital_angular_momentum,
    sk_angular_coefficients,
)
from kane3d.solvers.fft_vca import (
    AtomisticSolveResult,
    FFTVcaPreconditioner,
    _process_rss_mb,
    solve_atomistic_k_path,
    solve_atomistic_vca_feast_k,
    solve_atomistic_vca_k,
)

def test_process_rss_mb_reports_memory():
    rss = _process_rss_mb()
    assert np.isfinite(rss) and rss > 0
    if sys.platform == "win32":
        import psutil

        assert rss == pytest.approx(psutil.Process().memory_info().rss / 2**20, rel=0.05)


def _sparse_max_abs_diff(A, B) -> float:
    diff = (A - B).tocsr()
    diff.eliminate_zeros()
    return float(np.max(np.abs(diff.data))) if diff.nnz else 0.0


# ===========================================================================
# 1. Exact regression parity vs TB_GUI v8.3 CompactAtomicModel (<1e-14 eV)
# ===========================================================================

@pytest.mark.loop3
@pytest.mark.parametrize("n", [3, 5])
def test_regression_parity_vs_tb_gui_v83_cage(n: int, legacy_tb_gui) -> None:
    """Exact entry-by-entry H(k) parity <1e-14 eV vs TB_GUI v8.3 on n=3, n=5 {100} cage."""
    m_new = AtomisticSKModel.from_morphology("200_cage", n=n, params=HALASZ_BALENTS_2012_SP3S_STAR)

    for k_frac in [(0.0, 0.0, 0.0), (0.25, 0.125, 0.5)]:
        g_ref, H_ref = legacy_tb_gui.atomistic("200_cage", n, k_frac)
        assert m_new.n_atoms == g_ref["report"]["atom_count"]
        assert m_new.dimension == H_ref.shape[0]
        assert np.allclose(m_new.geometry.frac, g_ref["frac"], atol=1e-14, rtol=0)
        assert m_new.geometry.report["species_counts"] == g_ref["report"]["species_counts"]
        H_new = m_new.hamiltonian(k_frac, sparse=True)
        err = _sparse_max_abs_diff(H_new, H_ref)
        assert err < 1e-14, f"n={n}, k={k_frac}: max|H_kane3d - H_v83| = {err:.3e} eV"
        # Also verify exact Hermiticity
        herm_err = _sparse_max_abs_diff(H_new, H_new.getH())
        assert herm_err < 1e-14


@pytest.mark.loop3
@pytest.mark.parametrize(
    "kane3d_morph,legacy_morph",
    [
        ("200_cage", "200_cage"),
        ("triple_neck", "waveguide"),
        ("110_edge", "110_cage"),
        ("111_corner", "111_cage"),
        ("cdte_antidot", "antidot"),
    ],
)
def test_regression_parity_all_five_morphologies(kane3d_morph: str, legacy_morph: str, legacy_tb_gui) -> None:
    """All 5 canonical morphologies match TB_GUI v8.3 CompactAtomicModel to <1e-14 eV at n=4."""
    m_new = AtomisticSKModel.from_morphology(kane3d_morph, n=4, params=HALASZ_BALENTS_2012_SP3S_STAR)

    k_test = (0.25, 0.125, 0.5)
    _, H_ref = legacy_tb_gui.atomistic(legacy_morph, 4, k_test)
    err = _sparse_max_abs_diff(m_new.hamiltonian(k_test), H_ref)
    assert err < 1e-14, f"{kane3d_morph}: max|H_kane3d - H_v83| = {err:.3e} eV"


# ===========================================================================
# 2. Exact FFT-VCA identity (conventional & primitive_fcc, Gamma & non-Gamma)
# ===========================================================================

@pytest.mark.loop1
@pytest.mark.parametrize("block_mode", ["conventional", "primitive_fcc"])
@pytest.mark.parametrize("k_frac", [(0.0, 0.0, 0.0), (0.25, 0.125, 0.5)])
@pytest.mark.parametrize("shift", [0.0 + 0.0j, -0.15 + 0.15j])
def test_fft_vca_exactness_sp3s_star(block_mode: str, k_frac: tuple, shift: complex) -> None:
    """(H_VCA(k) - z I) P_VCA(z) v = v to <1e-14 in both block modes at Gamma and non-Gamma."""
    model = AtomisticSKModel.from_morphology("200_cage", n=3, params=HALASZ_BALENTS_2012_SP3S_STAR)
    H_vca = model.vca_sparse_hamiltonian(k_frac)

    prec = FFTVcaPreconditioner(model, k_frac=k_frac, shift=shift, block_mode=block_mode, c64_precond=False)

    rng = np.random.default_rng(42)
    v = rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)
    v /= np.linalg.norm(v)

    # Check forward FFT operator H_VCA(k) @ v
    h_err = np.linalg.norm(prec.apply_H_vca(v) - H_vca @ v) / np.linalg.norm(H_vca @ v)
    assert h_err < 1e-14, f"block_mode={block_mode}, k={k_frac}: H_VCA FFT rel_err={h_err:.3e}"

    # Check exact inverse identity (H_VCA(k) - z I) P_VCA(z) v = v
    pv = prec.apply(v)
    res_v = (H_vca @ pv - shift * pv) - v
    inv_err = float(np.linalg.norm(res_v) / np.linalg.norm(v))
    assert inv_err < 1e-14, f"block_mode={block_mode}, k={k_frac}, z={shift}: inv_err={inv_err:.3e}"

    # Check zero-copy adjoint_view() for conjugate shift z*
    if shift.imag != 0.0:
        prec_adj = prec.adjoint_view()
        assert prec_adj.memory_bytes == 0
        pv_adj = prec_adj.apply(v)
        z_conj = shift.conjugate()
        adj_err = float(np.linalg.norm((H_vca @ pv_adj - z_conj * pv_adj) - v) / np.linalg.norm(v))
        assert adj_err < 1e-14, f"adjoint_view error={adj_err:.3e}"


@pytest.mark.loop1
@pytest.mark.parametrize("block_mode", ["conventional", "primitive_fcc"])
def test_fft_vca_exactness_sp3d5s_star(block_mode: str) -> None:
    """Exact FFT-VCA inverse identity (<1e-14) also holds for 20-orbital sp3d5s*+SOC."""
    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE)
    k_frac = (0.25, 0.125, 0.5)
    shift = -0.10 + 0.20j
    H_vca = model.vca_sparse_hamiltonian(k_frac)
    prec = FFTVcaPreconditioner(model, k_frac=k_frac, shift=shift, block_mode=block_mode)

    rng = np.random.default_rng(7)
    v = rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)
    v /= np.linalg.norm(v)
    pv = prec.apply(v)
    err = float(np.linalg.norm((H_vca @ pv - shift * pv) - v))
    assert err < 1e-14, f"sp3d5s* {block_mode} inv_err={err:.3e}"

    # Also verify vca_block_hamiltonian shape matches expected block dimension
    H_blk = model.vca_block_hamiltonian(k_frac, block_mode=block_mode)
    expected_shape = (4, 4, 2, 40, 40) if block_mode == "primitive_fcc" else (2, 2, 2, 160, 160)
    assert H_blk.shape == expected_shape
    assert float(np.max(np.abs(H_blk - H_blk.conj().swapaxes(-1, -2)))) < 1e-14


# ===========================================================================
# 3. Exact solve parity on n=5 (1,000 atoms, 10,000-dim) vs direct splu
# ===========================================================================

@pytest.mark.loop2
def test_n5_fft_vca_arpack_matches_splu() -> None:
    """On n=5 (1,000 atoms, 10,000-dim), FFT-VCA GMRES+ARPACK matches splu to <1e-8 eV."""
    model = AtomisticSKModel.from_morphology("200_cage", n=5, params=HALASZ_BALENTS_2012_SP3S_STAR)
    assert model.n_atoms == 1000
    assert model.dimension == 10000

    k_frac = (0.25, 0.125, 0.5)
    H = model.hamiltonian(k_frac, sparse=True)

    # Ground truth via direct sparse LU shift-invert ARPACK
    lu = splu(H.tocsc())
    OPinv_lu = LinearOperator(H.shape, matvec=lu.solve, dtype=np.complex128)
    rng = np.random.default_rng(1729)
    v0 = rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)
    vals_lu, _ = eigsh(H, k=16, sigma=0.0, which="LM", OPinv=OPinv_lu, tol=1e-11, ncv=38, v0=v0)
    vals_lu = np.sort(vals_lu.real)

    # Test both complex128 and complex64 preconditioner factor storage
    for c64 in (False, True):
        res = solve_atomistic_vca_k(
            model,
            k_frac=k_frac,
            num_bands=16,
            sigma=0.0,
            tol=1e-9,
            gmres_tol=1e-9,
            max_gmres_iter=80,
            block_mode="primitive_fcc",
            c64_precond=c64,
        )
        assert isinstance(res, AtomisticSolveResult)
        assert res.solver_info["block_mode"] == "primitive_fcc"
        assert res.solver_info["c64_precond"] is c64
        max_diff = float(np.max(np.abs(res.energies - vals_lu)))
        assert max_diff < 1e-8, f"c64={c64}: max|E_vca - E_lu| = {max_diff:.3e} eV"
        assert res.max_residual_eV < 1e-8, f"c64={c64}: max_res = {res.max_residual_eV:.3e} eV"
        assert res.gmres_iters_avg < 25.0, f"c64={c64}: avg_gmres = {res.gmres_iters_avg:.2f}"
        # Check eigenvector orthonormality
        gram_err = float(np.max(np.abs(res.eigenvectors.conj().T @ res.eigenvectors - np.eye(16))))
        assert gram_err < 1e-13


# ===========================================================================
# 4. Certified FEAST check on n=3 (216 atoms) and n=5 (1,000 atoms)
# ===========================================================================

@pytest.mark.loop2
def test_certified_feast_n3_exact_window() -> None:
    """Certified FEAST on n=3 (216 atoms, 2,160-dim) recovers all exact eigenvalues in window to <1e-5 eV."""
    model = AtomisticSKModel.from_morphology("200_cage", n=3, params=HALASZ_BALENTS_2012_SP3S_STAR)
    assert model.n_atoms == 216
    k_frac = (0.0, 0.0, 0.0)
    H = model.hamiltonian(k_frac, sparse=True)
    evals_exact = np.linalg.eigvalsh(H.toarray())

    e_win = (-0.50, 0.50)
    exact_in = evals_exact[(evals_exact >= e_win[0]) & (evals_exact <= e_win[1])]
    assert len(exact_in) >= 4

    res = solve_atomistic_vca_feast_k(
        model,
        k_frac=k_frac,
        e_window=e_win,
        subspace_dim=max(16, len(exact_in) + 8),
        contour_points=8,
        max_iters=3,
        gmres_tol=1e-6,
        block_mode="auto",
    )
    assert res.window_certified is True
    assert len(res.energies) == len(exact_in), f"FEAST found {len(res.energies)} states, expected {len(exact_in)}"
    max_err = float(np.max(np.abs(res.energies - exact_in)))
    assert max_err < 1e-5, f"FEAST n=3 max eigenvalue error = {max_err:.3e} eV"
    assert res.max_residual_eV < 1e-5


@pytest.mark.loop2
def test_certified_feast_n5_exact_window() -> None:
    """Certified FEAST on n=5 (1,000 atoms, 10,000-dim) recovers exact in-window states to <1e-5 eV."""
    model = AtomisticSKModel.from_morphology("200_cage", n=5, params=HALASZ_BALENTS_2012_SP3S_STAR)
    k_frac = (0.0, 0.0, 0.0)
    # Reference 16 states centered on the upper valence subbands near -0.12 eV
    ref = solve_atomistic_vca_k(model, k_frac=k_frac, num_bands=16, sigma=-0.12, tol=1e-9, gmres_tol=1e-9)

    # Interior window (-0.295, +0.05) cleanly contains the top 10 valence states (4+4+2)
    e_lo, e_hi = -0.295, 0.05
    exact_in = ref.energies[(ref.energies >= e_lo) & (ref.energies <= e_hi)]
    assert len(exact_in) == 10

    res = solve_atomistic_vca_feast_k(
        model,
        k_frac=k_frac,
        e_window=(e_lo, e_hi),
        subspace_dim=20,
        contour_points=8,
        max_iters=3,
        gmres_tol=1e-5,
        block_mode="primitive_fcc",
    )
    assert res.window_certified is True
    assert len(res.energies) == len(exact_in), f"FEAST n=5 found {len(res.energies)} vs exact {len(exact_in)}"
    max_err = float(np.max(np.abs(res.energies - exact_in)))
    assert max_err < 1e-5, f"FEAST n=5 max eigenvalue error = {max_err:.3e} eV"
    assert res.max_residual_eV < 1e-5


# ===========================================================================
# 5. n=10 (8,000 atoms, 80,000-dim) single FFT-VCA GMRES <30 iters + 4x RAM win
# ===========================================================================

@pytest.mark.loop2
def test_n10_fft_vca_gmres_convergence_and_memory() -> None:
    """n=10 (8,000 atoms, 80,000-dim): GMRES converges in <30 iters; primitive_fcc is 4x leaner."""
    model = AtomisticSKModel.from_morphology("200_cage", n=10, params=HALASZ_BALENTS_2012_SP3S_STAR)
    assert model.n_atoms == 8000
    assert model.dimension == 80000

    k_frac = (0.0, 0.0, 0.0)
    H = model.hamiltonian(k_frac, sparse=True)

    # Verify primitive_fcc vs conventional preconditioner memory (exact 4x reduction in inv_k)
    prec_prim = FFTVcaPreconditioner(model, k_frac=k_frac, shift=0.0, block_mode="primitive_fcc", c64_precond=False)
    prec_conv = FFTVcaPreconditioner(model, k_frac=k_frac, shift=0.0, block_mode="conventional", c64_precond=False)
    prec_prim_c64 = FFTVcaPreconditioner(model, k_frac=k_frac, shift=0.0, block_mode="primitive_fcc", c64_precond=True)

    assert prec_prim._inv_k.nbytes * 4 == prec_conv._inv_k.nbytes
    assert prec_prim_c64._inv_k.nbytes * 2 == prec_prim._inv_k.nbytes

    rng = np.random.default_rng(77)
    rhs = rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)
    rhs /= np.linalg.norm(rhs)

    A_op = LinearOperator(H.shape, matvec=H.dot, dtype=np.complex128)
    for lbl, prec in [("prim_c128", prec_prim), ("prim_c64", prec_prim_c64)]:
        its = [0]
        sol, info = gmres(
            A_op,
            rhs,
            M=prec.as_linear_operator(),
            rtol=1e-8,
            atol=0.0,
            restart=40,
            maxiter=2,
            callback=lambda _: its.__setitem__(0, its[0] + 1),
            callback_type="pr_norm",
        )
        rel_res = float(np.linalg.norm(H @ sol - rhs))
        assert info == 0, f"{lbl}: GMRES did not converge (info={info})"
        assert its[0] < 30, f"{lbl}: took {its[0]} iters (>= 30)"
        assert rel_res < 1e-7, f"{lbl}: rel_res={rel_res:.3e}"


# ===========================================================================
# 6. sp3d5s* + SOC: Hermiticity, Kramers, bulk Td symmetry, Harrison, None!=0
# ===========================================================================

@pytest.mark.loop1
def _bulk_rayleigh_values(h: np.ndarray) -> np.ndarray:
    """Polish the 40-state eigenvalues without enforcing any symmetry.

    The absolute error of a direct eigenvalue scales with the full bandwidth.
    At the low-energy end this can exceed the 1e-14 symmetry test even for
    unitarily equivalent matrices. Check backward error first, then recompute
    each energy as the Rayleigh quotient of its own numerical eigenvector.
    Long double has double precision on some Windows builds.
    """
    e, v = np.linalg.eigh(h)
    residual = np.linalg.norm(h @ v - v*e, axis=0)
    assert np.max(residual) < 1e-14 * np.max(abs(e))
    v = v.astype(np.clongdouble)
    norm2 = np.sum(v.conj() * v, axis=0).real
    energy = np.sum(v.conj() * (h.astype(np.clongdouble) @ v), axis=0) / norm2
    assert np.max(abs(energy.imag)) < 1e-14
    return np.sort(energy.real)


def _bulk_threefold_rotation() -> np.ndarray:
    """Rotate x to y to z on both atoms, including the spin representation."""
    orbitals = HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE.orbitals
    assert orbitals == ("s", "s*", "px", "py", "pz", "dxy", "dyz", "dxz", "dx2-y2", "dz2")
    orbital = np.eye(10)
    orbital[2:5, 2:5] = orbital[5:8, 5:8] = np.roll(np.eye(3), 1, axis=0)
    orbital[8:, 8:] = 0.5 * np.array([[-1., np.sqrt(3.)], [-np.sqrt(3.), -1.]])
    spin = 0.5 * np.array([[1.-1j, -1.-1j], [1.-1j, 1.+1j]])
    return np.kron(np.eye(2), np.kron(orbital, spin))


def test_sp3d5s_star_algebra_symmetry_and_bulk_diagnostics() -> None:
    """Verify sp3d5s*+SOC Hermiticity (<1e-14), Kramers (<1e-14), Td cubic symmetry, and bulk Eg/Delta_SO."""
    # Check SK reverse symmetry for all 10x10 orbital pairs along a generic direction
    u = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    for oa in HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE.orbitals:
        for ob in HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE.orbitals:
            c_fwd = sk_angular_coefficients(oa, ob, u)
            c_rev = sk_angular_coefficients(ob, oa, -u)
            for kind in ("sigma", "pi", "delta"):
                assert abs(c_fwd[kind] - c_rev[kind]) < 1e-12

    # Check exact su(2) commutation [Lx, Ly] = i Lz and Casimir L^2 = l(l+1) on p and d shells
    Lx, Ly, Lz = orbital_angular_momentum(HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE.orbitals)
    assert float(np.max(np.abs(Lx @ Ly - Ly @ Lx - 1j * Lz))) < 1e-14
    assert float(np.max(np.abs(Ly @ Lz - Lz @ Ly - 1j * Lx))) < 1e-14
    assert float(np.max(np.abs(Lz @ Lx - Lx @ Lz - 1j * Ly))) < 1e-14
    L2 = (Lx @ Lx + Ly @ Ly + Lz @ Lz).real
    expected_l2 = np.diag([0.0, 0.0, 2.0, 2.0, 2.0, 6.0, 6.0, 6.0, 6.0, 6.0])
    assert float(np.max(np.abs(L2 - expected_l2))) < 1e-14

    # Check d-shell SOC eigenvalues: j=5/2 (6-fold, +lam_d) and j=3/2 (4-fold, -1.5*lam_d)
    zero_ons = {o: 0.0 for o in HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE.orbitals}
    B_d = atomic_onsite_soc_block(zero_ons, {"p": 0.0, "d": 0.4}, HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE.orbitals)
    ev_d = np.sort(np.linalg.eigvalsh(B_d))
    # 4 states at -0.6, 10 states at 0 (s,s*,p), 6 states at +0.4
    assert np.allclose(ev_d[:4], -0.6, atol=1e-14)
    assert np.allclose(ev_d[4:14], 0.0, atol=1e-14)
    assert np.allclose(ev_d[14:], 0.4, atol=1e-14)

    # Bulk Gamma diagnostics for HgTe (inverted) and CdTe (normal)
    diag_hg = bulk_gamma_diagnostics(HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, "Hg")
    diag_cd = bulk_gamma_diagnostics(HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, "Cd")
    assert diag_hg["hermitian_err_eV"] < 1e-14
    assert diag_hg["trs_operator_err_eV"] < 1e-14
    assert diag_hg["kramers_rel_err"] < 1e-14
    assert diag_cd["hermitian_err_eV"] < 1e-14
    assert diag_cd["trs_operator_err_eV"] < 1e-14
    assert diag_cd["kramers_rel_err"] < 1e-14
    # Low-energy valence/conduction doublets have absolute Kramers splitting <1e-14 eV
    for cat in ("Hg", "Cd"):
        ev_g = _bulk_rayleigh_values(bulk_primitive_hamiltonian(HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, cat, (0.0, 0.0, 0.0)))
        low_mask = np.abs(ev_g[0::2]) < 5.0
        assert float(np.max(np.abs(ev_g[1::2][low_mask] - ev_g[0::2][low_mask]))) < 1e-14
    assert diag_hg["inverted"] is True
    assert diag_cd["inverted"] is False
    assert abs(diag_hg["eg_eV"] - (-0.303)) < 1e-3
    assert abs(diag_hg["delta_so_eV"] - 1.080) < 1e-3
    assert abs(diag_cd["eg_eV"] - 1.606) < 1e-3
    assert abs(diag_cd["delta_so_eV"] - 0.910) < 1e-3
    assert abs((diag_cd["e_gamma8_eV"] - diag_hg["e_gamma8_eV"]) - (-0.570)) < 1e-3

    # Exact zincblende Td rotation around [111] permutes the <100> axes.
    rot = _bulk_threefold_rotation()
    np.testing.assert_allclose(np.linalg.matrix_power(rot, 3), -np.eye(40), rtol=0., atol=1.e-14)
    tr = np.kron(np.eye(20), np.array([[0., -1.], [1., 0.]]))
    for cat in ("Hg", "Cd"):
        axes = [bulk_primitive_hamiltonian(HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, cat, k)
                for k in 0.2 * np.eye(3)]
        for i, h in enumerate(axes):
            assert np.max(np.abs(rot @ h @ rot.conj().T - axes[(i+1) % 3])) < 1.e-14
        ev_x, ev_y, ev_z = map(_bulk_rayleigh_values, axes)
        assert float(np.max(np.abs(ev_x - ev_y) / np.maximum(1.0, np.abs(ev_x)))) < 1e-14
        assert float(np.max(np.abs(ev_x - ev_z) / np.maximum(1.0, np.abs(ev_x)))) < 1e-14

        # Time-reversal E(k) == E(-k) at generic low-symmetry k
        k_gen = (0.17, 0.29, 0.41)
        h_p = bulk_primitive_hamiltonian(HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, cat, k_gen)
        h_m = bulk_primitive_hamiltonian(HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, cat, tuple(-x for x in k_gen))
        assert np.max(np.abs(tr @ h_p.conj() @ tr.T - h_m)) < 1.e-14
        ev_p, ev_m = map(_bulk_rayleigh_values, (h_p, h_m))
        assert float(np.max(np.abs(ev_p - ev_m) / np.maximum(1.0, np.abs(ev_p)))) < 1e-14

    # Supercell n=1 bulk sp3d5s*+SOC (8 atoms, 160-dim): Hermiticity & Kramers at TRIM points
    m_bulk = AtomisticSKModel.from_morphology("bulk", n=1, params=HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, bulk_cation="Hg")
    assert m_bulk.dimension == 160
    U_tr_160 = np.kron(np.eye(80, dtype=np.complex128), np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.complex128))
    for k_trim in [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.5, 0.5)]:
        H = m_bulk.hamiltonian(k_trim, sparse=False)
        assert float(np.max(np.abs(H - H.conj().T))) < 1e-14
        assert float(np.max(np.abs(U_tr_160 @ H.conj() @ U_tr_160.conj().T - H))) < 1e-14
        ev = np.linalg.eigvalsh(H)
        norm_H = float(np.max(np.abs(ev)))
        assert float(np.max(np.abs(ev[1::2] - ev[0::2]))) / norm_H < 1e-14

    # Harrison bond-length scaling alters bulk gap smoothly under hydrostatic compression
    d_unstrained = bulk_gamma_diagnostics(HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, "Cd", a_A=6.4810, use_harrison_scaling=True)
    d_compressed = bulk_gamma_diagnostics(HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, "Cd", a_A=6.3500, use_harrison_scaling=True)
    assert abs(d_compressed["eg_eV"] - d_unstrained["eg_eV"]) > 0.01


@pytest.mark.loop1
def test_strict_none_not_equal_zero_provenance() -> None:
    """Missing (None) onsite, SOC, SK, or Harrison parameters must raise ValueError."""
    raw = HALASZ_BALENTS_2012_SP3S_STAR.to_dict()
    bad_onsite = deepcopy(raw)
    bad_onsite["onsite"]["Te"]["s"] = None
    with pytest.raises(ValueError, match="None"):
        ZincblendeSKParams.from_dict(bad_onsite)

    bad_soc = deepcopy(raw)
    bad_soc["soc"]["Hg"]["p"] = None
    with pytest.raises(ValueError, match="None"):
        ZincblendeSKParams.from_dict(bad_soc)

    bad_sk = deepcopy(raw)
    bad_sk["sk"]["Hg"]["s_s_sigma"] = None
    with pytest.raises(ValueError, match="None"):
        ZincblendeSKParams.from_dict(bad_sk)

    no_eta = deepcopy(raw)
    no_eta["harrison_eta"] = None
    params_no_eta = ZincblendeSKParams.from_dict(no_eta)
    with pytest.raises(ValueError, match="harrison_eta"):
        params_no_eta.evaluate_radial_sk("Te", "Hg", "s_s_sigma", 2.8, use_harrison_scaling=True)


# ===========================================================================
# 7. QD morphologies + spawn-safe parallel k-path solver
# ===========================================================================

@pytest.mark.loop2
@pytest.mark.parametrize("morph", ["spherical_qd", "tetrahedral_qd", "bulk"])
def test_qd_and_bulk_morphologies(morph: str) -> None:
    """Verify spherical_qd, tetrahedral_qd, and bulk supercells build Hermitian models."""
    m = AtomisticSKModel.from_morphology(morph, n=3, params=HALASZ_BALENTS_2012_SP3S_STAR)
    H = m.hamiltonian((0.1, 0.2, 0.3), sparse=True)
    assert _sparse_max_abs_diff(H, H.getH()) < 1e-14
    if morph != "bulk":
        counts = m.geometry.report["species_counts"]
        assert counts.get("Hg", 0) > 0 and counts.get("Cd", 0) > 0


@pytest.mark.loop2
def test_spawn_safe_parallel_k_path() -> None:
    """Spawn-safe parallel solve_atomistic_k_path matches sequential solve_atomistic_vca_k."""
    model = AtomisticSKModel.from_morphology("200_cage", n=3, params=HALASZ_BALENTS_2012_SP3S_STAR)
    k_pts = [(0.0, 0.0, 0.0), (0.25, 0.0, 0.0), (0.5, 0.0, 0.0)]

    seq = solve_atomistic_k_path(model, k_pts, method="shift_invert", workers=1, num_bands=8, tol=1e-9, gmres_tol=1e-9)
    par = solve_atomistic_k_path(model, k_pts, method="shift_invert", workers=2, num_bands=8, tol=1e-9, gmres_tol=1e-9)

    assert len(par) == len(seq) == 3
    for r_s, r_p in zip(seq, par):
        assert float(np.max(np.abs(r_s.energies - r_p.energies))) < 1e-9
        assert r_p.max_residual_eV < 1e-8
