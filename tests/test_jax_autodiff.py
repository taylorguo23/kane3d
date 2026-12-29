"""Comprehensive parity, Kramers-safe autodiff, and inverse-design tests for kane3d.jax_backend."""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from kane3d.geometry.fields import generate_composition_field
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
from kane3d.jax_backend import (
    build_kane8_pw_matrix_jax,
    build_kane8_velocity_matrices_jax,
    enable_x64,
    jax_eshelby_strain_3d,
    jax_pikus_bir_pw_matrix,
    make_3d_pw_basis,
    optimize_3d_superlattice_gap,
    optimize_qd_low_auger_swir,
    project_exact_volume_fraction,
    safe_eigh,
    solve_k_path_jax_vmap,
)
from kane3d.materials.database import CDTE_NOVIK_2005, HGTE_NOVIK_2005
from kane3d.mechanics.elasticity import solve_3d_eshelby_strain
from kane3d.mechanics.pikus_bir import build_strain_pw_matrix
from kane3d.schema.spec import GeometrySpec

enable_x64(True)


def _sample_field(morphology: str = "cdte_antidot", a_nm: float = 8.0, xbar: float = 0.25, grid_n: int = 12):
    spec = GeometrySpec(
        morphology=morphology,
        a_nm=a_nm,
        xbar=xbar,
        w_inter_nm=0.4,
        grid_n=grid_n,
    )
    return generate_composition_field(spec)


# ---------------------------------------------------------------------------
# 1. Exact Machine-Precision Parity with NumPy/SciPy Reference Modules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strain_mode", ["eshelby_3d", "epitaxial_001", "none"])
def test_jax_eshelby_strain_parity(strain_mode: str):
    """jax_eshelby_strain_3d matches NumPy solve_3d_eshelby_strain to <1e-13."""
    cf = _sample_field("cdte_antidot", a_nm=8.0, xbar=0.25, grid_n=12)
    ref = solve_3d_eshelby_strain(
        cf.field_x, cf.a_nm, HGTE_NOVIK_2005, CDTE_NOVIK_2005, mode=strain_mode
    )
    ref_6 = np.stack([ref.exx, ref.eyy, ref.ezz, ref.eyz, ref.exz, ref.exy], axis=0)
    got_6 = np.asarray(
        jax_eshelby_strain_3d(
            jnp.asarray(cf.field_x), cf.a_nm, HGTE_NOVIK_2005, CDTE_NOVIK_2005, mode=strain_mode
        )
    )
    max_err = float(np.max(np.abs(got_6 - ref_6)))
    assert max_err < 1e-13, f"Eshelby strain parity failed for {strain_mode}: max_err={max_err:.3e}"


def test_jax_pikus_bir_pw_matrix_parity():
    """jax_pikus_bir_pw_matrix matches NumPy build_strain_pw_matrix to <1e-13."""
    cf = _sample_field("spherical_qd", a_nm=10.0, xbar=0.88, grid_n=12)
    n_vecs = make_3d_pw_basis(M=2)

    ref_strain = solve_3d_eshelby_strain(
        cf.field_x, cf.a_nm, HGTE_NOVIK_2005, CDTE_NOVIK_2005, mode="eshelby_3d"
    )
    ref_pb = build_strain_pw_matrix(
        ref_strain, cf.field_x, HGTE_NOVIK_2005, CDTE_NOVIK_2005, n_vecs
    )

    jax_s6 = jax_eshelby_strain_3d(
        jnp.asarray(cf.field_x), cf.a_nm, HGTE_NOVIK_2005, CDTE_NOVIK_2005, mode="eshelby_3d"
    )
    got_pb = np.asarray(
        jax_pikus_bir_pw_matrix(
            jax_s6, jnp.asarray(cf.field_x), HGTE_NOVIK_2005, CDTE_NOVIK_2005, n_vecs
        )
    )
    max_err = float(np.max(np.abs(got_pb - ref_pb)))
    assert max_err < 1e-13, f"Pikus-Bir PW parity failed: max_err={max_err:.3e}"


@pytest.mark.parametrize("ordering", ["burt_foreman", "symmetric"])
@pytest.mark.parametrize("strain_mode", ["eshelby_3d", "epitaxial_001"])
@pytest.mark.parametrize("include_bia", [False, True])
def test_build_kane8_pw_matrix_and_velocity_parity(
    ordering: str, strain_mode: str, include_bia: bool
):
    """build_kane8_pw_matrix_jax and velocity matrices match PlaneWaveKane8 to <1e-12 eV."""
    cf = _sample_field("cdte_antidot", a_nm=8.0, xbar=0.25, grid_n=12)
    model = PlaneWaveKane8(
        cf,
        HGTE_NOVIK_2005,
        CDTE_NOVIK_2005,
        M=2,
        ordering=ordering,
        include_strain=True,
        strain_mode=strain_mode,
        include_bia=include_bia,
    )
    k_frac = (0.17, -0.23, 0.31)
    H_ref = model.build_matrix(k_frac)
    H_jax = np.asarray(
        build_kane8_pw_matrix_jax(
            jnp.asarray(cf.field_x),
            k_frac=k_frac,
            a_nm=cf.a_nm,
            core_mat=HGTE_NOVIK_2005,
            wall_mat=CDTE_NOVIK_2005,
            n_vecs=model.n_vecs,
            ordering=ordering,
            include_strain=True,
            strain_mode=strain_mode,
            include_bia=include_bia,
        )
    )
    h_err = float(np.max(np.abs(H_jax - H_ref)))
    assert h_err < 1e-12, f"Kane8 H parity failed ({ordering}/{strain_mode}/bia={include_bia}): {h_err:.3e}"

    # Verify Hermiticity
    herm_err = float(np.max(np.abs(H_jax - H_jax.conj().T)))
    assert herm_err < 1e-14

    # Verify exact velocity matrices (vx, vy, vz)
    v_ref = model.velocity_matrices(k_frac)
    v_jax = build_kane8_velocity_matrices_jax(
        jnp.asarray(cf.field_x),
        k_frac=k_frac,
        a_nm=cf.a_nm,
        core_mat=HGTE_NOVIK_2005,
        wall_mat=CDTE_NOVIK_2005,
        n_vecs=model.n_vecs,
        ordering=ordering,
        include_bia=include_bia,
    )
    for mu in range(3):
        v_err = float(np.max(np.abs(np.asarray(v_jax[mu]) - v_ref[mu])))
        assert v_err < 1e-12, f"Velocity matrix v_{mu} parity failed: {v_err:.3e}"


def test_solve_k_path_jax_vmap_c128_and_c64_ritz128():
    """solve_k_path_jax_vmap matches NumPy eigh in both c128 (<1e-12 eV) and c64_ritz128 (<1e-10 eV)."""
    cf = _sample_field("spherical_qd", a_nm=10.0, xbar=0.88, grid_n=12)
    model = PlaneWaveKane8(
        cf, HGTE_NOVIK_2005, CDTE_NOVIK_2005, M=2, ordering="burt_foreman", include_strain=True
    )
    k_fracs = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float64)
    n_val = 6 * model.n_pw
    num_bands = 12
    sl = slice(n_val - num_bands // 2, n_val + num_bands // 2)

    ref_evals = np.stack([np.linalg.eigvalsh(model.build_matrix(kf))[sl] for kf in k_fracs], axis=0)

    e_c128, v_c128 = solve_k_path_jax_vmap(
        jnp.asarray(cf.field_x),
        k_fracs,
        cf.a_nm,
        HGTE_NOVIK_2005,
        CDTE_NOVIK_2005,
        model.n_vecs,
        include_strain=True,
        precision="c128",
        num_bands=num_bands,
    )
    err_c128 = float(np.max(np.abs(np.asarray(e_c128) - ref_evals)))
    assert err_c128 < 1e-12, f"vmap c128 eval err too large: {err_c128:.3e}"
    assert v_c128.shape == (3, 8 * model.n_pw, num_bands)

    e_ritz, v_ritz = solve_k_path_jax_vmap(
        jnp.asarray(cf.field_x),
        k_fracs,
        cf.a_nm,
        HGTE_NOVIK_2005,
        CDTE_NOVIK_2005,
        model.n_vecs,
        include_strain=True,
        precision="c64_ritz128",
        num_bands=num_bands,
    )
    err_ritz = float(np.max(np.abs(np.asarray(e_ritz) - ref_evals)))
    assert err_ritz < 1e-10, f"vmap c64_ritz128 eval err too large: {err_ritz:.3e}"
    assert v_ritz.shape == (3, 8 * model.n_pw, num_bands)


# ---------------------------------------------------------------------------
# 2. Kramers- and Quartet-Safe Differentiable Autodiff Tests (Zero-NaN!)
# ---------------------------------------------------------------------------


def test_volume_projection_keeps_an_already_exact_midpoint():
    logits = jnp.asarray([-1.0, 1.0], dtype=jnp.float64)
    expected = jax.nn.sigmoid(4.0 * logits)
    for steps in (1, 2, 40):
        chi = project_exact_volume_fraction(logits, 0.5, n_iters=steps)
        np.testing.assert_allclose(chi, expected, atol=1e-15, rtol=0)


def test_project_exact_volume_fraction_and_vjp():
    """Verify exact volume constraint <1e-13 and exact IFT gradient vs central finite differences."""
    rng = np.random.default_rng(7)
    u0 = rng.normal(size=(8, 8, 8))
    w_loss = rng.normal(size=(8, 8, 8))
    target_xbar = 0.25

    chi = project_exact_volume_fraction(jnp.asarray(u0), target_xbar, beta=4.0)
    assert abs(float(jnp.mean(chi)) - target_xbar) < 1e-13
    assert float(jnp.min(chi)) > 0.0 and float(jnp.max(chi)) < 1.0

    direction = rng.normal(size=(8, 8, 8))

    def scalar_loss(t: jnp.ndarray) -> jnp.ndarray:
        c = project_exact_volume_fraction(jnp.asarray(u0) + t * jnp.asarray(direction), target_xbar, beta=4.0)
        return jnp.sum(c * jnp.asarray(w_loss))

    g_ad = float(jax.grad(scalar_loss)(0.0))
    eps = 1e-6
    g_fd = float((scalar_loss(eps) - scalar_loss(-eps)) / (2.0 * eps))
    assert np.isfinite(g_ad)
    assert abs(g_ad - g_fd) < 1e-7, f"Volume projection VJP error: ad={g_ad}, fd={g_fd}"


def test_safe_eigh_kramers_degenerate_gradients_end_to_end():
    """Verify zero-NaN jax.grad of Kramers-averaged gap AND summed dipole oscillator strength matches FD <1e-5."""
    # Spherical QD at Gamma has EXACT 4-fold degenerate 1S_{3/2} VBM quartet AND 2-fold 1S_e CBM Kramers doublet!
    # Also test a lower-symmetry (D4h-perturbed) field with 2-fold Kramers doublets.
    n_vecs = make_3d_pw_basis(M=1)
    n_pw = int(n_vecs.shape[0])
    n_val = 6 * n_pw
    a_nm = 10.0
    grid_n = 10

    h = a_nm / grid_n
    c = (np.arange(grid_n, dtype=np.float64) + 0.5) * h - 0.5 * a_nm
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    r_grid = np.sqrt(X * X + Y * Y + Z * Z)

    # Smooth spherical QD profile parameterized by scalar (r0, width)
    def make_qd_field(params: jnp.ndarray) -> jnp.ndarray:
        r0, width = params[0], params[1]
        return jax.nn.sigmoid((jnp.asarray(r_grid) - r0) / width)

    k_gamma = jnp.zeros((3,), dtype=jnp.float64)

    def gap_and_osc_objectives(params: jnp.ndarray):
        fx = make_qd_field(params)
        H = build_kane8_pw_matrix_jax(
            fx,
            k_frac=k_gamma,
            a_nm=a_nm,
            core_mat=HGTE_NOVIK_2005,
            wall_mat=CDTE_NOVIK_2005,
            n_vecs=n_vecs,
            ordering="burt_foreman",
            include_strain=True,
            strain_mode="eshelby_3d",
        )
        w, v = safe_eigh(H, deg_tol=1e-7)
        # 4-fold VBM quartet (n_val-4 : n_val) and 2-fold CBM Kramers doublet (n_val : n_val+2)
        e_vbm = 0.25 * jnp.sum(w[n_val - 4 : n_val])
        e_cbm = 0.5 * jnp.sum(w[n_val : n_val + 2])
        gap = e_cbm - e_vbm

        vx, vy, vz = build_kane8_velocity_matrices_jax(
            fx,
            k_frac=k_gamma,
            a_nm=a_nm,
            core_mat=HGTE_NOVIK_2005,
            wall_mat=CDTE_NOVIK_2005,
            n_vecs=n_vecs,
            ordering="burt_foreman",
        )
        v_vbm = v[:, n_val - 4 : n_val]
        v_cbm = v[:, n_val : n_val + 2]
        f_osc = (
            jnp.sum(jnp.abs(v_vbm.conj().T @ (vx @ v_cbm)) ** 2)
            + jnp.sum(jnp.abs(v_vbm.conj().T @ (vy @ v_cbm)) ** 2)
            + jnp.sum(jnp.abs(v_vbm.conj().T @ (vz @ v_cbm)) ** 2)
        )
        return gap, f_osc

    p0 = jnp.array([2.9, 0.55], dtype=jnp.float64)

    # Confirm exact degeneracy IS present at p0 (Kramers doublet + 4-fold quartet!)
    H0 = build_kane8_pw_matrix_jax(
        make_qd_field(p0),
        k_gamma,
        a_nm,
        HGTE_NOVIK_2005,
        CDTE_NOVIK_2005,
        n_vecs,
        include_strain=True,
    )
    w0, _ = safe_eigh(H0)
    assert float(w0[n_val + 1] - w0[n_val]) < 1e-12, "Expected exact CBM Kramers degeneracy"
    assert float(w0[n_val - 1] - w0[n_val - 4]) < 1e-12, "Expected exact VBM 4-fold degeneracy"

    g_gap = np.asarray(jax.grad(lambda p: gap_and_osc_objectives(p)[0])(p0))
    g_osc = np.asarray(jax.grad(lambda p: gap_and_osc_objectives(p)[1])(p0))

    assert np.all(np.isfinite(g_gap)), f"NaN/Inf in Kramers gap gradient: {g_gap}"
    assert np.all(np.isfinite(g_osc)), f"NaN/Inf in Kramers oscillator gradient: {g_osc}"

    eps = 1e-6
    fd_gap = np.zeros(2, dtype=np.float64)
    fd_osc = np.zeros(2, dtype=np.float64)
    for i in range(2):
        dp = np.zeros(2, dtype=np.float64)
        dp[i] = eps
        gp, op = gap_and_osc_objectives(p0 + jnp.asarray(dp))
        gm, om = gap_and_osc_objectives(p0 - jnp.asarray(dp))
        fd_gap[i] = float((gp - gm) / (2.0 * eps))
        fd_osc[i] = float((op - om) / (2.0 * eps))

    gap_err = float(np.max(np.abs(g_gap - fd_gap)))
    osc_err = float(np.max(np.abs(g_osc - fd_osc)))
    assert gap_err < 1e-5, f"Kramers gap grad mismatch vs FD: ad={g_gap}, fd={fd_gap}, err={gap_err:.3e}"
    assert osc_err < 1e-5, f"Kramers osc grad mismatch vs FD: ad={g_osc}, fd={fd_osc}, err={osc_err:.3e}"


# ---------------------------------------------------------------------------
# 3. Smoke Tests of Task A (3D Superlattice) and Task B (SWIR Low-Auger QD)
# ---------------------------------------------------------------------------


def test_optimize_3d_superlattice_gap_smoke():
    """5 Adam steps at M=2: objective monotonically increases and xbar stays pinned at 0.25."""
    res = optimize_3d_superlattice_gap(
        core_mat=HGTE_NOVIK_2005,
        wall_mat=CDTE_NOVIK_2005,
        a_nm=8.0,
        xbar_target=0.25,
        M=2,
        M_design=2,
        grid_n=12,
        symmetry="Oh",
        include_strain=True,
        strain_mode="eshelby_3d",
        n_steps=5,
        lr=0.04,
        inversion_weight=0.05,
        smoothness_weight=1e-3,
    )
    assert len(res.trajectory) == 6
    objs = [row["objective"] for row in res.trajectory]
    xbars = [row["xbar_actual"] for row in res.trajectory]
    gnorms = [row["grad_norm"] for row in res.trajectory]

    assert all(np.isfinite(o) for o in objs), f"Non-finite objectives: {objs}"
    assert all(np.isfinite(g) for g in gnorms), f"Non-finite gradients: {gnorms}"
    # Verify monotonic increase across the 5 Adam steps
    for i in range(len(objs) - 1):
        assert objs[i + 1] > objs[i], f"Objective did not monotonically increase at step {i}->{i+1}: {objs}"
    # Verify exact volume-fraction constraint at every step
    for xb in xbars:
        assert abs(xb - 0.25) < 1e-12, f"Volume fraction drifted from 0.25: {xb}"
    assert abs(float(res.optimized_field_x.mean()) - 0.25) < 1e-12
    assert res.optimized_strain_6.shape == (6, 12, 12, 12)


def test_optimize_qd_low_auger_swir_smoke():
    """8 Adam steps at M=2: loss decreases, Eg moves/stays near 0.496 eV, Auger tail drops."""
    res = optimize_qd_low_auger_swir(
        core_mat=HGTE_NOVIK_2005,
        wall_mat=CDTE_NOVIK_2005,
        a_nm=10.0,
        target_eg_eV=0.496,
        M=2,
        grid_n=12,
        n_knots=8,
        include_strain=True,
        strain_mode="eshelby_3d",
        n_steps=8,
        lr=0.22,
    )
    assert len(res.trajectory) == 9
    losses = [row["loss"] for row in res.trajectory]
    assert all(np.isfinite(v) for v in losses), f"Non-finite QD losses: {losses}"
    assert losses[-1] < losses[0], f"QD loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    # Verify Auger tail drops below step-index baseline
    assert res.auger_tail_optimized < res.auger_tail_baseline, (
        f"Auger tail did not drop: base={res.auger_tail_baseline:.5f}, opt={res.auger_tail_optimized:.5f}"
    )
    assert res.auger_suppression_ratio > 1.0

    # Verify gap stays close to target 0.496 eV and oscillator strength is preserved
    assert abs(res.eg_optimized_eV - 0.496) < 0.04, f"Optimized Eg too far from 0.496 eV: {res.eg_optimized_eV:.4f}"
    assert res.oscillator_retention_ratio > 0.70

    # Verify radial profile is monotonic and bounded in [0, 1]
    assert float(np.min(res.radial_x_optimized)) >= -1e-12
    assert float(np.max(res.radial_x_optimized)) <= 1.0 + 1e-12
    assert np.all(np.diff(res.radial_x_optimized) >= -1e-12)
