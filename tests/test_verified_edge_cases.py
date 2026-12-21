"""Checkpoint C2-verified edge-case regression pytest suite (Wave S1_S3).

Curated and sandbox-verified from StepFun ``step-5`` Best-of-8 generation +
Wave S1_S3 audit invariants covering predicates ``P2``, ``P3``, ``P4``, ``P5``,
``P7``, and ``P9`` on CPU (zero CuPy requirement; runs in < 10 s total).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kane3d.gpu_tb.block_sparse_stencil import (
    BlockSparseZincblendeStencil,
    build_analytic_radial_strain_q,
    eshelby_spherical_core_shell_strain,
)
from kane3d.gpu_tb.kpm_and_chefsi import (
    compute_kpm_multiregion_ldos,
    estimate_core_ldos_gap,
    estimate_dos_gap,
)
from kane3d.gpu_tb.kubo_hutchpp import compute_kubo_hutchpp_optical
from kane3d.gpu_tb.kubo_optical_gpu import (
    compute_kubo_optical_conductivity,
    exact_kubo_optical_conductivity_dense,
    recommended_kubo_params,
)
from kane3d.gpu_tb.qd_geometries import (
    build_2d_qdsl_mask,
    build_perovskite_superlattice_mask,
    build_single_qd_mask,
)
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
from kane3d.gpu_tb.stencil_perovskite_cuda import MatrixFreePerovskiteStencil
from kane3d.hamiltonians.materials_library import (
    HGTE_HALASZ_2012_SP3S_STAR,
    make_zb_heterostructure,
)
from kane3d.io.transport_export import (
    VerificationError,
    export_cqd_transport_bundle,
    extract_supercrystal_subarray_for_bundle,
    verify_cqd_transport_bundle,
)
from kane3d.multiscale.qtt_hybrid import HybridQTTSparsePotential


# ---------------------------------------------------------------------------
# P2: 2-Anion Zincblende Dense & Block-Sparse Stencil Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_size", (1, 2))
def test_p2_two_anion_cdse_zns_dense_vs_blocksparse_non_gamma_parity(
    block_size: int,
) -> None:
    """2-anion CdSe/ZnS dense vs BlockSparse parity across block_size=1,2 at non-Gamma k."""
    het = make_zb_heterostructure("CdSe", "ZnS", vbo_eV=-0.75)
    mask = build_single_qd_mask(
        n=2,
        core_diameter_nm=0.8,
        shell_thickness_nm=0.25,
        a_ref_A=float(het.a0_A["Cd"]),
    )
    k_pt = (0.11, -0.17, 0.23)
    st = MatrixFreeZincblendeStencil.from_qd_mask(mask, params=het, k_frac=k_pt, spin=False)
    bs = BlockSparseZincblendeStencil.from_qd_mask(
        mask, params=het, block_size=block_size, k_frac=k_pt, spin=False
    )

    rng = np.random.default_rng(2026 + block_size)
    x = rng.normal(size=st.dimension) + 1j * rng.normal(size=st.dimension)
    y = rng.normal(size=st.dimension) + 1j * rng.normal(size=st.dimension)
    st.zero_vacuum_inplace(x)
    st.zero_vacuum_inplace(y)

    hx = st.matvec_cpu(x)
    hy = st.matvec_cpu(y)
    assert abs(np.vdot(x, hy) - np.vdot(hx, y)) / max(1.0, abs(np.vdot(x, hy))) < 1e-13

    xb = bs.pack_dense_vector(x)
    hxb = bs.matvec_cpu(xb)
    assert np.linalg.norm(hxb - bs.pack_dense_vector(hx)) / np.linalg.norm(hxb) < 1e-13

    vx = st.velocity_matvec_cpu(x, axis=1)
    vxb = bs.velocity_matvec_cpu(xb, axis=1)
    assert np.linalg.norm(vxb - bs.pack_dense_vector(vx)) / np.linalg.norm(vxb) < 1e-13


def test_p2_two_anion_znse_zns_dirty_vacuum_and_fused_chebyshev() -> None:
    """Common-cation 2-anion ZnSe/ZnS ignores dirty vacuum inputs and matches fused Chebyshev scalars."""
    het = make_zb_heterostructure("ZnSe", "ZnS", vbo_eV=-0.60)
    mask = build_single_qd_mask(
        n=2,
        core_diameter_nm=0.8,
        shell_thickness_nm=0.25,
        a_ref_A=float(het.a0_A["Zn"]),
    )
    bs = BlockSparseZincblendeStencil.from_qd_mask(
        mask, params=het, block_size=2, k_frac=(0.07, 0.19, -0.13), spin=False
    )

    rng = np.random.default_rng(2102)
    x_dirty = rng.normal(size=bs.dimension) + 1j * rng.normal(size=bs.dimension)
    x_clean = x_dirty.copy()
    bs.zero_vacuum_inplace(x_clean)

    y_dirty = bs.matvec_cpu(x_dirty)
    y_clean = bs.matvec_cpu(x_clean)
    assert np.linalg.norm(y_dirty - y_clean) < 1e-13

    v_old = rng.normal(size=bs.dimension) + 1j * rng.normal(size=bs.dimension)
    bs.zero_vacuum_inplace(v_old)
    e_lo, e_hi = bs.estimate_spectral_bounds(margin=0.1)
    a_sc = 0.5 * (e_hi - e_lo)
    b_sh = 0.5 * (e_hi + e_lo)
    vo_out = v_old.copy()
    n2_out, dot_out = bs.chebyshev_step_fused_cpu(x_clean, vo_out, a_sc, b_sh)
    assert abs(n2_out - float(np.vdot(x_clean, x_clean).real)) < 1e-12
    assert abs(dot_out - float(np.vdot(vo_out, x_clean).real)) < 1e-12


# ---------------------------------------------------------------------------
# P3: Kubo Recommended Params, Convergence Upgrade & Lorentzian Dense Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("a_scale", (10.92, 22.16, 26.93))
@pytest.mark.parametrize("T_K", (4.0, 300.0, 1000.0))
@pytest.mark.parametrize("lineshape", ("gaussian", "lorentzian"))
def test_p3_kubo_params_s2_window_decay_converged(
    a_scale: float, T_K: float, lineshape: str
) -> None:
    rec = recommended_kubo_params(
        a_scale=a_scale,
        eta_eV=0.04,
        T_K=T_K,
        window_decay_tol=1e-3,
        max_sigma_f_eV=0.030,
        omega_max_eV=2.0,
        lineshape=lineshape,
    )

    assert rec["lineshape"] == lineshape
    assert np.isfinite(rec["window_at_tmax"])
    assert 0.0 < rec["window_at_tmax"] <= rec["window_decay_tol"]
    assert rec["t_max_eV_inv"] >= rec["t_max_required_eV_inv"]


@pytest.mark.parametrize("a_scale", (10.92, 22.16, 26.93))
@pytest.mark.parametrize("lineshape", ("gaussian", "lorentzian"))
def test_p3_kubo_params_s2_effective_temperature_at_300K(
    a_scale: float, lineshape: str
) -> None:
    rec = recommended_kubo_params(
        a_scale=a_scale,
        eta_eV=0.04,
        T_K=300.0,
        window_decay_tol=1e-3,
        max_sigma_f_eV=0.030,
        omega_max_eV=2.0,
        lineshape=lineshape,
    )

    assert np.isfinite(rec["t_eff_K"])
    assert rec["t_eff_K"] <= 350.0
    assert rec["fermi_degree"] >= 128
    assert rec["fermi_broadening_eV"] > 0.0


@pytest.mark.parametrize(
    ("overrides", "match"),
    (
        ({"a_scale": 0.0}, "a_scale"),
        ({"a_scale": -1.0}, "a_scale"),
        ({"eta_eV": 0.0}, "eta_eV"),
        ({"eta_eV": -0.04}, "eta_eV"),
        ({"window_decay_tol": 1.0}, "window_decay_tol"),
        ({"window_decay_tol": 1.1}, "window_decay_tol"),
        ({"lineshape": "voigt"}, "Unknown lineshape"),
    ),
)
def test_p3_kubo_params_s2_invalid_parameters_raise(overrides, match) -> None:
    params = {
        "a_scale": 26.93,
        "eta_eV": 0.04,
        "T_K": 300.0,
        "window_decay_tol": 1e-3,
        "max_sigma_f_eV": 0.030,
        "omega_max_eV": 2.0,
        "lineshape": "gaussian",
    }
    params.update(overrides)

    with pytest.raises(ValueError, match=match):
        recommended_kubo_params(**params)


def test_p3_kubo_enforce_convergence_upgrade_and_lorentzian_dense_parity() -> None:
    """Under-resolved Kubo inputs auto-upgrade under enforce_window_convergence and match dense ref."""
    st = MatrixFreeZincblendeStencil(
        repeat=1,
        cation_bits=np.zeros(1, dtype=np.uint8),
        params=HGTE_HALASZ_2012_SP3S_STAR,
        spin=False,
    )
    w_grid = np.linspace(1.5, 4.5, 12)
    res = compute_kubo_optical_conductivity(
        st,
        axis="x",
        fermi_eV=0.0,
        temperature_K=300.0,
        omega_eV=w_grid,
        broadening_eV=0.25,
        n_time_steps=12,
        fermi_degree=64,
        lineshape="lorentzian",
        backend="cpu",
        dtype="c128",
        exact_full_trace=True,
        enforce_window_convergence=True,
        window_decay_tol=1e-3,
    )
    assert res.n_time_steps > 12
    assert res.fermi_degree > 64
    assert res.window_at_tmax <= 1e-3
    assert res.t_eff_K <= 350.0
    assert res.positivity_gate_passed is True

    eye = np.eye(st.dimension, dtype=np.complex128)
    H_dense = np.column_stack([st.matvec_cpu(eye[:, j]) for j in range(st.dimension)])
    M_dense = np.column_stack([st.velocity_matvec_cpu(eye[:, j], axis=0) for j in range(st.dimension)])
    ref = exact_kubo_optical_conductivity_dense(
        H_dense,
        M_dense,
        omega_eV=w_grid,
        fermi_eV=0.0,
        temperature_K=300.0,
        broadening_eV=0.25,
        cell_volume_A3=res.cell_volume_A3,
        refractive_index=3.5,
        lineshape="lorentzian",
    )
    sig_ref = ref.sigma_re_S_m
    rel_l2 = float(
        np.linalg.norm(res.sigma_re_S_m - sig_ref) / max(1e-30, np.linalg.norm(sig_ref))
    )
    assert rel_l2 < 0.02


# ---------------------------------------------------------------------------
# P4: Core-LDOS Deconvolution & Multi-Region KPM Edge Cases
# ---------------------------------------------------------------------------


def _p4_s5_broadened_spectrum():
    a_scale = 1.0
    n_moments = 64
    vbm, cbm = -0.25, 0.25

    e = np.linspace(-1.0, 1.0, 4097, dtype=np.float64)
    sigma_j0 = (np.pi * a_scale / n_moments) * n_moments / (n_moments + 1.0)
    sigma_j_v = sigma_j0 * np.sqrt(1.0 - (vbm / a_scale) ** 2)
    sigma_j_c = sigma_j0 * np.sqrt(1.0 - (cbm / a_scale) ** 2)

    dx = e[1] - e[0]

    def _conv(arr: np.ndarray, sig: float) -> np.ndarray:
        radius = int(np.ceil(6.0 * sig / dx))
        offsets = np.arange(-radius, radius + 1, dtype=np.float64) * dx
        kern = np.exp(-0.5 * (offsets / sig) ** 2)
        kern /= kern.sum()
        return np.convolve(arr, kern, mode="same")

    val_ideal = np.where(e <= vbm, 1.0, 0.0)
    sigma_peak = 0.002
    cond_ideal = (
        0.04
        / (np.sqrt(2.0 * np.pi) * sigma_peak)
        * np.exp(-0.5 * ((e - cbm) / sigma_peak) ** 2)
    )
    dos = np.maximum(_conv(val_ideal, sigma_j_v) + _conv(cond_ideal, sigma_j_c), 0.0)
    dos /= np.trapezoid(dos, e)
    return e, dos, vbm, cbm, a_scale, n_moments


def test_p4_core_ldos_s5_reversed_grid_and_raw_mode() -> None:
    e, dos, _, _, a_scale, n_moments = _p4_s5_broadened_spectrum()

    gap_up, edges_up, diag_up = estimate_core_ldos_gap(
        e, dos, a_scale, n_moments=n_moments, gap_center_eV=0.0, deconvolve_kpm=True, return_diagnostics=True
    )
    gap_down, edges_down, diag_down = estimate_core_ldos_gap(
        e[::-1], dos[::-1], a_scale, n_moments=n_moments, gap_center_eV=0.0, deconvolve_kpm=True, return_diagnostics=True
    )

    assert diag_up["is_true_gap"] is True
    assert diag_down["is_true_gap"] is True
    assert gap_down == pytest.approx(gap_up, abs=1e-14)
    assert edges_down == pytest.approx(edges_up, abs=1e-14)

    raw_gap, raw_edges, raw_diag = estimate_core_ldos_gap(
        e, dos, a_scale, n_moments=n_moments, gap_center_eV=0.0, deconvolve_kpm=False, return_diagnostics=True
    )
    assert raw_diag["valence_mode"] == "raw"
    assert raw_diag["conduction_mode"] == "raw"
    assert raw_diag["deconvolved"] is False
    assert raw_edges == pytest.approx(raw_diag["raw_edges_eV"], abs=1e-14)
    assert raw_gap == pytest.approx(raw_edges[1] - raw_edges[0], abs=1e-14)


def test_p4_core_ldos_s5_isolated_peak_and_step_deconvolution() -> None:
    e, dos, vbm, cbm, a_scale, n_moments = _p4_s5_broadened_spectrum()

    gap, edges, diag = estimate_core_ldos_gap(
        e, dos, a_scale, n_moments=n_moments, gap_center_eV=0.0, deconvolve_kpm=True, return_diagnostics=True
    )

    assert diag["is_true_gap"] is True
    assert diag["deconvolved"] is True
    assert diag["valence_mode"] != "raw"
    assert diag["conduction_mode"] != "raw"
    assert edges[0] == pytest.approx(vbm, abs=6e-3)
    assert edges[1] == pytest.approx(cbm, abs=6e-3)
    assert gap == pytest.approx(cbm - vbm, abs=1.2e-2)
    assert gap > diag["raw_gap_eV"]


def test_p4_core_ldos_s5_gapless_finite_dos_at_center() -> None:
    e = np.linspace(-1.0, 1.0, 257, dtype=np.float64)
    dos = np.full_like(e, 0.5)

    gap, edges, diag = estimate_core_ldos_gap(
        e, dos, 1.0, n_moments=64, gap_center_eV=0.0, return_diagnostics=True
    )
    assert gap == 0.0
    assert edges == (0.0, 0.0)
    assert diag["is_true_gap"] is False
    assert diag["valence_mode"] is None
    assert diag["conduction_mode"] is None


def test_p4_estimate_dos_gap_zero_and_multiregion_partition_counts() -> None:
    """All-zero DOS fails closed cleanly, and multi-region KPM LDOS preserves active-atom partition counts."""
    e = np.linspace(-2.0, 2.0, 513)
    g0, _, d0 = estimate_dos_gap(e, np.zeros_like(e), 2.0, 64, return_diagnostics=True)
    assert g0 == 0.0 and d0["is_true_gap"] is False

    mask = build_single_qd_mask(n=2, core_diameter_nm=0.9, shell_thickness_nm=0.25)
    st = MatrixFreeZincblendeStencil.from_qd_mask(mask, spin=False)
    act = st.active_atom_mask_cpu().ravel()
    idx_act = np.flatnonzero(act)
    m_a = np.zeros_like(act, dtype=bool)
    m_b = np.zeros_like(act, dtype=bool)
    m_a[idx_act[: idx_act.size // 2]] = True
    m_b[idx_act[idx_act.size // 2 :]] = True
    res = compute_kpm_multiregion_ldos(
        st,
        {"half_a": m_a, "half_b": m_b},
        n_moments=48,
        n_random=2,
        backend="cpu",
        dtype="c128",
        seed=42,
    )
    assert set(res.keys()) == {"half_a", "half_b"}
    assert np.array_equal(res["half_a"].e_grid, res["half_b"].e_grid)
    assert res["half_a"].dos_normalized.shape == res["half_a"].e_grid.shape
    assert np.all(np.isfinite(res["half_a"].dos_normalized))
    assert np.all(np.isfinite(res["half_b"].dos_normalized))


# ---------------------------------------------------------------------------
# P5: Lamé-Eshelby Continuum Limits & Int8 Strain Hermiticity Edge Cases
# ---------------------------------------------------------------------------


def test_p5_eshelby_limits_s6_infinite_matrix_limits() -> None:
    r_core = 2.0
    r = np.array([0.0, 0.5 * r_core, r_core, 2.0 * r_core, 10.0 * r_core])
    mismatch_eps = 0.01
    nu = 0.35

    finite_limit = eshelby_spherical_core_shell_strain(
        r, r_core, 1.0e5 * r_core, mismatch_eps, poisson_ratio=nu
    )
    for r_out in (None, np.inf):
        actual = eshelby_spherical_core_shell_strain(
            r, r_core, r_out, mismatch_eps, poisson_ratio=nu
        )
        for got, expected in zip(actual, finite_limit):
            np.testing.assert_allclose(got, expected, rtol=0.0, atol=1.0e-15)


def test_p5_eshelby_limits_s6_odd_antisymmetry() -> None:
    r_core = 1.0
    r_out = 3.0
    r = np.array([0.0, 0.5 * r_core, r_core, 2.0 * r_core, r_out])
    nu = 0.35

    positive = eshelby_spherical_core_shell_strain(r, r_core, r_out, 0.02, poisson_ratio=nu)
    negative = eshelby_spherical_core_shell_strain(r, r_core, r_out, -0.02, poisson_ratio=nu)
    for pos, neg in zip(positive, negative):
        np.testing.assert_allclose(neg, -pos, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("nu", [0.0, 0.49])
def test_p5_eshelby_limits_s6_stress_continuity_and_free_outer_surface(nu: float) -> None:
    E = 50.0
    R = 2.0
    R_out = 5.0
    mismatch_eps = 0.0031
    pref = E / ((1.0 + nu) * (1.0 - 2.0 * nu))

    eps_c, err_in, ett_in = eshelby_spherical_core_shell_strain(R, R, R_out, mismatch_eps, poisson_ratio=nu)
    _, err_out, ett_out = eshelby_spherical_core_shell_strain(R_out, R, R_out, mismatch_eps, poisson_ratio=nu)

    sig_c = pref * (1.0 + nu) * float(eps_c)
    sig_r_in = pref * ((1.0 - nu) * float(err_in) + 2.0 * nu * float(ett_in))
    sig_r_out = pref * ((1.0 - nu) * float(err_out) + 2.0 * nu * float(ett_out))

    assert abs(sig_r_in - sig_c) < 1.0e-12
    assert abs(sig_r_out) < 1.0e-12


@pytest.mark.parametrize("nu", [-1.0, -1.000001, 0.5, 0.500001])
def test_p5_eshelby_limits_s6_invalid_poisson_ratio_raises(nu: float) -> None:
    with pytest.raises(ValueError, match="poisson_ratio"):
        eshelby_spherical_core_shell_strain(1.0, 1.0, 2.0, 0.01, poisson_ratio=nu)


def test_p5_bare_qd_zero_strain_and_strained_non_gamma_hermiticity() -> None:
    """Bare QD yields exact 0 strain for +-mismatch; strained CdSe/ZnS preserves H and v Hermiticity."""
    het = make_zb_heterostructure("CdSe", "ZnS", vbo_eV=-0.75)
    mask_bare = build_single_qd_mask(
        n=2, core_diameter_nm=0.8, shell_thickness_nm=0.0, a_ref_A=float(het.a0_A["Cd"])
    )
    bs_bare = BlockSparseZincblendeStencil.from_qd_mask(mask_bare, params=het, block_size=2, spin=False)
    for f_mis in (+0.05, -0.05):
        q_b, _ = build_analytic_radial_strain_q(
            bs_bare, qd_mask=mask_bare, mismatch_eps=f_mis, neck_strain_eps=0.0
        )
        assert int(np.max(np.abs(q_b))) == 0

    mask_cs = build_single_qd_mask(
        n=2, core_diameter_nm=0.8, shell_thickness_nm=0.25, a_ref_A=float(het.a0_A["Cd"])
    )
    k_pt = (0.13, -0.19, 0.27)
    bs_unstr = BlockSparseZincblendeStencil.from_qd_mask(
        mask_cs, params=het, block_size=2, k_frac=k_pt, spin=False
    )
    q_cs, sm_cs = build_analytic_radial_strain_q(
        bs_unstr, qd_mask=mask_cs, mismatch_eps=0.04, neck_strain_eps=0.0
    )
    assert int(np.max(np.abs(q_cs))) > 0
    bs_str = BlockSparseZincblendeStencil.from_qd_mask(
        mask_cs,
        params=het,
        block_size=2,
        k_frac=k_pt,
        spin=False,
        bond_strain_q=q_cs,
        strain_scale_max=sm_cs,
    )
    rng = np.random.default_rng(505)
    x = rng.normal(size=bs_str.dimension) + 1j * rng.normal(size=bs_str.dimension)
    y = rng.normal(size=bs_str.dimension) + 1j * rng.normal(size=bs_str.dimension)
    bs_str.zero_vacuum_inplace(x)
    bs_str.zero_vacuum_inplace(y)
    assert abs(np.vdot(x, bs_str.matvec_cpu(y)) - np.vdot(bs_str.matvec_cpu(x), y)) < 1e-12
    assert (
        abs(
            np.vdot(x, bs_str.velocity_matvec_cpu(y, axis=2))
            - np.vdot(bs_str.velocity_matvec_cpu(x, axis=2), y)
        )
        < 1e-12
    )


# ---------------------------------------------------------------------------
# P7: Bandpass Hutch++ Edge Cases, Blind QTT Boundary Defects & Bundle v2 Tamper
# ---------------------------------------------------------------------------


def test_p7_hutchpp_optical_validation_empty_window_and_quad_upgrade() -> None:
    """Hutch++ optical validates n_hutchpp_probes>=6, upgrades n_quad_energy=4, and handles disjoint window."""
    st = MatrixFreeZincblendeStencil(
        repeat=1,
        cation_bits=np.zeros(1, dtype=np.uint8),
        params=HGTE_HALASZ_2012_SP3S_STAR,
        spin=False,
    )
    with pytest.raises(ValueError, match="n_hutchpp_probes"):
        compute_kubo_hutchpp_optical(
            st,
            omega_eV=np.array([0.4, 0.8]),
            n_hutchpp_probes=4,
            backend="cpu",
            dtype="c128",
        )

    res_empty = compute_kubo_hutchpp_optical(
        st,
        omega_eV=np.array([0.4, 0.8]),
        broadening_eV=0.08,
        n_hutchpp_probes=6,
        n_quad_energy=4,
        energy_window=(100.0, 101.0),
        backend="cpu",
        dtype="c128",
    )
    assert res_empty.quad_undersampling_upgraded is True
    assert np.all(res_empty.sigma_re_S_m == 0.0)


def test_p7_blind_qtt_boundary_cluster_and_subarray_bundle_tamper(tmp_path: Path) -> None:
    """Blind QTT recovers boundary + adjacent defects to <1e-9; subarray bundle v2 detects SHA tampering."""
    n = 128
    x = np.linspace(0.0, 2.0 * np.pi, n)
    v = 0.5 * np.cos(x) + 0.2 * np.sin(2.0 * x) + 1.0
    v[0] += 1.4
    v[n - 1] -= 1.1
    v[40] += 0.9
    v[41] -= 0.7
    hyb = HybridQTTSparsePotential.from_total_potential(v, tol=1e-10, max_rank=16, auto_detect_defects=True)
    rel_err = float(np.linalg.norm(hyb.reconstruct() - v) / np.linalg.norm(v))
    assert rel_err < 1e-9

    # Build a synthetic 3x3x2 parent supercrystal with Hermitian onsite + nearest-neighbor couplings
    parent = (3, 3, 2)
    n_qd = int(np.prod(parent))
    m = 4
    H_ons = np.stack([np.diag([-0.2, -0.2, 0.3, 0.3]).astype(np.complex128) for _ in range(n_qd)], axis=0)
    idx3 = np.arange(n_qd, dtype=np.int64).reshape(parent)
    src_l, dst_l, T_l = [], [], []
    T_blk = np.diag([0.05, 0.05, -0.04, -0.04]).astype(np.complex128)
    for ix in range(parent[0]):
        for iy in range(parent[1]):
            for iz in range(parent[2]):
                p = int(idx3[ix, iy, iz])
                for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    if ix + dx < parent[0] and iy + dy < parent[1] and iz + dz < parent[2]:
                        src_l.append(p)
                        dst_l.append(int(idx3[ix + dx, iy + dy, iz + dz]))
                        T_l.append(T_blk.copy())
    asm = SimpleNamespace(
        onsite_blocks=H_ons,
        edge_src=np.asarray(src_l, dtype=np.int64),
        edge_dst=np.asarray(dst_l, dtype=np.int64),
        coupling_blocks=np.stack(T_l, axis=0),
        grid_shape=parent,
    )
    sub = extract_supercrystal_subarray_for_bundle(
        asm, sub_shape=(2, 2, 2), origin=(1, 0, 0), include_reciprocal_edges=True
    )
    out_dir = tmp_path / "bundle_v2_sub"
    export_cqd_transport_bundle(out_dir, **sub)
    ver = verify_cqd_transport_bundle(out_dir, raise_on_error=True)
    assert ver.passed is True

    # Tamper with transport_arrays.npz and verify cryptographic SHA-256 check fails
    npz_path = out_dir / "transport_arrays.npz"
    npz_path.write_bytes(npz_path.read_bytes() + b"\x00")
    with pytest.raises(VerificationError):
        verify_cqd_transport_bundle(out_dir, raise_on_error=True)


# ---------------------------------------------------------------------------
# P9: Perovskite Stencil Parity & 2D Square / Honeycomb QDSL TRIM Hermiticity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("material", ("CsPbCl3", "CsPbBr3", "CsPbI3"))
@pytest.mark.parametrize("block_size", (None, 2))
def test_p9_fill_s3_perovskite_csr_velocity_and_spinless_hermiticity(
    material: str, block_size: int | None
) -> None:
    st = MatrixFreePerovskiteStencil.from_nanocube(
        2,
        material,
        pad_cells=1,
        termination="pb_terminated",
        block_size=block_size,
        k_frac=(0.13, -0.21, 0.31),
        spin=False,
    )
    H = st.to_explicit_csr()
    assert H.shape[0] > 0

    idx = np.arange(H.shape[0], dtype=np.float64)
    x = np.cos(0.37 * idx) + 0.25 * np.sin(0.11 * idx)

    assert np.max(np.abs(st.matvec_cpu(x) - H @ x)) < 1e-13
    V = st.velocity_csr(axis=1)
    assert np.max(np.abs(st.velocity_matvec_cpu(x, axis=1) - V @ x)) < 1e-13

    dH = (H - H.conj().T).tocsr()
    assert dH.nnz == 0 or np.max(np.abs(dH.data)) < 1e-13


@pytest.mark.parametrize("geometry", ("square_2d", "honeycomb_2d"))
def test_p9_2d_qdsl_trim_stencil_hermiticity_and_perovskite_superlattice_voids(
    geometry: str,
) -> None:
    """2D square and honeycomb QDSL masks yield Hermitian TRIM stencils; B=4 perovskite SL tracks voids."""
    mask = build_2d_qdsl_mask(
        geometry=geometry,
        n=(4, 4, 2) if geometry == "square_2d" else (4, 6, 2),
        core_diameter_nm=1.3,
        neck_diameter_nm=0.5,
        vacuum_z_nm=0.4,
        a_ref_A=6.4615,
        neck_mode="legacy_cylinder",  # v2.1 fixture: thin z-coupled slab, rejected by epitaxial z-isolation
    )
    st = MatrixFreeZincblendeStencil.from_qd_mask(mask, k_frac=(0.5, 0.0, 0.0), spin=False)
    assert int(np.count_nonzero(st.active_atom_mask_cpu())) > 0

    rng = np.random.default_rng(909)
    x = rng.normal(size=st.dimension) + 1j * rng.normal(size=st.dimension)
    y = rng.normal(size=st.dimension) + 1j * rng.normal(size=st.dimension)
    st.zero_vacuum_inplace(x)
    st.zero_vacuum_inplace(y)
    assert abs(np.vdot(x, st.matvec_cpu(y)) - np.vdot(st.matvec_cpu(x), y)) < 1e-12

    if geometry == "square_2d":
        pv_mask = build_perovskite_superlattice_mask(
            n_cubes_per_axis=2, cube_n_pb=2, gap_cells=6, block_size=4
        )
        pv_st = MatrixFreePerovskiteStencil.from_superlattice_mask(pv_mask, block_size=4)
        assert pv_st.n_void_blocks > 0
        assert 0.0 < pv_st.void_block_fraction < 1.0
        assert pv_st.n_total_abx3_atoms == pv_st.n_active_bx3_atoms + pv_st.n_spectator_a_sites
        nx, ny, nz = pv_st.grid_shape
        assert pv_st.box_equivalent_abx3_atoms == 5 * nx * ny * nz
