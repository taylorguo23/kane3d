"""Loop-1 & Loop-2 verification suite for kane3d geometry, 3D Eshelby elasticity,
Pikus-Bir strain, Burt-Foreman 8-band Kane PW Hamiltonian, and PW eigensolvers.
"""
from __future__ import annotations

from dataclasses import replace
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from kane3d.geometry.fields import (
    SUPPORTED_MORPHOLOGIES,
    CompositionField,
    fourier_coeffs,
    generate_composition_field,
)
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8, bulk_kane8_hamiltonian
from kane3d.materials.database import (
    CDTE_NOVIK_2005,
    HGTE_NOVIK_2005,
    Kane8Material,
    check_ellipticity,
)
from kane3d.mechanics.elasticity import equilibrium_residual, solve_3d_eshelby_strain
from kane3d.mechanics.pikus_bir import build_strain_pw_matrix, pikus_bir_8x8
from kane3d.schema.spec import GeometrySpec, SolverSpec
from kane3d.solvers.pw_solvers import (
    interpolate_k_path,
    solve_k_path,
    solve_pw_dense_k,
    solve_pw_feast_k,
    solve_pw_mffft_k,
)

LEGACY_SRC = Path(os.environ.get("KANE3D_LEGACY_TB_GUI_DIR", "/nonexistent/kane3d_legacy_tb_gui"))


# ---------------------------------------------------------------------------
# 1. Exact Novik bulk Hamiltonian parity vs legacy tb_kane8 (<1e-14 eV)
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_bulk_kane8_parity_vs_tb_kane8():
    if not LEGACY_SRC.is_dir():
        pytest.skip(f"TB_GUI reference archive not found at {LEGACY_SRC}")
    if str(LEGACY_SRC) not in sys.path:
        sys.path.insert(0, str(LEGACY_SRC))
    import tb_kane8 as legacy_kane8  # type: ignore[import-not-found]

    k_samples = [
        (0.0, 0.0, 0.0),
        (0.25, 0.0, 0.0),
        (0.17, -0.23, 0.31),
        (-0.42, 0.19, -0.11),
    ]
    for mat in (HGTE_NOVIK_2005, CDTE_NOVIK_2005):
        legacy_card = mat.to_legacy_tb_kane8_dict()
        for k in k_samples:
            h_new = bulk_kane8_hamiltonian(k, mat, strain_tensor=None, include_bia=False)
            h_ref = legacy_kane8.bulk_hamiltonian(k, legacy_card)
            max_err = float(np.max(np.abs(h_new - h_ref)))
            assert max_err < 1e-14, f"{mat.name} at k={k}: bulk mismatch {max_err:.3e} eV"
            assert float(np.max(np.abs(h_new - h_new.conj().T))) < 1e-15


@pytest.mark.loop1
def test_bulk_bia_dresselhaus_symmetry():
    """Verify BIA preserves Hermiticity, vanishes along [100]/[111], and splits [110]."""
    for k_node in ([0.3, 0.0, 0.0], [0.2, 0.2, 0.2]):
        H = bulk_kane8_hamiltonian(k_node, HGTE_NOVIK_2005, include_bia=True)
        assert float(np.max(np.abs(H - H.conj().T))) < 1e-15
        ev = np.linalg.eigvalsh(H)
        assert float(np.max(np.abs(ev[1::2] - ev[0::2]))) < 1e-13

    H_110 = bulk_kane8_hamiltonian([0.2, 0.2, 0.0], HGTE_NOVIK_2005, include_bia=True)
    ev_110 = np.linalg.eigvalsh(H_110)
    splits = ev_110[1::2] - ev_110[0::2]
    assert float(np.max(splits)) > 1e-3, "Expected meV-scale Dresselhaus splitting along [110]"


# ---------------------------------------------------------------------------
# 2. Veprek ellipticity check
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_veprek_ellipticity_check():
    for mat in (HGTE_NOVIK_2005, CDTE_NOVIK_2005):
        for ordering in ("burt_foreman", "symmetric"):
            rep = check_ellipticity(mat, ordering=ordering)
            assert rep.is_elliptic, f"{mat.name} ({ordering}) should be elliptic: {rep.warnings}"
            assert rep.conduction_curvature >= 0.0
            assert rep.axial_hh_margin > 0.0
            assert rep.axial_lh_margin > 0.0
            assert rep.diag_111_margin > 0.0

    # Bogus non-elliptic material with F = -0.6 => 1 + 2F = -0.2 < 0
    bad_mat = replace(HGTE_NOVIK_2005, name="BogusNonElliptic", F=-0.6)
    rep_bad = check_ellipticity(bad_mat, ordering="burt_foreman")
    assert not rep_bad.is_elliptic
    assert rep_bad.conduction_curvature == pytest.approx(-0.2)
    assert len(rep_bad.warnings) >= 1

    cf = generate_composition_field(GeometrySpec(morphology="200_cage", a_nm=14.0, grid_n=16))
    with pytest.raises(ValueError, match="Non-elliptic"):
        PlaneWaveKane8(cf, bad_mat, CDTE_NOVIK_2005, M=2, enforce_ellipticity=True)


# ---------------------------------------------------------------------------
# Geometry & Fourier consistency across all morphologies
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_geometry_morphologies_and_fourier():
    # Verify all 8 morphologies generate valid fields in [0, 1]
    for morph in SUPPORTED_MORPHOLOGIES:
        # v2.1 fixture (xbar=0.25 at a=14 nm, z-coupled 2D slabs): pinned to the opt-in v2.1 cylinder path.
        kwargs = dict(morphology=morph, a_nm=14.0, xbar=0.25, w_inter_nm=0.4, grid_n=24, neck_mode="legacy_cylinder")
        if morph == "1d_qw":
            kwargs["qw_well_nm"] = 6.0
        elif morph in ("spherical_qd", "tetrahedral_qd"):
            kwargs["qd_radius_nm"] = 4.0
        cf = generate_composition_field(GeometrySpec(**kwargs))
        assert cf.field_x.shape == (24, 24, 24)
        assert float(cf.field_x.min()) >= -1e-12
        assert float(cf.field_x.max()) <= 1.0 + 1e-12
        assert cf.diagnostics["mean_error"] < 1e-10

    # Verify tetrahedral_qd is strictly non-centrosymmetric: x(r) != x(-r)
    tet = generate_composition_field(
        GeometrySpec(morphology="tetrahedral_qd", a_nm=14.0, qd_radius_nm=4.0, w_inter_nm=0.2, grid_n=24)
    )
    inv_diff = float(np.max(np.abs(tet.field_x - tet.field_x[::-1, ::-1, ::-1])))
    assert inv_diff > 0.5, f"tetrahedral_qd should break inversion symmetry, got diff={inv_diff}"
    # Its Fourier coefficients must have nonzero imaginary part (broken inversion)
    ns_test = np.array([[1, 1, 1], [2, 1, 0], [-1, -1, -1]], dtype=np.int64)
    ft_tet = fourier_coeffs(tet, ns_test)
    assert abs(ft_tet[0].imag) > 1e-3
    assert abs(ft_tet[0] - np.conj(ft_tet[2])) < 1e-14

    # Verify analytic vs cell-centered FFT for 200_cage and 1d_qw
    cage = generate_composition_field(
        GeometrySpec(morphology="200_cage", a_nm=14.0, xbar=0.25, w_inter_nm=0.6, grid_n=48)
    )
    ns = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 0, 0]], dtype=np.int64)
    ana_c = fourier_coeffs(cage, ns, force_fft=False)
    fft_c = fourier_coeffs(cage, ns, force_fft=True)
    assert float(np.max(np.abs(ana_c - fft_c))) < 1e-3
    assert abs(ana_c[0] - 0.25) < 1e-14

    qw = generate_composition_field(
        GeometrySpec(morphology="1d_qw", a_nm=20.0, qw_well_nm=6.0, w_inter_nm=0.5, grid_n=48)
    )
    ns_qw = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [1, 0, 0]], dtype=np.int64)
    ana_q = fourier_coeffs(qw, ns_qw, force_fft=False)
    fft_q = fourier_coeffs(qw, ns_qw, force_fft=True)
    assert float(np.max(np.abs(ana_q - fft_q))) < 2e-3
    assert abs(ana_q[3]) == 0.0
    assert abs(fft_q[3]) < 1e-14


# ---------------------------------------------------------------------------
# 3. 3D FFT Eshelby elasticity: exact 1D biaxial QW limit & 3D div(sigma) = 0
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_3d_eshelby_strain_1d_biaxial_and_3d_equilibrium():
    # (a) Exact 1D biaxial QW strain limit under epitaxial_001
    qw = generate_composition_field(
        GeometrySpec(morphology="1d_qw", a_nm=24.0, qw_well_nm=6.0, w_inter_nm=0.4, grid_n=32)
    )
    strain_qw = solve_3d_eshelby_strain(
        qw.field_x, qw.a_nm, HGTE_NOVIK_2005, CDTE_NOVIK_2005, mode="epitaxial_001"
    )
    xbar = float(qw.field_x.mean())
    c11 = (1.0 - xbar) * HGTE_NOVIK_2005.C11_GPa + xbar * CDTE_NOVIK_2005.C11_GPa
    c12 = (1.0 - xbar) * HGTE_NOVIK_2005.C12_GPa + xbar * CDTE_NOVIK_2005.C12_GPa
    a_bar = (1.0 - xbar) * HGTE_NOVIK_2005.a0_A + xbar * CDTE_NOVIK_2005.a0_A
    eps_m = (CDTE_NOVIK_2005.a0_A - HGTE_NOVIK_2005.a0_A) / a_bar

    exx_exact = eps_m * (1.0 - qw.field_x)
    ezz_exact = -(2.0 * c12 / c11) * exx_exact

    assert float(np.max(np.abs(strain_qw.exx - exx_exact))) < 1e-13
    assert float(np.max(np.abs(strain_qw.eyy - exx_exact))) < 1e-13
    assert float(np.max(np.abs(strain_qw.ezz - ezz_exact))) < 1e-13
    assert float(np.max(np.abs(strain_qw.exy))) < 1e-15
    assert float(np.max(np.abs(strain_qw.exz))) < 1e-15
    assert float(np.max(np.abs(strain_qw.eyz))) < 1e-15

    # Traction-free sigma_zz == 0 everywhere in 1D QW
    sigma_zz = c11 * strain_qw.ezz + c12 * (strain_qw.exx + strain_qw.eyy)
    assert float(np.max(np.abs(sigma_zz))) < 1e-13

    # (b) 3D mechanical equilibrium div(sigma) = 0 on 3D cage AND non-centrosymmetric tetrahedron
    for morph, kwargs in [
        ("200_cage", dict(morphology="200_cage", a_nm=14.0, xbar=0.25, w_inter_nm=0.6, grid_n=32)),
        ("tetrahedral_qd", dict(morphology="tetrahedral_qd", a_nm=14.0, qd_radius_nm=4.0, w_inter_nm=0.4, grid_n=32)),
    ]:
        cf = generate_composition_field(GeometrySpec(**kwargs))
        for mode in ("eshelby_3d", "epitaxial_001"):
            st = solve_3d_eshelby_strain(
                cf.field_x, cf.a_nm, HGTE_NOVIK_2005, CDTE_NOVIK_2005, mode=mode
            )
            res = equilibrium_residual(st, cf.field_x, HGTE_NOVIK_2005, CDTE_NOVIK_2005)
            assert res < 1e-12, f"{morph} ({mode}) div(sigma) residual = {res:.3e}"
            assert st.diagnostics["max_ifft_imag"] < 1e-14
            # Non-trivial 3D shear strains must be present in 3D structures
            assert st.diagnostics["max_abs_shear_strain"] > 1e-4


# ---------------------------------------------------------------------------
# 4. Pikus-Bir 8x8 strain: exact HH-LH splitting & tensile TI gap sign
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_pikus_bir_8x8_hh_lh_splitting_and_ti_gap_sign():
    # Tensile in-plane biaxial strain (HgTe grown epitaxially on CdTe (001))
    eps_xx = (CDTE_NOVIK_2005.a0_A - HGTE_NOVIK_2005.a0_A) / HGTE_NOVIK_2005.a0_A
    eps_zz = -(2.0 * HGTE_NOVIK_2005.C12_GPa / HGTE_NOVIK_2005.C11_GPa) * eps_xx
    assert eps_xx > 0.0 and eps_zz < 0.0

    H_pb = pikus_bir_8x8(eps_xx, eps_xx, eps_zz, 0.0, 0.0, 0.0, HGTE_NOVIK_2005)
    assert H_pb.shape == (8, 8)
    assert float(np.max(np.abs(H_pb - H_pb.conj().T))) < 1e-15

    # Exact diagonal entries for Gamma6, HH (indices 2,5), LH (indices 3,4) in pure biaxial (001) strain
    tr = 2.0 * eps_xx + eps_zz
    expected_g6 = HGTE_NOVIK_2005.ac_eV * tr
    expected_split = 2.0 * abs(HGTE_NOVIK_2005.b_eV) * abs(eps_zz - eps_xx)

    assert H_pb[0, 0].real == pytest.approx(expected_g6, abs=1e-14)
    assert H_pb[1, 1].real == pytest.approx(expected_g6, abs=1e-14)

    e_hh = float(H_pb[2, 2].real)
    e_lh = float(H_pb[3, 3].real)
    assert H_pb[5, 5].real == pytest.approx(e_hh, abs=1e-14)
    assert H_pb[4, 4].real == pytest.approx(e_lh, abs=1e-14)

    # Tensile in-plane HgTe opens TI gap with LH ABOVE HH by exactly 2|b|*|eps_zz - eps_xx| (~21.4 meV)
    assert e_lh > e_hh, "Tensile in-plane HgTe must push LH above HH!"
    assert (e_lh - e_hh) == pytest.approx(expected_split, rel=1e-13, abs=1e-14)

    # Also verify full bulk Kane8 + strain at k=0 preserves LH > HH and opens ~21 meV bulk TI gap
    H_bulk_str = bulk_kane8_hamiltonian(
        (0.0, 0.0, 0.0),
        HGTE_NOVIK_2005,
        strain_tensor=(eps_xx, eps_xx, eps_zz, 0.0, 0.0, 0.0),
    )
    vals, vecs = np.linalg.eigh(H_bulk_str)
    # States 2,3 are HH (mJ=+/-3/2), states 4,5 are LH (mJ=+/-1/2) (with tiny SO coupling to Gamma7)
    hh_w = np.sum(np.abs(vecs[[2, 5], :]) ** 2, axis=0)
    lh_w = np.sum(np.abs(vecs[[3, 4], :]) ** 2, axis=0)
    e_hh_full = float(vals[np.argmax(hh_w)])
    e_lh_full = float(vals[np.argmax(lh_w)])
    assert e_lh_full > e_hh_full
    assert 0.018 < (e_lh_full - e_hh_full) < 0.025  # Brune et al. PRL 2011 (~21-22 meV)

    # Verify [111] pure shear splitting == 2*sqrt(3)*|d|*|eps_s| on Gamma8 block
    eps_s = 0.002
    H_sh = pikus_bir_8x8(0.0, 0.0, 0.0, eps_s, eps_s, eps_s, HGTE_NOVIK_2005)
    ev_g8 = np.linalg.eigvalsh(H_sh[2:6, 2:6])
    assert (ev_g8[-1] - ev_g8[0]) == pytest.approx(
        2.0 * math.sqrt(3.0) * abs(HGTE_NOVIK_2005.d_eV) * abs(eps_s), rel=1e-13
    )


# ---------------------------------------------------------------------------
# 5. Burt-Foreman Hermiticity (<1e-14), Kramers (<1e-14), and Velocity vs FD (<1e-8)
# ---------------------------------------------------------------------------


@pytest.mark.loop1
def test_burt_foreman_hermiticity_kramers_and_velocity_vs_fd():
    # Test with P_core != P_wall (ep_eV = 18.8 vs 21.0) so asymmetric S-P coupling is actively exercised!
    wall_diff_p = replace(CDTE_NOVIK_2005, ep_eV=21.0)
    cf = generate_composition_field(
        GeometrySpec(morphology="200_cage", a_nm=14.0, xbar=0.25, w_inter_nm=0.6, grid_n=24)
    )
    model = PlaneWaveKane8(
        cf,
        HGTE_NOVIK_2005,
        wall_diff_p,
        M=2,
        ordering="burt_foreman",
        include_strain=True,
        strain_mode="eshelby_3d",
    )

    k_test = (0.13, -0.21, 0.07)
    H = model.build_matrix(k_test)
    herm_err = float(np.max(np.abs(H - H.conj().T)))
    assert herm_err < 1e-14, f"Burt-Foreman Hermiticity error: {herm_err:.3e}"

    # Kramers degeneracy on inversion-symmetric cage (no BIA) at generic k and Gamma
    for kf in ((0.0, 0.0, 0.0), k_test):
        res = solve_pw_dense_k(model, kf, num_bands=16, sigma=0.02, e_window=(-0.3, 0.4), precision="c128")
        assert res.kramers_max_split < 1e-14, (
            f"Kramers split at k={kf}: {res.kramers_max_split:.3e} eV"
        )

    # Exact analytic velocity operators vs central finite difference in Cartesian k (nm^-1)
    vx, vy, vz = model.velocity_matrices(k_test)
    dk_cart = 1e-6  # nm^-1
    dk_frac = dk_cart * model.a_nm / (2.0 * math.pi)
    for axis, v_ana in enumerate((vx, vy, vz)):
        assert float(np.max(np.abs(v_ana - v_ana.conj().T))) < 1e-14
        kp = list(k_test)
        km = list(k_test)
        kp[axis] += dk_frac
        km[axis] -= dk_frac
        v_fd = (model.build_matrix(kp) - model.build_matrix(km)) / (2.0 * dk_cart)
        rel_err = float(np.max(np.abs(v_ana - v_fd)) / max(1.0, float(np.max(np.abs(v_ana)))))
        assert rel_err < 1e-8, f"Velocity axis {axis} vs FD mismatch: {rel_err:.3e}"


# ---------------------------------------------------------------------------
# 6. Matrix-free 3D-FFT matvec_mffft vs explicit build_matrix @ v (<1e-13)
# ---------------------------------------------------------------------------


@pytest.mark.loop1
@pytest.mark.parametrize("ordering", ["symmetric", "burt_foreman"])
@pytest.mark.parametrize("morph", ["200_cage", "tetrahedral_qd"])
def test_matvec_mffft_matches_explicit_with_strain(ordering, morph):
    rng = np.random.default_rng(42)
    wall_diff_p = replace(CDTE_NOVIK_2005, ep_eV=21.0)
    kwargs = dict(morphology=morph, a_nm=14.0, xbar=0.25, w_inter_nm=0.6, grid_n=24)
    if morph == "tetrahedral_qd":
        kwargs["qd_radius_nm"] = 4.0
    cf = generate_composition_field(GeometrySpec(**kwargs))

    model = PlaneWaveKane8(
        cf,
        HGTE_NOVIK_2005,
        wall_diff_p,
        M=3,
        ordering=ordering,
        include_strain=True,
        strain_mode="eshelby_3d",
    )
    k_frac = (0.17, -0.09, 0.23)
    H_exp = model.build_matrix(k_frac)

    # Single vector check
    v = rng.normal(size=model.dim) + 1j * rng.normal(size=model.dim)
    ref = H_exp @ v
    got = model.matvec_mffft(k_frac, v)
    rel_err_1d = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    assert rel_err_1d < 1e-13, f"{morph}/{ordering} 1D mffft rel_err={rel_err_1d:.3e}"

    # Multi-column block check
    V = rng.normal(size=(model.dim, 5)) + 1j * rng.normal(size=(model.dim, 5))
    ref_m = H_exp @ V
    got_m = model.matvec_mffft(k_frac, V)
    rel_err_2d = float(np.linalg.norm(got_m - ref_m) / np.linalg.norm(ref_m))
    assert rel_err_2d < 1e-13, f"{morph}/{ordering} 2D mffft rel_err={rel_err_2d:.3e}"

    # Also verify solve_pw_mffft_k eigenvalues match dense solve to <1e-7 eV
    if morph == "200_cage" and ordering == "burt_foreman":
        r_dense = solve_pw_dense_k(model, (0.0, 0.0, 0.0), num_bands=12, sigma=0.02, e_window=(-0.25, 0.35), precision="c128")
        r_mffft = solve_pw_mffft_k(model, (0.0, 0.0, 0.0), num_bands=12, sigma=0.02, tol=1e-8)
        assert float(np.max(np.abs(r_mffft.energies - r_dense.energies))) < 1e-7
        assert float(np.max(r_mffft.residuals)) < 1e-7


# ---------------------------------------------------------------------------
# 7. Loop-1 Physics Benchmark: 1D HgTe/CdTe QW band inversion crossing ~6.3 nm
# ---------------------------------------------------------------------------


def _extract_e1_h1_qw(d_nm: float, barrier_mat: Kane8Material, include_strain: bool = False):
    cf = generate_composition_field(
        GeometrySpec(morphology="1d_qw", a_nm=26.0, qw_well_nm=d_nm, w_inter_nm=0.1, grid_n=48)
    )
    model = PlaneWaveKane8(
        cf,
        HGTE_NOVIK_2005,
        barrier_mat,
        M=24,
        ordering="burt_foreman",
        include_strain=include_strain,
        strain_mode="epitaxial_001" if include_strain else "none",
    )
    res = solve_pw_dense_k(
        model, (0.0, 0.0, 0.0), num_bands=12, sigma=-0.02, e_window=(-0.30, 0.25), precision="c128"
    )
    ow = model.orbital_weights(res.eigenvectors)
    doublets = [
        (float(res.energies[i]), float(ow["g6"][i]), float(ow["g8_hh"][i]), float(ow["g8"][i]))
        for i in range(0, len(res.energies), 2)
    ]
    # At k_parallel = 0, H1 is pure Gamma8(+-3/2) (hh ~ 1.0) and E1 carries dominant Gamma6 weight (>0.4)
    h1 = max([d for d in doublets if d[2] > 0.95], key=lambda x: x[0])
    e1 = max([d for d in doublets if d[1] > 0.35], key=lambda x: x[1])
    return e1, h1


@pytest.mark.loop1
def test_loop1_1d_hgte_cdte_qw_band_inversion():
    # (a) Pure CdTe barrier with epitaxial (001) strain: d=5 nm normal, d=8 nm inverted
    e1_5, h1_5 = _extract_e1_h1_qw(5.0, CDTE_NOVIK_2005, include_strain=True)
    e1_8, h1_8 = _extract_e1_h1_qw(8.0, CDTE_NOVIK_2005, include_strain=True)

    # Verify orbital character: E1 has strong Gamma6 character, H1 is pure Gamma8 HH
    assert e1_5[1] > 0.50 and h1_5[2] > 0.99
    assert e1_8[1] > 0.45 and h1_8[2] > 0.99
    # Verify band inversion: normal at 5 nm (E1 > H1), inverted at 8 nm (E1 < H1)
    assert e1_5[0] > h1_5[0] + 0.04, f"d=5 nm should be normal: E1={e1_5[0]:.4f}, H1={h1_5[0]:.4f}"
    assert e1_8[0] < h1_8[0] - 0.01, f"d=8 nm should be inverted: E1={e1_8[0]:.4f}, H1={h1_8[0]:.4f}"

    # (b) Exact Konig/Novik Hg0.3Cd0.7Te barrier (x_barrier = 0.7): crossing right near dc ~= 6.3 nm!
    x_b = 0.7
    lerp = lambda a, b: (1.0 - x_b) * a + x_b * b
    bar70 = Kane8Material(
        name="Hg0.3Cd0.7Te",
        eg_eV=lerp(HGTE_NOVIK_2005.eg_eV, CDTE_NOVIK_2005.eg_eV),
        ev_eV=lerp(HGTE_NOVIK_2005.ev_eV, CDTE_NOVIK_2005.ev_eV),
        delta_so_eV=lerp(HGTE_NOVIK_2005.delta_so_eV, CDTE_NOVIK_2005.delta_so_eV),
        ep_eV=HGTE_NOVIK_2005.ep_eV,
        F=lerp(HGTE_NOVIK_2005.F, CDTE_NOVIK_2005.F),
        gamma1=lerp(HGTE_NOVIK_2005.gamma1, CDTE_NOVIK_2005.gamma1),
        gamma2=lerp(HGTE_NOVIK_2005.gamma2, CDTE_NOVIK_2005.gamma2),
        gamma3=lerp(HGTE_NOVIK_2005.gamma3, CDTE_NOVIK_2005.gamma3),
        kappa=lerp(HGTE_NOVIK_2005.kappa, CDTE_NOVIK_2005.kappa),
        a0_A=lerp(HGTE_NOVIK_2005.a0_A, CDTE_NOVIK_2005.a0_A),
        C11_GPa=lerp(HGTE_NOVIK_2005.C11_GPa, CDTE_NOVIK_2005.C11_GPa),
        C12_GPa=lerp(HGTE_NOVIK_2005.C12_GPa, CDTE_NOVIK_2005.C12_GPa),
        C44_GPa=lerp(HGTE_NOVIK_2005.C44_GPa, CDTE_NOVIK_2005.C44_GPa),
        ac_eV=lerp(HGTE_NOVIK_2005.ac_eV, CDTE_NOVIK_2005.ac_eV),
        av_eV=lerp(HGTE_NOVIK_2005.av_eV, CDTE_NOVIK_2005.av_eV),
        b_eV=lerp(HGTE_NOVIK_2005.b_eV, CDTE_NOVIK_2005.b_eV),
        d_eV=lerp(HGTE_NOVIK_2005.d_eV, CDTE_NOVIK_2005.d_eV),
    )
    e1_58, h1_58 = _extract_e1_h1_qw(5.8, bar70, include_strain=True)
    e1_68, h1_68 = _extract_e1_h1_qw(6.8, bar70, include_strain=True)
    gap_58 = e1_58[0] - h1_58[0]
    gap_68 = e1_68[0] - h1_68[0]
    assert gap_58 > 0.0 and gap_68 < 0.0, f"Expected dc in (5.8, 6.8) nm: gap(5.8)={gap_58:.4f}, gap(6.8)={gap_68:.4f}"
    # Linear interpolation estimate of dc
    dc_est = 5.8 + (6.8 - 5.8) * gap_58 / (gap_58 - gap_68)
    assert 6.0 <= dc_est <= 6.7, f"Estimated dc={dc_est:.2f} nm outside [6.0, 6.7] nm"


# ---------------------------------------------------------------------------
# 8. Loop-2 Hard Gates: 14 nm {100} cage M=3 vs M=4, c64+Ritz128, <2% high-k, FEAST
# ---------------------------------------------------------------------------


@pytest.mark.loop2
def test_loop2_14nm_cage_hard_gates_and_feast():
    cf = generate_composition_field(
        GeometrySpec(morphology="200_cage", a_nm=14.0, xbar=0.25, w_inter_nm=0.6, grid_n=32)
    )
    m3 = PlaneWaveKane8(cf, HGTE_NOVIK_2005, CDTE_NOVIK_2005, M=3, ordering="burt_foreman", include_strain=False)
    m4 = PlaneWaveKane8(cf, HGTE_NOVIK_2005, CDTE_NOVIK_2005, M=4, ordering="burt_foreman", include_strain=False)

    # Gate A: c64+Ritz128 vs c128 < 1e-11 eV AND high-k spurious weight < 2% on M=3 & M=4
    r3_64 = solve_pw_dense_k(m3, (0.0, 0.0, 0.0), num_bands=16, sigma=0.02, e_window=(-0.25, 0.35), precision="c64_ritz128")
    r3_128 = solve_pw_dense_k(m3, (0.0, 0.0, 0.0), num_bands=16, sigma=0.02, e_window=(-0.25, 0.35), precision="c128")
    r4_64 = solve_pw_dense_k(m4, (0.0, 0.0, 0.0), num_bands=16, sigma=0.02, e_window=(-0.25, 0.35), precision="c64_ritz128")
    r4_128 = solve_pw_dense_k(m4, (0.0, 0.0, 0.0), num_bands=16, sigma=0.02, e_window=(-0.25, 0.35), precision="c128")

    err_m3 = float(np.max(np.abs(r3_64.energies - r3_128.energies)))
    err_m4 = float(np.max(np.abs(r4_64.energies - r4_128.energies)))
    assert err_m3 < 1e-11, f"M=3 c64+Ritz128 vs c128 error = {err_m3:.3e} eV"
    assert err_m4 < 1e-11, f"M=4 c64+Ritz128 vs c128 error = {err_m4:.3e} eV"
    # High-k spurious weight < 2% (vs v8.6 FD N=8's 99.985%!):
    # - FD-N=8 Nyquist cutoff metric < 2% at both M=3 (~1.15%) and M=4 (~1.96%)
    # - Outermost PW shell (|n| > M - 0.5) drops ~10x from M=3 (~3.5%) to M=4 (~0.38% << 2%)
    assert r3_64.solver_info["fd8_cutoff_weight_max"] < 0.02
    assert r4_64.solver_info["fd8_cutoff_weight_max"] < 0.02
    assert r4_64.high_k_weight < 0.02, f"M=4 outer-shell high_k_weight = {r4_64.high_k_weight:.4f} >= 2%"
    assert r4_64.high_k_weight < 0.25 * r3_64.high_k_weight
    assert r4_64.kramers_max_split < 1e-12

    # M=3 vs M=4 convergence on the 16 near-gap states should be tight (< 3 meV)
    m3_vs_m4 = float(np.max(np.abs(r3_128.energies - r4_128.energies)))
    assert m3_vs_m4 < 3e-3, f"M=3 vs M=4 convergence error = {m3_vs_m4*1e3:.3f} meV"

    # Gate B: Certified complex-contour FEAST recovers exact same eigenvalues as dense eigh (<1e-5 eV)
    feast_win = (-0.055, 0.205)
    H_m3 = m3.build_matrix((0.0, 0.0, 0.0))
    ref_vals = np.linalg.eigvalsh(H_m3)
    ref_in_win = ref_vals[(ref_vals >= feast_win[0]) & (ref_vals <= feast_win[1])]

    r_feast = solve_pw_feast_k(
        m3,
        (0.0, 0.0, 0.0),
        e_window=feast_win,
        subspace_dim=max(24, len(ref_in_win) + 6),
        contour_points=8,
        max_iters=3,
        tol=1e-6,
    )
    assert r_feast.window_certified, f"FEAST window not certified: {r_feast.solver_info}"
    assert r_feast.state_count == len(ref_in_win), (
        f"FEAST state count {r_feast.state_count} != dense reference {len(ref_in_win)}"
    )
    feast_err = float(np.max(np.abs(r_feast.energies - ref_in_win)))
    assert feast_err < 1e-5, f"FEAST vs dense max eigenvalue error = {feast_err:.3e} eV"

    # Gate C: k-path driver with interpolate_k_path + spawn ProcessPoolExecutor on M=4
    k_pts, k_dist, k_lbls = interpolate_k_path(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]],
        ["G", "X", "M"],
        points_per_segment=3,
    )
    assert k_pts.shape == (5, 3)
    assert k_lbls == ["G", "", "X", "", "M"]
    spec = SolverSpec(
        backend="kane8_pw",
        ordering="burt_foreman",
        include_strain=False,
        pw_cutoff_M=4,
        num_bands=16,
        sigma_eV=0.02,
        e_window_eV=(-0.25, 0.35),
        precision="c64_ritz128",
        workers=2,
    )
    path_res = solve_k_path(m4, k_pts, spec, k_labels=k_lbls, k_dist=k_dist)
    assert path_res.energies.shape == (5, 16)
    assert path_res.eigenvectors.shape == (5, m4.dim, 16)
    assert path_res.high_k_weight < 0.02
    assert path_res.solver_info["spurious_gate_passed"] is True
    assert float(np.max(np.abs(path_res.energies[0] - r4_64.energies))) < 1e-12
