"""Phase-2 physics, topology, atomistic mechanics, and interoperability test suite.

Covers all 8 rigorous verification gates:
1. Quantum Geometric Tensor (QGT) on 2-band QWZ & multiband models + Berry Curvature Dipole (BCD).
2. CPGE injection tensor: identically zero (<1e-12) in centrosymmetric {100} cage,
   finite and non-zero in non-centrosymmetric <111> tetrahedral QD.
3. Sancho-Rubio surface Green's function on 2D BHZ topological insulator slab:
   sharp mid-gap Dirac surface peak (A_surf(0) >> A_bulk(0)) for M < 0 vs zero peak for M > 0.
4. Clifford Spectral Localizer on finite 2D QWZ open-boundary lattice:
   exact +/-1 index inside bulk for m = +/-1, 0 outside and for trivial m = 3,
   with localizer gap closing at the open boundary (+ 3D localizer check).
5. Exciton direct Coulomb binding energy with Madelung correction (analytic Gaussian
   benchmark + real PlaneWaveKane8 states), Vaxenburg-Efros-Rodina Auger high-k tail
   suppression in smooth vs sharp-interface QDs, Hansen-Schmit-Casselman Eg(T)
   thermal band-inversion crossover T_c, and Popescu-Zunger band unfolding sum rules.
6. Keating VFF relaxation on coherent n=2 HgTe/CdTe supercell: analytic gradient
   verification, strict energy decrease (E_final < E_init), max force < 1e-4 eV/A,
   and exact zero force (< 1e-14 eV/A) on bulk pure HgTe.
7. Facet-selective surface ligand passivation on {111}-faceted vs {110}-faceted QDs:
   exact coordination and facet classification + exact sp^3 dangling-bond shift spectrum.
8. Wannier90 *_hr.dat round-trip (< 1e-6 eV, including AtomisticSKModel CSR blocks),
   Extended XYZ (Lattice="..." header), and ParaView ASCII VTK STRUCTURED_POINTS export.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg

from kane3d.geometry.fields import generate_composition_field
from kane3d.hamiltonians.atomistic_sk import (
    AtomisticSKModel,
    HALASZ_BALENTS_2012_SP3S_STAR,
    build_zincblende_supercell,
)
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
from kane3d.io.interop import (
    export_vtk_structured_points,
    export_wannier90_hr,
    export_xyz,
    read_wannier90_hr,
)
from kane3d.materials.database import CDTE_NOVIK_2005, HGTE_NOVIK_2005
from kane3d.mechanics.vff_and_ligands import (
    MARTIN_1970_ALPHA_N_M,
    MARTIN_1970_BETA_N_M,
    MARTIN_1970_D0_A,
    N_PER_M_TO_EV_PER_A2,
    _extract_periodic_bonds_and_angles,
    apply_facet_ligand_passivation,
    keating_vff_energy_and_grad,
    keating_vff_relax,
)
from kane3d.observables.auger_and_exciton import (
    COULOMB_E2_OVER_4PI_EPS0_EV_NM,
    MADELUNG_SIMPLE_CUBIC,
    compute_auger_suppression_metrics,
    compute_band_unfolding,
    compute_exciton_binding_coulomb,
    compute_temperature_sweep_eg,
)
from kane3d.schema.spec import GeometrySpec
from kane3d.topology.invariants import compute_berry_curvature_2d
from kane3d.topology.quantum_geometry import (
    compute_berry_curvature_dipole,
    compute_cpge_injection_tensor,
    compute_quantum_geometric_tensor,
    compute_spectral_localizer,
    sancho_rubio_surface_greens_function,
)


# ---------------------------------------------------------------------------
# Helpers: QWZ continuum & real-space finite lattice, BHZ principal layers
# ---------------------------------------------------------------------------

_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_I2 = np.eye(2, dtype=np.complex128)


def _qwz_hamiltonian_and_velocities(kx: float, ky: float, m: float):
    """H_QWZ(k) = sin(kx) sx + sin(ky) sy + (m + cos kx + cos ky) sz and exact dH/dk."""
    h = math.sin(kx) * _SX + math.sin(ky) * _SY + (m + math.cos(kx) + math.cos(ky)) * _SZ
    vx = math.cos(kx) * _SX - math.sin(kx) * _SZ
    vy = math.cos(ky) * _SY - math.sin(ky) * _SZ
    vz = np.zeros((2, 2), dtype=np.complex128)
    return h, vx, vy, vz


def _build_finite_qwz_lattice(L: int, m: float):
    """Build open-boundary finite L x L 2D QWZ Hamiltonian and diagonal X, Y operators."""
    n_sites = L * L
    dim = 2 * n_sites
    H = np.zeros((dim, dim), dtype=np.complex128)
    tx = 0.5 * (_SZ - 1j * _SX)
    ty = 0.5 * (_SZ - 1j * _SY)

    x_diag = np.zeros(dim, dtype=np.float64)
    y_diag = np.zeros(dim, dtype=np.float64)

    for ix in range(L):
        for iy in range(L):
            s = ix * L + iy
            sl = slice(2 * s, 2 * s + 2)
            H[sl, sl] = m * _SZ
            x_diag[sl] = float(ix)
            y_diag[sl] = float(iy)
            if ix + 1 < L:
                sx_n = (ix + 1) * L + iy
                sln = slice(2 * sx_n, 2 * sx_n + 2)
                H[sl, sln] += tx
                H[sln, sl] += tx.conj().T
            if iy + 1 < L:
                sy_n = ix * L + (iy + 1)
                sln = slice(2 * sy_n, 2 * sy_n + 2)
                H[sl, sln] += ty
                H[sln, sl] += ty.conj().T
    return H, x_diag, y_diag


def _bhz_slab_blocks(kx: float, M: float, A: float = 1.0, B: float = 0.5):
    """Return 4x4 principal-layer (H0, H1) along y for 2D BHZ QSH insulator at momentum kx.

    H_BHZ(kx, ky) = [M + 2B(2 - cos kx - cos ky)] (tau_z kron I_2)
                  + A sin(kx) (tau_x kron sigma_z)
                  + A sin(ky) (tau_y kron I_2).
    Inverted QSH phase for -4B < M < 0; trivial insulator for M > 0.
    """
    tau_z_i2 = np.kron(_SZ, _I2)
    tau_x_sz = np.kron(_SX, _SZ)
    tau_y_i2 = np.kron(_SY, _I2)

    H0 = (M + 2.0 * B * (2.0 - math.cos(kx))) * tau_z_i2 + A * math.sin(kx) * tau_x_sz
    # -2B cos(ky) = -B (e^{i ky} + e^{-i ky});  A sin(ky) = (-iA/2) e^{i ky} + (iA/2) e^{-i ky}
    H1 = -B * tau_z_i2 - 0.5j * A * tau_y_i2
    return H0, H1


# ---------------------------------------------------------------------------
# 1. Quantum Geometric Tensor (QGT) on QWZ + multiband + Berry Curvature Dipole
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("m,expected_chern", [(-1.0, +1), (+1.0, -1), (+3.0, 0)])
def test_qgt_qwz_metric_bound_and_chern_matches_fhs(m: float, expected_chern: int) -> None:
    n_k = 24
    ks = np.linspace(0.0, 2.0 * math.pi, n_k, endpoint=False)
    dk = 2.0 * math.pi / n_k

    vecs_grid = np.zeros((n_k, n_k, 2, 2), dtype=np.complex128)
    omega_xy_qgt = np.zeros((n_k, n_k), dtype=np.float64)
    omega_xy_qgt_plaq = np.zeros((n_k, n_k), dtype=np.float64)

    for i, kx in enumerate(ks):
        for j, ky in enumerate(ks):
            h, vx, vy, vz = _qwz_hamiltonian_and_velocities(kx, ky, m)
            evals, evecs = np.linalg.eigh(h)
            vecs_grid[i, j] = evecs

            qgt = compute_quantum_geometric_tensor(
                evals, evecs, vx, vy, vz, occupied_indices=[0], eta_eV=1e-6
            )
            g = qgt["metric_g"]
            om = qgt["berry_curvature"]

            # Symmetry & antisymmetry checks
            np.testing.assert_allclose(g, g.T, atol=1e-14)
            np.testing.assert_allclose(om, -om.T, atol=1e-14)
            np.testing.assert_allclose(qgt["omega_vec"], [om[1, 2], om[2, 0], om[0, 1]], atol=1e-14)

            # Quantum metric g_ab must be positive semi-definite everywhere
            g_eigs = np.linalg.eigvalsh(g)
            assert np.all(g_eigs >= -1e-13)

            # Fundamental quantum-geometry bound: det(g_{2x2}) >= (1/4) Omega_xy^2
            assert qgt["inequality_margin"] >= -1e-12
            assert qgt["trace_bound_margin"] >= -1e-12

            omega_xy_qgt[i, j] = om[0, 1]

            # Evaluate at plaquette center (kx + dk/2, ky + dk/2) for exact comparison with FHS
            hc, vxc, vyc, vzc = _qwz_hamiltonian_and_velocities(kx + 0.5 * dk, ky + 0.5 * dk, m)
            ec, vc = np.linalg.eigh(hc)
            qgt_c = compute_quantum_geometric_tensor(
                ec, vc, vxc, vyc, vzc, occupied_indices=[0], eta_eV=1e-6
            )
            omega_xy_qgt_plaq[i, j] = qgt_c["berry_curvature"][0, 1]

    # Exact integral C = (1 / 2pi) int Omega_xy d^2k == expected_chern (+/-1 or 0)
    chern_qgt = float(np.sum(omega_xy_qgt) * (dk * dk) / (2.0 * math.pi))
    np.testing.assert_allclose(chern_qgt, float(expected_chern), atol=1e-3)

    # Cross-check against FHS plaquette Chern number (invariants.py uses +Im log det(U_x U_y U_x^H U_y^H)
    # which equals -Omega_xy^{Kubo} by link sign convention)
    omega_fhs, chern_fhs = compute_berry_curvature_2d(
        vecs_grid, occupied_indices=[0], area_element=dk * dk
    )
    np.testing.assert_allclose(chern_qgt, -chern_fhs, atol=1e-3)
    np.testing.assert_allclose(abs(chern_qgt), abs(chern_fhs), atol=1e-3)
    # Pointwise agreement at plaquette centers to O(dk^2)
    assert np.corrcoef(omega_xy_qgt_plaq.ravel(), (-omega_fhs).ravel())[0, 1] > 0.999 or expected_chern == 0


def test_qgt_multiband_strict_inequality_and_bcd_symmetry() -> None:
    # Random 4-band gapped Hermitian system verifying strict multiband det(g) - 1/4 Omega^2 >= 0
    rng = np.random.default_rng(77)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = 0.5 * (A + A.conj().T) + np.diag([-2.0, -1.5, 1.5, 2.5])
    vs = []
    for _ in range(3):
        B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        vs.append(0.5 * (B + B.conj().T))
    evals, evecs = np.linalg.eigh(H)
    qgt = compute_quantum_geometric_tensor(
        evals, evecs, vs[0], vs[1], vs[2], occupied_indices=[0, 1], eta_eV=1e-6
    )
    assert np.all(np.linalg.eigvalsh(qgt["metric_g"]) >= -1e-13)
    assert qgt["inequality_margin"] > 0.0
    assert np.all(qgt["inequality_margins_all"] > 0.0)

    # Berry Curvature Dipole (BCD) symmetry test on a 3D periodic mesh:
    # 1. Centrosymmetric: E(-k)=E(k), Omega(-k)=+Omega(k) => D_ab == 0 identically
    # 2. Inversion-broken TR-symmetric: E(-k)=E(k), Omega(-k)=-Omega(k) => D_ab != 0!
    nk = 16
    ks = np.linspace(-math.pi, math.pi, nk, endpoint=False)
    dk = 2.0 * math.pi / nk
    KX, KY, KZ = np.meshgrid(ks, ks, ks, indexing="ij")
    E_grid = -0.3 * (np.cos(KX) + np.cos(KY) + np.cos(KZ))  # Even in k

    omega_even = np.zeros((nk, nk, nk, 1, 3), dtype=np.float64)
    omega_even[..., 0, 2] = np.cos(KX) * np.cos(KY)  # Inversion-even Berry curvature
    bcd_sym = compute_berry_curvature_dipole(
        omega_even, E_grid[..., None], fermi_eV=0.1, k_grid_spacing_nm_inv=dk, temperature_K=50.0
    )
    assert np.max(np.abs(bcd_sym["bcd_tensor"])) < 1e-13

    omega_odd = np.zeros((nk, nk, nk, 1, 3), dtype=np.float64)
    omega_odd[..., 0, 2] = np.sin(KX) * np.cos(KY)  # TR-symmetric, inversion-broken Berry curvature
    bcd_tr = compute_berry_curvature_dipole(
        omega_odd, E_grid[..., None], fermi_eV=0.1, k_grid_spacing_nm_inv=dk, temperature_K=50.0
    )
    # D_{xz} = int (-df/dE) (0.3 sin kx) (sin kx cos ky) != 0
    assert abs(bcd_tr["bcd_tensor"][0, 2]) > 1e-4


# ---------------------------------------------------------------------------
# 2. CPGE injection tensor: zero in centrosymmetric {100} cage, nonzero in <111> tetrahedral QD
# ---------------------------------------------------------------------------

def test_cpge_vanishes_in_centrosymmetric_cage_and_nonzero_in_tetrahedral_qd() -> None:
    # 1. Centrosymmetric {100} cage (200_cage, include_bia=False) -> exact PT symmetry
    spec_cage = GeometrySpec(
        morphology="200_cage", a_nm=10.0, xbar=0.30, w_inter_nm=0.6, grid_n=24
    )
    cf_cage = generate_composition_field(spec_cage)
    model_cage = PlaneWaveKane8(
        cf_cage,
        HGTE_NOVIK_2005,
        CDTE_NOVIK_2005,
        M=2,
        ordering="burt_foreman",
        include_strain=False,
        include_bia=False,
    )

    # 2. Non-centrosymmetric <111> tetrahedral QD (with zincblende BIA enabled as in real HgTe/CdTe)
    spec_tet = GeometrySpec(
        morphology="tetrahedral_qd", a_nm=10.0, xbar=0.55, w_inter_nm=0.5, grid_n=24
    )
    cf_tet = generate_composition_field(spec_tet)
    model_tet = PlaneWaveKane8(
        cf_tet,
        HGTE_NOVIK_2005,
        CDTE_NOVIK_2005,
        M=2,
        ordering="burt_foreman",
        include_strain=False,
        include_bia=True,
    )

    k_probe = (0.14, 0.21, 0.08)
    photon_grid = np.linspace(0.05, 1.20, 120)

    # Solve both at k_probe with a clean window around charge neutrality (6 * n_pw)
    for tag, model in (("cage", model_cage), ("tet", model_tet)):
        H = model.build_matrix(k_probe)
        vx, vy, vz = model.velocity_matrices(k_probe)
        n_occ = 6 * model.n_pw
        lo = max(0, n_occ - 12)
        hi = min(model.dim - 1, n_occ + 11)
        evals, evecs = linalg.eigh(H, driver="evr", subset_by_index=[lo, hi], check_finite=False)
        vbm_idx = (n_occ - 1) - lo
        cbm_idx = n_occ - lo
        ef = 0.5 * (float(evals[vbm_idx]) + float(evals[cbm_idx]))

        res = compute_cpge_injection_tensor(
            evals,
            evecs,
            vx,
            vy,
            vz,
            fermi_eV=ef,
            photon_eV_grid=photon_grid,
            broadening_eV=0.02,
            cell_volume_nm3=model.a_nm**3,
        )
        if tag == "cage":
            # Exact PT symmetry enforces identical cancellation (< 1e-12 in geometric tensor)
            beta_cage_raw = float(np.max(np.abs(res["beta_raw_nm_per_eV"])))
            assert beta_cage_raw < 1e-12
        else:
            beta_tet_raw = float(np.max(np.abs(res["beta_raw_nm_per_eV"])))
            assert beta_tet_raw > 1e-4
            assert res["max_abs_beta_SI"] > 1e6
            assert beta_tet_raw / max(beta_cage_raw, 1e-30) > 1e10

    # Also verify tetrahedral QD WITHOUT BIA (purely geometric <111> inversion breaking!) gives nonzero CPGE
    model_tet_nobia = PlaneWaveKane8(
        cf_tet,
        HGTE_NOVIK_2005,
        CDTE_NOVIK_2005,
        M=2,
        ordering="burt_foreman",
        include_strain=False,
        include_bia=False,
    )
    H_nb = model_tet_nobia.build_matrix(k_probe)
    vx_nb, vy_nb, vz_nb = model_tet_nobia.velocity_matrices(k_probe)
    n_occ = 6 * model_tet_nobia.n_pw
    evals_nb, evecs_nb = linalg.eigh(
        H_nb, driver="evr", subset_by_index=[n_occ - 12, n_occ + 11], check_finite=False
    )
    ef_nb = 0.5 * (float(evals_nb[11]) + float(evals_nb[12]))
    res_nb = compute_cpge_injection_tensor(
        evals_nb,
        evecs_nb,
        vx_nb,
        vy_nb,
        vz_nb,
        fermi_eV=ef_nb,
        photon_eV_grid=photon_grid,
        broadening_eV=0.02,
        cell_volume_nm3=model_tet_nobia.a_nm**3,
    )
    assert float(np.max(np.abs(res_nb["beta_raw_nm_per_eV"]))) > 1e-5


# ---------------------------------------------------------------------------
# 3. Sancho-Rubio Surface Green's Function on 2D BHZ TI slab
# ---------------------------------------------------------------------------

def test_sancho_rubio_bhz_dirac_surface_peak_inverted_vs_trivial() -> None:
    energies = np.linspace(-0.8, 0.8, 81)
    idx_zero = int(np.argmin(np.abs(energies)))
    assert abs(energies[idx_zero]) < 1e-14

    # Inverted QSH regime (M = -0.5 < 0, B = 0.5, A = 1.0): helical Dirac cone at kx=0, E=0
    H0_inv, H1_inv = _bhz_slab_blocks(kx=0.0, M=-0.5, A=1.0, B=0.5)
    res_inv = sancho_rubio_surface_greens_function(
        H0_inv, H1_inv, energies, eta=5e-3, max_iter=80, tol=1e-11
    )
    assert res_inv["converged"] is True
    assert np.all(res_inv["A_surf"] >= 0.0)
    assert np.all(res_inv["A_bulk"] >= 0.0)
    # Sharp mid-gap Dirac surface state peak at E=0 while bulk is gapped
    a_surf_0_inv = float(res_inv["A_surf"][idx_zero])
    a_bulk_0_inv = float(res_inv["A_bulk"][idx_zero])
    assert a_surf_0_inv > 50.0 * a_bulk_0_inv
    assert a_surf_0_inv > 50.0
    # Both top and bottom surfaces host the helical edge state
    np.testing.assert_allclose(res_inv["A_surf"][idx_zero], res_inv["A_surf_bot"][idx_zero], rtol=1e-6)

    # Trivial insulator regime (M = +0.5 > 0): bulk gap with NO mid-gap surface state
    H0_triv, H1_triv = _bhz_slab_blocks(kx=0.0, M=+0.5, A=1.0, B=0.5)
    res_triv = sancho_rubio_surface_greens_function(
        H0_triv, H1_triv, energies, eta=5e-3, max_iter=80, tol=1e-11
    )
    assert res_triv["converged"] is True
    a_surf_0_triv = float(res_triv["A_surf"][idx_zero])
    assert a_surf_0_triv < 0.05
    assert a_surf_0_inv > 1000.0 * a_surf_0_triv

    # Analytic 1D tight-binding chain benchmark (H0=0, H1=-t, t=1):
    # A_bulk(0) = 1 / (2*pi*t) * 2 = 1 / (2*pi) * ... wait: 1 / (pi * sqrt(4t^2 - E^2)) = 1 / (2*pi)
    # A_surf(0) = sqrt(4t^2 - E^2) / (2*pi*t^2) = 1 / pi
    res_1d = sancho_rubio_surface_greens_function(
        np.array([[0.0]]), np.array([[-1.0]]), np.array([0.0]), eta=1e-4
    )
    np.testing.assert_allclose(res_1d["A_bulk"][0], 1.0 / (2.0 * math.pi), rtol=1e-3)
    np.testing.assert_allclose(res_1d["A_surf"][0], 1.0 / math.pi, rtol=1e-3)


# ---------------------------------------------------------------------------
# 4. Clifford Spectral Localizer on finite 2D QWZ open-boundary lattice (+ 3D)
# ---------------------------------------------------------------------------

def test_spectral_localizer_2d_qwz_indices_and_boundary_gap_closing() -> None:
    L = 10
    center = 0.5 * (L - 1)  # 4.5

    # Topological m = -1 and m = +1: opposite non-zero integer Chern indices inside bulk
    H_neg, X, Y = _build_finite_qwz_lattice(L=L, m=-1.0)
    H_pos, _, _ = _build_finite_qwz_lattice(L=L, m=+1.0)
    H_triv, _, _ = _build_finite_qwz_lattice(L=L, m=+3.0)

    loc_neg_bulk = compute_spectral_localizer(H_neg, X, Y, x0=center, y0=center, E0=0.0, kappa=0.25)
    loc_pos_bulk = compute_spectral_localizer(H_pos, X, Y, x0=center, y0=center, E0=0.0, kappa=0.25)
    loc_triv_bulk = compute_spectral_localizer(H_triv, X, Y, x0=center, y0=center, E0=0.0, kappa=0.25)
    loc_neg_out = compute_spectral_localizer(H_neg, X, Y, x0=-5.0, y0=center, E0=0.0, kappa=0.25)

    assert abs(loc_neg_bulk["local_index"]) == pytest.approx(1.0, abs=1e-12)
    assert abs(loc_pos_bulk["local_index"]) == pytest.approx(1.0, abs=1e-12)
    assert loc_neg_bulk["local_index"] == pytest.approx(-loc_pos_bulk["local_index"], abs=1e-12)
    assert loc_triv_bulk["local_index"] == pytest.approx(0.0, abs=1e-12)
    assert loc_neg_out["local_index"] == pytest.approx(0.0, abs=1e-12)

    # Scan across the open boundary x0 in [-2, center]: gap MUST close near the edge (x0 ~ 0)
    xs = np.linspace(-2.0, center, 19)
    gaps = [
        compute_spectral_localizer(H_neg, X, Y, x0=float(x), y0=center, E0=0.0, kappa=0.25)["localizer_gap"]
        for x in xs
    ]
    edge_min_gap = min(gaps)
    bulk_gap = loc_neg_bulk["localizer_gap"]
    assert bulk_gap > 0.3
    assert edge_min_gap < 0.25 * bulk_gap

    # 3D Dirac-Clifford localizer sanity check (gap & symmetry)
    Z_zero = np.zeros_like(X)
    loc_3d = compute_spectral_localizer(H_triv[:16, :16], X[:16], Y[:16], Z_zero[:16], kappa=0.2)
    assert loc_3d["dimension"] == 3
    assert loc_3d["localizer_gap"] > 0.0


# ---------------------------------------------------------------------------
# 5. Exciton Coulomb + Auger suppression + Temperature sweep + Band unfolding
# ---------------------------------------------------------------------------

def test_exciton_coulomb_analytic_gaussian_and_madelung_correction() -> None:
    # Exact analytical test: identical 3D Gaussian envelope psi(r) ~ exp(-r^2 / (2 * sigma^2))
    # => density rho(r) = (pi * sigma^2)^(-3/2) exp(-r^2 / sigma^2),
    # exact isolated Coulomb integral: J_exact = (e^2 / (4 pi eps0 eps_eff)) * sqrt(2/pi) / sigma!
    M = 4
    rng = np.arange(-M, M + 1, dtype=np.int64)
    gx, gy, gz = np.meshgrid(rng, rng, rng, indexing="ij")
    n_vecs = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    a_nm = 20.0
    eps_eff = 15.2
    sigma_nm = 2.0  # sigma / a = 0.10 => well-isolated in box

    G_vecs = (2.0 * math.pi / a_nm) * n_vecs.astype(np.float64)
    # Fourier transform of psi(r) ~ exp(-r^2/(2 sigma^2)) is c(G) ~ exp(-0.5 * G^2 * sigma^2)
    c_G = np.exp(-0.5 * np.sum(G_vecs**2, axis=1) * (sigma_nm**2))
    c_G /= np.linalg.norm(c_G)
    psi = np.zeros((len(n_vecs), 8), dtype=np.complex128)
    psi[:, 0] = c_G
    psi_flat = psi.ravel()

    res = compute_exciton_binding_coulomb(psi_flat, psi_flat, n_vecs, a_nm=a_nm, eps_eff=eps_eff)
    j_exact = (COULOMB_E2_OVER_4PI_EPS0_EV_NM / eps_eff) * math.sqrt(2.0 / math.pi) / sigma_nm
    expected_madelung = (COULOMB_E2_OVER_4PI_EPS0_EV_NM / eps_eff) * MADELUNG_SIMPLE_CUBIC / a_nm

    np.testing.assert_allclose(res["madelung_correction_eV"], expected_madelung, rtol=1e-12)
    assert res["raw_coulomb_eV"] > 0.0
    assert res["binding_energy_eV"] > res["raw_coulomb_eV"]
    # Isolated binding energy with Madelung correction matches exact continuum Gaussian within 2%!
    np.testing.assert_allclose(res["binding_energy_eV"], j_exact, rtol=0.02)


def test_auger_suppression_smooth_vs_sharp_interface_qd() -> None:
    # Build identical spherical HgTe/CdTe QDs with sharp (w=0.0 nm) vs smooth graded (w=0.8 nm) interface
    cf_sharp = generate_composition_field(
        GeometrySpec(morphology="spherical_qd", a_nm=10.0, xbar=0.55, w_inter_nm=0.0, grid_n=32)
    )
    cf_smooth = generate_composition_field(
        GeometrySpec(morphology="spherical_qd", a_nm=10.0, xbar=0.55, w_inter_nm=0.8, grid_n=32)
    )

    m_sharp = PlaneWaveKane8(
        cf_sharp, HGTE_NOVIK_2005, CDTE_NOVIK_2005, M=3, ordering="burt_foreman", include_strain=False
    )
    m_smooth = PlaneWaveKane8(
        cf_smooth, HGTE_NOVIK_2005, CDTE_NOVIK_2005, M=3, ordering="burt_foreman", include_strain=False
    )

    n_occ = 6 * m_sharp.n_pw
    _, v_sharp = linalg.eigh(
        m_sharp.build_matrix((0.0, 0.0, 0.0)),
        driver="evr",
        subset_by_index=[n_occ - 4, n_occ + 3],
        check_finite=False,
    )
    _, v_smooth = linalg.eigh(
        m_smooth.build_matrix((0.0, 0.0, 0.0)),
        driver="evr",
        subset_by_index=[n_occ - 4, n_occ + 3],
        check_finite=False,
    )

    # Evaluate Vaxenburg-Efros-Rodina high-k tail on confined CBM electron doublet [4, 5]
    aug_sharp = compute_auger_suppression_metrics(
        v_sharp, m_sharp.n_vecs, a_nm=10.0, band_indices=[4, 5], k_cutoff_nm_inv=1.5
    )
    aug_smooth = compute_auger_suppression_metrics(
        v_smooth, m_smooth.n_vecs, a_nm=10.0, band_indices=[4, 5], k_cutoff_nm_inv=1.5
    )

    # Smooth confinement strictly suppresses high-k Fourier tail, gradient norm, and relative Auger rate
    assert aug_smooth["high_k_tail_mean"] < aug_sharp["high_k_tail_mean"]
    assert aug_smooth["grad_norm_sq_mean"] < aug_sharp["grad_norm_sq_mean"]
    assert aug_smooth["relative_auger_rate"] < aug_sharp["relative_auger_rate"]

    # Also compute exciton Coulomb binding between CBM electron (idx 4) and VBM hole (idx 3)
    exc = compute_exciton_binding_coulomb(
        v_smooth[:, 4], v_smooth[:, 3], m_smooth.n_vecs, a_nm=10.0, eps_eff=15.2
    )
    assert exc["binding_energy_eV"] > 0.01  # > 10 meV for 10 nm QD


def test_temperature_sweep_eg_crossover_and_band_unfolding() -> None:
    # 7.2 nm HgTe/CdTe 1D quantum well: inverted at 4 K, crosses into normal regime upon heating to 300 K!
    cf_qw = generate_composition_field(
        GeometrySpec(morphology="1d_qw", a_nm=24.0, qw_well_nm=7.2, w_inter_nm=0.4, grid_n=48)
    )
    temps = np.array([4.0, 75.0, 150.0, 225.0, 300.0])
    sweep = compute_temperature_sweep_eg(
        cf_qw,
        HGTE_NOVIK_2005,
        CDTE_NOVIK_2005,
        temperatures_K=temps,
        M=6,
        ordering="burt_foreman",
        include_strain=False,
    )
    assert sweep["signed_gap_eV"][0] < 0.0
    assert sweep["signed_gap_eV"][-1] > 0.0
    assert bool(sweep["is_inverted"][0]) is True
    assert bool(sweep["is_inverted"][-1]) is False
    assert sweep["crossover_T_K"] is not None
    assert 4.0 < sweep["crossover_T_K"] < 300.0
    # Signed gap increases monotonically with temperature (positive HgTe dEg/dT)
    assert np.all(np.diff(sweep["signed_gap_eV"]) > 0.0)

    # Popescu-Zunger band unfolding sum rule & homogeneous bulk exact dispersion check
    # Use kz = 0.13 != 0 to lift exact +Gz / -Gz mirror degeneracy in homogeneous bulk
    cf_bulk = generate_composition_field(
        GeometrySpec(morphology="1d_qw", a_nm=10.0, xbar=0.0, w_inter_nm=0.0, grid_n=16)
    )
    m_bulk = PlaneWaveKane8(
        cf_bulk, HGTE_NOVIK_2005, CDTE_NOVIK_2005, M=2, include_strain=False
    )
    k_bulk = (0.1, 0.0, 0.13)
    evals, evecs = np.linalg.eigh(m_bulk.build_matrix(k_bulk))
    e_grid = np.linspace(float(evals.min()) - 0.5, float(evals.max()) + 0.5, 601)
    unf = compute_band_unfolding(
        evecs, evals, m_bulk.n_vecs, k_frac=k_bulk, energy_grid=e_grid, broadening_eV=0.02, a_nm=10.0
    )
    # Exact Popescu-Zunger weight normalization: sum_G P_n(K + G) == 1 for every band
    np.testing.assert_allclose(np.sum(unf["weights"], axis=0), np.ones(len(evals)), atol=1e-13)
    # Total integrated spectral function equals total band count
    total_int = float(np.trapezoid(np.sum(unf["spectral_function"], axis=0), e_grid))
    np.testing.assert_allclose(total_int, float(len(evals)), rtol=1e-4)
    # In homogeneous bulk with non-degenerate |k+G|, every state unfolds cleanly onto a single G vector
    assert float(np.max(np.abs(unf["weights"] * (1.0 - unf["weights"])))) < 1e-12


# ---------------------------------------------------------------------------
# 6. Keating VFF relaxation: analytic gradient, n=2 HgTe/CdTe supercell, bulk zero force
# ---------------------------------------------------------------------------

def test_keating_vff_bulk_zero_force_grad_check_and_supercell_relax() -> None:
    # 1. Pure bulk HgTe: exact zero net force (< 1e-14 eV/A) by tetrahedral symmetry
    sc_bulk = build_zincblende_supercell("bulk", n=2, bulk_cation="Hg")
    res_bulk = keating_vff_relax(sc_bulk, max_iter=30, tol=1e-6)
    assert res_bulk["max_force_init_eV_A"] < 1e-14
    assert res_bulk["max_force_final_eV_A"] < 1e-14
    assert res_bulk["iterations"] == 0

    # 2. Analytic gradient check via central finite differences on a distorted n=2 HgTe/CdTe supercell
    sc_het = build_zincblende_supercell("200_cage", n=2, xbar=0.35, require_two_phase=True)
    bond_i, bond_j, bond_T, angles_ijk, ang_meta = _extract_periodic_bonds_and_angles(sc_het)
    angle_b1 = ang_meta[:, 0].astype(np.int64)
    angle_b2 = ang_meta[:, 1].astype(np.int64)
    angle_T1 = ang_meta[:, 2:5]
    angle_T2 = ang_meta[:, 5:8]

    sp_atom = [sc_het.species[int(c)] for c in sc_het.species_codes]
    b_alpha = np.array(
        [
            MARTIN_1970_ALPHA_N_M[(sp_atom[i], sp_atom[j]) if (sp_atom[i], sp_atom[j]) in MARTIN_1970_ALPHA_N_M else (sp_atom[j], sp_atom[i])]
            * N_PER_M_TO_EV_PER_A2
            for i, j in zip(bond_i, bond_j)
        ]
    )
    b_beta = np.array(
        [
            MARTIN_1970_BETA_N_M[(sp_atom[i], sp_atom[j]) if (sp_atom[i], sp_atom[j]) in MARTIN_1970_BETA_N_M else (sp_atom[j], sp_atom[i])]
            * N_PER_M_TO_EV_PER_A2
            for i, j in zip(bond_i, bond_j)
        ]
    )
    b_d0 = np.array(
        [
            MARTIN_1970_D0_A[(sp_atom[i], sp_atom[j]) if (sp_atom[i], sp_atom[j]) in MARTIN_1970_D0_A else (sp_atom[j], sp_atom[i])]
            for i, j in zip(bond_i, bond_j)
        ]
    )
    ang_beta = np.sqrt(b_beta[angle_b1] * b_beta[angle_b2])
    ang_d1 = b_d0[angle_b1]
    ang_d2 = b_d0[angle_b2]

    rng = np.random.default_rng(123)
    r_test = sc_het.frac @ sc_het.vectors_A + rng.normal(scale=0.02, size=(sc_het.n_atoms, 3))
    _, grad_ana = keating_vff_energy_and_grad(
        r_test, bond_i, bond_j, bond_T, b_alpha, b_d0, angles_ijk, angle_T1, angle_T2, ang_beta, ang_d1, ang_d2
    )
    eps_fd = 1e-6
    for atom_idx in (0, 5, 17, 33):
        for comp in range(3):
            rp = r_test.copy()
            rm = r_test.copy()
            rp[atom_idx, comp] += eps_fd
            rm[atom_idx, comp] -= eps_fd
            ep, _ = keating_vff_energy_and_grad(
                rp, bond_i, bond_j, bond_T, b_alpha, b_d0, angles_ijk, angle_T1, angle_T2, ang_beta, ang_d1, ang_d2
            )
            em, _ = keating_vff_energy_and_grad(
                rm, bond_i, bond_j, bond_T, b_alpha, b_d0, angles_ijk, angle_T1, angle_T2, ang_beta, ang_d1, ang_d2
            )
            fd = (ep - em) / (2.0 * eps_fd)
            np.testing.assert_allclose(grad_ana[atom_idx, comp], fd, atol=1e-7, rtol=1e-6)

    # 3. Full Keating VFF relaxation on coherent n=2 HgTe/CdTe supercell
    res_het = keating_vff_relax(sc_het, max_iter=120, tol=1e-5)
    assert res_het["energy_init_eV"] > 0.0
    assert res_het["energy_final_eV"] < res_het["energy_init_eV"]
    assert res_het["energy_drop_eV"] < 0.0
    assert res_het["max_force_final_eV_A"] < 1e-4
    assert res_het["converged"] is True
    # Local strain diagnostics populated and finite
    assert res_het["hydrostatic_strain"].shape == (sc_het.n_atoms,)
    assert res_het["tetragonal_strain"].shape == (sc_het.n_atoms,)
    assert np.all(np.isfinite(res_het["local_strain_tensor"]))


# ---------------------------------------------------------------------------
# 7. Facet-selective surface ligand passivation ({111} polar vs {110} non-polar)
# ---------------------------------------------------------------------------

def test_facet_ligand_passivation_identifies_111_vs_110_and_shifts_dangling_bonds() -> None:
    # Build finite {111}-faceted tetrahedral HgTe QD cluster (extract_core=True)
    sc_tet = build_zincblende_supercell("tetrahedral_qd", n=4, xbar=0.70, require_two_phase=True)
    pass_tet = apply_facet_ligand_passivation(sc_tet, extract_core=True, ligand="thiol")

    assert len(pass_tet["surface_indices"]) > 0
    assert pass_tet["facet_counts"].get("bulk", 0) > 0
    assert pass_tet["facet_counts"].get("111_polar", 0) > 0

    # Build finite {110}-faceted rhombic dodecahedral HgTe QD cluster (110_edge core!)
    sc_110 = build_zincblende_supercell("110_edge", n=4, xbar=0.45, require_two_phase=True)
    pass_110 = apply_facet_ligand_passivation(sc_110, extract_core=True, ligand="thiol")

    assert len(pass_110["surface_indices"]) > 0
    assert pass_110["facet_counts"].get("110_nonpolar", 0) > 0
    # Non-polar {110} facets host both cation (Hg) and anion (Te) surface sites
    assert pass_110["site_class_counts"].get("110_nonpolar_Hg", 0) > 0
    assert pass_110["site_class_counts"].get("110_nonpolar_Te", 0) > 0

    # Verify exact sp^3 dangling-bond projector properties on delta_H_diag and delta_H_sparse:
    # 1. Bulk atoms (z == 4) receive ZERO passivation shift
    ldim = 10  # sp3s* with spin
    diag = pass_110["delta_H_diag"]
    mat_sp = pass_110["delta_H_sparse"]
    np.testing.assert_allclose(mat_sp.diagonal(), diag, atol=1e-14)

    bulk_atoms = np.flatnonzero(pass_110["coordination"] == 4)
    for bi in bulk_atoms[:10]:
        sl = slice(bi * ldim, (bi + 1) * ldim)
        np.testing.assert_allclose(diag[sl], 0.0, atol=1e-15)

    # 2. For any z==3 surface atom (1 dangling bond), the 10x10 local block of delta_H_sparse
    #    has EXACTLY 2 eigenvalues equal to applied_shifts_eV[i] (spin up/dn dangling hybrid)
    #    and 8 eigenvalues equal to 0.0 (3 intact sp^3 back-bonds + s*, all spin-doubled)!
    z3_atoms = np.flatnonzero(pass_110["coordination"] == 3)
    assert z3_atoms.size > 0
    for si in z3_atoms[:8]:
        dE = float(pass_110["applied_shifts_eV"][si])
        assert dE != 0.0
        sl = slice(si * ldim, (si + 1) * ldim)
        local_blk = mat_sp[sl, sl].toarray()
        ev = np.sort(np.linalg.eigvalsh(local_blk))
        expected = np.sort(np.array([dE, dE] + [0.0] * 8))
        np.testing.assert_allclose(ev, expected, atol=1e-13)


# ---------------------------------------------------------------------------
# 8. Interoperability: Wannier90 *_hr.dat round-trip, Extended XYZ, ParaView VTK
# ---------------------------------------------------------------------------

def test_interop_wannier90_xyz_and_vtk_exports(tmp_path: Path) -> None:
    # 1. Wannier90 *_hr.dat round-trip on complex Hermitian blocks with multi-line degeneracies
    rng = np.random.default_rng(2026)
    num_wann = 4
    r_vecs = [(rx, ry, rz) for rx in (-1, 0, 1) for ry in (-1, 0, 1) for rz in (0, 1)]  # 18 R-pts (>15/line!)
    h_blocks = {}
    degen_map = {}
    for idx, r in enumerate(r_vecs):
        m = rng.normal(size=(num_wann, num_wann)) + 1j * rng.normal(size=(num_wann, num_wann))
        h_blocks[r] = m
        degen_map[r] = 1 + (idx % 3)

    hr_path = tmp_path / "test_tb_hr.dat"
    export_wannier90_hr(
        hr_path, h_blocks, num_wann=num_wann, header="kane3d unit test", degeneracy=degen_map
    )
    parsed = read_wannier90_hr(hr_path)
    assert parsed["header"] == "kane3d unit test"
    assert parsed["num_wann"] == num_wann
    assert parsed["nrpts"] == len(r_vecs)
    for idx, r in enumerate(sorted(r_vecs)):
        assert int(parsed["degeneracy"][idx]) == degen_map[r]
        np.testing.assert_allclose(parsed["H_blocks"][r], h_blocks[r], atol=1e-9)

    # 1b. Direct sparse CSR export from AtomisticSKModel (n=1 bulk HgTe, 80 orbitals)
    model_sk = AtomisticSKModel.from_morphology("bulk", n=1, params=HALASZ_BALENTS_2012_SP3S_STAR)
    sk_blocks = model_sk.real_space_blocks()
    sk_hr_path = tmp_path / "hgte_sk_hr.dat"
    export_wannier90_hr(sk_hr_path, sk_blocks, num_wann=model_sk.dimension)
    sk_read = read_wannier90_hr(sk_hr_path)
    assert sk_read["num_wann"] == model_sk.dimension
    assert sk_read["nrpts"] == len(sk_blocks)
    for r_key, blk_csr in sk_blocks.items():
        max_diff = float(np.max(np.abs(sk_read["H_blocks"][r_key] - blk_csr.toarray())))
        assert max_diff < 1e-6

    # 2. Extended XYZ export (both AtomisticSupercell and raw coords)
    sc = build_zincblende_supercell("200_cage", n=2, xbar=0.25)
    xyz_path = tmp_path / "hgte_cdte_cage.xyz"
    export_xyz(xyz_path, sc, comment="morphology=200_cage")
    xyz_lines = xyz_path.read_text(encoding="utf-8").splitlines()
    assert int(xyz_lines[0].strip()) == sc.n_atoms
    assert 'Lattice="' in xyz_lines[1]
    assert "Properties=species:S:1:pos:R:3" in xyz_lines[1]
    assert "morphology=200_cage" in xyz_lines[1]
    assert len(xyz_lines) == sc.n_atoms + 2
    first_tokens = xyz_lines[2].split()
    assert first_tokens[0] in sc.species
    assert len(first_tokens) == 4

    # 3. ParaView Legacy ASCII VTK STRUCTURED_POINTS export & Fortran-order verification
    nx, ny, nz = 4, 5, 6
    x_idx, y_idx, z_idx = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nz, dtype=np.float64),
        indexing="ij",
    )
    chi_field = x_idx + 10.0 * y_idx + 100.0 * z_idx
    psi2_field = np.exp(-0.1 * (x_idx**2 + y_idx**2 + z_idx**2))
    vtk_path = tmp_path / "fields.vtk"
    export_vtk_structured_points(
        vtk_path,
        {"chi": chi_field, "psi2": psi2_field},
        a_nm=(8.0, 10.0, 12.0),
    )
    vtk_text = vtk_path.read_text(encoding="utf-8")
    assert "# vtk DataFile Version 3.0" in vtk_text
    assert "DATASET STRUCTURED_POINTS" in vtk_text
    assert f"DIMENSIONS {nx} {ny} {nz}" in vtk_text
    assert "SPACING 2 2 2" in vtk_text
    assert f"POINT_DATA {nx * ny * nz}" in vtk_text
    assert "SCALARS chi double 1" in vtk_text
    assert "SCALARS psi2 double 1" in vtk_text

    # Parse back the chi values and verify exact Fortran (x-fastest) ordering
    lines = vtk_text.splitlines()
    start_chi = lines.index("SCALARS chi double 1") + 2
    start_psi = lines.index("SCALARS psi2 double 1")
    chi_vals = np.array([float(tok) for ln in lines[start_chi:start_psi] for tok in ln.split()])
    assert chi_vals.size == nx * ny * nz
    np.testing.assert_allclose(chi_vals.reshape((nx, ny, nz), order="F"), chi_field, atol=1e-9)
