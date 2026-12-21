"""Verification suite for matrix-free Chebyshev KPM (Mode A) and streamed CheFSI (Mode B).

Covers:
1. Exact Jackson kernel positivity, monotonicity, and unit normalization (1.000 +- 1e-3).
2. Exact Chebyshev double-moment identity (<1e-12) and exact 2x-moments-per-matvec count
   for both even and odd ``n_moments`` on a lightweight ``AtomisticSKModel`` stencil wrapper.
3. KPM DOS, per-atom DOS, core/wall ``site_mask`` LDOS, and gap estimation vs exact
   ``AtomisticSKModel`` ``n=2`` and ``n=3`` ``200_cage`` spectra (plus gapless metal check).
4. Jackson-damped bandpass Chebyshev filter profile (positivity, peak at ``target_eV``,
   out-of-band rejection).
5. Column-streamed CheFSI (``solve_chefsi_streamed``) convergence to exact interior
   band-edge eigenvalues (<1e-4 eV residual in c64, <1e-10 eV in c128) on ``n=2``
   ``200_cage``, Kramers doublet fidelity, multi-slab ``accumulate_on_host=True`` vs
   ``False`` parity, and 101.2M-atom L4 VRAM auto-switch threshold.
6. Automatic parity tests against real ``MatrixFreeZincblendeStencil`` (when
   ``kane3d.gpu_tb.stencil_cuda`` is importable) on ``n=2`` and ``n=3`` ``200_cage``
   (Gamma, non-Gamma, and ``sp3d5s*+SOC``).
7. End-to-end GPU code-path verification via a lightweight CuPy shim exercising every
   GPU helper, pinned-slab D2H/H2D streaming, 2-vector Lanczos tightening, and VRAM
   auto-threshold switching locally without requiring physical CUDA hardware.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import pytest

from kane3d.gpu_tb import compute_kpm_dos, solve_chefsi_streamed
from kane3d.gpu_tb.kpm_and_chefsi import (
    CheFSIResult,
    KPMResult,
    MatrixFreeStencilProtocol,
    _should_accumulate_on_host,
    bandpass_chebyshev_coeffs,
    jackson_kernel,
    reconstruct_kpm_dos,
)
from kane3d.hamiltonians.atomistic_sk import (
    HALASZ_BALENTS_2012_SP3S_STAR,
    HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE,
    AtomisticSKModel,
)

try:
    from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
    _HAS_STENCIL_CUDA = True
except ImportError:
    MatrixFreeZincblendeStencil = None  # type: ignore[assignment]
    _HAS_STENCIL_CUDA = False


# ---------------------------------------------------------------------------
# Lightweight Hermitian TB wrapper around AtomisticSKModel implementing protocol
# ---------------------------------------------------------------------------

class AtomisticSKStencilWrapper:
    """Protocol-compliant Hermitian TB wrapper around ``AtomisticSKModel``."""

    has_gpu: bool = False

    def __init__(
        self,
        model: AtomisticSKModel,
        k_frac: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.model = model
        self.k_frac = tuple(float(x) for x in k_frac)
        self.H_c128 = model.hamiltonian(self.k_frac, sparse=True).tocsr()
        self.H_c64 = self.H_c128.astype(np.complex64)

        self.dimension: int = int(model.dimension)
        self.n_atoms: int = int(model.n_atoms)
        self.local_dim: int = int(model.local_dim)
        nx, ny, nz = (int(r) for r in model.geometry.repeat)
        self.grid_shape: Tuple[int, int, int] = (2 * nx, 2 * ny, nz)
        self.n_prim: int = int(2 * nx * 2 * ny * nz)
        counts = model.geometry.report.get("species_counts", {})
        n_cd = int(counts.get("Cd", 0))
        n_hg = int(counts.get("Hg", 0))
        self.xbar_actual: float = float(n_cd) / float(max(1, n_cd + n_hg))

        # Tight Gershgorin bounds from sparse CSR H
        diag = self.H_c128.diagonal().real
        abs_row_sum = np.asarray(np.abs(self.H_c128).sum(axis=1)).reshape(-1) - np.abs(diag)
        lo = float(np.min(diag - abs_row_sum))
        hi = float(np.max(diag + abs_row_sum))
        pad = 0.02 * (hi - lo)
        self._bounds: Tuple[float, float] = (lo - pad, hi + pad)

    def estimate_spectral_bounds(self) -> Tuple[float, float]:
        return self._bounds

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x)
        if arr.dtype == np.complex64:
            return (self.H_c64 @ arr.reshape(-1)).astype(np.complex64, copy=False).reshape(arr.shape)
        return (self.H_c128 @ arr.reshape(-1)).astype(np.complex128, copy=False).reshape(arr.shape)

    def chebyshev_step_cpu(
        self,
        v_cur: np.ndarray,
        v_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> None:
        hv = self.matvec_cpu(v_cur)
        rdt = np.float32 if v_old.dtype == np.complex64 else np.float64
        two_over_a = rdt(2.0 / float(a_scale))
        b_val = rdt(float(b_shift))
        if b_shift != 0.0:
            hv = hv - b_val * v_cur
        hv *= two_over_a
        np.subtract(hv, v_old, out=v_old)

    def matvec_gpu(self, x: Any, y: Any = None) -> Any:
        raise NotImplementedError("AtomisticSKStencilWrapper is CPU-only.")

    def chebyshev_step_gpu(
        self,
        v_cur: Any,
        v_old: Any,
        a_scale: float,
        b_shift: float,
    ) -> None:
        raise NotImplementedError("AtomisticSKStencilWrapper is CPU-only.")

    def bytes_per_matvec(self, dtype: Any = np.complex64) -> int:
        itemsize = np.dtype(dtype).itemsize
        return int(2 * self.dimension * itemsize)


def _exact_jackson_broadened_dos(
    evals: np.ndarray,
    e_grid: np.ndarray,
    a_scale: float,
    b_shift: float,
    n_moments: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact trace moments and Jackson-reconstructed DOS from exact eigenvalues."""
    x = (evals - b_shift) / a_scale
    mu = np.zeros(n_moments, dtype=np.float64)
    mu[0] = 1.0
    if n_moments >= 2:
        t0 = np.ones_like(x)
        t1 = x.copy()
        mu[1] = float(np.mean(t1))
        for n in range(2, n_moments):
            t2 = 2.0 * x * t1 - t0
            mu[n] = float(np.mean(t2))
            t0, t1 = t1, t2
    dos = reconstruct_kpm_dos(mu, e_grid, a_scale, b_shift, kernel="jackson")
    return mu, dos


# ---------------------------------------------------------------------------
# 1. Jackson kernel positivity & normalization (1.000 +- 1e-3)
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_jackson_kernel_properties_and_normalization() -> None:
    """Jackson kernel matches Weiße RMP 78, 275 Eq. (71), is strictly positive, and integrates to 1."""
    for n_mom in (1, 2, 16, 128, 512):
        g = jackson_kernel(n_mom)
        assert g.shape == (n_mom,)
        assert g.dtype == np.float64
        assert g[0] == pytest.approx(1.0, abs=1e-15)
        assert np.all(g > 0.0)
        assert np.all(g <= 1.0 + 1e-15)
        if n_mom > 1:
            assert np.all(np.diff(g) <= 1e-14)
            # Direct spot check of Weiße Eq. (71) at mid-index
            k = n_mom // 2
            expected = (
                (n_mom - k + 1) * math.cos(math.pi * k / (n_mom + 1))
                + math.sin(math.pi * k / (n_mom + 1)) / math.tan(math.pi / (n_mom + 1))
            ) / (n_mom + 1)
            assert g[k] == pytest.approx(expected, rel=1e-14, abs=1e-15)

    # Single delta peak at x0 -> moments mu_n = T_n(x0)
    a_scale, b_shift = 10.5, -1.2
    e_grid = np.linspace(b_shift - a_scale, b_shift + a_scale, 4096)
    for x0 in (-0.75, 0.0, 0.42):
        n_mom = 256
        n = np.arange(n_mom, dtype=np.float64)
        mu = np.cos(n * math.acos(x0))
        dos_j = reconstruct_kpm_dos(mu, e_grid, a_scale, b_shift, kernel="jackson")
        assert float(np.min(dos_j)) >= -1e-14, f"Jackson DOS negative: {np.min(dos_j):.3e}"
        integral_j = float(np.trapezoid(dos_j, e_grid))
        assert abs(integral_j - 1.0) < 1e-3, f"Jackson norm = {integral_j:.6f}"
        # Peak centered at physical energy E0 = a*x0 + b
        e0 = a_scale * x0 + b_shift
        e_peak = float(e_grid[int(np.argmax(dos_j))])
        assert abs(e_peak - e0) < 0.05

        # Dirichlet kernel exhibits Gibbs ringing (negative values), whereas Jackson does not
        dos_d = reconstruct_kpm_dos(mu, e_grid, a_scale, b_shift, kernel="none")
        assert float(np.min(dos_d)) < -1e-2

        # Lorentz kernel is also positive and normalized
        dos_l = reconstruct_kpm_dos(mu, e_grid, a_scale, b_shift, kernel="lorentz")
        assert float(np.min(dos_l)) >= -1e-14
        assert abs(float(np.trapezoid(dos_l, e_grid)) - 1.0) < 5e-3


# ---------------------------------------------------------------------------
# 2. Exact Chebyshev double-moment identity (<1e-12) & exact 2x matvec count
# ---------------------------------------------------------------------------

@pytest.mark.loop1
@pytest.mark.parametrize("n_moments", [64, 65])
def test_double_moment_identity_exact(n_moments: int) -> None:
    """Double-moment 2-vector KPM matches exact <v0|T_n(H_s)|v0> to <1e-12 with 2x fewer matvecs."""
    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=HALASZ_BALENTS_2012_SP3S_STAR)
    wrapper = AtomisticSKStencilWrapper(model)
    assert isinstance(wrapper, MatrixFreeStencilProtocol)

    H_dense = model.hamiltonian((0.0, 0.0, 0.0), sparse=False)
    evals, evecs = np.linalg.eigh(H_dense)
    raw_bounds = (float(evals[0]), float(evals[-1]))

    # Run 1-vector KPM in complex128 with fixed seed
    res = compute_kpm_dos(
        wrapper,
        n_moments=n_moments,
        n_random=1,
        bounds=raw_bounds,
        backend="cpu",
        dtype="c128",
        seed=2026,
    )
    assert isinstance(res, KPMResult)
    # Exact 2x moments per matvec: n_moments // 2 for even, (n_moments - 1) // 2 for odd
    expected_matvecs = n_moments // 2 if (n_moments % 2 == 0) else (n_moments - 1) // 2
    assert res.matvec_count == expected_matvecs

    # Reconstruct the exact same initial random phase vector v0 used by seed=2026
    ss = np.random.SeedSequence(2026)
    s_seed = int(ss.spawn(1)[0].generate_state(1, dtype=np.uint64)[0])
    rng = np.random.default_rng(s_seed)
    theta = rng.random(wrapper.dimension, dtype=np.float64) * (2.0 * math.pi)
    v0 = (np.cos(theta) + 1j * np.sin(theta)) / math.sqrt(wrapper.dimension)

    # Exact moments via spectral decomposition: mu_n = sum_k |<k|v0>|^2 T_n(x_k)
    weights = np.abs(evecs.conj().T @ v0) ** 2
    x_ev = (evals - res.b_shift) / res.a_scale
    t0 = np.ones_like(x_ev)
    t1 = x_ev.copy()
    mu_exact = np.empty(n_moments, dtype=np.float64)
    mu_exact[0] = float(np.sum(weights))
    mu_exact[1] = float(np.sum(weights * t1))
    for k in range(2, n_moments):
        t2 = 2.0 * x_ev * t1 - t0
        mu_exact[k] = float(np.sum(weights * t2))
        t0, t1 = t1, t2

    max_err = float(np.max(np.abs(res.moments - mu_exact)))
    assert max_err < 1e-12, f"n_moments={n_moments}: double-moment max err = {max_err:.3e}"


# ---------------------------------------------------------------------------
# 3. KPM DOS, LDOS (site_mask), and gap estimation vs exact n=2 & n=3 200_cage
# ---------------------------------------------------------------------------

@pytest.mark.loop2
@pytest.mark.parametrize("n_cell", [2, 3])
def test_kpm_dos_and_gap_vs_exact_200_cage(n_cell: int) -> None:
    """KPM DOS matches exact broadened AtomisticSKModel n=2/n=3 200_cage spectrum and gap."""
    model = AtomisticSKModel.from_morphology("200_cage", n=n_cell, params=HALASZ_BALENTS_2012_SP3S_STAR)
    wrapper = AtomisticSKStencilWrapper(model)
    H_dense = model.hamiltonian((0.0, 0.0, 0.0), sparse=False)
    evals = np.linalg.eigvalsh(H_dense)
    raw_bounds = (float(evals[0]), float(evals[-1]))

    n_moments = 768
    n_random = 16
    res = compute_kpm_dos(
        wrapper,
        n_moments=n_moments,
        n_random=n_random,
        bounds=raw_bounds,
        backend="cpu",
        dtype="c64",
        seed=1729,
        gap_center_eV=0.05,
    )

    # Telemetry fields
    assert res.n_atoms == model.n_atoms
    assert res.dimension == model.dimension
    assert res.matvec_count == n_random * (n_moments // 2)
    assert res.elapsed_s > 0.0
    assert res.ms_per_matvec > 0.0
    assert res.effective_bandwidth_gbs > 0.0
    assert res.peak_vram_gb == 0.0
    assert res.moments.shape == (n_moments,)
    assert res.dos_normalized.shape == res.e_grid.shape
    assert res.dos_per_atom.shape == res.e_grid.shape

    # Positivity & exact normalization
    assert float(np.min(res.dos_normalized)) >= -1e-6
    norm = float(np.trapezoid(res.dos_normalized, res.e_grid))
    norm_per_atom = float(np.trapezoid(res.dos_per_atom, res.e_grid))
    assert abs(norm - 1.0) < 1e-3, f"n={n_cell}: norm = {norm:.6f}"
    assert abs(norm_per_atom - model.local_dim) < 1e-2

    # High correlation with exact Jackson-broadened trace DOS
    _, dos_exact = _exact_jackson_broadened_dos(
        evals, res.e_grid, res.a_scale, res.b_shift, n_moments
    )
    corr = float(np.corrcoef(res.dos_normalized, dos_exact)[0, 1])
    assert corr > 0.98, f"n={n_cell}: DOS Pearson correlation = {corr:.4f}"

    # Gap estimation around 0.05 eV: positive and bounded by true spectral gap
    below = evals[evals < 0.05]
    above = evals[evals >= 0.05]
    true_gap = float(above[0] - below[-1])
    assert res.estimated_gap_eV > 0.25, f"n={n_cell}: estimated_gap_eV = {res.estimated_gap_eV:.4f}"
    assert res.estimated_gap_eV <= true_gap + 0.05


@pytest.mark.loop1
def test_kpm_site_mask_core_wall_ldos_and_gapless_metal() -> None:
    """site_mask separates core Hg vs barrier Cd LDOS; gapless metal reports 0.0 eV gap."""
    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=HALASZ_BALENTS_2012_SP3S_STAR)
    wrapper = AtomisticSKStencilWrapper(model)
    g = model.geometry
    hg_mask = g.species_codes == g.species.index("Hg")
    cd_mask = g.species_codes == g.species.index("Cd")
    assert np.any(hg_mask) and np.any(cd_mask)

    H_dense = model.hamiltonian((0.0, 0.0, 0.0), sparse=False)
    evals = np.linalg.eigvalsh(H_dense)
    raw_bounds = (float(evals[0]), float(evals[-1]))

    res_hg = compute_kpm_dos(
        wrapper, n_moments=512, n_random=8, bounds=raw_bounds,
        backend="cpu", dtype="c64", seed=101, site_mask=hg_mask,
    )
    res_cd = compute_kpm_dos(
        wrapper, n_moments=512, n_random=8, bounds=raw_bounds,
        backend="cpu", dtype="c64", seed=101, site_mask=cd_mask,
    )
    # Both projected LDOS normalize to 1.000 +- 1e-3
    assert abs(float(np.trapezoid(res_hg.dos_normalized, res_hg.e_grid)) - 1.0) < 1e-3
    assert abs(float(np.trapezoid(res_cd.dos_normalized, res_cd.e_grid)) - 1.0) < 1e-3

    # Near the HgTe core band edge [-0.6, +0.3] eV, core Hg LDOS dominates over wide-gap CdTe wall
    win = (res_hg.e_grid >= -0.6) & (res_hg.e_grid <= 0.3)
    w_hg = float(np.trapezoid(res_hg.dos_normalized[win], res_hg.e_grid[win]))
    w_cd = float(np.trapezoid(res_cd.dos_normalized[win], res_cd.e_grid[win]))
    assert w_hg > w_cd * 1.5, f"Expected core Hg edge weight ({w_hg:.4f}) > 1.5x wall Cd ({w_cd:.4f})"

    # Also test DOF-level mask shape (dimension,)
    dof_mask = np.repeat(hg_mask, model.local_dim)
    res_dof = compute_kpm_dos(
        wrapper, n_moments=128, n_random=2, bounds=raw_bounds,
        backend="cpu", dtype="c64", seed=101, site_mask=dof_mask,
    )
    assert abs(float(np.trapezoid(res_dof.dos_normalized, res_dof.e_grid)) - 1.0) < 1e-3

    # Gapless 1D tight-binding chain -> estimated_gap_eV == 0.0
    n_chain = 256
    e_chain = 2.0 * np.cos(2.0 * math.pi * np.arange(n_chain) / n_chain)
    e_grid_m = np.linspace(-2.1, 2.1, 2048)
    _, dos_metal = _exact_jackson_broadened_dos(e_chain, e_grid_m, 2.05, 0.0, 256)
    from kane3d.gpu_tb.kpm_and_chefsi import estimate_dos_gap
    gap_metal, _ = estimate_dos_gap(e_grid_m, dos_metal, 2.05, 256, gap_center_eV=0.0)
    assert gap_metal == 0.0


# ---------------------------------------------------------------------------
# 4. Bandpass Chebyshev filter coefficients
# ---------------------------------------------------------------------------

@pytest.mark.loop1
def test_bandpass_chebyshev_coeffs_profile() -> None:
    """Bandpass filter is strictly non-negative, equals 1.0 at target_eV, and suppresses out-of-band."""
    a_scale, b_shift = 10.5, -1.5
    target_eV, half_width_eV, degree = 0.05, 0.12, 120
    c = bandpass_chebyshev_coeffs(target_eV, half_width_eV, a_scale, b_shift, degree)
    assert c.shape == (degree + 1,)
    assert c.dtype == np.float64

    e = np.linspace(b_shift - a_scale + 1e-6, b_shift + a_scale - 1e-6, 10001)
    p = np.polynomial.chebyshev.chebval((e - b_shift) / a_scale, c)
    assert float(np.min(p)) >= -1e-12, f"Bandpass went negative: {np.min(p):.3e}"
    p_target = float(np.polynomial.chebyshev.chebval((target_eV - b_shift) / a_scale, c))
    assert p_target == pytest.approx(1.0, abs=1e-12)
    e_peak = float(e[int(np.argmax(p))])
    assert abs(e_peak - target_eV) < 0.02
    # Strong suppression 1 eV outside window
    p_far_lo = float(np.polynomial.chebyshev.chebval((target_eV - 1.0 - b_shift) / a_scale, c))
    p_far_hi = float(np.polynomial.chebyshev.chebval((target_eV + 1.0 - b_shift) / a_scale, c))
    assert max(abs(p_far_lo), abs(p_far_hi)) < 0.01


# ---------------------------------------------------------------------------
# 5. Streamed CheFSI convergence on n=2 200_cage + host-slab & VRAM threshold
# ---------------------------------------------------------------------------

@pytest.mark.loop2
@pytest.mark.parametrize("dtype", ["c64", "c128"])
def test_chefsi_streamed_convergence_n2_200_cage(dtype: str) -> None:
    """solve_chefsi_streamed converges to exact interior eigenvalues (<1e-4 eV residual) on n=2 200_cage."""
    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=HALASZ_BALENTS_2012_SP3S_STAR)
    wrapper = AtomisticSKStencilWrapper(model)
    H_dense = model.hamiltonian((0.0, 0.0, 0.0), sparse=False)
    evals_exact = np.linalg.eigvalsh(H_dense)
    near_idx = np.argsort(np.abs(evals_exact - 0.05))[:4]
    exact_4 = np.sort(evals_exact[near_idx])

    tol = 1e-4 if dtype == "c64" else 1e-9
    res = solve_chefsi_streamed(
        wrapper,
        target_eV=0.05,
        half_width_eV=0.12,
        num_bands=4,
        subspace_dim=8,
        poly_degree=120,
        max_outer_iters=8,
        tol=tol,
        backend="cpu",
        dtype=dtype,
        accumulate_on_host=False,
        seed=1729,
    )
    assert isinstance(res, CheFSIResult)
    assert res.converged is True
    assert res.energies.shape == (4,)
    assert res.eigenvectors.shape == (wrapper.dimension, 4)
    assert res.residuals.shape == (4,)
    assert res.max_residual_eV < tol, f"dtype={dtype}: max_res = {res.max_residual_eV:.3e} eV"

    # Exact eigenvalue agreement vs dense eigvalsh
    max_ev_err = float(np.max(np.abs(res.energies - exact_4)))
    ev_tol = 1e-5 if dtype == "c64" else 1e-10
    assert max_ev_err < ev_tol, f"dtype={dtype}: max |E_chefsi - E_exact| = {max_ev_err:.3e} eV"

    # Independent verification of original-H residuals against exact complex128 H
    V128 = res.eigenvectors.astype(np.complex128)
    for k in range(4):
        vk = V128[:, k] / np.linalg.norm(V128[:, k])
        r_indep = float(np.linalg.norm(H_dense @ vk - res.energies[k] * vk))
        assert r_indep < tol * 2.0

    # Eigenvector orthonormality & Kramers doublet degeneracy
    gram_err = float(np.max(np.abs(V128.conj().T @ V128 - np.eye(4))))
    assert gram_err < (1e-5 if dtype == "c64" else 1e-13)
    assert res.kramers_splitting_eV < (1e-5 if dtype == "c64" else 1e-11)


@pytest.mark.loop1
def test_chefsi_host_slab_accumulation_parity_and_vram_threshold() -> None:
    """Multi-slab accumulate_on_host=True matches False, and auto threshold triggers at 101.2M atoms."""
    # 1. Exact VRAM auto-switch decision rule at 1x L4 (22.5 GiB total, ~21.5 GiB free)
    gib = 1024 ** 3
    free_l4 = int(21.5 * gib)
    vec_101m_c64 = 101_191_592 * 10 * 8  # 7.539 GiB/vector
    vec_40m_c64 = 40_000_000 * 10 * 8    # 2.980 GiB/vector
    assert _should_accumulate_on_host("auto", vec_101m_c64, free_l4, is_gpu=True) is True
    assert _should_accumulate_on_host("auto", vec_40m_c64, free_l4, is_gpu=True) is False
    assert _should_accumulate_on_host(True, vec_40m_c64, free_l4, is_gpu=True) is True
    assert _should_accumulate_on_host(False, vec_101m_c64, free_l4, is_gpu=True) is False
    assert _should_accumulate_on_host("auto", vec_101m_c64, None, is_gpu=False) is False

    # 2. Force multi-slab accumulation (slab_mb=0.004 -> 4 KiB slabs on 640*8=5.12 KiB vectors -> multiple slabs)
    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=HALASZ_BALENTS_2012_SP3S_STAR)
    wrapper = AtomisticSKStencilWrapper(model)

    res_vram = solve_chefsi_streamed(
        wrapper, target_eV=0.05, half_width_eV=0.12, num_bands=4, subspace_dim=8,
        poly_degree=120, max_outer_iters=6, tol=1e-4, backend="cpu", dtype="c64",
        accumulate_on_host=False, seed=1729,
    )
    res_slab = solve_chefsi_streamed(
        wrapper, target_eV=0.05, half_width_eV=0.12, num_bands=4, subspace_dim=8,
        poly_degree=120, max_outer_iters=6, tol=1e-4, backend="cpu", dtype="c64",
        accumulate_on_host=True, seed=1729, slab_mb=0.004,
    )
    assert res_vram.accumulate_on_host is False
    assert res_slab.accumulate_on_host is True
    assert res_slab.converged is True
    assert float(np.max(np.abs(res_vram.energies - res_slab.energies))) < 1e-6
    assert res_slab.max_residual_eV < 1e-4


# ---------------------------------------------------------------------------
# 6. Automatic parity tests with real MatrixFreeZincblendeStencil
# ---------------------------------------------------------------------------

@pytest.mark.loop2
@pytest.mark.skipif(not _HAS_STENCIL_CUDA, reason="stencil_cuda.py not importable")
@pytest.mark.parametrize("n_cell", [2, 3])
def test_real_stencil_kpm_and_chefsi_parity(n_cell: int) -> None:
    """Real MatrixFreeZincblendeStencil matches AtomisticSKModel on n=2 and n=3 200_cage."""
    stencil = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=n_cell, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    assert isinstance(stencil, MatrixFreeStencilProtocol)

    model = AtomisticSKModel.from_morphology("200_cage", n=n_cell, params=HALASZ_BALENTS_2012_SP3S_STAR)
    evals_exact = np.linalg.eigvalsh(model.hamiltonian((0.0, 0.0, 0.0), sparse=False))
    exact_4 = np.sort(evals_exact[np.argsort(np.abs(evals_exact - 0.05))[:4]])

    # Mode A: KPM DOS with real stencil
    kpm = compute_kpm_dos(
        stencil, n_moments=512, n_random=8,
        bounds=(float(evals_exact[0]), float(evals_exact[-1])),
        backend="cpu", dtype="c64", seed=1729, gap_center_eV=0.05,
    )
    assert kpm.matvec_count == 8 * 256
    assert abs(float(np.trapezoid(kpm.dos_normalized, kpm.e_grid)) - 1.0) < 1e-3
    assert kpm.estimated_gap_eV > 0.2
    _, dos_ref = _exact_jackson_broadened_dos(
        evals_exact, kpm.e_grid, kpm.a_scale, kpm.b_shift, 512
    )
    assert float(np.corrcoef(kpm.dos_normalized, dos_ref)[0, 1]) > 0.97

    # Mode B-CheFSI: real stencil with default automatic Lanczos bound tightening
    chefsi = solve_chefsi_streamed(
        stencil, target_eV=0.05, half_width_eV=0.12, num_bands=4, subspace_dim=8,
        poly_degree=120, max_outer_iters=8, tol=1e-4, backend="cpu", dtype="c64", seed=1729,
    )
    assert chefsi.converged is True
    assert chefsi.outer_iters <= 5
    assert chefsi.max_residual_eV < 1e-4
    assert float(np.max(np.abs(chefsi.energies - exact_4))) < 1e-5
    assert chefsi.kramers_splitting_eV < 1e-5


@pytest.mark.loop2
@pytest.mark.skipif(not _HAS_STENCIL_CUDA, reason="stencil_cuda.py not importable")
def test_real_stencil_nongamma_and_sp3d5s_star_chefsi() -> None:
    """Streamed CheFSI on real stencil handles non-Gamma k_frac and 20-orbital sp3d5s*+SOC."""
    k_frac = (0.25, 0.125, 0.5)
    stencil_k = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=2, params=HALASZ_BALENTS_2012_SP3S_STAR, k_frac=k_frac
    )
    model_k = AtomisticSKModel.from_morphology("200_cage", n=2, params=HALASZ_BALENTS_2012_SP3S_STAR)
    ev_k = np.linalg.eigvalsh(model_k.hamiltonian(k_frac, sparse=False))
    # Non-Gamma k=(0.25, 0.125, 0.5) has valence band edge around -0.65 eV (gap [-0.618, +0.824])
    target_k = -0.65
    exact_k4 = np.sort(ev_k[np.argsort(np.abs(ev_k - target_k))[:4]])

    res_k = solve_chefsi_streamed(
        stencil_k, target_eV=target_k, half_width_eV=0.15, num_bands=4, subspace_dim=10,
        poly_degree=160, max_outer_iters=8, tol=1e-4, backend="cpu", dtype="c64", seed=1729,
    )
    assert res_k.converged is True
    assert res_k.max_residual_eV < 1e-4
    assert float(np.max(np.abs(res_k.energies - exact_k4))) < 1e-5

    # 20-orbital sp3d5s*+SOC KPM normalization check
    stencil_d = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=2, params=HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE
    )
    assert stencil_d.local_dim == 20
    kpm_d = compute_kpm_dos(
        stencil_d, n_moments=256, n_random=4, backend="cpu", dtype="c64", seed=42
    )
    assert abs(float(np.trapezoid(kpm_d.dos_normalized, kpm_d.e_grid)) - 1.0) < 1e-3
    assert abs(float(np.trapezoid(kpm_d.dos_per_atom, kpm_d.e_grid)) - 20.0) < 2e-2


# ---------------------------------------------------------------------------
# 7. End-to-end GPU path verification via lightweight CuPy shim (no CUDA needed)
# ---------------------------------------------------------------------------

class _MockGPUArray:
    """Minimal CuPy-compatible array wrapper backed by NumPy for GPU-path unit tests."""

    def __init__(self, arr: np.ndarray) -> None:
        a = np.asarray(arr)
        self._arr = a if a.ndim == 0 else np.ascontiguousarray(a)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._arr.shape

    @property
    def size(self) -> int:
        return self._arr.size

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    @property
    def nbytes(self) -> int:
        return self._arr.nbytes

    def reshape(self, *shape: Any) -> "_MockGPUArray":
        return _MockGPUArray(self._arr.reshape(*shape))

    def view(self, dtype: Any) -> np.ndarray:
        return self._arr.view(dtype)

    def __getitem__(self, key: Any) -> Any:
        sub = self._arr[key]
        if isinstance(sub, np.ndarray):
            return _MockGPUArray(sub) if sub.flags.c_contiguous else sub
        return sub

    def __setitem__(self, key: Any, val: Any) -> None:
        self._arr[key] = val._arr if isinstance(val, _MockGPUArray) else val

    def set(self, host_arr: np.ndarray) -> None:
        np.copyto(self._arr, host_arr)

    def get(self, out: Optional[np.ndarray] = None) -> np.ndarray:
        if out is not None:
            np.copyto(out, self._arr)
            return out
        return self._arr.copy()

    def sum(self) -> "_MockGPUArray":
        return _MockGPUArray(np.asarray(self._arr.sum()))

    def item(self) -> Any:
        return self._arr.item()


class _MockCuPy:
    """Minimal CuPy API shim exercising every GPU code path in ``kpm_and_chefsi``."""

    float32 = np.float32
    float64 = np.float64
    complex64 = np.complex64
    complex128 = np.complex128

    def __init__(self, free_vram_bytes: int, total_vram_bytes: int) -> None:
        self._free_b = int(free_vram_bytes)
        self._total_b = int(total_vram_bytes)
        self._pool = SimpleNamespace(
            used_bytes=lambda: 128 * 1024 * 1024,
            free_all_blocks=lambda: None,
        )
        self.cuda = SimpleNamespace(
            Stream=SimpleNamespace(null=SimpleNamespace(synchronize=lambda: None)),
            runtime=SimpleNamespace(
                getDeviceCount=lambda: 1,
                memGetInfo=lambda: (self._free_b, self._total_b),
            ),
            alloc_pinned_memory=lambda nbytes: bytearray(int(nbytes)),
        )
        self.random = SimpleNamespace(
            default_rng=lambda seed: np.random.default_rng(int(seed)),
        )

    def get_default_memory_pool(self) -> Any:
        return self._pool

    def empty(self, shape: Any, dtype: Any = np.float64) -> _MockGPUArray:
        return _MockGPUArray(np.empty(shape, dtype=dtype))

    def asarray(self, a: Any, dtype: Any = None) -> np.ndarray:
        arr = a._arr if isinstance(a, _MockGPUArray) else a
        return np.asarray(arr, dtype=dtype)

    def repeat(self, a: Any, repeats: int) -> np.ndarray:
        arr = a._arr if isinstance(a, _MockGPUArray) else a
        return np.repeat(arr, repeats)

    def cos(self, a: Any) -> np.ndarray:
        return np.cos(a._arr if isinstance(a, _MockGPUArray) else a)

    def sin(self, a: Any) -> np.ndarray:
        return np.sin(a._arr if isinstance(a, _MockGPUArray) else a)

    def multiply(self, a: Any, b: Any, out: Any = None) -> Any:
        aa = a._arr if isinstance(a, _MockGPUArray) else a
        bb = b._arr if isinstance(b, _MockGPUArray) else b
        oo = out._arr if isinstance(out, _MockGPUArray) else out
        return np.multiply(aa, bb, out=oo)

    def dot(self, a: Any, b: Any) -> _MockGPUArray:
        aa = a._arr if isinstance(a, _MockGPUArray) else a
        bb = b._arr if isinstance(b, _MockGPUArray) else b
        return _MockGPUArray(np.asarray(np.dot(aa, bb)))

    def vdot(self, a: Any, b: Any) -> _MockGPUArray:
        aa = a._arr if isinstance(a, _MockGPUArray) else a
        bb = b._arr if isinstance(b, _MockGPUArray) else b
        return _MockGPUArray(np.asarray(np.vdot(aa, bb)))

    def ElementwiseKernel(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("No NVRTC in mock CuPy; exercise slab fallback cleanly.")


class _MockGPUStencil(AtomisticSKStencilWrapper):
    """Stencil wrapper exposing GPU methods backed by ``_MockGPUArray``."""

    has_gpu: bool = True

    def matvec_gpu(self, x_gpu: _MockGPUArray, y_gpu: Optional[_MockGPUArray] = None) -> _MockGPUArray:
        out = self.matvec_cpu(x_gpu._arr)
        if y_gpu is None:
            return _MockGPUArray(out)
        np.copyto(y_gpu._arr, out)
        return y_gpu

    def chebyshev_step_gpu(
        self,
        v_cur_gpu: _MockGPUArray,
        v_old_gpu: _MockGPUArray,
        a_scale: float,
        b_shift: float,
    ) -> None:
        self.chebyshev_step_cpu(v_cur_gpu._arr, v_old_gpu._arr, a_scale, b_shift)


@pytest.mark.loop1
def test_gpu_code_paths_end_to_end_via_cupy_shim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise GPU KPM (with site_mask) and GPU CheFSI (both 3-vec VRAM & 2-vec host-slab modes)."""
    import kane3d.gpu_tb.kpm_and_chefsi as mod

    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=HALASZ_BALENTS_2012_SP3S_STAR)
    stencil = _MockGPUStencil(model)
    evals_exact = np.linalg.eigvalsh(model.hamiltonian((0.0, 0.0, 0.0), sparse=False))
    exact_4 = np.sort(evals_exact[np.argsort(np.abs(evals_exact - 0.05))[:4]])
    hg_mask = model.geometry.species_codes == model.geometry.species.index("Hg")

    # Case A: Plenty of free VRAM -> accumulate_on_host="auto" picks False (3-vec VRAM mode)
    fake_cp_big = _MockCuPy(free_vram_bytes=20 * 1024 ** 3, total_vram_bytes=22 * 1024 ** 3)
    monkeypatch.setattr(mod, "_try_import_cupy", lambda: fake_cp_big)
    monkeypatch.setattr(mod, "_CUPY_KERNELS", {})

    kpm_gpu = compute_kpm_dos(
        stencil, n_moments=128, n_random=2,
        bounds=(float(evals_exact[0]), float(evals_exact[-1])),
        backend="gpu", dtype="c64", seed=1729, site_mask=hg_mask,
    )
    assert kpm_gpu.backend == "gpu"
    assert kpm_gpu.matvec_count == 2 * 64
    assert kpm_gpu.peak_vram_gb > 0.0
    assert abs(float(np.trapezoid(kpm_gpu.dos_normalized, kpm_gpu.e_grid)) - 1.0) < 1e-3

    ch_vram = solve_chefsi_streamed(
        stencil, target_eV=0.05, half_width_eV=0.12, num_bands=4, subspace_dim=8,
        poly_degree=120, max_outer_iters=6, tol=1e-4, backend="gpu", dtype="c64",
        accumulate_on_host="auto", seed=1729,
    )
    assert ch_vram.backend == "gpu"
    assert ch_vram.accumulate_on_host is False
    assert ch_vram.converged is True
    assert ch_vram.max_residual_eV < 1e-4
    assert float(np.max(np.abs(ch_vram.energies - exact_4))) < 1e-5

    # Case B: Tight free VRAM -> accumulate_on_host="auto" picks True (2-vec + pinned 4 KiB slabs)
    fake_cp_tight = _MockCuPy(free_vram_bytes=12 * 1024, total_vram_bytes=22 * 1024 ** 3)
    monkeypatch.setattr(mod, "_try_import_cupy", lambda: fake_cp_tight)

    ch_host = solve_chefsi_streamed(
        stencil, target_eV=0.05, half_width_eV=0.12, num_bands=4, subspace_dim=8,
        poly_degree=120, max_outer_iters=6, tol=1e-4, backend="gpu", dtype="c64",
        accumulate_on_host="auto", seed=1729, slab_mb=0.004,
    )
    assert ch_host.backend == "gpu"
    assert ch_host.accumulate_on_host is True
    assert ch_host.converged is True
    assert ch_host.max_residual_eV < 1e-4
    assert float(np.max(np.abs(ch_host.energies - ch_vram.energies))) < 1e-6
