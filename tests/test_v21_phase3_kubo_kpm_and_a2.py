"""Phase 3A v2.1 Verification Suite: Kubo Convergence, Core-LDOS Gap, Hutch++ Optical Parity, and AdamW Recovery.

Verifies all four Phase 3A physical and algorithmic invariants:
1. ``P3`` (``kubo_optical_gpu.py``): ``recommended_kubo_params`` + converged
   ``compute_kubo_optical_conductivity`` (``W(t_max) <= 1e-3``, ``T_eff <= 350 K``,
   ``positivity_gate_passed=True``, and ``<= 3%`` spectral parity vs exact dense
   diagonalization) while faithfully catching truncated v2.0.0 settings.
2. ``P4`` (``kpm_and_chefsi.py``): ``estimate_core_ldos_gap`` eliminates CdTe
   barrier dilution on matrix-embedded CQD supercrystals (recovering the true
   ``~0.44 eV`` core gap on archived ``ordered_cqd_matrix`` vs old ``1.028 eV``,
   physical downward Urbach redshift on disordered supercrystals, and exact
   ``0.0000 eV`` on pure bulk HgTe).
3. ``P7`` (``kubo_hutchpp.py``): Bandpass-projected time-domain Hutch++ optical
   conductivity achieves ``< 5%`` peak and L2 spectral parity vs exact dense
   diagonalization on 64-atom (``n=2``) 3D ``sp3s*+SOC`` HgTe/CdTe supercells
   (even under legacy ``n_hutchpp_probes=12, n_quad_energy=4`` calls).
4. ``P7`` (``cheb_adjoint.py``): ``adamw_inverse_design_kpm`` achieves ``< 2%``
   L2 and max relative parameter recovery error (and ``< 1e-8`` reverse-mode
   gradient parity vs central finite differences) on both the Track A2 Chebyshev
   DOS inverse-design benchmark and a real 3D ``sp3s*+SOC`` HgTe/CdTe tight-binding
   parameter-recovery problem.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from kane3d.gpu_tb.cheb_adjoint import (
    AdamWInverseDesignResult,
    adamw_inverse_design_kpm,
    checkpointed_kpm_moments_and_grad,
)
from kane3d.gpu_tb.chebfd_gpu import apply_velocity_matvec
from kane3d.gpu_tb.kpm_and_chefsi import (
    compute_kpm_dos,
    estimate_core_ldos_gap,
    jackson_kernel,
)
from kane3d.gpu_tb.kubo_hutchpp import (
    KuboHutchPPOpticalResult,
    compute_kubo_hutchpp_optical,
)
from kane3d.gpu_tb.kubo_optical_gpu import (
    KuboOpticalResult,
    _infer_cell_volume_A3,
    compute_kubo_optical_conductivity,
    exact_kubo_optical_conductivity_dense,
    recommended_kubo_params,
)
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil


class _DenseFastStencil:
    """Exact dense-matrix protocol wrapper for fast CPU exact-full-trace verification."""

    def __init__(self, H: np.ndarray, Vx: np.ndarray, orig_st: MatrixFreeZincblendeStencil) -> None:
        self.H64 = np.ascontiguousarray(H, dtype=np.complex64)
        self.H128 = np.ascontiguousarray(H, dtype=np.complex128)
        self.Vx = np.ascontiguousarray(Vx, dtype=np.complex128)
        self.has_gpu = False
        self.dimension = int(orig_st.dimension)
        self.local_dim = int(orig_st.local_dim)
        self.n_atoms = int(orig_st.n_atoms)
        self.n_prim = int(orig_st.n_prim)
        self.grid_shape = orig_st.grid_shape
        self.a_ref_A = float(orig_st.a_ref_A)
        self.velocity_operators = {"x": self.Vx}
        self._bounds = orig_st.estimate_spectral_bounds()

    def estimate_spectral_bounds(self) -> Tuple[float, float]:
        return self._bounds

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x)
        M = self.H64 if arr.dtype == np.complex64 else self.H128
        return (M @ arr.reshape(-1)).astype(arr.dtype, copy=False).reshape(arr.shape)

    def chebyshev_step_cpu(
        self, v_cur: np.ndarray, v_old: np.ndarray, a_scale: float, b_shift: float
    ) -> None:
        hv = self.matvec_cpu(v_cur)
        rdt = np.float32 if v_old.dtype == np.complex64 else np.float64
        np.subtract(rdt(2.0 / a_scale) * (hv - rdt(b_shift) * v_cur), v_old, out=v_old)


def _extract_dense_H_Vx(stencil: MatrixFreeZincblendeStencil) -> Tuple[np.ndarray, np.ndarray]:
    """Extract exact dense (H, Vx) matrices directly from a small MatrixFreeZincblendeStencil."""
    dim = int(stencil.dimension)
    eye = np.eye(dim, dtype=np.complex128)
    H = np.column_stack([np.asarray(stencil.matvec_cpu(eye[:, j]), dtype=np.complex128) for j in range(dim)])
    Vx = np.column_stack([np.asarray(apply_velocity_matvec(stencil, eye[:, j], 0), dtype=np.complex128) for j in range(dim)])
    H = 0.5 * (H + H.conj().T)
    Vx = 0.5 * (Vx + Vx.conj().T)
    return H, Vx


# ---------------------------------------------------------------------------
# P3: Converged Kubo Optical Time Integration, T=300 K Fermi Degree & Positivity
# ---------------------------------------------------------------------------

def test_p3_recommended_kubo_params_and_telemetry_gates() -> None:
    """recommended_kubo_params guarantees W(t_max) <= 1e-3 and T_eff <= 350 K across scales."""
    for a_scale in (10.92, 22.16, 26.93):
        for lineshape in ("gaussian", "lorentzian"):
            rec = recommended_kubo_params(
                a_scale=a_scale,
                eta_eV=0.04,
                T_K=300.0,
                window_decay_tol=1e-3,
                max_sigma_f_eV=0.030,
                omega_max_eV=2.0,
                lineshape=lineshape,
            )
            assert rec["window_at_tmax"] <= 1e-3
            assert rec["fermi_broadening_eV"] <= 0.030
            assert rec["t_eff_K"] <= 350.0
            assert abs(rec["t_eff_K"] - 300.0) < 1e-6
            assert rec["dt_eV_inv"] <= math.pi / (1.05 * a_scale)
            assert rec["n_time_steps"] >= int(math.ceil(rec["t_max_required_eV_inv"] / rec["dt_eV_inv"])) + 1
            if lineshape == "gaussian":
                expected_t_req = math.sqrt(-2.0 * math.log(1e-3)) / 0.04
            else:
                expected_t_req = -math.log(1e-3) / 0.04
            assert math.isclose(rec["t_max_required_eV_inv"], expected_t_req, rel_tol=1e-12)

    # Cryogenic T=10 K stays bounded with sigma_f <= max_sigma_f_eV
    rec_cryo = recommended_kubo_params(a_scale=10.92, eta_eV=0.04, T_K=10.0, max_sigma_f_eV=0.025)
    assert rec_cryo["fermi_broadening_eV"] <= 0.025
    assert rec_cryo["t_eff_K"] <= 300.0
    assert rec_cryo["window_at_tmax"] <= 1e-3


def test_p3_kubo_optical_convergence_positivity_and_dense_parity() -> None:
    """Converged Kubo optical achieves W(t_max)<=1e-3, T_eff<=350K, positivity gate, and <=3% dense parity."""
    # (A) Real 3D sp3s*+SOC HgTe/CdTe zincblende supercell (n=1, 8 atoms, dim=80):
    #     before-vs-after exact full-trace comparison against dense diagonalization
    st1 = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=1, xbar=0.50)
    H1, Vx1 = _extract_dense_H_Vx(st1)
    vol1 = _infer_cell_volume_A3(st1, None)
    st1_fast = _DenseFastStencil(H1, Vx1, st1)

    w_grid = np.linspace(0.05, 2.00, 61, dtype=np.float64)
    ref1 = exact_kubo_optical_conductivity_dense(
        H1, Vx1, fermi_eV=0.10, temperature_K=300.0, omega_eV=w_grid,
        broadening_eV=0.05, cell_volume_A3=vol1, refractive_index=3.5, lineshape="gaussian",
    )

    # Old truncated settings fail positivity gate & show severe ringing + inflated T_eff
    res_trunc = compute_kubo_optical_conductivity(
        st1_fast, axis="x", fermi_eV=0.10, temperature_K=300.0, omega_eV=w_grid,
        broadening_eV=0.05, n_time_steps=80, fermi_degree=448,
        cell_volume_A3=vol1, refractive_index=3.5, exact_full_trace=True,
        enforce_window_convergence=False, backend="cpu", dtype="c64",
    )
    assert isinstance(res_trunc, KuboOpticalResult)
    assert res_trunc.window_at_tmax > 0.40
    assert res_trunc.t_eff_K > 800.0
    assert res_trunc.n_negative_alpha > 0
    assert res_trunc.max_negative_ratio > 0.10
    assert not res_trunc.positivity_gate_passed

    # Converged n_time_steps=None, fermi_degree=None passes all gates & <= 3% dense parity
    res_conv = compute_kubo_optical_conductivity(
        st1_fast, axis="x", fermi_eV=0.10, temperature_K=300.0, omega_eV=w_grid,
        broadening_eV=0.05, n_time_steps=None, fermi_degree=None, window_decay_tol=1e-3,
        cell_volume_A3=vol1, refractive_index=3.5, exact_full_trace=True,
        backend="cpu", dtype="c64",
    )
    l2_err = float(np.linalg.norm(res_conv.alpha_cm1 - ref1.alpha_cm1) / np.linalg.norm(ref1.alpha_cm1))
    pk_err = float(abs(np.max(res_conv.alpha_cm1) - np.max(ref1.alpha_cm1)) / np.max(ref1.alpha_cm1))
    assert res_conv.window_at_tmax <= 1e-3
    assert res_conv.fermi_broadening_eV <= 0.030
    assert res_conv.t_eff_K <= 350.0
    assert res_conv.max_negative_ratio < 0.01
    assert res_conv.positivity_gate_passed
    assert l2_err <= 0.03, f"Converged Kubo L2 parity error {l2_err*100:.3f}% > 3%"
    assert pk_err <= 0.03, f"Converged Kubo peak parity error {pk_err*100:.3f}% > 3%"

    # (B) Live 64-atom (n=2) 3D sp3s*+SOC MatrixFreeZincblendeStencil: enforce_window_convergence=True
    #     upgrades truncated (n_time_steps=140, fermi_degree=448) automatically
    st2 = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=2, xbar=0.50)
    assert st2.n_atoms == 64
    res_live = compute_kubo_optical_conductivity(
        st2, axis="x", fermi_eV=0.10, temperature_K=300.0, omega_eV=w_grid,
        broadening_eV=0.04, n_time_steps=140, fermi_degree=448, n_random=2,
        enforce_window_convergence=True, backend="cpu", dtype="c64", seed=1729,
    )
    assert res_live.n_time_steps > 300
    assert res_live.fermi_degree >= 1400
    assert res_live.window_at_tmax <= 1e-3
    assert res_live.fermi_broadening_eV <= 0.030
    assert res_live.t_eff_K <= 350.0


# ---------------------------------------------------------------------------
# P4: Core-LDOS KPM Gap Estimator Avoiding CdTe Barrier Dilution
# ---------------------------------------------------------------------------

def test_p4_core_ldos_gap_recovers_ordered_cqd_and_urbach_disorder() -> None:
    """estimate_core_ldos_gap recovers ~0.44 eV ordered CQD gap, physical Urbach redshift, and 0 eV bulk HgTe."""
    # (A) Archived Track A1 134M-atom CQD supercrystal core-LDOS spectra (read-only)
    npz_path = Path(__file__).resolve().parents[1] / "benchmarks" / "v2_outputs" / "track_a1_spectra.npz"
    if npz_path.is_file():
        npz = np.load(npz_path)
        e_ord = np.asarray(npz["e_grid_ordered_cqd_matrix"], dtype=np.float64)
        core_ord = np.asarray(npz["ldos_ordered_cqd_matrix_core"], dtype=np.float64)
        e_dis = np.asarray(npz["e_grid_disordered_percolated_interdiffused"], dtype=np.float64)
        core_dis = np.asarray(npz["ldos_disordered_percolated_interdiffused_core"], dtype=np.float64)
        e_hg = np.asarray(npz["e_grid_pure_hgte_ctrl"], dtype=np.float64)
        dos_hg = np.asarray(npz["dos_pure_hgte_ctrl"], dtype=np.float64)

        # Saved e_grid is the zoomed [-2.0, +2.5] eV evaluation window; load true Lanczos a_scale from JSON
        a_ord, a_dis, a_hg = 10.9219, 10.9203, 10.345
        json_path = npz_path.with_name("track_a1_blocksparse_134m_physics.json")
        if json_path.is_file():
            import json as _json
            meta = _json.loads(json_path.read_text(encoding="utf8"))
            a_hg = float(meta["pure_hgte_negative_control"]["a_scale_lanczos"])
            for entry in meta.get("disorder_dos_and_ldos_134m", []):
                nm = str(entry.get("name", ""))
                if nm.startswith("Ordered 32^3"):
                    a_ord = float(entry["a_scale_lanczos"])
                elif "Percolated" in nm:
                    a_dis = float(entry["a_scale_lanczos"])

        gap_ord, _, diag_ord = estimate_core_ldos_gap(
            e_ord, core_ord, a_ord, n_moments=1024, gap_center_eV=0.05, return_diagnostics=True,
        )
        gap_dis, _, diag_dis = estimate_core_ldos_gap(
            e_dis, core_dis, a_dis, n_moments=1024, gap_center_eV=0.05, return_diagnostics=True,
        )
        gap_hg, _, diag_hg = estimate_core_ldos_gap(
            e_hg, dos_hg, a_hg, n_moments=2048, gap_center_eV=0.0, return_diagnostics=True,
        )

        # Ordered CQD supercrystal recovers exact unit-cell 0.442 eV (vs old 1.028 eV barrier artifact!)
        assert diag_ord["is_true_gap"] is True
        assert 0.42 <= gap_ord <= 0.48, f"Expected ordered CQD core gap ~0.44 eV, got {gap_ord:.4f} eV"
        assert abs(gap_ord - 0.442) < 0.025

        # Disorder produces physical downward Urbach redshift (NOT backwards +196 meV widening!)
        assert diag_dis["is_true_gap"] is True
        assert gap_dis < gap_ord, f"Disordered core gap {gap_dis:.4f} eV should redshift below ordered {gap_ord:.4f} eV"
        assert 0.34 <= gap_dis <= 0.44

        # Pure bulk HgTe semimetal remains exactly 0.0000 eV (zero false gap)
        assert diag_hg["is_true_gap"] is False
        assert gap_hg == 0.0

    # (B) Synthetic exact 0.442 eV CQD spectrum: KPM Jackson resolution invariance across M=1024..4096
    a_syn, b_syn = 11.0, 0.0
    vbm_true, cbm_true = -0.252, 0.190  # exact gap = 0.442 eV
    e_dense = np.linspace(-a_syn + 0.05, a_syn - 0.05, 8192, dtype=np.float64)
    for n_mom in (1024, 2048, 4096):
        # Exact KPM moments of continuous valence/conduction bands + narrow 1S_e miniband
        n_q = 4 * n_mom
        j = np.arange(n_q, dtype=np.float64)
        x_q = np.cos(math.pi * (j + 0.5) / float(n_q))
        e_q = a_syn * x_q + b_syn
        rho_true = np.zeros_like(e_q)
        rho_true[e_q <= vbm_true] = 0.06
        rho_true[e_q >= 0.70] = 0.06
        # 1S_e narrow miniband centered at cbm_true (2-fold doublet ~0.8% core weight)
        rho_true += 0.008 * np.exp(-0.5 * ((e_q - cbm_true) / 0.004) ** 2) / (math.sqrt(2.0 * math.pi) * 0.004)
        # Project onto Chebyshev moments with exact Jackson damping
        from scipy import fft as sp_fft
        # rho(x) * sqrt(1 - x^2) expansion
        w_jac = jackson_kernel(n_mom)
        c_dct = sp_fft.dct(rho_true * np.sqrt(np.maximum(1.0 - x_q * x_q, 0.0)), type=2, norm=None)[:n_mom]
        mu = (c_dct / float(n_q)) * (math.pi / 2.0) * w_jac
        # Evaluate reconstructed KPM DOS on e_dense
        x_d = np.clip((e_dense - b_syn) / a_syn, -0.9999, 0.9999)
        t_k = np.cos(np.outer(np.arccos(x_d), np.arange(n_mom, dtype=np.float64)))
        coeffs = mu.copy()
        coeffs[1:] *= 2.0
        dos_kpm = np.maximum(0.0, (t_k @ coeffs) / (math.pi * a_syn * np.sqrt(1.0 - x_d * x_d)))
        dos_kpm /= max(float(np.trapezoid(dos_kpm, e_dense)), 1e-30)

        g_syn, _, d_syn = estimate_core_ldos_gap(
            e_dense, dos_kpm, a_syn, n_moments=n_mom, gap_center_eV=0.0, return_diagnostics=True,
        )
        assert d_syn["is_true_gap"] is True
        assert abs(g_syn - 0.442) < 0.020, f"Synthetic M={n_mom}: gap={g_syn:.4f} eV vs true 0.442 eV"

    # (C) Live 3D sp3s*+SOC zincblende controls: bulk HgTe (0.0 eV) vs bulk CdTe (~1.59 eV)
    st_hg = MatrixFreeZincblendeStencil.from_morphology("bulk", n=2, bulk_cation="Hg")
    kpm_hg = compute_kpm_dos(st_hg, n_moments=512, n_random=8, backend="cpu", dtype="c64", seed=19)
    gap_live_hg, _, diag_live_hg = estimate_core_ldos_gap(
        kpm_hg.e_grid, kpm_hg.dos_normalized, kpm_hg.a_scale, 512, gap_center_eV=0.0, return_diagnostics=True,
    )
    assert diag_live_hg["is_true_gap"] is False
    assert gap_live_hg == 0.0

    st_cd = MatrixFreeZincblendeStencil.from_morphology("bulk", n=2, bulk_cation="Cd")
    kpm_cd = compute_kpm_dos(st_cd, n_moments=512, n_random=8, backend="cpu", dtype="c64", seed=19)
    gap_live_cd, _, diag_live_cd = estimate_core_ldos_gap(
        kpm_cd.e_grid, kpm_cd.dos_normalized, kpm_cd.a_scale, 512, gap_center_eV=0.0, return_diagnostics=True,
    )
    assert diag_live_cd["is_true_gap"] is True
    assert 1.40 <= gap_live_cd <= 1.75, f"Bulk CdTe core gap {gap_live_cd:.4f} eV outside [1.40, 1.75] eV"


# ---------------------------------------------------------------------------
# P7a: Track A2 Hutch++ Optical < 5% Parity on 64-Atom (n=2) 3D sp3s*+SOC
# ---------------------------------------------------------------------------

def test_p7_hutchpp_optical_n2_zincblende_sub5pct_parity() -> None:
    """Hutch++ optical conductivity matches exact dense to < 5% (peak & L2) on n=2 (64 atoms) 3D sp3s*+SOC."""
    st = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=2, xbar=0.50)
    assert st.n_atoms == 64
    assert st.dimension == 640

    H, Vx = _extract_dense_H_Vx(st)
    vol = _infer_cell_volume_A3(st, None)
    omega = np.linspace(0.05, 1.80, 10, dtype=np.float64)

    ref = exact_kubo_optical_conductivity_dense(
        H, Vx, fermi_eV=0.10, temperature_K=300.0, omega_eV=omega,
        broadening_eV=0.06, cell_volume_A3=vol, refractive_index=3.5, lineshape="gaussian",
    )
    # Exact legacy Track A2 benchmark invocation (n_hutchpp_probes=12, n_quad_energy=4, c64)
    res = compute_kubo_hutchpp_optical(
        st, axis="x", fermi_eV=0.10, temperature_K=300.0, omega_eV=omega,
        broadening_eV=0.06, n_hutchpp_probes=12, n_quad_energy=4,
        backend="cpu", dtype="c64", seed=1729,
    )
    assert isinstance(res, KuboHutchPPOpticalResult)
    assert res.quad_undersampling_upgraded is True
    assert res.mean_sketch_rank >= 1.0
    assert np.all(np.isfinite(res.sigma_re_S_m))
    assert np.all(np.isfinite(res.sigma_re_stderr_S_m))

    peak_rel_err = float(abs(np.max(res.alpha_cm1) - np.max(ref.alpha_cm1)) / np.max(ref.alpha_cm1))
    l2_rel_err = float(np.linalg.norm(res.alpha_cm1 - ref.alpha_cm1) / np.linalg.norm(ref.alpha_cm1))
    assert peak_rel_err < 0.05, f"Hutch++ n=2 peak error {peak_rel_err*100:.2f}% >= 5%"
    assert l2_rel_err < 0.05, f"Hutch++ n=2 L2 spectral error {l2_rel_err*100:.2f}% >= 5%"


# ---------------------------------------------------------------------------
# P7b: AdamW Inverse Design < 2% Parameter Recovery & < 1e-8 Gradient Parity
# ---------------------------------------------------------------------------

def test_p7_adamw_inverse_design_sub2pct_recovery_and_gradient_parity() -> None:
    """adamw_inverse_design_kpm recovers target parameters within < 2% L2 & < 1e-8 gradient parity."""
    from kane3d.gpu_tb.cheb_adjoint import kpm_dos_reconstruction_matrix

    # (A) Exact Track A2 2-parameter Chebyshev DOS inverse-design problem
    N = 128
    H0 = np.diag(np.linspace(-1.5, 1.5, N)).astype(np.complex128)
    D1 = np.diag(np.cos(np.linspace(0.0, 4.0 * math.pi, N))).astype(np.complex128)
    off = np.ones(N - 1, dtype=np.complex128)
    D2 = (np.diag(off, 1) + np.diag(off, -1)).astype(np.complex128)

    dH_ops = [lambda v: D1 @ v, lambda v: D2 @ v]

    def _build_ops(th: np.ndarray):
        H_cur = H0 + float(th[0]) * D1 + float(th[1]) * D2
        return (lambda v, M=H_cur: M @ v), dH_ops

    theta_target = np.array([0.65, 0.42], dtype=np.float64)
    theta_init = np.array([0.20, 0.15], dtype=np.float64)
    a_scale, b_shift, n_mom = 4.0, 0.0, 128

    # Verify reverse-mode gradient parity < 1e-8 vs central finite differences
    rng_g = np.random.default_rng(7)
    v0 = np.exp(1j * rng_g.uniform(0.0, 2.0 * math.pi, size=N)) / math.sqrt(float(N))
    w_mu = np.linspace(1.0, 0.1, n_mom, dtype=np.float64)

    def _scalar_obj(th: np.ndarray) -> float:
        op_h, _ = _build_ops(th)
        r = checkpointed_kpm_moments_and_grad(op_h, [], v0, n_mom, a_scale, b_shift, w_mu)
        return float(np.dot(w_mu, r.moments))

    op_init, _ = _build_ops(theta_init)
    adj_res = checkpointed_kpm_moments_and_grad(op_init, dH_ops, v0, n_mom, a_scale, b_shift, w_mu)
    eps = 1e-6
    fd_grad = np.zeros(2, dtype=np.float64)
    for p in range(2):
        tp, tm = theta_init.copy(), theta_init.copy()
        tp[p] += eps
        tm[p] -= eps
        fd_grad[p] = (_scalar_obj(tp) - _scalar_obj(tm)) / (2.0 * eps)
    grad_rel_err = float(np.linalg.norm(adj_res.grad_theta - fd_grad) / max(np.linalg.norm(fd_grad), 1e-30))
    assert grad_rel_err < 1e-8, f"Track A2 adjoint gradient parity error {grad_rel_err:.2e} >= 1e-8"

    # Compute exact target Chebyshev DOS on Track A2 probe and energy grid
    e_grid = np.linspace(-1.2, 1.2, 48, dtype=np.float64)
    probes = v0[None, :]
    op_tgt, _ = _build_ops(theta_target)
    zero_w = np.zeros(n_mom, dtype=np.float64)
    mu_tgt = checkpointed_kpm_moments_and_grad(op_tgt, [], v0, n_mom, a_scale, b_shift, zero_w).moments
    target_dos = kpm_dos_reconstruction_matrix(e_grid, n_mom, a_scale, b_shift) @ mu_tgt

    for sched in ("constant", "cosine"):
        inv_res = adamw_inverse_design_kpm(
            theta_init, _build_ops, a_scale=a_scale, b_shift=b_shift,
            n_moments=n_mom, probes=probes, e_grid=e_grid, target_dos=target_dos,
            lr_schedule=sched, theta_target=theta_target, seed=1729,
        )
        assert isinstance(inv_res, AdamWInverseDesignResult)
        assert inv_res.param_rel_err is not None and inv_res.param_rel_err < 0.02, (
            f"AdamW ({sched}) L2 param error {inv_res.param_rel_err} >= 2%"
        )
        assert inv_res.param_max_rel_err is not None and inv_res.param_max_rel_err < 0.02, (
            f"AdamW ({sched}) max param error {inv_res.param_max_rel_err} >= 2%"
        )
        assert inv_res.loss_reduction_ratio > 1e4

    # (B) Real 3D atomistic sp3s*+SOC HgTe/CdTe tight-binding parameter recovery (n=1, 8 atoms, dim=80)
    st_tb = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=1, xbar=0.50)
    H_tb0, _ = _extract_dense_H_Vx(st_tb)
    dim_tb = int(st_tb.dimension)
    is_wall = np.unpackbits(st_tb.cation_bits, bitorder="little")[: st_tb.n_prim].astype(bool)
    diag_cd = np.zeros(dim_tb, dtype=np.float64)
    for idx_p, wall_flag in enumerate(is_wall):
        if wall_flag:
            base = (2 * idx_p + 1) * st_tb.local_dim
            diag_cd[base : base + st_tb.local_dim] = 1.0
    H_vbo = np.diag(diag_cd).astype(np.complex128)
    H_hop = H_tb0 - np.diag(np.diag(H_tb0))

    dH_tb = [lambda v: H_vbo @ v, lambda v: H_hop @ v]

    def _build_ops_tb(th: np.ndarray):
        H_cur = H_tb0 + float(th[0]) * H_vbo + float(th[1]) * H_hop
        return (lambda v, M=H_cur: M @ v), dH_tb

    th_tb_tgt = np.array([0.25, 0.08], dtype=np.float64)
    th_tb_init = np.array([-0.15, -0.05], dtype=np.float64)
    a_tb, b_tb = 14.0, 0.0
    n_mom_tb = 48

    # Gradient parity < 1e-8 on real 3D sp3s*+SOC Hamiltonian
    v0_tb = np.ones(dim_tb, dtype=np.complex128) / math.sqrt(float(dim_tb))
    w_tb = np.sin(np.arange(1, n_mom_tb + 1, dtype=np.float64) * 0.3)
    op_tb_init, _ = _build_ops_tb(th_tb_init)
    adj_tb = checkpointed_kpm_moments_and_grad(op_tb_init, dH_tb, v0_tb, n_mom_tb, a_tb, b_tb, w_tb)
    fd_tb = np.zeros(2, dtype=np.float64)
    for p in range(2):
        tp, tm = th_tb_init.copy(), th_tb_init.copy()
        tp[p] += 1e-6
        tm[p] -= 1e-6
        op_p, _ = _build_ops_tb(tp)
        op_m, _ = _build_ops_tb(tm)
        rp = checkpointed_kpm_moments_and_grad(op_p, [], v0_tb, n_mom_tb, a_tb, b_tb, w_tb)
        rm = checkpointed_kpm_moments_and_grad(op_m, [], v0_tb, n_mom_tb, a_tb, b_tb, w_tb)
        fd_tb[p] = (float(np.dot(w_tb, rp.moments)) - float(np.dot(w_tb, rm.moments))) / 2e-6
    tb_grad_err = float(np.linalg.norm(adj_tb.grad_theta - fd_tb) / max(np.linalg.norm(fd_tb), 1e-30))
    assert tb_grad_err < 1e-8, f"3D TB adjoint gradient parity error {tb_grad_err:.2e} >= 1e-8"

    # Parameter recovery < 2% on real 3D sp3s*+SOC HgTe/CdTe tight-binding model
    e_tb = np.linspace(-8.0, 8.0, 256, dtype=np.float64)
    rng_tb = np.random.default_rng(42)
    probes_tb = np.empty((4, dim_tb), dtype=np.complex128)
    for j in range(4):
        th_p = rng_tb.uniform(0.0, 2.0 * math.pi, size=dim_tb)
        probes_tb[j] = (np.cos(th_p) + 1j * np.sin(th_p)) / math.sqrt(float(dim_tb))
    op_tb_tgt, _ = _build_ops_tb(th_tb_tgt)
    zero_w_tb = np.zeros(n_mom_tb, dtype=np.float64)
    mu_tb_tgt = np.mean(
        [checkpointed_kpm_moments_and_grad(op_tb_tgt, [], probes_tb[j], n_mom_tb, a_tb, b_tb, zero_w_tb).moments for j in range(4)],
        axis=0,
    )
    dos_tb_tgt = kpm_dos_reconstruction_matrix(e_tb, n_mom_tb, a_tb, b_tb) @ mu_tb_tgt

    res_tb = adamw_inverse_design_kpm(
        th_tb_init, _build_ops_tb, a_scale=a_tb, b_shift=b_tb,
        n_moments=n_mom_tb, probes=probes_tb, e_grid=e_tb, target_dos=dos_tb_tgt,
        n_steps=140, lr=0.05, theta_target=th_tb_tgt, seed=42,
    )
    assert res_tb.param_rel_err is not None and res_tb.param_rel_err < 0.02, (
        f"3D TB AdamW L2 param recovery error {res_tb.param_rel_err*100:.2f}% >= 2%"
    )
    assert res_tb.param_max_rel_err is not None and res_tb.param_max_rel_err < 0.02, (
        f"3D TB AdamW max param recovery error {res_tb.param_max_rel_err*100:.2f}% >= 2%"
    )
