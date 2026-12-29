"""Differentiable JAX Inverse Design for 3D Topological Superlattices and SWIR Low-Auger QDs.

Implements two GPU-ready end-to-end differentiable inverse-design engines built on
``kane3d.jax_backend.kane8_jax`` (Burt-Foreman + 3D Eshelby/Pikus-Bir + ``safe_eigh``):

  - **Task A (`optimize_3d_superlattice_gap`)**:
    Fourier-parameterized 3D composition field (``Oh``, ``D4h``, or ``unconstrained``)
    projected through an exact Implicit-Function-Theorem volume-fraction sigmoid
    (``mean(chi) == xbar`` to <1e-13). Maximizes the 3D strain-resilient indirect
    bandgap via Kramers-pair averaged smooth LogSumExp extrema across symmetry
    k-points while rewarding Gamma_6 band inversion and spatial smoothness.

  - **Task B (`optimize_qd_low_auger_swir`)**:
    Monotonic C^2 quintic radial I-spline core-shell QD parameterization. Pins the
    bandgap ``Eg(Gamma)`` to target SWIR ``0.496 eV`` (``lambda = 2.50 um``),
    minimizes the high-k Auger Fourier tail ``A_tail = sum_{|G|>G_Auger} |psi_1S(G)|^2``
    (Vaxenburg-Efros-Rodina soft-confinement suppression), and preserves strong
    1S_h -> 1S_e interband dipole oscillator strength.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from kane3d.jax_backend.kane8_jax import (
    build_kane8_pw_matrix_from_tables_jax,
    build_kane8_velocity_matrices_from_xmat_jax,
    jax_eshelby_strain_3d,
    jax_fourier_matrix_from_field,
    jax_pikus_bir_pw_matrix,
    make_3d_pw_basis,
    safe_eigh,
)
from kane3d.materials.database import CDTE_NOVIK_2005, HGTE_NOVIK_2005, Kane8Material

_HC_EV_UM: float = 1.2398419843320026


# ---------------------------------------------------------------------------
# 1. Exact Volume-Constrained Sigmoid Projection (Safeguarded Newton + IFT VJP)
# ---------------------------------------------------------------------------


def _solve_volume_shift(
    u: jnp.ndarray,
    target_xbar: float,
    beta: float,
    n_iters: int,
) -> jnp.ndarray:
    """Solve mean(sigmoid(beta * (u - mu))) == target_xbar via safeguarded Newton-bisection."""
    dtype = u.dtype
    xb = jnp.asarray(target_xbar, dtype=dtype)
    b = jnp.asarray(beta, dtype=dtype)
    logit_x = jnp.log(xb / (1.0 - xb))

    # Mathematically guaranteed bracket containing the unique root mu*
    mu_lo = jnp.min(u) - logit_x / b
    mu_hi = jnp.max(u) - logit_x / b
    mu_guess = jnp.mean(u) - logit_x / b
    mu = jnp.clip(mu_guess, mu_lo, mu_hi)

    def _body(_, state):
        lo, hi, cur = state
        chi = jax.nn.sigmoid(b * (u - cur))
        f = jnp.mean(chi) - xb
        df = -b * jnp.mean(chi * (1.0 - chi))
        # Update bracket strictly preserving f(lo) >= 0 >= f(hi)
        lo_new = jnp.where(f > 0.0, cur, lo)
        hi_new = jnp.where(f > 0.0, hi, cur)
        # Safeguarded Newton step with bisection fallback
        safe_df = jnp.where(jnp.abs(df) > 1e-24, df, -1e-24)
        cand = cur - f / safe_df
        in_bracket = (cand > lo_new) & (cand < hi_new)
        nxt = jnp.where(in_bracket, cand, 0.5 * (lo_new + hi_new))
        # At convergence the root becomes a bracket endpoint. A strict
        # interior check must not bisect away from an already solved shift.
        converged = (cand == cur) | (jnp.abs(f) <= 4 * jnp.finfo(dtype).eps * xb)
        nxt = jnp.where(converged, cur, nxt)
        return (lo_new, hi_new, nxt)

    _, _, mu_star = jax.lax.fori_loop(0, int(n_iters), _body, (mu_lo, mu_hi, mu))
    return mu_star


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3))
def project_exact_volume_fraction(
    logits: jnp.ndarray,
    target_xbar: float,
    beta: float = 4.0,
    n_iters: int = 40,
) -> jnp.ndarray:
    """Project real field ``logits`` to ``chi in (0, 1)`` with exact ``mean(chi) == target_xbar``.

    Uses safeguarded Newton-bisection in the forward pass and exact Implicit Function
    Theorem differentiation in the backward pass:
        dL/du_i = beta * w_i * (g_i - sum_j(w_j * g_j) / sum_j(w_j)),
        w_i = chi_i * (1 - chi_i).
    """
    if not (0.0 < float(target_xbar) < 1.0):
        raise ValueError(f"target_xbar must lie strictly in (0, 1), got {target_xbar}.")
    if float(beta) <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}.")
    mu_star = _solve_volume_shift(logits, target_xbar, beta, n_iters)
    return jax.nn.sigmoid(jnp.asarray(beta, dtype=logits.dtype) * (logits - mu_star))


def _proj_vol_fwd(
    logits: jnp.ndarray,
    target_xbar: float,
    beta: float,
    n_iters: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    mu_star = _solve_volume_shift(logits, target_xbar, beta, n_iters)
    chi = jax.nn.sigmoid(jnp.asarray(beta, dtype=logits.dtype) * (logits - mu_star))
    return chi, chi


def _proj_vol_bwd(
    target_xbar: float,
    beta: float,
    n_iters: int,
    chi: jnp.ndarray,
    g_chi: jnp.ndarray,
) -> Tuple[jnp.ndarray]:
    b = jnp.asarray(beta, dtype=chi.dtype)
    w = chi * (1.0 - chi)
    w_sum = jnp.maximum(jnp.sum(w), jnp.asarray(1e-30, dtype=chi.dtype))
    weighted_mean_g = jnp.sum(w * g_chi) / w_sum
    g_u = b * w * (g_chi - weighted_mean_g)
    return (g_u,)


project_exact_volume_fraction.defvjp(_proj_vol_fwd, _proj_vol_bwd)


# ---------------------------------------------------------------------------
# 2. Pure-JAX Adam Optimizer Helper (zero external optimizer dependencies)
# ---------------------------------------------------------------------------


def _adam_init(params: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, int]:
    return jnp.zeros_like(params), jnp.zeros_like(params), 0


def _adam_step(
    params: jnp.ndarray,
    grads: jnp.ndarray,
    state: Tuple[jnp.ndarray, jnp.ndarray, int],
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    max_grad_norm: Optional[float] = 10.0,
) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, int], float]:
    m, v, step = state
    gnorm = float(jnp.linalg.norm(grads))
    if max_grad_norm is not None and gnorm > max_grad_norm and gnorm > 0.0:
        grads = grads * (max_grad_norm / gnorm)
    step_new = step + 1
    m_new = beta1 * m + (1.0 - beta1) * grads
    v_new = beta2 * v + (1.0 - beta2) * (grads * grads)
    m_hat = m_new / (1.0 - beta1**step_new)
    v_hat = v_new / (1.0 - beta2**step_new)
    params_new = params - lr * m_hat / (jnp.sqrt(v_hat) + eps)
    return params_new, (m_new, v_new, step_new), gnorm


# ---------------------------------------------------------------------------
# 3. Task A — Differentiable 3D Topological Superlattice Inverse Design
# ---------------------------------------------------------------------------


def _build_3d_fourier_design_basis(
    grid_n: int,
    M_design: int,
    symmetry: str = "Oh",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build real 3D cell-centered Fourier design basis ``(n_basis, N, N, N)``.

    Supports:
      - ``"Oh"``: full 48-element cubic O_h point-group invariant cosine stars.
      - ``"D4h"``: tetragonal inversion-symmetric stars (x <-> y symmetric, z independent).
      - ``"unconstrained"``: real cosine & sine harmonics over the half-sphere ``0 < |m| <= M_design``.
    """
    N = int(grid_n)
    m_max = int(M_design)
    if N < 4:
        raise ValueError(f"grid_n must be >= 4, got {grid_n}.")
    if m_max < 1:
        raise ValueError(f"M_design must be >= 1, got {M_design}.")

    c = (np.arange(N, dtype=np.float64) + 0.5) / float(N) - 0.5
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    two_pi = 2.0 * math.pi

    sym = str(symmetry).strip()
    sym_low = sym.lower()

    basis_list: List[np.ndarray] = []
    m2_list: List[float] = []
    labels: List[str] = []

    if sym_low == "oh":
        orbits: List[Tuple[int, int, int]] = []
        for a in range(0, m_max + 1):
            for b in range(0, a + 1):
                for d in range(0, b + 1):
                    r2 = a * a + b * b + d * d
                    if 0 < r2 <= m_max * m_max:
                        orbits.append((a, b, d))
        orbits.sort(key=lambda t: (t[0] ** 2 + t[1] ** 2 + t[2] ** 2, t))
        for a, b, d in orbits:
            perms = {
                (a, b, d),
                (a, d, b),
                (b, a, d),
                (b, d, a),
                (d, a, b),
                (d, b, a),
            }
            acc = np.zeros((N, N, N), dtype=np.float64)
            for p, q, r in perms:
                acc += (
                    np.cos(two_pi * p * X)
                    * np.cos(two_pi * q * Y)
                    * np.cos(two_pi * r * Z)
                )
            acc /= float(len(perms))
            # Normalize to unit RMS for well-conditioned Adam step sizes
            rms = float(np.sqrt(np.mean(acc * acc)))
            if rms > 1e-12:
                acc /= rms
            basis_list.append(acc)
            m2_list.append(float(a * a + b * b + d * d))
            labels.append(f"Oh({a},{b},{d})")

    elif sym_low == "d4h":
        orbits_d4h: List[Tuple[int, int, int]] = []
        for a in range(0, m_max + 1):
            for b in range(0, a + 1):
                for d in range(0, m_max + 1):
                    r2 = a * a + b * b + d * d
                    if 0 < r2 <= m_max * m_max:
                        orbits_d4h.append((a, b, d))
        orbits_d4h.sort(key=lambda t: (t[0] ** 2 + t[1] ** 2 + t[2] ** 2, t))
        for a, b, d in orbits_d4h:
            perms = {(a, b, d), (b, a, d)}
            acc = np.zeros((N, N, N), dtype=np.float64)
            for p, q, r in perms:
                acc += (
                    np.cos(two_pi * p * X)
                    * np.cos(two_pi * q * Y)
                    * np.cos(two_pi * r * Z)
                )
            acc /= float(len(perms))
            rms = float(np.sqrt(np.mean(acc * acc)))
            if rms > 1e-12:
                acc /= rms
            basis_list.append(acc)
            m2_list.append(float(a * a + b * b + d * d))
            labels.append(f"D4h({a},{b},{d})")

    elif sym_low == "unconstrained":
        modes: List[Tuple[int, int, int]] = []
        for mx in range(-m_max, m_max + 1):
            for my in range(-m_max, m_max + 1):
                for mz in range(-m_max, m_max + 1):
                    r2 = mx * mx + my * my + mz * mz
                    if 0 < r2 <= m_max * m_max:
                        # Canonical half-space so m and -m are not duplicated
                        if (mx > 0) or (mx == 0 and my > 0) or (mx == 0 and my == 0 and mz > 0):
                            modes.append((mx, my, mz))
        modes.sort(key=lambda t: (t[0] ** 2 + t[1] ** 2 + t[2] ** 2, t))
        for mx, my, mz in modes:
            phase = two_pi * (mx * X + my * Y + mz * Z)
            for kind, arr in (("cos", np.cos(phase)), ("sin", np.sin(phase))):
                rms = float(np.sqrt(np.mean(arr * arr)))
                if rms > 1e-12:
                    basis_list.append(arr / rms)
                    m2_list.append(float(mx * mx + my * my + mz * mz))
                    labels.append(f"{kind}({mx},{my},{mz})")
    else:
        raise ValueError(
            f"Unknown symmetry '{symmetry}'. Expected 'Oh', 'D4h', or 'unconstrained'."
        )

    return (
        np.stack(basis_list, axis=0),
        np.asarray(m2_list, dtype=np.float64),
        labels,
    )


def _spectral_smoothness_weights(grid_n: int) -> np.ndarray:
    """Return dimensionless |n|^2 weights on the 3D FFT grid for Dirichlet energy regularization."""
    k1 = np.fft.fftfreq(int(grid_n), d=1.0 / float(grid_n))
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
    return (kx * kx + ky * ky + kz * kz).astype(np.float64)


@dataclass
class SuperlatticeDesignResult:
    """Result bundle from differentiable 3D superlattice bandgap inverse design."""

    initial_field_x: np.ndarray
    optimized_field_x: np.ndarray
    initial_strain_6: np.ndarray
    optimized_strain_6: np.ndarray
    initial_coeffs: np.ndarray
    optimized_coeffs: np.ndarray
    basis_labels: List[str]
    best_step: int
    trajectory: List[Dict[str, float]]
    initial_metrics: Dict[str, float]
    optimized_metrics: Dict[str, float]
    config: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "best_step": int(self.best_step),
            "initial_metrics": dict(self.initial_metrics),
            "optimized_metrics": dict(self.optimized_metrics),
            "initial_coeffs": [float(v) for v in self.initial_coeffs],
            "optimized_coeffs": [float(v) for v in self.optimized_coeffs],
            "basis_labels": list(self.basis_labels),
            "trajectory": list(self.trajectory),
            "config": dict(self.config),
        }


def optimize_3d_superlattice_gap(
    core_mat: Kane8Material = HGTE_NOVIK_2005,
    wall_mat: Kane8Material = CDTE_NOVIK_2005,
    a_nm: float = 8.0,
    xbar_target: float = 0.25,
    M: int = 3,
    M_design: int = 2,
    grid_n: int = 16,
    symmetry: str = "Oh",
    ordering: str = "burt_foreman",
    include_strain: bool = True,
    strain_mode: str = "eshelby_3d",
    include_bia: bool = False,
    k_fracs: Optional[Sequence[Sequence[float]]] = None,
    n_steps: int = 40,
    lr: float = 0.05,
    sigmoid_beta: float = 4.0,
    lse_tau: float = 60.0,
    inversion_weight: float = 0.05,
    smoothness_weight: float = 1e-3,
    init_coeffs: Optional[Sequence[float]] = None,
    deg_tol: float = 1e-7,
) -> SuperlatticeDesignResult:
    """Maximize the 3D strain-resilient indirect bandgap of a periodic 8-band Kane superlattice.

    Parameterizes ``chi(r) in (0, 1)`` via low-frequency Fourier harmonics
    ``|m| <= M_design`` projected through ``project_exact_volume_fraction`` so
    ``mean(chi) == xbar_target`` to <1e-13 at every optimization step.

    Maximizes:
        J(c) = Delta_SL_soft(c)
               + inversion_weight * W_{Gamma6, G=0}^{occ}(Gamma)
               - smoothness_weight * E_Dirichlet(chi),

    where ``Delta_SL_soft = soft_min_k(E_CBM(k)) - soft_max_k(E_VBM(k))`` uses
    Kramers-pair averaged energies across symmetry points (Gamma, X, M, R, ...).
    """
    n_vecs_np = make_3d_pw_basis(M, basis_mode="3d")
    n_pw = int(n_vecs_np.shape[0])
    n_val = 6 * n_pw
    # Locate exact G = (0, 0, 0) index for gauge-invariant Gamma_6 s-envelope inversion metric
    g0_matches = np.flatnonzero(np.all(n_vecs_np == 0, axis=1))
    if len(g0_matches) != 1:
        raise RuntimeError("Plane-wave basis is missing the G=(0,0,0) mode.")
    g0_idx = int(g0_matches[0])

    basis_np, m2_np, basis_labels = _build_3d_fourier_design_basis(
        grid_n=grid_n, M_design=M_design, symmetry=symmetry
    )
    n_basis = int(basis_np.shape[0])

    mode_key = str(strain_mode).strip().lower()
    use_strain = bool(include_strain) and (mode_key != "none")

    if k_fracs is None:
        if symmetry.lower() == "oh" and mode_key != "epitaxial_001":
            k_list = [
                [0.0, 0.0, 0.0],  # Gamma
                [0.5, 0.0, 0.0],  # X
                [0.5, 0.5, 0.0],  # M
                [0.5, 0.5, 0.5],  # R
            ]
        else:
            k_list = [
                [0.0, 0.0, 0.0],  # Gamma
                [0.5, 0.0, 0.0],  # X
                [0.0, 0.0, 0.5],  # Z
                [0.5, 0.5, 0.0],  # M_xy
                [0.5, 0.0, 0.5],  # M_xz
                [0.5, 0.5, 0.5],  # R
            ]
    else:
        k_list = [list(map(float, kf)) for kf in k_fracs]

    # Ensure Gamma is at index 0 for band-inversion character evaluation
    k_np = np.asarray(k_list, dtype=np.float64)
    gamma_rows = np.flatnonzero(np.all(np.isclose(k_np, 0.0, atol=1e-12), axis=1))
    gamma_k_idx = int(gamma_rows[0]) if len(gamma_rows) > 0 else 0

    rdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    cdtype = jnp.complex128 if jax.config.jax_enable_x64 else jnp.complex64

    basis_jnp = jnp.asarray(basis_np, dtype=rdtype)
    smooth_w_k = jnp.asarray(_spectral_smoothness_weights(grid_n), dtype=rdtype)
    k_jnp = jnp.asarray(k_np, dtype=rdtype)
    n_vecs_jnp = jnp.asarray(n_vecs_np, dtype=jnp.int32)
    a_jnp = jnp.asarray(float(a_nm), dtype=rdtype)

    if init_coeffs is None:
        # Gentle structured initial harmonic profile breaking uniform-field zero-gradient saddle
        c0 = np.zeros((n_basis,), dtype=np.float64)
        c0[0] = -0.65
        if n_basis > 1:
            c0[1] = -0.25
        if n_basis > 2:
            c0[2] = 0.12
    else:
        c0 = np.asarray(init_coeffs, dtype=np.float64).reshape(-1)
        if c0.shape != (n_basis,):
            raise ValueError(f"init_coeffs length {c0.shape[0]} does not match n_basis={n_basis}.")

    tau = float(lse_tau)
    inv_w = float(inversion_weight)
    sm_w = float(smoothness_weight)
    xbar_f = float(xbar_target)
    beta_f = float(sigmoid_beta)
    dtol_f = float(deg_tol)

    def _coeffs_to_field(coeffs: jnp.ndarray) -> jnp.ndarray:
        logits = jnp.tensordot(coeffs, basis_jnp, axes=([0], [0]))
        return project_exact_volume_fraction(logits, xbar_f, beta_f, 40)

    def _evaluate(coeffs: jnp.ndarray) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
        fx = _coeffs_to_field(coeffs)
        X_mat = jax_fourier_matrix_from_field(fx, n_vecs_jnp, dtype=cdtype)
        if use_strain:
            strain_6 = jax_eshelby_strain_3d(
                fx, a_jnp, core_mat, wall_mat, mode=mode_key, dtype=rdtype
            )
            h_pb = jax_pikus_bir_pw_matrix(
                strain_6, fx, core_mat, wall_mat, n_vecs_jnp, dtype=cdtype
            )
        else:
            h_pb = None

        def _solve_k(kf: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
            H = build_kane8_pw_matrix_from_tables_jax(
                X_mat=X_mat,
                k_frac=kf,
                a_nm=a_jnp,
                core_mat=core_mat,
                wall_mat=wall_mat,
                n_vecs=n_vecs_jnp,
                ordering=ordering,
                h_pb_pw=h_pb,
                include_bia=include_bia,
                dtype=cdtype,
            )
            return safe_eigh(H, deg_tol=dtol_f)

        evals_k, evecs_k = jax.vmap(_solve_k)(k_jnp)  # (n_k, dim), (n_k, dim, dim)

        # Kramers-pair averaged VBM and CBM at every symmetry k-point
        e_vbm_k = 0.5 * (evals_k[:, n_val - 2] + evals_k[:, n_val - 1])
        e_cbm_k = 0.5 * (evals_k[:, n_val] + evals_k[:, n_val + 1])

        # Exact indirect / direct gaps
        indirect_gap = jnp.min(e_cbm_k) - jnp.max(e_vbm_k)
        direct_gaps = e_cbm_k - e_vbm_k
        direct_gap_gamma = direct_gaps[gamma_k_idx]
        min_direct_gap = jnp.min(direct_gaps)

        # Smooth LogSumExp lower bound on indirect bandgap (zero k-switching kinks)
        soft_cbm = -jax.scipy.special.logsumexp(-tau * e_cbm_k) / tau
        soft_vbm = jax.scipy.special.logsumexp(tau * e_vbm_k) / tau
        soft_indirect_gap = soft_cbm - soft_vbm

        # Gauge-invariant Gamma_6 G=0 s-envelope occupancy at Gamma in [0, 1]
        v_gamma = evecs_k[gamma_k_idx]  # (8*N_pw, 8*N_pw)
        v_g0_occ = v_gamma[8 * g0_idx : 8 * g0_idx + 2, :n_val]
        gamma6_occ_g0 = 0.5 * jnp.sum(jnp.abs(v_g0_occ) ** 2)

        # Gauge-invariant Gamma_6 character of the CBM Kramers doublet at Gamma
        v_cbm_g = v_gamma[:, n_val : n_val + 2].reshape(n_pw, 8, 2)
        gamma6_cbm = 0.5 * jnp.sum(jnp.abs(v_cbm_g[:, 0:2, :]) ** 2)

        # Spatial smoothness (dimensionless Dirichlet gradient energy via FFT)
        fft_chi = jnp.fft.fftn(fx) / float(grid_n**3)
        smooth_pen = jnp.sum(smooth_w_k * (jnp.abs(fft_chi) ** 2))

        objective = soft_indirect_gap + inv_w * gamma6_occ_g0 - sm_w * smooth_pen
        loss = -objective
        aux = {
            "objective": objective,
            "indirect_gap_eV": indirect_gap,
            "soft_indirect_gap_eV": soft_indirect_gap,
            "direct_gap_gamma_eV": direct_gap_gamma,
            "min_direct_gap_eV": min_direct_gap,
            "gamma6_occ_g0": gamma6_occ_g0,
            "gamma6_cbm": gamma6_cbm,
            "smoothness_penalty": smooth_pen,
            "xbar_actual": jnp.mean(fx),
        }
        return loss, aux

    val_and_grad_fn = jax.jit(jax.value_and_grad(_evaluate, has_aux=True))

    params = jnp.asarray(c0, dtype=rdtype)
    opt_state = _adam_init(params)
    trajectory: List[Dict[str, float]] = []

    best_obj = -float("inf")
    best_params = params
    best_step = 0
    best_metrics: Dict[str, float] = {}
    init_metrics: Dict[str, float] = {}

    for step in range(int(n_steps) + 1):
        (loss_val, aux), grads = val_and_grad_fn(params)
        gnorm = float(jnp.linalg.norm(grads))
        row = {
            "step": float(step),
            "loss": float(loss_val),
            "objective": float(aux["objective"]),
            "indirect_gap_eV": float(aux["indirect_gap_eV"]),
            "soft_indirect_gap_eV": float(aux["soft_indirect_gap_eV"]),
            "direct_gap_gamma_eV": float(aux["direct_gap_gamma_eV"]),
            "min_direct_gap_eV": float(aux["min_direct_gap_eV"]),
            "gamma6_occ_g0": float(aux["gamma6_occ_g0"]),
            "gamma6_cbm": float(aux["gamma6_cbm"]),
            "smoothness_penalty": float(aux["smoothness_penalty"]),
            "xbar_actual": float(aux["xbar_actual"]),
            "grad_norm": gnorm,
        }
        trajectory.append(row)
        if step == 0:
            init_metrics = dict(row)
        if row["objective"] > best_obj:
            best_obj = row["objective"]
            best_params = params
            best_step = step
            best_metrics = dict(row)

        if step < int(n_steps):
            params, opt_state, _ = _adam_step(params, grads, opt_state, lr=float(lr))

    # Reconstruct initial and optimized 3D fields and strain tensors
    init_fx_jnp = _coeffs_to_field(jnp.asarray(c0, dtype=rdtype))
    opt_fx_jnp = _coeffs_to_field(best_params)

    if use_strain:
        init_s6 = np.asarray(
            jax_eshelby_strain_3d(init_fx_jnp, a_jnp, core_mat, wall_mat, mode=mode_key, dtype=rdtype),
            dtype=np.float64,
        )
        opt_s6 = np.asarray(
            jax_eshelby_strain_3d(opt_fx_jnp, a_jnp, core_mat, wall_mat, mode=mode_key, dtype=rdtype),
            dtype=np.float64,
        )
    else:
        init_s6 = np.zeros((6, grid_n, grid_n, grid_n), dtype=np.float64)
        opt_s6 = np.zeros((6, grid_n, grid_n, grid_n), dtype=np.float64)

    return SuperlatticeDesignResult(
        initial_field_x=np.asarray(init_fx_jnp, dtype=np.float64),
        optimized_field_x=np.asarray(opt_fx_jnp, dtype=np.float64),
        initial_strain_6=init_s6,
        optimized_strain_6=opt_s6,
        initial_coeffs=np.asarray(c0, dtype=np.float64),
        optimized_coeffs=np.asarray(best_params, dtype=np.float64),
        basis_labels=basis_labels,
        best_step=best_step,
        trajectory=trajectory,
        initial_metrics=init_metrics,
        optimized_metrics=best_metrics,
        config={
            "core_mat": core_mat.name,
            "wall_mat": wall_mat.name,
            "a_nm": float(a_nm),
            "xbar_target": xbar_f,
            "M": int(M),
            "M_design": int(M_design),
            "grid_n": int(grid_n),
            "symmetry": symmetry,
            "ordering": ordering,
            "include_strain": bool(use_strain),
            "strain_mode": mode_key,
            "include_bia": bool(include_bia),
            "k_fracs": k_np.tolist(),
            "n_steps": int(n_steps),
            "lr": float(lr),
            "sigmoid_beta": beta_f,
            "lse_tau": tau,
            "inversion_weight": inv_w,
            "smoothness_weight": sm_w,
        },
    )


# ---------------------------------------------------------------------------
# 4. Task B — Differentiable Soft-Confinement SWIR 2.5 um Low-Auger QD Design
# ---------------------------------------------------------------------------


def _quintic_smoothstep(t: np.ndarray) -> np.ndarray:
    """C^2-continuous monotonic quintic ramp 6t^5 - 15t^4 + 10t^3 on [0, 1]."""
    tc = np.clip(t, 0.0, 1.0)
    return tc * tc * tc * (tc * (6.0 * tc - 15.0) + 10.0)


def _build_radial_ispline_basis(
    r_grid: np.ndarray,
    r_knots: np.ndarray,
) -> np.ndarray:
    """Build monotonic C^2 quintic radial I-spline basis ``(n_knots, *r_grid.shape)``.

    For knots ``0 = r_0 < r_1 < ... < r_K = r_max``:
      - ``I_k(0) == 0`` for all k
      - ``I_k(r) == 1`` for all ``r >= r_max``
      - ``I_k'(r) >= 0`` everywhere (guaranteed monotonic core-to-shell grading).
    Any convex combination ``x(r) = sum_k p_k * I_k(r)`` (``p_k >= 0, sum p_k = 1``)
    yields a smooth monotonic radial profile ``0 <= x(r) <= 1``.
    """
    n_k = len(r_knots) - 1
    out = np.empty((n_k, *r_grid.shape), dtype=np.float64)
    for k in range(n_k):
        r0 = float(r_knots[k])
        r1 = float(r_knots[k + 1])
        out[k] = _quintic_smoothstep((r_grid - r0) / max(r1 - r0, 1e-12))
    return out


def _step_index_sphere_field(r_grid: np.ndarray, radius_nm: float, width_nm: float) -> np.ndarray:
    """Smoothly anti-aliased sharp step-index spherical QD profile (x=0 core, x=1 wall)."""
    # Matches voxel-averaged sharp sphere interface over ~1 voxel width
    t = (r_grid - float(radius_nm)) / max(float(width_nm), 1e-9) + 0.5
    return np.clip(t, 0.0, 1.0)


@dataclass
class QDLowAugerDesignResult:
    """Result bundle from SWIR soft-confinement low-Auger core-shell QD inverse design."""

    baseline_field_x: np.ndarray
    optimized_field_x: np.ndarray
    baseline_strain_6: np.ndarray
    optimized_strain_6: np.ndarray
    radial_r_nm: np.ndarray
    radial_x_baseline: np.ndarray
    radial_x_optimized: np.ndarray
    radial_knots_nm: np.ndarray
    baseline_radius_nm: float
    eg_target_eV: float
    eg_baseline_eV: float
    eg_optimized_eV: float
    eg_error_meV: float
    wavelength_target_um: float
    wavelength_optimized_um: float
    auger_tail_baseline: float
    auger_tail_optimized: float
    auger_suppression_ratio: float
    oscillator_strength_baseline: float
    oscillator_strength_optimized: float
    oscillator_retention_ratio: float
    g_auger_nm_inv: float
    best_step: int
    optimized_coeffs: np.ndarray
    trajectory: List[Dict[str, float]]
    config: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "baseline_radius_nm": float(self.baseline_radius_nm),
            "eg_target_eV": float(self.eg_target_eV),
            "eg_baseline_eV": float(self.eg_baseline_eV),
            "eg_optimized_eV": float(self.eg_optimized_eV),
            "eg_error_meV": float(self.eg_error_meV),
            "wavelength_target_um": float(self.wavelength_target_um),
            "wavelength_optimized_um": float(self.wavelength_optimized_um),
            "auger_tail_baseline": float(self.auger_tail_baseline),
            "auger_tail_optimized": float(self.auger_tail_optimized),
            "auger_suppression_ratio": float(self.auger_suppression_ratio),
            "oscillator_strength_baseline": float(self.oscillator_strength_baseline),
            "oscillator_strength_optimized": float(self.oscillator_strength_optimized),
            "oscillator_retention_ratio": float(self.oscillator_retention_ratio),
            "g_auger_nm_inv": float(self.g_auger_nm_inv),
            "best_step": int(self.best_step),
            "radial_r_nm": [float(v) for v in self.radial_r_nm],
            "radial_x_baseline": [float(v) for v in self.radial_x_baseline],
            "radial_x_optimized": [float(v) for v in self.radial_x_optimized],
            "optimized_coeffs": [float(v) for v in self.optimized_coeffs],
            "trajectory": list(self.trajectory),
            "config": dict(self.config),
        }


def optimize_qd_low_auger_swir(
    core_mat: Kane8Material = HGTE_NOVIK_2005,
    wall_mat: Kane8Material = CDTE_NOVIK_2005,
    a_nm: float = 10.0,
    target_eg_eV: float = 0.496,
    M: int = 3,
    grid_n: int = 16,
    n_knots: int = 10,
    r_max_frac: float = 0.48,
    allow_alloy_core: bool = True,
    max_core_x: float = 0.35,
    g_auger_nm_inv: Optional[float] = None,
    ordering: str = "burt_foreman",
    include_strain: bool = True,
    strain_mode: str = "eshelby_3d",
    include_bia: bool = False,
    n_steps: int = 60,
    lr: float = 0.20,
    gap_weight: float = 8.0,
    auger_weight: float = 1.5,
    osc_weight: float = 0.20,
    osc_floor_ratio: float = 0.80,
    osc_floor_weight: float = 5.0,
    deg_tol: float = 1e-7,
) -> QDLowAugerDesignResult:
    """Inverse-design a soft-confinement graded 3D SWIR (2.5 um) low-Auger core-shell QD.

    Uses ``jax.value_and_grad`` through 3D Eshelby/Pikus-Bir strain, Burt-Foreman
    8-band Kane Hamiltonian, ``safe_eigh``, and exact analytic dipole velocity
    matrices to simultaneously:
      1. Pin ``Eg(Gamma)`` to ``target_eg_eV`` (default ``0.496 eV`` = ``2.50 um`` SWIR).
      2. Minimize the high-k Auger Fourier tail ``A_tail = sum_{|G| > G_Auger} |psi_1S(G)|^2``
         (Vaxenburg-Efros-Rodina soft-confinement Auger suppression metric).
      3. Preserve strong interband dipole oscillator strength ``f_{1S_h -> 1S_e}``
         (gauge-invariant sum over the 4-fold 1S_3/2 VBM quartet and 2-fold 1S_e CBM doublet).
    """
    n_vecs_np = make_3d_pw_basis(M, basis_mode="3d")
    n_pw = int(n_vecs_np.shape[0])
    n_val = 6 * n_pw
    mode_key = str(strain_mode).strip().lower()
    use_strain = bool(include_strain) and (mode_key != "none")

    # Wavevector norms |G| in nm^-1 and Auger high-k cutoff mask
    g_norms = (2.0 * math.pi / float(a_nm)) * np.linalg.norm(n_vecs_np.astype(np.float64), axis=1)
    g_max = float(np.max(g_norms))
    if g_auger_nm_inv is None:
        # Physical SWIR 2.5 um HgTe Auger transfer momentum (~1.2-1.5 nm^-1),
        # scaling cleanly at smaller M so the high-k outer shell mask is non-empty.
        g_cut = min(1.50, 0.72 * g_max)
    else:
        g_cut = float(g_auger_nm_inv)
    tail_mask_np = (g_norms > g_cut).astype(np.float64)
    if float(np.sum(tail_mask_np)) == 0.0:
        raise ValueError(
            f"g_auger_nm_inv={g_cut:.4f} nm^-1 exceeds max PW |G|={g_max:.4f} nm^-1 at M={M}, a={a_nm} nm."
        )

    # Cell-centered 3D radial grid
    h = float(a_nm) / float(grid_n)
    c1d = (np.arange(grid_n, dtype=np.float64) + 0.5) * h - 0.5 * float(a_nm)
    X, Y, Z = np.meshgrid(c1d, c1d, c1d, indexing="ij")
    r_grid_np = np.sqrt(X * X + Y * Y + Z * Z)

    r_max = float(r_max_frac) * float(a_nm)
    r_knots_np = np.linspace(0.0, r_max, int(n_knots) + 1, dtype=np.float64)
    spline_basis_np = _build_radial_ispline_basis(r_grid_np, r_knots_np)  # (K, N, N, N)

    rdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    cdtype = jnp.complex128 if jax.config.jax_enable_x64 else jnp.complex64

    n_vecs_jnp = jnp.asarray(n_vecs_np, dtype=jnp.int32)
    a_jnp = jnp.asarray(float(a_nm), dtype=rdtype)
    k_gamma = jnp.zeros((3,), dtype=rdtype)
    tail_mask_jnp = jnp.asarray(tail_mask_np, dtype=rdtype)
    spline_basis_jnp = jnp.asarray(spline_basis_np, dtype=rdtype)
    dtol_f = float(deg_tol)

    @jax.jit
    def _eval_field_observables(fx: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        X_mat = jax_fourier_matrix_from_field(fx, n_vecs_jnp, dtype=cdtype)
        if use_strain:
            strain_6 = jax_eshelby_strain_3d(
                fx, a_jnp, core_mat, wall_mat, mode=mode_key, dtype=rdtype
            )
            h_pb = jax_pikus_bir_pw_matrix(
                strain_6, fx, core_mat, wall_mat, n_vecs_jnp, dtype=cdtype
            )
        else:
            h_pb = None

        H = build_kane8_pw_matrix_from_tables_jax(
            X_mat=X_mat,
            k_frac=k_gamma,
            a_nm=a_jnp,
            core_mat=core_mat,
            wall_mat=wall_mat,
            n_vecs=n_vecs_jnp,
            ordering=ordering,
            h_pb_pw=h_pb,
            include_bia=include_bia,
            dtype=cdtype,
        )
        evals, evecs = safe_eigh(H, deg_tol=dtol_f)

        # Gauge-invariant energies: 4-fold 1S_{3/2} VBM quartet & 2-fold 1S_e CBM Kramers doublet
        e_vbm = 0.25 * jnp.sum(evals[n_val - 4 : n_val])
        e_cbm = 0.5 * jnp.sum(evals[n_val : n_val + 2])
        eg = e_cbm - e_vbm

        # Gauge-invariant high-k Auger Fourier tail of 1S_e CBM doublet
        v_cbm_3d = evecs[:, n_val : n_val + 2].reshape(n_pw, 8, 2)
        pw_prob_cbm = 0.5 * jnp.sum(jnp.abs(v_cbm_3d) ** 2, axis=(1, 2))
        auger_tail = jnp.sum(pw_prob_cbm * tail_mask_jnp)

        # Gauge-invariant 1S_h (quartet) -> 1S_e (doublet) summed dipole oscillator strength
        vx, vy, vz = build_kane8_velocity_matrices_from_xmat_jax(
            X_mat=X_mat,
            k_frac=k_gamma,
            a_nm=a_jnp,
            core_mat=core_mat,
            wall_mat=wall_mat,
            n_vecs=n_vecs_jnp,
            ordering=ordering,
            include_bia=include_bia,
            dtype=cdtype,
        )
        v_vbm = evecs[:, n_val - 4 : n_val]
        v_cbm = evecs[:, n_val : n_val + 2]
        f_osc = (
            jnp.sum(jnp.abs(v_vbm.conj().T @ (vx @ v_cbm)) ** 2)
            + jnp.sum(jnp.abs(v_vbm.conj().T @ (vy @ v_cbm)) ** 2)
            + jnp.sum(jnp.abs(v_vbm.conj().T @ (vz @ v_cbm)) ** 2)
        )

        # Gamma_6 character of CBM doublet
        g6_cbm = 0.5 * jnp.sum(jnp.abs(v_cbm_3d[:, 0:2, :]) ** 2)

        return {
            "eg_eV": eg,
            "e_vbm_eV": e_vbm,
            "e_cbm_eV": e_cbm,
            "auger_tail": auger_tail,
            "oscillator_strength": f_osc,
            "gamma6_cbm": g6_cbm,
        }

    # 1. Calibrate exact sharp step-index baseline QD radius R_step matching target_eg_eV
    r_lo = 0.14 * float(a_nm)
    r_hi = 0.44 * float(a_nm)
    w_step = h
    for _ in range(10):
        r_mid = 0.5 * (r_lo + r_hi)
        fx_try = jnp.asarray(_step_index_sphere_field(r_grid_np, r_mid, w_step), dtype=rdtype)
        eg_try = float(_eval_field_observables(fx_try)["eg_eV"])
        if eg_try > float(target_eg_eV):
            r_lo = r_mid
        else:
            r_hi = r_mid
    r_step = 0.5 * (r_lo + r_hi)

    fx_base_np = _step_index_sphere_field(r_grid_np, r_step, w_step)
    fx_base_jnp = jnp.asarray(fx_base_np, dtype=rdtype)
    base_obs = _eval_field_observables(fx_base_jnp)
    eg_base = float(base_obs["eg_eV"])
    auger_base = float(base_obs["auger_tail"])
    osc_base = float(base_obs["oscillator_strength"])

    # 2. Initialize radial I-spline logits concentrated near R_step with non-vanishing gradient support
    #    Clamp logit floor at -2.2 so every radial knot starts with healthy softmax weight >= ~0.02
    knot_mids = 0.5 * (r_knots_np[:-1] + r_knots_np[1:])
    knot_step = float(r_knots_np[1] - r_knots_np[0])
    c_knots_init = -0.5 * ((knot_mids - r_step) / max(1.35 * knot_step, 1e-6)) ** 2
    c_knots_init = np.maximum(c_knots_init - np.max(c_knots_init), -2.2)

    use_alloy_core = bool(allow_alloy_core) and (float(max_core_x) > 0.0)
    core_cap = float(max_core_x)
    if use_alloy_core:
        # Append learnable core-alloy logit starting near pure HgTe (x_core ~ 0.016)
        c_init_np = np.concatenate([c_knots_init, np.array([-3.0], dtype=np.float64)])
    else:
        c_init_np = c_knots_init

    n_knot_params = int(len(c_knots_init))

    def _coeffs_to_qd_field(coeffs: jnp.ndarray) -> jnp.ndarray:
        weights = jax.nn.softmax(coeffs[:n_knot_params])
        prof = jnp.tensordot(weights, spline_basis_jnp, axes=([0], [0]))
        if use_alloy_core:
            x_core = core_cap * jax.nn.sigmoid(coeffs[n_knot_params])
            return x_core + (1.0 - x_core) * prof
        return prof

    eg_tgt = float(target_eg_eV)
    w_gap = float(gap_weight)
    w_aug = float(auger_weight)
    w_osc = float(osc_weight)
    osc_floor = float(osc_floor_ratio)
    w_osc_fl = float(osc_floor_weight)

    def _loss_fn(coeffs: jnp.ndarray) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
        fx = _coeffs_to_qd_field(coeffs)
        obs = _eval_field_observables(fx)
        eg = obs["eg_eV"]
        auger_tail = obs["auger_tail"]
        f_osc = obs["oscillator_strength"]

        gap_term = w_gap * ((eg - eg_tgt) / 0.05) ** 2
        auger_ratio = auger_tail / (auger_base + 1e-12)
        auger_term = w_aug * (
            0.5 * auger_ratio + 0.5 * jnp.log((auger_tail + 1e-10) / (auger_base + 1e-10))
        )
        osc_ratio = f_osc / (osc_base + 1e-12)
        osc_deficit = jnp.maximum(0.0, osc_floor - osc_ratio)
        osc_term = -w_osc * osc_ratio + w_osc_fl * (osc_deficit**2)

        loss = gap_term + auger_term + osc_term
        aux = {
            "eg_eV": eg,
            "auger_tail": auger_tail,
            "auger_suppression": (auger_base + 1e-15) / (auger_tail + 1e-15),
            "oscillator_strength": f_osc,
            "osc_retention": osc_ratio,
            "gamma6_cbm": obs["gamma6_cbm"],
            "gap_term": gap_term,
            "auger_term": auger_term,
        }
        return loss, aux

    val_and_grad_fn = jax.jit(jax.value_and_grad(_loss_fn, has_aux=True))

    params = jnp.asarray(c_init_np, dtype=rdtype)
    opt_state = _adam_init(params)
    trajectory: List[Dict[str, float]] = []

    best_loss = float("inf")
    best_params = params
    best_step = 0
    best_aux: Dict[str, float] = {}

    for step in range(int(n_steps) + 1):
        (loss_val, aux), grads = val_and_grad_fn(params)
        gnorm = float(jnp.linalg.norm(grads))
        row = {
            "step": float(step),
            "loss": float(loss_val),
            "eg_eV": float(aux["eg_eV"]),
            "eg_error_meV": 1000.0 * abs(float(aux["eg_eV"]) - eg_tgt),
            "auger_tail": float(aux["auger_tail"]),
            "auger_suppression": float(aux["auger_suppression"]),
            "oscillator_strength": float(aux["oscillator_strength"]),
            "osc_retention": float(aux["osc_retention"]),
            "gamma6_cbm": float(aux["gamma6_cbm"]),
            "grad_norm": gnorm,
        }
        trajectory.append(row)
        if row["loss"] < best_loss:
            best_loss = row["loss"]
            best_params = params
            best_step = step
            best_aux = dict(row)

        if step < int(n_steps):
            params, opt_state, _ = _adam_step(params, grads, opt_state, lr=float(lr))

    opt_fx_jnp = _coeffs_to_qd_field(best_params)

    # 1D radial curves for clean inspection/plotting
    radial_r_nm = np.linspace(0.0, 0.5 * float(a_nm), 101, dtype=np.float64)
    radial_x_base = _step_index_sphere_field(radial_r_nm, r_step, w_step)
    basis_1d = _build_radial_ispline_basis(radial_r_nm, r_knots_np)
    opt_weights_np = np.asarray(jax.nn.softmax(best_params[:n_knot_params]), dtype=np.float64)
    radial_x_opt = np.tensordot(opt_weights_np, basis_1d, axes=([0], [0]))
    if use_alloy_core:
        x_core_opt = float(core_cap * jax.nn.sigmoid(best_params[n_knot_params]))
        radial_x_opt = x_core_opt + (1.0 - x_core_opt) * radial_x_opt

    if use_strain:
        base_s6 = np.asarray(
            jax_eshelby_strain_3d(fx_base_jnp, a_jnp, core_mat, wall_mat, mode=mode_key, dtype=rdtype),
            dtype=np.float64,
        )
        opt_s6 = np.asarray(
            jax_eshelby_strain_3d(opt_fx_jnp, a_jnp, core_mat, wall_mat, mode=mode_key, dtype=rdtype),
            dtype=np.float64,
        )
    else:
        base_s6 = np.zeros((6, grid_n, grid_n, grid_n), dtype=np.float64)
        opt_s6 = np.zeros((6, grid_n, grid_n, grid_n), dtype=np.float64)

    eg_opt = float(best_aux["eg_eV"])
    auger_opt = float(best_aux["auger_tail"])
    osc_opt = float(best_aux["oscillator_strength"])

    return QDLowAugerDesignResult(
        baseline_field_x=fx_base_np,
        optimized_field_x=np.asarray(opt_fx_jnp, dtype=np.float64),
        baseline_strain_6=base_s6,
        optimized_strain_6=opt_s6,
        radial_r_nm=radial_r_nm,
        radial_x_baseline=radial_x_base,
        radial_x_optimized=radial_x_opt,
        radial_knots_nm=r_knots_np,
        baseline_radius_nm=float(r_step),
        eg_target_eV=eg_tgt,
        eg_baseline_eV=eg_base,
        eg_optimized_eV=eg_opt,
        eg_error_meV=1000.0 * abs(eg_opt - eg_tgt),
        wavelength_target_um=_HC_EV_UM / max(eg_tgt, 1e-6),
        wavelength_optimized_um=_HC_EV_UM / max(eg_opt, 1e-6),
        auger_tail_baseline=auger_base,
        auger_tail_optimized=auger_opt,
        auger_suppression_ratio=auger_base / max(auger_opt, 1e-15),
        oscillator_strength_baseline=osc_base,
        oscillator_strength_optimized=osc_opt,
        oscillator_retention_ratio=osc_opt / max(osc_base, 1e-15),
        g_auger_nm_inv=float(g_cut),
        best_step=best_step,
        optimized_coeffs=np.asarray(best_params, dtype=np.float64),
        trajectory=trajectory,
        config={
            "core_mat": core_mat.name,
            "wall_mat": wall_mat.name,
            "a_nm": float(a_nm),
            "target_eg_eV": eg_tgt,
            "M": int(M),
            "grid_n": int(grid_n),
            "n_knots": int(n_knots),
            "r_max_frac": float(r_max_frac),
            "g_auger_nm_inv": float(g_cut),
            "ordering": ordering,
            "include_strain": bool(use_strain),
            "strain_mode": mode_key,
            "include_bia": bool(include_bia),
            "n_steps": int(n_steps),
            "lr": float(lr),
            "gap_weight": w_gap,
            "auger_weight": w_aug,
            "osc_weight": w_osc,
            "osc_floor_ratio": osc_floor,
            "osc_floor_weight": w_osc_fl,
        },
    )
