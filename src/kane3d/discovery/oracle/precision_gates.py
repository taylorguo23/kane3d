"""Hardware roofline precision policies and conservation/invariant gates for Path A Oracles.

Enforces the 5-tier hardware roofline rules:
- ``local-rtx4060-smoke``, ``colab-t4``, ``colab-l4`` (Pascal/Turing/Ada GPUs with 1:32 to 1:64
  FP64 throughput): strictly ``c64`` grid/slice storage with ``f64`` boundary accumulation,
  forbidding full-grid ``complex128`` allocations.
- ``cpu-ci``, ``colab-a100`` (CPU CI and Ampere SM 8.0 1:2 FP64): supports ``complex128``
  exact certification anchors alongside ``c64_f64_accum`` parity checks.

Also provides exact residual verifiers (< 1e-10 required):
- Hermiticity: ``||H - H^H||_F``
- Scattering unitarity: ``|R(E) + T(E) - N_ch(E)|`` and ``||S(E)^H S(E) - I||_F``
- Classical Kirchhoff conservation: ``|I_in - I_out|`` and interior ``max |div J|``
- Monomer decoupling limit (``t_neck -> 0``)
- Sparse-Plus-Low-Rank Matrix Determinant Lemma factorization and Cauchy contour winding
  on the ``M x M`` macroscopic bosonic dielectric matrix ``D_M(z)`` (Spec Section 3.1).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np

from kane3d.discovery.schemas import VALID_TIERS

GATE_TOLERANCE: float = 1.0e-10

VALID_EXTENDED_TIERS: tuple[str, ...] = VALID_TIERS + ("desktop-gtx1070-smoke",)

ADA_TURING_PASCAL_TIERS: tuple[str, ...] = (
    "local-rtx4060-smoke",
    "desktop-gtx1070-smoke",
    "colab-t4",
    "colab-l4",
)

C128_ANCHOR_TIERS: tuple[str, ...] = (
    "cpu-ci",
    "colab-a100",
)

SMOKE_PREVIEW_TIERS: tuple[str, ...] = (
    "cpu-ci",
    "local-rtx4060-smoke",
    "desktop-gtx1070-smoke",
)


class PrecisionPolicyViolationError(ValueError):
    """Raised when a requested tier or dtype violates hardware roofline rules."""


@dataclass(frozen=True)
class TierPrecisionPolicy:
    """Resolved execution precision and provenance contract for one hardware tier."""

    tier: str
    precision_policy: str  # "c64_f64_accum" or "c128_exact_anchor"
    grid_storage_dtype: np.dtype
    accum_real_dtype: np.dtype
    accum_complex_dtype: np.dtype
    allow_full_grid_c128: bool
    provenance_tier: str


def resolve_oracle_precision_policy(
    tier: str,
    *,
    requested_grid_dtype: str | np.dtype | None = None,
    force_full_grid_c128: bool = False,
    prefer_c64_sweep: bool = False,
) -> TierPrecisionPolicy:
    """Resolve and validate the precision policy for ``tier``.

    Parameters
    ----------
    tier : str
        One of ``VALID_TIERS`` (``cpu-ci``, ``local-rtx4060-smoke``, ``colab-t4``,
        ``colab-l4``, ``colab-a100``).
    requested_grid_dtype : str or np.dtype, optional
        Optional explicit grid storage dtype override. Requesting ``c128``/``complex128``
        on Ada/Turing/Pascal tiers raises ``PrecisionPolicyViolationError``.
    force_full_grid_c128 : bool, default False
        Explicitly demand full-grid ``complex128`` storage; raises
        ``PrecisionPolicyViolationError`` on ``local-rtx4060-smoke``, ``colab-t4``,
        and ``colab-l4``.
    prefer_c64_sweep : bool, default False
        When True on ``cpu-ci`` or ``colab-a100``, run the ``c64_f64_accum`` sweep mode
        so ``c64``-vs-``c128`` anchor precision drift can be certified directly.
    """
    if not isinstance(tier, str):
        raise PrecisionPolicyViolationError(f"tier must be a string, got {type(tier).__name__}")
    norm_tier = tier.strip().lower()
    if norm_tier not in VALID_EXTENDED_TIERS:
        raise PrecisionPolicyViolationError(
            f"Unsupported tier {tier!r}; expected one of {VALID_TIERS}."
        )

    allow_c128 = norm_tier in C128_ANCHOR_TIERS
    prov = "SMOKE_PREVIEW" if norm_tier in SMOKE_PREVIEW_TIERS else norm_tier

    req_c128 = bool(force_full_grid_c128)
    req_c64 = False
    if requested_grid_dtype is not None:
        dt_str = str(requested_grid_dtype).strip().lower()
        if dt_str in ("c128", "complex128", "<c16"):
            req_c128 = True
        elif dt_str in ("c64", "complex64", "<c8"):
            req_c64 = True
        else:
            dt_obj = np.dtype(requested_grid_dtype)
            if dt_obj == np.dtype(np.complex128):
                req_c128 = True
            elif dt_obj == np.dtype(np.complex64):
                req_c64 = True
            else:
                raise PrecisionPolicyViolationError(
                    f"Unsupported complex grid storage dtype {requested_grid_dtype!r}."
                )

    if req_c128 and not allow_c128:
        raise PrecisionPolicyViolationError(
            f"Full-grid complex128 is strictly forbidden on tier {norm_tier!r} "
            "(1:32 to 1:64 FP64 hardware roofline penalty); use c64 + f64 accumulation."
        )

    use_c128_grid = allow_c128 and (not prefer_c64_sweep) and (not req_c64)
    if req_c128:
        use_c128_grid = True

    if use_c128_grid:
        return TierPrecisionPolicy(
            tier=norm_tier,
            precision_policy="c128_exact_anchor",
            grid_storage_dtype=np.dtype(np.complex128),
            accum_real_dtype=np.dtype(np.float64),
            accum_complex_dtype=np.dtype(np.complex128),
            allow_full_grid_c128=allow_c128,
            provenance_tier=prov,
        )

    return TierPrecisionPolicy(
        tier=norm_tier,
        precision_policy="c64_f64_accum",
        grid_storage_dtype=np.dtype(np.complex64),
        accum_real_dtype=np.dtype(np.float64),
        accum_complex_dtype=np.dtype(np.complex128),
        allow_full_grid_c128=allow_c128,
        provenance_tier=prov,
    )


def enforce_grid_array_precision(
    arr: np.ndarray,
    policy: TierPrecisionPolicy,
    *,
    hermitian: bool = False,
) -> np.ndarray:
    """Cast a Hamiltonian/coupling block to ``policy.grid_storage_dtype`` with roofline guard."""
    cast = np.asarray(arr, dtype=policy.grid_storage_dtype).copy()
    if hermitian:
        if cast.ndim < 2 or cast.shape[-1] != cast.shape[-2]:
            raise ValueError(f"Hermitian projection requires square trailing axes, got {cast.shape}.")
        cast = (0.5 * (cast + cast.conj().swapaxes(-1, -2))).astype(
            policy.grid_storage_dtype, copy=False
        )
        # Ensure diagonal imaginary part is identically zero in target precision
        diag_idx = np.arange(cast.shape[-1])
        cast[..., diag_idx, diag_idx] = cast[..., diag_idx, diag_idx].real.astype(
            policy.grid_storage_dtype
        )
    if not policy.allow_full_grid_c128 and cast.dtype == np.dtype(np.complex128):
        raise PrecisionPolicyViolationError(
            f"Illegal complex128 grid array detected under tier {policy.tier!r}."
        )
    return cast


def compute_matrix_hermiticity_residual(matrix: np.ndarray) -> float:
    """Return exact Frobenius Hermiticity residual ``||H - H^H||_F``."""
    h_mat = np.asarray(matrix, dtype=np.complex128)
    if h_mat.ndim != 2 or h_mat.shape[0] != h_mat.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {h_mat.shape}.")
    diff = h_mat - h_mat.conj().T
    return float(np.linalg.norm(diff, ord="fro"))


def compute_block_chain_hermiticity_residual(
    h_slices: Sequence[np.ndarray],
    v_forward: Sequence[np.ndarray],
    v_backward: Sequence[np.ndarray],
) -> float:
    """Return exact full-column Frobenius norm ``||H - H^H||_F`` from block-tridiagonal slices."""
    if len(v_forward) != len(v_backward):
        raise ValueError("v_forward and v_backward must have equal length.")
    sq_sum = 0.0
    for h_z in h_slices:
        hz_128 = np.asarray(h_z, dtype=np.complex128)
        diff_diag = hz_128 - hz_128.conj().T
        sq_sum += float(np.sum(diff_diag.real**2 + diff_diag.imag**2))
    for v_f, v_b in zip(v_forward, v_backward):
        vf_128 = np.asarray(v_f, dtype=np.complex128)
        vb_128 = np.asarray(v_b, dtype=np.complex128)
        diff_off = vf_128 - vb_128.conj().T
        sq_sum += 2.0 * float(np.sum(diff_off.real**2 + diff_off.imag**2))
    return float(math.sqrt(max(0.0, sq_sum)))


def compute_unitarity_residual(
    reflection_vals: np.ndarray,
    transmission_vals: np.ndarray,
    open_channels: np.ndarray | float,
    s_matrix_defects: np.ndarray | None = None,
) -> float:
    """Return worst-case flux conservation and S-matrix unitarity defect across energies."""
    r_arr = np.asarray(reflection_vals, dtype=np.float64)
    t_arr = np.asarray(transmission_vals, dtype=np.float64)
    n_ch = np.asarray(open_channels, dtype=np.float64)
    flux_err = float(np.max(np.abs((r_arr + t_arr) - n_ch))) if r_arr.size > 0 else 0.0
    if s_matrix_defects is not None and np.size(s_matrix_defects) > 0:
        s_err = float(np.max(np.abs(np.asarray(s_matrix_defects, dtype=np.float64))))
        return max(flux_err, s_err)
    return flux_err


def compute_kirchhoff_residual(
    i_in: float,
    i_out: float,
    interior_nodal_div: np.ndarray,
) -> float:
    """Return worst-case global ``|I_in - I_out|`` and interior ``|div J|`` residual."""
    fin = float(i_in)
    fout = float(i_out)
    div_arr = np.asarray(interior_nodal_div, dtype=np.float64)
    max_div = float(np.max(np.abs(div_arr))) if div_arr.size > 0 else 0.0
    abs_term_err = abs(fin - fout)
    scale = max(abs(fin), abs(fout), 1.0e-30)
    if max(abs(fin), abs(fout)) == 0.0:
        return max(abs_term_err, max_div)
    rel_term_err = abs_term_err / scale
    rel_div_err = max_div / scale
    return float(max(abs_term_err, rel_term_err, max_div, rel_div_err))


def evaluate_splr_determinant_and_cauchy_winding(
    a_short_fn: Callable[[complex], np.ndarray],
    q_mat: np.ndarray,
    p_mat: np.ndarray,
    g_field_fn: Callable[[complex], np.ndarray],
    *,
    contour_center: complex,
    contour_radius: float,
    n_contour_pts: int = 192,
    h_short_const: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify Matrix Determinant Lemma factorization and Cauchy winding for ``L(z)``.

    Implements Spec Section 3.1 for Sparse-Plus-Low-Rank collective operators:
        ``L(z) = A_short(z) + Q G_field(z) P^H``
        ``det L(z) = det A_short(z) * det(I_M + G_field(z) P^H A_short(z)^{-1} Q)``

    When ``h_short_const`` is supplied for linear short-range resolvents
    ``A_short(z) = z I - h_short_const``, factors ``h_short_const = Z T Z^H`` once via
    exact unitary complex Schur decomposition so contour evaluation takes ``O(N^2 M)``
    triangular solves instead of ``O(N_pts * N^3)`` dense LU factorizations, while still
    verifying dense ``slogdet(L(z))`` parity at the 4 cardinal contour points.
    """
    if contour_radius <= 0.0:
        raise ValueError(f"contour_radius must be > 0, got {contour_radius}.")
    if n_contour_pts < 16:
        raise ValueError(f"n_contour_pts must be >= 16, got {n_contour_pts}.")

    q_128 = np.asarray(q_mat, dtype=np.complex128)
    p_128 = np.asarray(p_mat, dtype=np.complex128)
    if q_128.ndim != 2 or p_128.ndim != 2 or q_128.shape != p_128.shape:
        raise ValueError(
            f"Q and P must be 2D matrices of identical shape (N, M), got {q_128.shape} vs {p_128.shape}."
        )
    dim_n, rank_m = q_128.shape
    p_dag = p_128.conj().T
    eye_m = np.eye(rank_m, dtype=np.complex128)

    # Nyquist-safe contour resolution: enclosing dim_n poles winds phase by 2*pi*dim_n,
    # so require >= 12 points per enclosed pole (minimum 256) to prevent modulo-2*pi aliasing
    # (which previously aliased 180 poles on 64 points to 180 - 3*64 = -12).
    eff_n_pts = max(int(n_contour_pts), 12 * int(dim_n), 256)

    def _run_contour_pass(num_pts: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        thetas = np.linspace(0.0, 2.0 * math.pi, int(num_pts) + 1, dtype=np.float64)
        z_pts = complex(contour_center) + float(contour_radius) * np.exp(1j * thetas)

        s_short = np.empty(thetas.size, dtype=np.complex128)
        s_macro = np.empty(thetas.size, dtype=np.complex128)
        s_total = np.empty(thetas.size, dtype=np.complex128)
        mdl_rel_err = 0.0
        chk_indices = {0, num_pts // 4, num_pts // 2, (3 * num_pts) // 4}

        if h_short_const is not None:
            from scipy import linalg as _sla

            h_sc = np.asarray(h_short_const, dtype=np.complex128)
            if h_sc.shape != (dim_n, dim_n):
                raise ValueError(f"h_short_const shape {h_sc.shape} != ({dim_n}, {dim_n}).")
            t_schur, z_schur = _sla.schur(h_sc, output="complex")
            diag_t = np.diag(t_schur)
            q_schur = z_schur.conj().T @ q_128
            p_dag_schur = p_dag @ z_schur

            # Vectorized short-range determinant phases across all contour points at once
            diffs_all = z_pts[:, None] - diag_t[None, :]
            abs_diffs_all = np.abs(diffs_all)
            if float(np.min(abs_diffs_all)) < 1.0e-14:
                raise ArithmeticError("Contour encountered singular A_short(z).")
            unit_diffs = diffs_all / abs_diffs_all
            s_short[:] = np.prod(unit_diffs, axis=1)
            logs_a = np.sum(np.log(abs_diffs_all), axis=1)

            diag_idx = np.arange(dim_n)
            for idx, z_val in enumerate(z_pts):
                z_c = complex(z_val)
                s_a = s_short[idx]
                log_a = float(logs_a[idx])

                if rank_m > 0:
                    g_f = np.asarray(g_field_fn(z_c), dtype=np.complex128)
                    t_shift = -t_schur.copy()
                    t_shift[diag_idx, diag_idx] += z_c
                    a_inv_q_schur = _sla.solve_triangular(t_shift, q_schur, lower=False)
                    d_macro = eye_m + g_f @ (p_dag_schur @ a_inv_q_schur)
                    s_d, log_d = np.linalg.slogdet(d_macro)
                    if abs(s_d) < 0.5:
                        raise ArithmeticError(
                            f"Contour intersected a collective pole of D_M(z) at z={z_c!r}."
                        )
                else:
                    g_f = np.zeros((0, 0), dtype=np.complex128)
                    s_d = 1.0 + 0.0j
                    log_d = 0.0

                s_macro[idx] = s_d
                s_total[idx] = s_a * s_d

                if idx in chk_indices:
                    a_mat = z_c * np.eye(dim_n, dtype=np.complex128) - h_sc
                    l_full = (a_mat + q_128 @ (g_f @ p_dag)) if rank_m > 0 else a_mat
                    s_full, log_full = np.linalg.slogdet(l_full)
                    ratio = (s_full * np.conj(s_a * s_d)) * math.exp(float(log_full - (log_a + log_d)))
                    mdl_rel_err = max(mdl_rel_err, float(abs(ratio - 1.0)))
        else:
            for idx, z_val in enumerate(z_pts):
                z_c = complex(z_val)
                a_mat = np.asarray(a_short_fn(z_c), dtype=np.complex128)
                if a_mat.shape != (dim_n, dim_n):
                    raise ValueError(f"A_short(z) shape {a_mat.shape} != ({dim_n}, {dim_n}).")
                s_a, log_a = np.linalg.slogdet(a_mat)
                if abs(s_a) < 0.5:
                    raise ArithmeticError(f"Contour encountered singular A_short(z) at z={z_c!r}.")

                if rank_m > 0:
                    g_f = np.asarray(g_field_fn(z_c), dtype=np.complex128)
                    if g_f.shape != (rank_m, rank_m):
                        raise ValueError(f"G_field(z) shape {g_f.shape} != ({rank_m}, {rank_m}).")
                    a_inv_q = np.linalg.solve(a_mat, q_128)
                    d_macro = eye_m + g_f @ (p_dag @ a_inv_q)
                    s_d, log_d = np.linalg.slogdet(d_macro)
                    if abs(s_d) < 0.5:
                        raise ArithmeticError(
                            f"Contour intersected a collective pole of D_M(z) at z={z_c!r}."
                        )
                else:
                    g_f = np.zeros((0, 0), dtype=np.complex128)
                    s_d = 1.0 + 0.0j
                    log_d = 0.0

                s_short[idx] = s_a
                s_macro[idx] = s_d
                s_total[idx] = s_a * s_d

                if idx in chk_indices:
                    l_full = (a_mat + q_128 @ (g_f @ p_dag)) if rank_m > 0 else a_mat
                    s_full, log_full = np.linalg.slogdet(l_full)
                    ratio = (s_full * np.conj(s_a * s_d)) * math.exp(float(log_full - (log_a + log_d)))
                    mdl_rel_err = max(mdl_rel_err, float(abs(ratio - 1.0)))

        s_short[-1] = s_short[0]
        s_macro[-1] = s_macro[0]
        s_total[-1] = s_total[0]
        return s_short, s_macro, s_total, mdl_rel_err

    def _phase_winding(unit_phases: np.ndarray) -> tuple[int, float, float]:
        ratios = unit_phases[1:] * np.conj(unit_phases[:-1])
        dphi = np.arctan2(ratios.imag, ratios.real)
        max_step = float(np.max(np.abs(dphi)))
        raw_w = float(np.sum(dphi) / (2.0 * math.pi))
        int_w = int(round(raw_w))
        return int_w, abs(raw_w - float(int_w)), max_step

    signs_short, signs_macro, signs_total, max_mdl_rel_err = _run_contour_pass(eff_n_pts)
    w_short, def_short, step_short = _phase_winding(signs_short)
    w_macro, def_macro, step_macro = _phase_winding(signs_macro)
    w_tot, def_tot, step_tot = _phase_winding(signs_total)

    # Adaptive refinement if a cluster of poles near the contour produced a large phase jump
    if max(step_tot, step_short, step_macro) > 0.45 * math.pi:
        eff_n_pts *= 4
        signs_short, signs_macro, signs_total, max_mdl_rel_err = _run_contour_pass(eff_n_pts)
        w_short, def_short, step_short = _phase_winding(signs_short)
        w_macro, def_macro, step_macro = _phase_winding(signs_macro)
        w_tot, def_tot, step_tot = _phase_winding(signs_total)

    return {
        "mdl_determinant_rel_err": float(max_mdl_rel_err),
        "winding_total": int(w_tot),
        "winding_short": int(w_short),
        "winding_macro_m": int(w_macro),
        "winding_additivity_exact": bool(w_tot == (w_short + w_macro)),
        "winding_integer_defect": float(max(def_tot, def_short, def_macro)),
        "max_phase_step_rad": float(max(step_tot, step_short, step_macro)),
        "rank_m": int(rank_m),
    }


def verify_all_oracle_gates(
    *,
    unitarity_residual: float,
    hermiticity_residual: float,
    kirchhoff_current_residual: float,
    monomer_limit_residual: float,
    tolerance: float = GATE_TOLERANCE,
) -> None:
    """Fail-closed check asserting all 4 physical conservation gates are < ``tolerance``."""
    checks = {
        "unitarity_residual": float(unitarity_residual),
        "hermiticity_residual": float(hermiticity_residual),
        "kirchhoff_current_residual": float(kirchhoff_current_residual),
        "monomer_limit_residual": float(monomer_limit_residual),
    }
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("The gate tolerance must be finite and positive")
    failures = {
        name: val for name, val in checks.items() if not 0.0 <= val < tolerance
    }
    if failures:
        raise AssertionError(
            f"Oracle physics conservation gate failure (tolerance={tolerance:.1e}): {failures}"
        )
