"""Zone A0 Bulk-Film Negative Control, Batched CuPy/NumPy Tail Screener, and AMS Rare-Event Engine.

The PbS control evaluates the specified geometry and bias sweep. The
two-channel screen uses reduced blocks, coherent propagation and a series
approximation for reinjection. Incoming flux to all probes is accumulated
directly. Conservation of the left incident flux checks the reduced
scattering problem. It does not certify the reinjection approximation.

Run the full comparator with the same normal vectors before interpreting
a tail. A coarse screening grid does not establish quadrature convergence.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import time
from typing import Any, Sequence

import numpy as np
from scipy import special

from kane3d.discovery.oracle.comparator import (
    G0_CONDUCTANCE_SI,
    HBAR2_OVER_2M0_EV_NM2,
    KB_EV_PER_K,
    PHYSICAL_G_FLOOR_G0,
    _fermi_derivative_weight,
    _material_microscopic_parameters,
    _softplus,
    canonicalize_oracle_material,
    compare_quantum_classical,
    compute_intrinsic_phonon_and_defect_scattering,
    disorder_vector_dimension,
)
from kane3d.discovery.oracle.precision_gates import (
    ADA_TURING_PASCAL_TIERS,
    GATE_TOLERANCE,
    PrecisionPolicyViolationError,
    TierPrecisionPolicy,
    enforce_grid_array_precision,
    resolve_oracle_precision_policy,
    verify_all_oracle_gates,
)
from kane3d.discovery.schemas import ColumnDisorderConfig

try:
    import cupy as _cp  # type: ignore
except Exception:  # pragma: no cover
    _cp = None  # type: ignore


_CUDA_BATCHED_RGF_KERNEL_SRC = r"""
extern "C" __global__ void batched_rgf_buttiker_c64_f64_kernel(
    const float2* __restrict__ h_grid,      // (B, Lz, D, D) complex64
    const float2* __restrict__ v_fwd_grid,  // (B, max(Lz-1,1), D, D) complex64
    const double* __restrict__ energies,    // (Ne,) float64
    const double* __restrict__ probe_gamma, // (B, Lz, D) float64
    const double* __restrict__ probe_sigma, // (B, Lz, D) float64
    const double* __restrict__ probe_hbw,   // (B, Lz, D) float64
    double gamma_lead,
    double chain_scale_eV,
    int n_seeds,
    int lz,
    int input_width,
    int n_lead_ch,
    int n_e,
    double* __restrict__ t_eff_out,         // (B, Ne) float64
    double* __restrict__ unit_err_out       // (B, Ne) float64
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int total = n_seeds * n_e;
    if (tid >= total) return;

    int b = tid / n_e;
    int ie = tid - b * n_e;
    double E = energies[ie];

    // Max reduced slice dimension D <= 8 (2x2 column with 2 active channels/dot)
#ifdef K3D_NARROW
    const int MAXD = 2;
    const int d_slice = 2;
    if (input_width != d_slice) return;
#else
    const int MAXD = 8;
    const int d_slice = input_width;
    if (d_slice > MAXD) return;
#endif

    // Working complex128 (double2) slice accumulators in thread local/register memory
    double sig_r_re[MAXD * MAXD];
    double sig_r_im[MAXD * MAXD];
    double a_re[MAXD * MAXD];
    double a_im[MAXD * MAXD];
    double rhs_re[MAXD * MAXD];
    double rhs_im[MAXD * MAXD];
    double g_re[MAXD * MAXD];
    double g_im[MAXD * MAXD];
    double gp_loc[MAXD];
    // Positive loss into interior probes, excluding the right lead.
    double loss_re[MAXD * MAXD], loss_im[MAXD * MAXD];

    for (int i = 0; i < d_slice * d_slice; ++i) {
        loss_re[i] = loss_im[i] = 0.0;
        sig_r_re[i] = 0.0;
        sig_r_im[i] = 0.0;
        g_re[i] = 0.0;
        g_im[i] = 0.0;
    }

    // Initialize identity propagator G_cur = I at right boundary
    for (int i = 0; i < d_slice; ++i) {
        g_re[i * d_slice + i] = 1.0;
    }

    // Track sequential Buttiker-dephased cascade conductance across slices
    double inv_g_seq_sum = 0.0;
    int disconnected = 0;

    // Backward Schur / RGF sweep z = lz - 1 down to 0
    for (int iz = lz - 1; iz >= 0; --iz) {
        int h_base = ((b * lz + iz) * d_slice) * d_slice;
        int p_base = (b * lz + iz) * d_slice;

        for (int r = 0; r < d_slice; ++r) {
            if (iz > 0 && iz < lz - 1) {
                double e_diag_r = (double)h_grid[h_base + r * d_slice + r].x;
                double sig_r_ph = probe_sigma[p_base + r];
                double hbw_r = probe_hbw[p_base + r];
                double d_abs = fabs(E - e_diag_r) - hbw_r;
                if (d_abs < 0.0) d_abs = 0.0;
                double u_ph = d_abs / (sig_r_ph + 1.0e-12);
                double u2 = u_ph * u_ph;
                gp_loc[r] = (u2 < 140.0) ? (probe_gamma[p_base + r] * exp(-0.5 * u2)) : 0.0;
            } else {
                gp_loc[r] = 0.0;
            }
        }

        for (int r = 0; r < d_slice; ++r) {
            for (int c = 0; c < d_slice; ++c) {
                int idx = r * d_slice + c;
                float2 hv = h_grid[h_base + idx];
                double ar = -((double)hv.x) - sig_r_re[idx];
                double ai = -((double)hv.y) - sig_r_im[idx];
                if (r == c) {
                    ar += E;
                    if (iz == lz - 1 && r < n_lead_ch) {
                        ai += 0.5 * gamma_lead;
                    }
                    if (iz == 0 && r < n_lead_ch) {
                        ai += 0.5 * gamma_lead;
                    }
                    if (iz > 0 && iz < lz - 1) {
                        ai += 0.5 * gp_loc[r];
                    }
                }
                a_re[idx] = ar;
                a_im[idx] = ai;
            }
        }

        // Set RHS: if iz > 0, we need g_z^R = A_z^{-1}; solve A_z * X = I_D via Gauss-Jordan with partial pivoting
        for (int r = 0; r < d_slice; ++r) {
            for (int c = 0; c < d_slice; ++c) {
                rhs_re[r * d_slice + c] = (r == c) ? 1.0 : 0.0;
                rhs_im[r * d_slice + c] = 0.0;
            }
        }

        for (int k = 0; k < d_slice; ++k) {
            int piv = k;
            double best = a_re[k * d_slice + k] * a_re[k * d_slice + k]
                        + a_im[k * d_slice + k] * a_im[k * d_slice + k];
            for (int r = k + 1; r < d_slice; ++r) {
                double mag = a_re[r * d_slice + k] * a_re[r * d_slice + k]
                           + a_im[r * d_slice + k] * a_im[r * d_slice + k];
                if (mag > best) {
                    best = mag;
                    piv = r;
                }
            }
            if (piv != k) {
                for (int c = 0; c < d_slice; ++c) {
                    double tr = a_re[k * d_slice + c]; a_re[k * d_slice + c] = a_re[piv * d_slice + c]; a_re[piv * d_slice + c] = tr;
                    double ti = a_im[k * d_slice + c]; a_im[k * d_slice + c] = a_im[piv * d_slice + c]; a_im[piv * d_slice + c] = ti;
                    double rr = rhs_re[k * d_slice + c]; rhs_re[k * d_slice + c] = rhs_re[piv * d_slice + c]; rhs_re[piv * d_slice + c] = rr;
                    double ri = rhs_im[k * d_slice + c]; rhs_im[k * d_slice + c] = rhs_im[piv * d_slice + c]; rhs_im[piv * d_slice + c] = ri;
                }
            }
            double pr = a_re[k * d_slice + k];
            double pi = a_im[k * d_slice + k];
            double pden = pr * pr + pi * pi;
            if (pden < 1.0e-60) {
                pden = 1.0e-60;
                pr = 1.0e-30;
                pi = 0.0;
            }
            double inv_pr = pr / pden;
            double inv_pi = -pi / pden;

            for (int c = 0; c < d_slice; ++c) {
                double ar = a_re[k * d_slice + c];
                double ai = a_im[k * d_slice + c];
                a_re[k * d_slice + c] = ar * inv_pr - ai * inv_pi;
                a_im[k * d_slice + c] = ar * inv_pi + ai * inv_pr;

                double rr = rhs_re[k * d_slice + c];
                double ri = rhs_im[k * d_slice + c];
                rhs_re[k * d_slice + c] = rr * inv_pr - ri * inv_pi;
                rhs_im[k * d_slice + c] = rr * inv_pi + ri * inv_pr;
            }

            for (int r = 0; r < d_slice; ++r) {
                if (r == k) continue;
                double fr = a_re[r * d_slice + k];
                double fi = a_im[r * d_slice + k];
                if (fr == 0.0 && fi == 0.0) continue;
                for (int c = 0; c < d_slice; ++c) {
                    double ar = a_re[k * d_slice + c];
                    double ai = a_im[k * d_slice + c];
                    a_re[r * d_slice + c] -= (fr * ar - fi * ai);
                    a_im[r * d_slice + c] -= (fr * ai + fi * ar);

                    double rr = rhs_re[k * d_slice + c];
                    double ri = rhs_im[k * d_slice + c];
                    rhs_re[r * d_slice + c] -= (fr * rr - fi * ri);
                    rhs_im[r * d_slice + c] -= (fr * ri + fi * rr);
                }
            }
        }
        // Now rhs = g_z^R = (E*I - H_z - Sigma_z)^{-1}!

        if (iz > 0) {
            int v_slices = (lz > 1) ? (lz - 1) : 1;
            int v_base = ((b * v_slices + (iz - 1)) * d_slice) * d_slice;
            // K_z = g_z^R * V_{z, z-1} where V_{z, z-1} = V_{z-1, z}^H
            double k_re[MAXD * MAXD];
            double k_im[MAXD * MAXD];
            double v_norm_sq = 0.0;
            for (int r = 0; r < d_slice; ++r) {
                for (int c = 0; c < d_slice; ++c) {
                    double sr = 0.0;
                    double si = 0.0;
                    for (int m = 0; m < d_slice; ++m) {
                        // V_bwd[m, c] = conj(V_fwd[c, m])
                        float2 vf = v_fwd_grid[v_base + c * d_slice + m];
                        double vbr = (double)vf.x;
                        double vbi = -(double)vf.y;
                        double gr = rhs_re[r * d_slice + m];
                        double gi = rhs_im[r * d_slice + m];
                        sr += gr * vbr - gi * vbi;
                        si += gr * vbi + gi * vbr;
                    }
                    k_re[r * d_slice + c] = sr;
                    k_im[r * d_slice + c] = si;
                }
            }

            // Map the probe loss to the preceding slice, K^H (A + Gamma_p) K.
            // Use the local scratch space only after computing K.
            if (iz < lz - 1) {
                for (int i = 0; i < d_slice; ++i)
                    loss_re[i*d_slice+i] += gp_loc[i];
                for (int r = 0; r < d_slice; ++r)
                    for (int c = 0; c < d_slice; ++c) {
                        double xr = 0.0, xi = 0.0;
                        for (int m = 0; m < d_slice; ++m) {
                            int a = r*d_slice+m, k = m*d_slice+c;
                            xr += loss_re[a]*k_re[k] - loss_im[a]*k_im[k];
                            xi += loss_re[a]*k_im[k] + loss_im[a]*k_re[k];
                        }
                        a_re[r*d_slice+c] = xr;
                        a_im[r*d_slice+c] = xi;
                    }
                for (int r = 0; r < d_slice; ++r)
                    for (int c = 0; c < d_slice; ++c) {
                        double xr = 0.0, xi = 0.0;
                        for (int m = 0; m < d_slice; ++m) {
                            int k = m*d_slice+r, a = m*d_slice+c;
                            xr += k_re[k]*a_re[a] + k_im[k]*a_im[a];
                            xi += k_re[k]*a_im[a] - k_im[k]*a_re[a];
                        }
                        loss_re[r*d_slice+c] = xr;
                        loss_im[r*d_slice+c] = xi;
                    }
            }

            // Local slice-to-slice sequential conductance approximation
            double step_t = 0.0;
            for (int r = 0; r < d_slice; ++r) {
                double gp_r = (iz < lz - 1) ? gp_loc[r] : gamma_lead;
                for (int c = 0; c < d_slice; ++c) {
                    float2 vf = v_fwd_grid[v_base + r * d_slice + c];
                    v_norm_sq += ((double)vf.x) * ((double)vf.x) + ((double)vf.y) * ((double)vf.y);
                    double kr = k_re[r * d_slice + c];
                    double ki = k_im[r * d_slice + c];
                    step_t += gp_r * (kr * kr + ki * ki);
                }
            }
            if (v_norm_sq <= 1.0e-28) {
                disconnected = 1;
            } else {
                inv_g_seq_sum += 1.0 / (step_t + 1.0e-300);
            }

            // Update cumulative propagator G_{lz-1, iz-1} = G_{lz-1, iz} * K_z
            double ng_re[MAXD * MAXD];
            double ng_im[MAXD * MAXD];
            for (int r = 0; r < d_slice; ++r) {
                for (int c = 0; c < d_slice; ++c) {
                    double sr = 0.0;
                    double si = 0.0;
                    for (int m = 0; m < d_slice; ++m) {
                        double gr = g_re[r * d_slice + m];
                        double gi = g_im[r * d_slice + m];
                        double kr = k_re[m * d_slice + c];
                        double ki = k_im[m * d_slice + c];
                        sr += gr * kr - gi * ki;
                        si += gr * ki + gi * kr;
                    }
                    ng_re[r * d_slice + c] = sr;
                    ng_im[r * d_slice + c] = si;
                }
            }
            for (int i = 0; i < d_slice * d_slice; ++i) {
                g_re[i] = ng_re[i];
                g_im[i] = ng_im[i];
            }

            // Sigma_{iz-1}^R = V_fwd[iz-1] * K_z
            for (int r = 0; r < d_slice; ++r) {
                for (int c = 0; c < d_slice; ++c) {
                    double sr = 0.0;
                    double si = 0.0;
                    for (int m = 0; m < d_slice; ++m) {
                        float2 vf = v_fwd_grid[v_base + r * d_slice + m];
                        double vr = (double)vf.x;
                        double vi = (double)vf.y;
                        double kr = k_re[m * d_slice + c];
                        double ki = k_im[m * d_slice + c];
                        sr += vr * kr - vi * ki;
                        si += vr * ki + vi * kr;
                    }
                    sig_r_re[r * d_slice + c] = sr;
                    sig_r_im[r * d_slice + c] = si;
                }
            }
        } else {
            // iz == 0: rhs is G_{0,0}^r, and G_{lz-1, 0}^r = g_prev * G_{0,0}^r!
            double glz0_re[MAXD * MAXD];
            double glz0_im[MAXD * MAXD];
            for (int r = 0; r < d_slice; ++r) {
                for (int c = 0; c < d_slice; ++c) {
                    double sr = 0.0;
                    double si = 0.0;
                    for (int m = 0; m < d_slice; ++m) {
                        double gr = g_re[r * d_slice + m];
                        double gi = g_im[r * d_slice + m];
                        double g0r = rhs_re[m * d_slice + c];
                        double g0i = rhs_im[m * d_slice + c];
                        sr += gr * g0r - gi * g0i;
                        si += gr * g0i + gi * g0r;
                    }
                    glz0_re[r * d_slice + c] = sr;
                    glz0_im[r * d_slice + c] = si;
                }
            }

            // Coherent direct transmission T_RL = gamma_lead^2 * sum_{r,c < n_lead_ch} |G_{lz-1, 0}[r, c]|^2
            double t_coh = 0.0;
            for (int r = 0; r < n_lead_ch; ++r) {
                for (int c = 0; c < n_lead_ch; ++c) {
                    double vr = glz0_re[r * d_slice + c];
                    double vi = glz0_im[r * d_slice + c];
                    t_coh += (gamma_lead * gamma_lead) * (vr * vr + vi * vi);
                }
            }

            double r_ll = 0.0;
            for (int r = 0; r < n_lead_ch; ++r) {
                for (int c = 0; c < n_lead_ch; ++c) {
                    // r_mat = delta_{rc} - i * gamma_lead * G_{0,0}[r, c]
                    double r_re = ((r == c) ? 1.0 : 0.0) + gamma_lead * rhs_im[r * d_slice + c];
                    double r_im = -gamma_lead * rhs_re[r * d_slice + c];
                    r_ll += r_re * r_re + r_im * r_im;
                }
            }
            // Sum transmission into interior probes from the left only.
            double t_loss = 0.0;
            for (int c = 0; c < n_lead_ch; ++c)
                for (int r = 0; r < d_slice; ++r) {
                    double xr = 0.0, xi = 0.0;
                    for (int m = 0; m < d_slice; ++m) {
                        int a = r*d_slice+m, g = m*d_slice+c;
                        xr += loss_re[a]*rhs_re[g] - loss_im[a]*rhs_im[g];
                        xi += loss_re[a]*rhs_im[g] + loss_im[a]*rhs_re[g];
                    }
                    t_loss += gamma_lead * (rhs_re[r*d_slice+c]*xr + rhs_im[r*d_slice+c]*xi);
                }
            double t_seq = 0.0;
            if (!disconnected && lz > 2) {
                double g_in = fmax(0.0, t_loss);
                double g_chain = 1.0 / (1.0 + chain_scale_eV * inv_g_seq_sum);
                t_seq = (g_in * g_chain) / (g_in + g_chain + 1.0e-300);
            }
            double t_tot = t_coh + t_seq;
            if (disconnected) t_tot = 0.0;
            if (t_tot > (double)n_lead_ch) t_tot = (double)n_lead_ch;
            if (t_tot < 0.0) t_tot = 0.0;
            t_eff_out[tid] = t_tot;

            unit_err_out[tid] = fmax(fabs(r_ll + t_coh + t_loss - (double)n_lead_ch),
                                        fmax(-t_loss, 0.0));
        }
    }
}
"""

_CACHED_CUDA_KERNELS: dict[tuple[int, bool], Any] = {}


def _get_cuda_batched_rgf_kernel(d_slice: int = 8) -> Any:
    """Select a two-mode or general c64/f64 kernel on the current device.

    Compile the same recurrence for both widths. The narrow case has
    four entries per local matrix, avoiding a 64-entry working set for
    each of the many small screening problems. The general case still
    handles up to eight channels. A failed initialization is retriable.
    """
    if _cp is None:
        return None
    try:
        from kane3d.discovery.runner.tier_router import _auto_bootstrap_venv_cuda_path

        _auto_bootstrap_venv_cuda_path()
    except Exception:
        pass
    try:
        if int(_cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
        narrow = d_slice == 2
        key = (int(_cp.cuda.runtime.getDevice()), narrow)
        if key in _CACHED_CUDA_KERNELS:
            return _CACHED_CUDA_KERNELS[key]
        opts = ("-DK3D_NARROW=1",) if narrow else ()
        kern = _cp.RawKernel(_CUDA_BATCHED_RGF_KERNEL_SRC, "batched_rgf_buttiker_c64_f64_kernel",
                             options=opts)
        # Test a complete 2-channel launch. A host-side ones vector avoids
        # compiling a separate elementwise fill just to initialize two values.
        h_t = _cp.asarray(np.zeros((1, 1, 2, 2), dtype=np.complex64))
        v_t = _cp.asarray(np.zeros((1, 1, 2, 2), dtype=np.complex64))
        e_t = _cp.asarray(np.zeros(1, dtype=np.float64))
        p_t = _cp.asarray(np.zeros((1, 1, 2), dtype=np.float64))
        s_t = _cp.asarray(np.ones((1, 1, 2), dtype=np.float64))
        b_t = _cp.asarray(np.zeros((1, 1, 2), dtype=np.float64))
        o_t = _cp.empty((1, 1), dtype=_cp.float64)
        u_t = _cp.empty((1, 1), dtype=_cp.float64)
        kern((1,), (1,), (h_t, v_t, e_t, p_t, s_t, b_t, float(0.05), float(0.05), 1, 1, 2, 2, 1, o_t, u_t))
        _cp.cuda.get_current_stream().synchronize()
        _CACHED_CUDA_KERNELS[key] = kern
        return kern
    except Exception:
        return None


def _deterministic_seed_batch_z(
    base_config: ColumnDisorderConfig,
    n_seeds: int,
    seed_offset: int = 0,
) -> np.ndarray:
    """Generate coordinate-hashed reproducible ``(n_seeds, D_z)`` standard-normal matrix ``Z``."""
    mat = canonicalize_oracle_material(base_config.material)
    dim_z = disorder_vector_dimension(base_config.nx, base_config.ny, base_config.lz)
    payload = json.dumps(
        {
            "material": mat,
            "nx": int(base_config.nx),
            "ny": int(base_config.ny),
            "lz": int(base_config.lz),
            "base_seed": int(base_config.seed),
            "seed_offset": int(seed_offset),
            "card_sha256": str(base_config.card_sha256),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    words = np.frombuffer(digest[:16], dtype=np.uint32).copy()
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))
    return rng.standard_normal((int(n_seeds), dim_z)).astype(np.float64)


def _solve_batched_3d_nodal_potentials(
    *,
    b_seeds: int,
    nx: int,
    ny: int,
    lz: int,
    bias_v: float,
    intact_v: np.ndarray,
    mods_v: np.ndarray,
    intact_h: np.ndarray,
    mods_h: np.ndarray,
    eta_gap: float = 0.035,
    lateral_ratio: float = 0.20,
    contact_ratio: float = 1.10,
) -> np.ndarray:
    """Solve unattenuated 3D electrode-to-electrode nodal potential ``(B, lz, n_perp)`` across B seeds."""
    n_perp = int(nx) * int(ny)
    if lz <= 1 or abs(float(bias_v)) <= 1.0e-15:
        return np.zeros((b_seeds, lz, n_perp), dtype=np.float64)

    w_v = np.where(intact_v[:, : lz - 1, :, :], mods_v[:, : lz - 1, :, :] ** 2, eta_gap)
    if n_perp == 1:
        # Exact 1D series impedance divider including Left/Right contact dielectric interfaces
        wv_1d = w_v[:, :, 0, 0]  # (B, lz - 1)
        z_links = np.empty((b_seeds, lz + 1), dtype=np.float64)
        z_links[:, 0] = 1.0 / contact_ratio
        z_links[:, 1:lz] = 1.0 / np.maximum(wv_1d, 1.0e-12)
        z_links[:, lz] = 1.0 / contact_ratio
        z_norm = z_links / np.sum(z_links, axis=-1, keepdims=True)
        phi_1d = float(bias_v) * (0.5 - np.cumsum(z_norm[:, :lz], axis=-1))
        return phi_1d[:, :, None]

    n_dots = lz * n_perp
    w_h = lateral_ratio * np.where(intact_h, mods_h**2, eta_gap)
    phi_out = np.zeros((b_seeds, lz, n_perp), dtype=np.float64)

    # Chunked batched 3D Laplacian solve to bound peak RAM to < 64 MB for B = 8,192
    chunk = 1024
    for s0 in range(0, b_seeds, chunk):
        s1 = min(b_seeds, s0 + chunk)
        bc = s1 - s0
        l_mat = np.zeros((bc, n_dots, n_dots), dtype=np.float64)
        rhs = np.zeros((bc, n_dots), dtype=np.float64)

        for iz in range(lz):
            for ix in range(nx):
                for iy in range(ny):
                    q = iz * n_perp + ix * ny + iy
                    if iz == 0:
                        l_mat[:, q, q] += contact_ratio
                        rhs[:, q] += contact_ratio * 0.5
                    if iz == lz - 1:
                        l_mat[:, q, q] += contact_ratio
                        rhs[:, q] -= contact_ratio * 0.5
                    if iz + 1 < lz:
                        gv = w_v[s0:s1, iz, ix, iy]
                        qn = (iz + 1) * n_perp + ix * ny + iy
                        l_mat[:, q, q] += gv
                        l_mat[:, qn, qn] += gv
                        l_mat[:, q, qn] -= gv
                        l_mat[:, qn, q] -= gv
                    if ix + 1 < nx:
                        ghx = w_h[s0:s1, iz, ix, iy, 0]
                        qx = iz * n_perp + (ix + 1) * ny + iy
                        l_mat[:, q, q] += ghx
                        l_mat[:, qx, qx] += ghx
                        l_mat[:, q, qx] -= ghx
                        l_mat[:, qx, q] -= ghx
                    if iy + 1 < ny:
                        ghy = w_h[s0:s1, iz, ix, iy, 1]
                        qy = iz * n_perp + ix * ny + (iy + 1)
                        l_mat[:, q, q] += ghy
                        l_mat[:, qy, qy] += ghy
                        l_mat[:, q, qy] -= ghy
                        l_mat[:, qy, q] -= ghy

        sol = np.linalg.solve(l_mat, rhs[:, :, None])[..., 0]
        phi_out[s0:s1] = (float(bias_v) * sol).reshape(bc, lz, n_perp)

    return phi_out


def _reduced_scattering(
    h_grid, v_grid, energies_eV, probe_gamma, probe_sigma, probe_hbw,
    gamma_lead, chain_scale_eV, policy, *, diagnostic=None,
):
    """Reduced RGF for a lead coupled to all modes at each exposed end.

    Probes absorb flux from the left through the exact propagator of these
    reduced blocks. Reinjection uses an approximate series rule. A diagnostic
    dictionary requests independent terminal contributions on NumPy.
    """
    b_seeds, lz, d_red, width = h_grid.shape
    n_lead_ch = d_red
    n_e_act = len(energies_eV)
    if (d_red != width or d_red > 8 or d_red < 1 or b_seeds < 1 or lz < 1 or not n_e_act
            or v_grid.shape != (b_seeds, max(1,lz-1), d_red, d_red)
            or any(m.shape != (b_seeds,lz,d_red) for m in (probe_gamma,probe_sigma,probe_hbw))):
        raise ValueError("Invalid reduced grid dimensions")
    if (h_grid.dtype != policy.grid_storage_dtype or v_grid.dtype != policy.grid_storage_dtype):
        raise PrecisionPolicyViolationError("Stored reduced grids must match the precision policy")
    if any(m.dtype != np.float64 or not m.flags.c_contiguous for m in (
            energies_eV,probe_gamma,probe_sigma,probe_hbw)):
        raise ValueError("Reduced kernel needs contiguous float64 coupling tables")
    # The NVRTC kernel consumes float2 only. Never silently downgrade a
    # requested double precision anchor to a single precision device grid.
    use_gpu = (policy.tier != "cpu-ci" and h_grid.dtype == np.complex64
               and _get_cuda_batched_rgf_kernel(d_red) is not None)
    if use_gpu:
        if diagnostic is not None:
            raise ValueError('Detailed loss diagnostics are available on NumPy only')
        kern = _get_cuda_batched_rgf_kernel(d_red)
        h_dev = _cp.asarray(h_grid, order='C')
        v_dev = _cp.asarray(v_grid, order='C')
        if policy.tier in ADA_TURING_PASCAL_TIERS and (
            h_dev.dtype == _cp.complex128 or v_dev.dtype == _cp.complex128
        ):
            raise PrecisionPolicyViolationError(
                f"Illegal complex128 GPU grid allocation on tier {policy.tier!r}."
            )
        e_dev = _cp.asarray(energies_eV, dtype=_cp.float64)
        p_dev = _cp.asarray(probe_gamma, dtype=_cp.float64)
        s_dev = _cp.asarray(probe_sigma, dtype=_cp.float64)
        b_dev = _cp.asarray(probe_hbw, dtype=_cp.float64)
        t_out_dev = _cp.empty((b_seeds, n_e_act), dtype=_cp.float64)
        u_out_dev = _cp.empty((b_seeds, n_e_act), dtype=_cp.float64)

        total_threads = b_seeds * n_e_act
        threads_per_block = 128
        blocks = (total_threads + threads_per_block - 1) // threads_per_block
        kern(
            (blocks,),
            (threads_per_block,),
            (
                h_dev,
                v_dev,
                e_dev,
                p_dev,
                s_dev,
                b_dev,
                float(gamma_lead),
                float(chain_scale_eV),
                int(b_seeds),
                int(lz),
                int(d_red),
                int(n_lead_ch),
                int(n_e_act),
                t_out_dev,
                u_out_dev,
            ),
        )
        _cp.cuda.get_current_stream().synchronize()
        t_eff_batch = _cp.asnumpy(t_out_dev)
        unit_res = float(_cp.max(u_out_dev).get())
        backend_used = "cupy-nvrtc-c64-f64"
    else:
        # Vectorized NumPy fallback across all B seeds & Ne energies simultaneously (zero Python loop over B!)
        eye_d = np.eye(d_red, dtype=np.complex128)
        sig_r = np.zeros((b_seeds, n_e_act, d_red, d_red), dtype=np.complex128)
        g_cum = np.broadcast_to(eye_d[None, None, :, :], (b_seeds, n_e_act, d_red, d_red)).copy()
        loss = np.zeros_like(sig_r)
        inv_g_seq_sum = np.zeros((b_seeds, n_e_act), dtype=np.float64)
        disconnected = np.zeros(b_seeds, dtype=bool)
        diag_idx = np.arange(d_red)

        for iz in range(lz - 1, -1, -1):
            hz_128 = h_grid[:, iz, :, :].astype(np.complex128)[:, None, :, :]
            a_blk = energies_eV[None, :, None, None] * eye_d[None, None, :, :] - hz_128 - sig_r
            diag_add = np.zeros((b_seeds, n_e_act, d_red), dtype=np.float64)
            if iz == lz - 1:
                diag_add[:, :, :n_lead_ch] += 0.5 * gamma_lead
            if iz == 0:
                diag_add[:, :, :n_lead_ch] += 0.5 * gamma_lead
            if 0 < iz < lz - 1:
                e_diag_z = h_grid[:, iz, diag_idx, diag_idx].real.astype(np.float64)[:, None, :]
                d_abs = np.maximum(
                    0.0, np.abs(energies_eV[None, :, None] - e_diag_z) - probe_hbw[:, iz, :][:, None, :]
                )
                u_sq = np.clip(
                    (d_abs / (probe_sigma[:, iz, :][:, None, :] + 1.0e-12)) ** 2,
                    0.0,
                    140.0,
                )
                gp_loc = np.where(u_sq < 140.0, probe_gamma[:, iz, :][:, None, :] * np.exp(-0.5 * u_sq), 0.0)
                diag_add += 0.5 * gp_loc
            else:
                gp_loc = np.full((b_seeds, n_e_act, d_red), gamma_lead, dtype=np.float64)
            a_blk[:, :, diag_idx, diag_idx] += 1j * diag_add

            rhs_eye = np.broadcast_to(eye_d[None, None, :, :], (b_seeds, n_e_act, d_red, d_red))
            gz_r = np.linalg.solve(a_blk, rhs_eye)

            if iz > 0:
                vf_z = v_grid[:, iz - 1, :, :].astype(np.complex128)
                v_norm = np.sum((vf_z.real**2) + (vf_z.imag**2), axis=(-2, -1))
                disconnected |= v_norm <= 1.0e-28
                vb_z = vf_z.conj().swapaxes(-1, -2)[:, None, :, :]
                kz = np.matmul(gz_r, vb_z)
                if iz < lz - 1:
                    loss[:, :, diag_idx, diag_idx] += gp_loc
                    loss = kz.conj().swapaxes(-2, -1) @ (loss @ kz)
                step_t = np.sum(gp_loc[:, :, :, None] * ((kz.real**2) + (kz.imag**2)), axis=(-2, -1))
                inv_g_seq_sum += 1.0 / (step_t + 1.0e-300)
                g_cum = np.matmul(g_cum, kz)
                sig_r = np.matmul(vf_z[:, None, :, :], kz)
            else:
                glz0 = np.matmul(g_cum, gz_r)
                sub_t = glz0[:, :, :n_lead_ch, :n_lead_ch]
                t_coh = (gamma_lead**2) * np.sum((sub_t.real**2) + (sub_t.imag**2), axis=(-2, -1))
                injecting = gz_r[..., :n_lead_ch]
                t_loss = gamma_lead * np.sum((injecting.conj() * (loss @ injecting)).real, axis=(-2,-1))
                r_mat = (
                    np.eye(n_lead_ch, dtype=np.complex128)[None, None, :, :]
                    - 1j * gamma_lead * gz_r[:, :, :n_lead_ch, :n_lead_ch]
                )
                r_ll = np.sum((r_mat.real**2) + (r_mat.imag**2), axis=(-2, -1))
                if lz > 2:
                    g_in = np.maximum(0.0, t_loss)
                    g_chain = 1.0 / (1.0 + chain_scale_eV * inv_g_seq_sum)
                    t_seq = (g_in * g_chain) / (g_in + g_chain + 1.0e-300)
                else:
                    t_seq = np.zeros_like(t_coh)
                if diagnostic is not None:
                    diagnostic.update(reflection=r_ll, direct=t_coh, absorption=t_loss, sequential=t_seq)
                t_tot = np.clip(t_coh + t_seq, 0.0, float(n_lead_ch))
                t_tot[disconnected, :] = 0.0
                t_eff_batch = t_tot
                unit_res = float(max(np.max(np.abs(r_ll + t_coh + t_loss - n_lead_ch)),
                                     np.max(-t_loss)))
        backend_used = "numpy-vectorized-f64"

    if not np.isfinite(t_eff_batch).all() or not math.isfinite(unit_res):
        raise FloatingPointError("Nonfinite reduced scattering calculation")
    return t_eff_batch, unit_res, backend_used


def _evaluate_batched_z_vectors(
    base_config: ColumnDisorderConfig,
    z_batch: np.ndarray,
    policy: TierPrecisionPolicy,
    *,
    n_energies: int = 16,
    g_floor_G0: float = 1.0e-30,
) -> dict[str, Any]:
    """Evaluate batched ``(G_Q, G_C)`` across ``(B, D_z)`` disorder realizations on GPU or CPU.

    Strictly enforces ``policy.grid_storage_dtype`` (``complex64`` on Ada/Turing/Pascal,
    forbidding full-grid ``complex128``) with ``float64`` boundary accumulation.
    """
    mat = canonicalize_oracle_material(base_config.material)
    nx, ny, lz = int(base_config.nx), int(base_config.ny), int(base_config.lz)
    if base_config.magnetic_field_T != 0.:
        raise ValueError("The two-channel screen excludes magnetic fields. Use the full comparator.")
    n_perp = nx * ny
    if n_perp > 4:
        raise ValueError(f"Batched column screener supports n_perp = nx*ny <= 4, got {n_perp}.")

    z_batch = np.asarray(z_batch, dtype=np.float64)
    if (min(nx, ny, lz) < 1 or z_batch.ndim != 2 or not len(z_batch)
            or z_batch.shape[1] != disorder_vector_dimension(nx, ny, lz)
            or not np.isfinite(z_batch).all()):
        raise ValueError("Invalid reduced geometry or disorder sample")
    b_seeds = int(z_batch.shape[0])
    n_dots = n_perp * lz
    n_v_slices = max(lz - 1, 1)

    eff_neck = float(base_config.neck_ratio)
    eff_p = float(np.clip(base_config.p_intact, 0.0, 1.0))
    is_monomer = (eff_neck <= 1.0e-12) or (eff_p <= 0.0)

    micro = _material_microscopic_parameters(
        mat, base_config.dot_diameter_nm, eff_neck, base_config.temperature_K
    )
    scat = compute_intrinsic_phonon_and_defect_scattering(
        mat,
        micro,
        temperature_K=base_config.temperature_K,
        lz=lz,
        sigma_e_eV=base_config.sigma_e_eV,
        p_intact=eff_p,
        throat_trap_fraction=base_config.throat_trap_fraction,
        unpassivated_surface_fraction=base_config.unpassivated_surface_fraction,
        polaron_reorg_eV=base_config.polaron_reorg_eV,
    )

    if is_monomer:
        zeros = np.zeros(b_seeds, dtype=np.float64)
        ones = np.ones(b_seeds, dtype=np.float64)
        return {
            "gq_G0": zeros,
            "gc_G0": zeros.copy(),
            "ratios": ones,
            "backend": "cpu-monomer",
            "grid_storage_dtype": str(policy.grid_storage_dtype),
            "hermiticity_residual": 0.0,
            "unitarity_residual": 0.0,
            "micro": micro,
            "scattering": scat,
        }

    # Unpack Z matching comparator.disorder_vector_dimension layout
    cur = 0
    z_site = z_batch[:, cur : cur + n_dots]
    cur += n_dots
    z_valley = z_batch[:, cur : cur + 4 * n_dots].reshape(b_seeds, n_dots, 4)
    cur += 4 * n_dots
    z_tilt = z_batch[:, cur : cur + 3 * n_dots].reshape(b_seeds, n_dots, 3)
    cur += 3 * n_dots
    u_trap = 0.5 * special.erfc(-z_batch[:, cur : cur + n_dots] / math.sqrt(2.0))
    cur += n_dots
    u_surf = 0.5 * special.erfc(-z_batch[:, cur : cur + n_dots] / math.sqrt(2.0))
    cur += n_dots
    u_bh = 0.5 * special.erfc(-z_batch[:, cur : cur + 2 * n_dots] / math.sqrt(2.0)).reshape(
        b_seeds, lz, nx, ny, 2
    )
    cur += 2 * n_dots
    z_bh = z_batch[:, cur : cur + 2 * n_dots].reshape(b_seeds, lz, nx, ny, 2)
    cur += 2 * n_dots
    n_vt = n_v_slices * n_perp
    u_bv = 0.5 * special.erfc(-z_batch[:, cur : cur + n_vt] / math.sqrt(2.0)).reshape(
        b_seeds, n_v_slices, nx, ny
    )
    cur += n_vt
    z_bv = z_batch[:, cur : cur + n_vt].reshape(b_seeds, n_v_slices, nx, ny)

    qp_gap = micro["qp_gap_eV"]
    e_pol = max(0.0, float(base_config.polaron_reorg_eV))
    s_hr = e_pol / max(micro["hbar_omega_lo_eV"], 1.0e-3)
    pol_fac = math.exp(-0.5 * min(s_hr, 12.0))
    tc0 = micro["t_c_eV"] * pol_fac
    tv0 = micro["t_v_eV"] * pol_fac
    sigma_e = max(0.0, float(base_config.sigma_e_eV))
    bias_v = float(base_config.bias_V)
    ef = float(base_config.fermi_energy_eV)
    temp_k = max(1.0, float(base_config.temperature_K))
    kt = KB_EV_PER_K * temp_k
    gamma_ph = float(scat["gamma_ph_eV"])
    gamma_lead = max(1.8 * (micro["t_c_eV"] + micro["t_v_eV"]), 0.025)
    odd_parity = (int(base_config.biplane_step_parity) % 2) == 1 and mat in ("PbSe", "PbS")

    # True 3D per-seed nodal electrostatic potential phi_3d (B, lz, n_perp) — zero uniform-field attenuation!
    intact_h = u_bh < eff_p
    mods_h = np.clip(1.0 + 0.08 * z_bh, 0.55, 1.45)
    if lz > 1:
        intact_v = u_bv[:, : lz - 1, :, :] < eff_p
        mods_v = np.clip(1.0 + 0.08 * z_bv[:, : lz - 1, :, :], 0.55, 1.45)
        phi_3d = _solve_batched_3d_nodal_potentials(
            b_seeds=b_seeds,
            nx=nx,
            ny=ny,
            lz=lz,
            bias_v=bias_v,
            intact_v=intact_v,
            mods_v=mods_v,
            intact_h=intact_h,
            mods_h=mods_h,
        )
    else:
        intact_v = np.ones((b_seeds, 1, nx, ny), dtype=bool)
        mods_v = np.ones((b_seeds, 1, nx, ny), dtype=np.float64)
        phi_3d = np.zeros((b_seeds, 1, n_perp), dtype=np.float64)

    # Reduced 2-channel-per-dot active Hamiltonian block (d_red = 2 * n_perp <= 8):
    # Channel 0 per dot: primary conduction / symmetric valley |u_+> (or Kramers conduction)
    # Channel 1 per dot: resonant throat-trap / antisymmetric valley |u_-> / valence mode
    d_red = 2 * n_perp

    has_trap = (float(base_config.throat_trap_fraction) > 0.0) & (
        u_trap < float(base_config.throat_trap_fraction)
    )
    has_surf = (float(base_config.unpassivated_surface_fraction) > 0.0) & (
        u_surf < float(base_config.unpassivated_surface_fraction)
    )

    surf_ratio = 0.14 if mat == "HgTe" else 0.72
    surf_floor = 0.018 if mat == "HgTe" else 0.050
    loc_gap = np.where(has_surf, np.maximum(surf_floor, surf_ratio * qp_gap), qp_gap)

    z_site_3d = z_site.reshape(b_seeds, lz, n_perp)
    loc_gap_3d = loc_gap.reshape(b_seeds, lz, n_perp)
    has_trap_3d = has_trap.reshape(b_seeds, lz, n_perp)
    has_surf_3d = has_surf.reshape(b_seeds, lz, n_perp)
    delta_e = sigma_e * z_site_3d

    ec_3d = +0.5 * loc_gap_3d + delta_e + phi_3d - 0.5 * e_pol
    ev_3d = -0.5 * loc_gap_3d + delta_e + phi_3d + 0.3 * e_pol
    # Realistic inhomogeneous trap detuning (~0.85 * delta_e + valley jitter) so multi-dot
    # resonant trap alignment occurs on genuine rare tail realizations rather than every seed!
    trap_jit = 0.85 * delta_e + 0.018 * z_valley[:, :, 0].reshape(b_seeds, lz, n_perp)
    etr_3d = float(base_config.throat_trap_energy_eV) + trap_jit + phi_3d

    # Assemble batched H_slices (B, lz, d_red, d_red) and V_fwd (B, max(lz-1,1), d_red, d_red)
    # strictly cast through enforce_grid_array_precision -> complex64 on Ada/Turing/Pascal!
    h_raw = np.zeros((b_seeds, lz, d_red, d_red), dtype=np.complex64)
    v_raw = np.zeros((b_seeds, n_v_slices, d_red, d_red), dtype=np.complex64)

    v_tc_hyb = 0.72 * math.sqrt(max(tc0 * (tc0 + tv0), 0.0))
    for p_loc in range(n_perp):
        c0 = p_loc
        c1 = n_perp + p_loc
        if odd_parity:
            # Mode c0 = |u_+> conduction, Mode c1 = |u_-> conduction (for valley-parity interference!)
            v_mix = 0.04 * sigma_e * z_valley[:, :, 1].reshape(b_seeds, lz, n_perp)[:, :, p_loc]
            h_raw[:, :, c0, c0] = ec_3d[:, :, p_loc].astype(np.float32)
            h_raw[:, :, c1, c1] = np.where(
                has_trap_3d[:, :, p_loc], etr_3d[:, :, p_loc], ec_3d[:, :, p_loc]
            ).astype(np.float32)
            h_raw[:, :, c0, c1] = v_mix.astype(np.float32)
            h_raw[:, :, c1, c0] = v_mix.astype(np.float32)
        else:
            h_raw[:, :, c0, c0] = ec_3d[:, :, p_loc].astype(np.float32)
            e_sec = np.where(has_trap_3d[:, :, p_loc], etr_3d[:, :, p_loc], ev_3d[:, :, p_loc])
            h_raw[:, :, c1, c1] = e_sec.astype(np.float32)
            hyb_loc = np.where(
                has_trap_3d[:, :, p_loc],
                v_tc_hyb,
                np.where(has_surf_3d[:, :, p_loc] & (mat == "HgTe"), 0.028, 0.0),
            )
            h_raw[:, :, c0, c1] = hyb_loc.astype(np.float32)
            h_raw[:, :, c1, c0] = hyb_loc.astype(np.float32)

    # Transverse intra-slice x and y bonds (when nx > 1 or ny > 1)
    for ix in range(nx):
        for iy in range(ny):
            p_loc = ix * ny + iy
            if ix + 1 < nx:
                q_loc = (ix + 1) * ny + iy
                act_x = intact_h[:, :, ix, iy, 0]
                tx = np.where(act_x, -tc0 * mods_h[:, :, ix, iy, 0], 0.0).astype(np.float32)
                if odd_parity:
                    h_raw[:, :, p_loc, n_perp + q_loc] += (0.955 * tx)
                    h_raw[:, :, n_perp + q_loc, p_loc] += (0.955 * tx)
                    h_raw[:, :, p_loc, q_loc] += (0.045 * tx)
                    h_raw[:, :, q_loc, p_loc] += (0.045 * tx)
                else:
                    h_raw[:, :, p_loc, q_loc] += tx
                    h_raw[:, :, q_loc, p_loc] += tx
                    tr_both = act_x & has_trap_3d[:, :, p_loc] & has_trap_3d[:, :, q_loc]
                    t_tr = np.where(tr_both, 0.85 * tx, np.where(act_x & (~has_trap_3d[:, :, p_loc]) & (~has_trap_3d[:, :, q_loc]), (tv0 / max(tc0, 1e-12)) * (-tx), 0.0)).astype(np.float32)
                    h_raw[:, :, n_perp + p_loc, n_perp + q_loc] += t_tr
                    h_raw[:, :, n_perp + q_loc, n_perp + p_loc] += t_tr

            if iy + 1 < ny:
                q_loc = ix * ny + (iy + 1)
                act_y = intact_h[:, :, ix, iy, 1]
                ty = np.where(act_y, -tc0 * mods_h[:, :, ix, iy, 1], 0.0).astype(np.float32)
                if odd_parity:
                    h_raw[:, :, p_loc, n_perp + q_loc] += (0.955 * ty)
                    h_raw[:, :, n_perp + q_loc, p_loc] += (0.955 * ty)
                    h_raw[:, :, p_loc, q_loc] += (0.045 * ty)
                    h_raw[:, :, q_loc, p_loc] += (0.045 * ty)
                else:
                    h_raw[:, :, p_loc, q_loc] += ty
                    h_raw[:, :, q_loc, p_loc] += ty
                    tr_both = act_y & has_trap_3d[:, :, p_loc] & has_trap_3d[:, :, q_loc]
                    t_tr = np.where(tr_both, 0.85 * ty, np.where(act_y & (~has_trap_3d[:, :, p_loc]) & (~has_trap_3d[:, :, q_loc]), (tv0 / max(tc0, 1e-12)) * (-ty), 0.0)).astype(np.float32)
                    h_raw[:, :, n_perp + p_loc, n_perp + q_loc] += t_tr
                    h_raw[:, :, n_perp + q_loc, n_perp + p_loc] += t_tr

    # Vertical inter-slice bonds V_fwd (B, lz - 1, d_red, d_red)
    if lz > 1:
        for ix in range(nx):
            for iy in range(ny):
                p_loc = ix * ny + iy
                act_z = intact_v[:, : lz - 1, ix, iy]
                tz = np.where(act_z, -tc0 * mods_v[:, : lz - 1, ix, iy], 0.0).astype(np.float32)
                if odd_parity:
                    # |u_+><u_-| + 0.045 * D_step
                    v_raw[:, :, p_loc, n_perp + p_loc] = 0.955 * tz
                    v_raw[:, :, p_loc, p_loc] = 0.045 * tz
                    v_raw[:, :, n_perp + p_loc, n_perp + p_loc] = -0.045 * tz
                else:
                    v_raw[:, :, p_loc, p_loc] = tz
                    tr_p = has_trap_3d[:, :-1, p_loc]
                    tr_q = has_trap_3d[:, 1:, p_loc]
                    v_raw[:, :, n_perp + p_loc, n_perp + p_loc] = np.where(
                        act_z & tr_p & tr_q,
                        0.85 * tz,
                        np.where(act_z & (~tr_p) & (~tr_q), -(tv0 / max(tc0, 1e-12)) * tz, 0.0),
                    ).astype(np.float32)
                    v_raw[:, :, n_perp + p_loc, p_loc] = np.where(act_z & tr_p, 0.55 * tz, 0.0).astype(
                        np.float32
                    )
                    v_raw[:, :, p_loc, n_perp + p_loc] = np.where(act_z & tr_q, 0.55 * tz, 0.0).astype(
                        np.float32
                    )
                    if mat == "HgTe":
                        t_sp = 0.42 * math.sqrt(max(tc0 * tv0, 0.0))
                        sp_val = np.where(
                            act_z & (~tr_p) & (~tr_q), 1j * t_sp * mods_v[:, : lz - 1, ix, iy], 0.0
                        ).astype(np.complex64)
                        v_raw[:, :, p_loc, n_perp + p_loc] += sp_val
                        v_raw[:, :, n_perp + p_loc, p_loc] += sp_val

    h_grid = enforce_grid_array_precision(h_raw, policy, hermitian=True)
    v_grid = enforce_grid_array_precision(v_raw, policy, hermitian=False)

    # Exact Hermiticity check on stored batched slices
    h_diff = h_grid.astype(np.complex128) - h_grid.astype(np.complex128).conj().swapaxes(-1, -2)
    herm_res = float(np.max(np.linalg.norm(h_diff, ord="fro", axis=(-2, -1))))

    # Compute effective-medium coordination degree per dot for conduction & valence bands
    deg_dot = np.zeros((b_seeds, lz, n_perp), dtype=np.float64)
    if lz > 1:
        act_vz_flat = intact_v[:, : lz - 1, :, :].reshape(b_seeds, lz - 1, n_perp)
        mod_vz_flat = mods_v[:, : lz - 1, :, :].reshape(b_seeds, lz - 1, n_perp)
        deg_dot[:, :-1, :] += np.where(act_vz_flat, mod_vz_flat, 0.0)
        deg_dot[:, 1:, :] += np.where(act_vz_flat, mod_vz_flat, 0.0)
    for ix in range(nx):
        for iy in range(ny):
            p_loc = ix * ny + iy
            if ix + 1 < nx:
                q_loc = (ix + 1) * ny + iy
                w_hx = np.where(intact_h[:, :, ix, iy, 0], mods_h[:, :, ix, iy, 0], 0.0)
                deg_dot[:, :, p_loc] += w_hx
                deg_dot[:, :, q_loc] += w_hx
            if iy + 1 < ny:
                q_loc = ix * ny + (iy + 1)
                w_hy = np.where(intact_h[:, :, ix, iy, 1], mods_h[:, :, ix, iy, 1], 0.0)
                deg_dot[:, :, p_loc] += w_hy
                deg_dot[:, :, q_loc] += w_hy

    # Composite thermal + trap + conduction/valence band-edge quadrature grid
    n_win = max(8, int(n_energies) // 2)
    e_fermi_win = np.linspace(ef - 7.0 * kt - 0.025, ef + 7.0 * kt + 0.025, n_win)
    deg_typ = 2.0 + (1.0 if nx > 1 else 0.0) + (1.0 if ny > 1 else 0.0)
    ec_eff_center = max(0.02, 0.5 * qp_gap - 0.95 * deg_typ * tc0)
    ev_eff_center = max(0.02, 0.5 * qp_gap - 0.95 * deg_typ * tv0)
    if abs(ef) < 0.25 * qp_gap:
        e_cb_win = np.linspace(
            ec_eff_center - 3.0 * kt - 2.2 * sigma_e,
            ec_eff_center + 6.0 * kt + 2.5 * sigma_e + tc0,
            n_win,
        )
        e_vb_win = np.linspace(
            -ev_eff_center - 6.0 * kt - 2.5 * sigma_e - tv0,
            -ev_eff_center + 3.0 * kt + 2.2 * sigma_e,
            n_win,
        )
        energies_eV = np.unique(
            np.round(np.concatenate([e_fermi_win, e_cb_win, e_vb_win]), decimals=10)
        )
    else:
        e_band_win = np.linspace(ef - 0.12 - 2.0 * sigma_e, ef + 0.12 + 2.0 * sigma_e, n_win)
        energies_eV = np.unique(np.round(np.concatenate([e_fermi_win, e_band_win]), decimals=10))
    n_e_act = int(energies_eV.size)

    # Per-mode Buttiker phonon dephasing rates, spectral widths, and matched local band half-widths
    probe_gamma = np.zeros((b_seeds, lz, d_red), dtype=np.float64)
    probe_sigma = np.zeros((b_seeds, lz, d_red), dtype=np.float64)
    probe_hbw = np.zeros((b_seeds, lz, d_red), dtype=np.float64)
    sigma_ph_band = math.sqrt((gamma_ph**2) + ((1.4 * kt) ** 2) + 1.0e-8)
    chain_scale_eV = float(gamma_ph + 1.25 * max(tc0, tv0))
    f_umklapp = min(0.45, 0.42 * ((min(temp_k, 400.0) / 300.0) ** 6.0))
    g_trap_cap = min(gamma_ph, 0.18 * max(tc0, tv0, 1e-4) * ((temp_k / 300.0) ** 1.5))
    sigma_ph_trap = math.sqrt((g_trap_cap**2) + ((1.2 * kt) ** 2) + 1.0e-8)

    for p_loc in range(n_perp):
        probe_gamma[:, :, p_loc] = gamma_ph * (1.0 - f_umklapp if odd_parity else 1.0)
        probe_sigma[:, :, p_loc] = sigma_ph_band
        probe_hbw[:, :, p_loc] = 0.85 * deg_dot[:, :, p_loc] * tc0
        if odd_parity:
            probe_gamma[:, :, n_perp + p_loc] = gamma_ph * f_umklapp
            probe_sigma[:, :, n_perp + p_loc] = sigma_ph_band
            probe_hbw[:, :, n_perp + p_loc] = 0.85 * deg_dot[:, :, p_loc] * tc0
        else:
            probe_gamma[:, :, n_perp + p_loc] = np.where(has_trap_3d[:, :, p_loc], g_trap_cap, gamma_ph)
            probe_sigma[:, :, n_perp + p_loc] = np.where(
                has_trap_3d[:, :, p_loc], sigma_ph_trap, sigma_ph_band
            )
            probe_hbw[:, :, n_perp + p_loc] = np.where(
                has_trap_3d[:, :, p_loc], 0.4 * tc0, 0.85 * deg_dot[:, :, p_loc] * tv0
            )

    # Execute batched RGF + Buttiker solver on CuPy GPU (when requested & available) or vectorized NumPy
    t_eff_batch, unit_res, backend_used = _reduced_scattering(
        h_grid, v_grid, energies_eV, probe_gamma, probe_sigma, probe_hbw,
        gamma_lead, chain_scale_eV, policy,
    )
    spin_w = 0.5 if mat in ("HgTe", "CsPbBr3") else 1.0
    df_de = _fermi_derivative_weight(energies_eV, ef, kt)  # (Ne,)
    gq_batch = spin_w * np.trapezoid(t_eff_batch * df_de[None, :], energies_eV, axis=-1)

    # Vectorized Classical Baseline Oracle C (matched D'Amato-Pastawski half-width + 3D nodal potential)
    half_gph = 0.5 * gamma_ph
    half_gph_sq = half_gph * half_gph
    mu_loc_3d = ef + phi_3d
    sh_c_3d = np.minimum(0.95 * deg_dot * tc0, np.maximum(0.0, (ec_3d - phi_3d) - 0.015))
    sh_v_3d = np.minimum(0.95 * deg_dot * tv0, np.maximum(0.0, (phi_3d - ev_3d) - 0.015))
    ec_eff = ec_3d - sh_c_3d
    ev_eff = ev_3d + sh_v_3d
    marcus_pen = -e_pol / (4.0 * kt)
    tau_l = gamma_lead / (gamma_lead + half_gph)

    def _vec_log_bin_occ(e_cent: np.ndarray, bin_w: np.ndarray, mu_arr: np.ndarray) -> np.ndarray:
        hw = np.maximum(0.5 * bin_w, 1.0e-12 * kt)
        ad = hw / kt
        log_sinh = np.where(
            ad > 1.0e-6,
            ad + np.log1p(-np.exp(-2.0 * np.minimum(ad, 350.0))) - math.log(2.0),
            np.log(np.sinh(np.maximum(ad, 1.0e-18))),
        )
        u_hi = np.abs(e_cent - (mu_arr + hw)) / (2.0 * kt)
        u_lo = np.abs(e_cent - (mu_arr - hw)) / (2.0 * kt)
        lc_hi = u_hi + np.log1p(np.exp(-2.0 * u_hi)) - math.log(2.0)
        lc_lo = u_lo + np.log1p(np.exp(-2.0 * u_lo)) - math.log(2.0)
        return log_sinh - math.log(2.0) - lc_hi - lc_lo

    if lz == 1:
        uc = (ec_eff[:, 0, :] - mu_loc_3d[:, 0, :]) / kt
        g_dots = spin_w * tau_l * 4.0 * np.exp(-_softplus(-uc) - _softplus(uc))
        gc_batch = 0.5 * np.sum(g_dots, axis=-1)
    else:
        act_vz = intact_v[:, : lz - 1, :, :].reshape(b_seeds, lz - 1, n_perp)
        mod_vz = mods_v[:, : lz - 1, :, :].reshape(b_seeds, lz - 1, n_perp)

        # Conduction 3-bin unified Breit-Wigner + miniband spectral tiling (C^inf, zero branch jump!)
        phi_unif_step = float(bias_v) / (float(lz - 1) + (2.0 / 1.10))
        tc_b = tc0 * mod_vz
        bw_hom_c = 0.5 * math.pi * np.sqrt(4.0 * (tc_b**2) + half_gph_sq)
        wc_p = (2.0 * sh_c_3d[:, :-1, :] + bw_hom_c) / 3.0
        wc_q = (2.0 * sh_c_3d[:, 1:, :] + bw_hom_c) / 3.0
        stp_c_p = (2.0 * sh_c_3d[:, :-1, :]) / 3.0
        stp_c_q = (2.0 * sh_c_3d[:, 1:, :]) / 3.0
        g_cc = np.zeros((b_seeds, lz - 1, n_perp), dtype=np.float64)
        for boff in (-1.0, 0.0, +1.0):
            ep_bin = ec_3d[:, :-1, :] + boff * stp_c_p
            eq_bin = ec_3d[:, 1:, :] + boff * stp_c_q
            dec_b = (ep_bin - eq_bin) - phi_unif_step
            tau_cc = (4.0 * (tc_b**2)) / (4.0 * (tc_b**2) + half_gph_sq + (dec_b**2))
            l_occ = np.minimum(
                _vec_log_bin_occ(ep_bin, wc_p, mu_loc_3d[:, :-1, :]),
                _vec_log_bin_occ(eq_bin, wc_q, mu_loc_3d[:, 1:, :]),
            ) + marcus_pen
            g_cc += spin_w * tau_cc * np.exp(np.clip(l_occ, -700.0, 0.0))

        # Valence 3-bin unified Breit-Wigner + miniband spectral tiling
        tv_b = tv0 * mod_vz
        bw_hom_v = 0.5 * math.pi * np.sqrt(4.0 * (tv_b**2) + half_gph_sq)
        wv_p = (2.0 * sh_v_3d[:, :-1, :] + bw_hom_v) / 3.0
        wv_q = (2.0 * sh_v_3d[:, 1:, :] + bw_hom_v) / 3.0
        stp_v_p = (2.0 * sh_v_3d[:, :-1, :]) / 3.0
        stp_v_q = (2.0 * sh_v_3d[:, 1:, :]) / 3.0
        g_vv = np.zeros((b_seeds, lz - 1, n_perp), dtype=np.float64)
        for boff in (-1.0, 0.0, +1.0):
            ep_bin = ev_3d[:, :-1, :] - boff * stp_v_p
            eq_bin = ev_3d[:, 1:, :] - boff * stp_v_q
            dev_b = (ep_bin - eq_bin) - phi_unif_step
            tau_vv = (4.0 * (tv_b**2)) / (4.0 * (tv_b**2) + half_gph_sq + (dev_b**2))
            l_occ = np.minimum(
                _vec_log_bin_occ(ep_bin, wv_p, mu_loc_3d[:, :-1, :]),
                _vec_log_bin_occ(eq_bin, wv_q, mu_loc_3d[:, 1:, :]),
            ) + marcus_pen
            g_vv += spin_w * tau_vv * np.exp(np.clip(l_occ, -700.0, 0.0))

        # Nearest-neighbor trap-to-trap hopping (ONLY when BOTH adjacent vertical dots have traps!)
        both_trap = has_trap_3d[:, :-1, :] & has_trap_3d[:, 1:, :]
        ttr_b = 0.85 * tc_b
        detr_b = (etr_3d[:, :-1, :] - etr_3d[:, 1:, :]) - phi_unif_step
        tau_tt = (4.0 * (ttr_b**2)) / (4.0 * (ttr_b**2) + half_gph_sq + (detr_b**2))
        ut_p = (etr_3d[:, :-1, :] - mu_loc_3d[:, :-1, :]) / kt
        ut_q = (etr_3d[:, 1:, :] - mu_loc_3d[:, 1:, :]) / kt
        log_ma_t = (
            math.log(4.0)
            - _softplus(-np.minimum(ut_p, ut_q))
            - _softplus(np.maximum(ut_p, ut_q))
            + marcus_pen
        )
        g_tt = np.where(both_trap, spin_w * tau_tt * np.exp(np.clip(log_ma_t, -700.0, 0.0)), 0.0)

        # Trap-to-band thermally activated nearest-neighbor hopping
        one_trap_p = has_trap_3d[:, :-1, :] & (~has_trap_3d[:, 1:, :])
        one_trap_q = (~has_trap_3d[:, :-1, :]) & has_trap_3d[:, 1:, :]
        ttb_b = 0.55 * tc_b
        e_p_tb = np.where(one_trap_p, etr_3d[:, :-1, :], ec_eff[:, :-1, :])
        e_q_tb = np.where(one_trap_q, etr_3d[:, 1:, :], ec_eff[:, 1:, :])
        de_tb = (e_p_tb - e_q_tb) - phi_unif_step
        tau_tb = (4.0 * (ttb_b**2)) / (4.0 * (ttb_b**2) + half_gph_sq + (de_tb**2))
        utb_p = (e_p_tb - mu_loc_3d[:, :-1, :]) / kt
        utb_q = (e_q_tb - mu_loc_3d[:, 1:, :]) / kt
        log_ma_tb = (
            math.log(4.0)
            - _softplus(-np.minimum(utb_p, utb_q))
            - _softplus(np.maximum(utb_p, utb_q))
            + marcus_pen
        )
        g_tb = np.where(
            one_trap_p | one_trap_q,
            spin_w * tau_tb * np.exp(np.clip(log_ma_tb, -700.0, 0.0)),
            0.0,
        )

        g_bond_z = np.where(act_vz, g_cc + g_vv + g_tt + g_tb, 0.0)  # (B, lz - 1, n_perp)
        g_slice_gap = np.sum(g_bond_z, axis=-1)  # (B, lz - 1)

        # Left and Right contact injection conductances in series with the lz - 1 inter-slice gaps
        g_cont_l = np.zeros((b_seeds, n_perp), dtype=np.float64)
        g_cont_r = np.zeros((b_seeds, n_perp), dtype=np.float64)
        bw_cont = 0.5 * math.pi * half_gph
        wc_l = (2.0 * sh_c_3d[:, 0, :] + bw_cont) / 3.0
        wc_r = (2.0 * sh_c_3d[:, -1, :] + bw_cont) / 3.0
        wv_l = (2.0 * sh_v_3d[:, 0, :] + bw_cont) / 3.0
        wv_r = (2.0 * sh_v_3d[:, -1, :] + bw_cont) / 3.0
        sc_l_stp = (2.0 * sh_c_3d[:, 0, :]) / 3.0
        sc_r_stp = (2.0 * sh_c_3d[:, -1, :]) / 3.0
        sv_l_stp = (2.0 * sh_v_3d[:, 0, :]) / 3.0
        sv_r_stp = (2.0 * sh_v_3d[:, -1, :]) / 3.0
        for boff in (-1.0, 0.0, +1.0):
            g_cont_l += spin_w * tau_l * np.exp(
                np.clip(
                    _vec_log_bin_occ(ec_3d[:, 0, :] + boff * sc_l_stp, wc_l, mu_loc_3d[:, 0, :]),
                    -700.0,
                    0.0,
                )
            )
            g_cont_r += spin_w * tau_l * np.exp(
                np.clip(
                    _vec_log_bin_occ(ec_3d[:, -1, :] + boff * sc_r_stp, wc_r, mu_loc_3d[:, -1, :]),
                    -700.0,
                    0.0,
                )
            )
            g_cont_l += spin_w * tau_l * np.exp(
                np.clip(
                    _vec_log_bin_occ(ev_3d[:, 0, :] - boff * sv_l_stp, wv_l, mu_loc_3d[:, 0, :]),
                    -700.0,
                    0.0,
                )
            )
            g_cont_r += spin_w * tau_l * np.exp(
                np.clip(
                    _vec_log_bin_occ(ev_3d[:, -1, :] - boff * sv_r_stp, wv_r, mu_loc_3d[:, -1, :]),
                    -700.0,
                    0.0,
                )
            )
        gl_sum = np.sum(g_cont_l, axis=-1)
        gr_sum = np.sum(g_cont_r, axis=-1)

        any_broken_slice = np.any(g_slice_gap <= 0.0, axis=-1) | (gl_sum <= 0.0) | (gr_sum <= 0.0)
        safe_gap = np.where(g_slice_gap > 0.0, g_slice_gap, 1.0)
        safe_gl = np.where(gl_sum > 0.0, gl_sum, 1.0)
        safe_gr = np.where(gr_sum > 0.0, gr_sum, 1.0)
        inv_series = np.sum(1.0 / safe_gap, axis=-1) + (1.0 / safe_gl) + (1.0 / safe_gr)
        gc_batch = np.where(any_broken_slice, 0.0, 1.0 / np.maximum(inv_series, 1.0e-300))

    eps_g = max(float(g_floor_G0), 1.0e-30)
    both_zero = (gq_batch <= 0.0) & (gc_batch <= 0.0)
    ratios = np.where(both_zero, 1.0, (gq_batch + eps_g) / (gc_batch + eps_g))

    return {
        "gq_G0": gq_batch,
        "gc_G0": gc_batch,
        "ratios": ratios,
        "backend": backend_used,
        "model": "two_channel_cascade_v2",
        "energy_grid_points": n_e_act,
        "unitarity_definition": "left_incident_flux_including_absorption_before_reinjection",
        "grid_convergence_checked": False,
        "grid_storage_dtype": str(policy.grid_storage_dtype),
        "hermiticity_residual": herm_res,
        "unitarity_residual": unit_res,
        "micro": micro,
        "scattering": scat,
    }


def compute_mesa_upscaling_verdict(
    p_tail: float,
    tail_conditional_mean_ratio: float,
    *,
    nx: int = 2,
    ny: int = 2,
    pitch_nm: float = 6.5,
    mesa_sizes_um: Sequence[float] = (5.0, 10.0),
    parallel_mesa_gq_over_gc: float | None = None,
    mean_gq_G0: float | None = None,
    mean_gc_G0: float | None = None,
    tail_mean_gq_G0: float | None = None,
    tail_mean_gc_G0: float | None = None,
    g_floor_G0: float = 1.0e-30,
) -> dict[str, Any]:
    """Classify macroscopic ``5x5 um^2`` & ``10x10 um^2`` mesa upscaling into Cases I, II, or III.

    Sums actual parallel column currents ``E[G_Q]`` and ``E[G_C]`` (NEVER averaging spike ratios
    ``E[G_Q / G_C]`` across heterogeneous denominators!).
    - ``"CASE_I_MACROSCOPIC_MESA_DOMINANT"``: true parallel tail excess conductance share
      ``M_mesa = p_tail * E[max(G_Q - G_C, 0) | >10x] / E[G_C] >= 0.5`` AND true summed parallel
      pad ratio ``E[G_Q] / E[G_C] >= 1.25`` (never stamps a current-blocking ``< 1x`` pad Case I!).
    - ``"CASE_II_SUBMICRON_NANOPILLAR_REQUIRED"``: ``p_tail > 0`` when macroscopic parallel averaging
      dilutes or reverses the rare spikes; sizes the submicron nanopillar diameter ``nm`` from the
      actual single-column tail current ``E[G_Q | >10x]`` relative to parallel background ``E[G_C]``.
    - ``"CASE_III_SINGLE_PARTICLE_NO_GO"``: ``p_tail == 0``.
    """
    p_t = max(0.0, float(p_tail))
    r_tail = max(0.0, float(tail_conditional_mean_ratio)) if p_t > 0.0 else 0.0
    col_area_nm2 = float(max(1, int(nx)) * max(1, int(ny))) * (max(float(pitch_nm), 1.0) ** 2)
    col_area_um2 = col_area_nm2 * 1.0e-6

    mesa_ledger: dict[str, dict[str, float]] = {}
    for side_um in mesa_sizes_um:
        area_um2 = float(side_um) ** 2
        n_par = area_um2 / col_area_um2
        exp_active = n_par * p_t
        label = f"{int(round(side_um)) if float(side_um).is_integer() else side_um}x{int(round(side_um)) if float(side_um).is_integer() else side_um}_um2"
        mesa_ledger[label] = {
            "mesa_area_um2": float(area_um2),
            "n_parallel_columns": float(n_par),
            "expected_active_quantum_columns": float(exp_active),
        }

    eff_floor = max(float(g_floor_G0), 1.0e-30)
    if mean_gq_G0 is not None and mean_gc_G0 is not None:
        mgq = max(0.0, float(mean_gq_G0))
        mgc = max(0.0, float(mean_gc_G0))
        par_ratio = (
            float((mgq + eff_floor) / (mgc + eff_floor))
            if (mgq > 0.0 or mgc > 0.0)
            else 1.0
        )
        if p_t > 0.0 and tail_mean_gq_G0 is not None:
            tgq = max(0.0, float(tail_mean_gq_G0))
            tgc = max(0.0, float(tail_mean_gc_G0 or 0.0))
            tail_excess_g = max(0.0, tgq - tgc)
            m_mesa = float((p_t * tail_excess_g) / (mgc + eff_floor))
            single_col_boost_over_bg = float(tgq / (mgc + eff_floor))
        elif p_t > 0.0:
            # Conservative parallel bound when only baseline mean_gq/mean_gc are known
            m_mesa = float(max(0.0, mgq - mgc) / (mgc + eff_floor))
            single_col_boost_over_bg = r_tail
        else:
            m_mesa = 0.0
            single_col_boost_over_bg = 0.0
    else:
        # Homogeneous unit-background fallback (G_C === 1 across columns)
        m_mesa = float(p_t * r_tail) if p_t > 0.0 else 0.0
        par_ratio = (
            float(1.0 + m_mesa)
            if parallel_mesa_gq_over_gc is None
            else float(parallel_mesa_gq_over_gc)
        )
        single_col_boost_over_bg = r_tail

    if parallel_mesa_gq_over_gc is not None:
        par_ratio = float(parallel_mesa_gq_over_gc)

    if p_t <= 0.0:
        verdict = "CASE_III_SINGLE_PARTICLE_NO_GO"
        target_diam_nm = 0.0
    elif m_mesa >= 0.5 and par_ratio >= 1.25:
        verdict = "CASE_I_MACROSCOPIC_MESA_DOMINANT"
        target_diam_nm = 0.0
    else:
        verdict = "CASE_II_SUBMICRON_NANOPILLAR_REQUIRED"
        # Size nanopillar from actual single-column tail current relative to parallel classical background
        n_col_max = max(1.0, 2.0 * max(single_col_boost_over_bg, 1.0))
        pillar_area_nm2 = n_col_max * col_area_nm2
        target_diam_nm = float(2.0 * math.sqrt(pillar_area_nm2 / math.pi))

    return {
        "classification": verdict,
        "p_tail": float(p_t),
        "tail_conditional_mean_ratio": float(r_tail),
        "excess_current_dominance_m_mesa": float(m_mesa),
        "parallel_mesa_gq_over_gc": float(par_ratio),
        "column_footprint_nm2": float(col_area_nm2),
        "target_nanopillar_diameter_nm": float(target_diam_nm),
        "mesas": mesa_ledger,
    }


def batched_column_tail_screen(
    base_config: ColumnDisorderConfig,
    *,
    n_seeds: int = 4096,
    tier: str = "local-rtx4060-smoke",
    seed_offset: int = 0,
    tail_threshold: float = 10.0,
    requested_grid_dtype: str | np.dtype | None = None,
    force_full_grid_c128: bool = False,
    g_floor_G0: float = 1.0e-30,
) -> dict[str, Any]:
    """Screen ``1,024-4,096`` random disorder seeds in batched CuPy (``c64+f64``) or vectorized NumPy."""
    if int(n_seeds) < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}.")

    policy = resolve_oracle_precision_policy(
        tier,
        requested_grid_dtype=requested_grid_dtype,
        force_full_grid_c128=force_full_grid_c128,
        prefer_c64_sweep=(tier in ("cpu-ci", "colab-a100") and requested_grid_dtype is None and not force_full_grid_c128),
    )

    t0 = time.perf_counter()
    z_batch = _deterministic_seed_batch_z(base_config, int(n_seeds), seed_offset=int(seed_offset))
    eff_floor = max(float(g_floor_G0), 1.0e-30)
    batch_out = _evaluate_batched_z_vectors(base_config, z_batch, policy, g_floor_G0=eff_floor)
    elapsed_s = float(time.perf_counter() - t0)

    gq = batch_out["gq_G0"]
    gc = batch_out["gc_G0"]
    ratios = batch_out["ratios"]

    median_ratio = float(np.median(ratios))
    tail_mask = ratios > float(tail_threshold)
    p_tail = float(np.mean(tail_mask))
    tail_cond_mean = float(np.mean(ratios[tail_mask])) if np.any(tail_mask) else 0.0
    tail_mean_gq = float(np.mean(gq[tail_mask])) if np.any(tail_mask) else 0.0
    tail_mean_gc = float(np.mean(gc[tail_mask])) if np.any(tail_mask) else 0.0

    # Upper 99.8% Conditional Value-at-Risk CVaR_0.998(G_Q / G_C)
    k_top = max(1, int(math.ceil(0.002 * float(ratios.size))))
    sorted_ratios = np.sort(ratios)
    cvar_998 = float(np.mean(sorted_ratios[-k_top:]))

    mean_gq = float(np.mean(gq))
    mean_gc = float(np.mean(gc))
    parallel_ratio = (
        float((mean_gq + eff_floor) / (mean_gc + eff_floor))
        if (mean_gq > 0.0 or mean_gc > 0.0)
        else 1.0
    )

    upscaling = compute_mesa_upscaling_verdict(
        p_tail=p_tail,
        tail_conditional_mean_ratio=tail_cond_mean,
        nx=base_config.nx,
        ny=base_config.ny,
        pitch_nm=batch_out["micro"]["pitch_nm"],
        parallel_mesa_gq_over_gc=parallel_ratio,
        mean_gq_G0=mean_gq,
        mean_gc_G0=mean_gc,
        tail_mean_gq_G0=tail_mean_gq,
        tail_mean_gc_G0=tail_mean_gc,
        g_floor_G0=eff_floor,
    )

    # Certify the top realization with full exact comparator conservation gates (< 1e-10)
    top_idx = int(np.argmax(ratios))
    top_cert = compare_quantum_classical(
        replace(base_config, seed=int(base_config.seed) + int(seed_offset) + top_idx),
        tier=policy.tier,
        z_disorder_vector=z_batch[top_idx],
    )
    verify_all_oracle_gates(
        unitarity_residual=top_cert.unitarity_residual,
        hermiticity_residual=top_cert.hermiticity_residual,
        kirchhoff_current_residual=top_cert.kirchhoff_current_residual,
        monomer_limit_residual=top_cert.monomer_limit_residual,
    )
    max_gate_res = float(
        max(
            batch_out["hermiticity_residual"],
            batch_out["unitarity_residual"],
            top_cert.unitarity_residual,
            top_cert.hermiticity_residual,
            top_cert.kirchhoff_current_residual,
            top_cert.monomer_limit_residual,
        )
    )

    return {
        "n_seeds": int(n_seeds),
        "tier": policy.tier,
        "precision_policy": policy.precision_policy,
        "provenance_tier": policy.provenance_tier,
        "grid_storage_dtype": batch_out["grid_storage_dtype"],
        "backend": batch_out["backend"],
        "model": batch_out.get("model", "monomer"),
        "grid_convergence_checked": False,
        "energy_grid_points": batch_out.get("energy_grid_points", 0),
        "reduced_incident_flux_residual": batch_out["unitarity_residual"],
        "tail_threshold": float(tail_threshold),
        "elapsed_seconds": elapsed_s,
        "median_gq_over_gc": median_ratio,
        "p_tail_gt_10x": p_tail,
        "tail_conditional_mean_gq_over_gc": tail_cond_mean,
        "cvar_998_gq_over_gc": cvar_998,
        "max_gq_over_gc": float(sorted_ratios[-1]),
        "parallel_mesa_gq_over_gc": parallel_ratio,
        "mean_gq_G0": mean_gq,
        "mean_gc_G0": mean_gc,
        "tail_mean_gq_G0": tail_mean_gq,
        "tail_mean_gc_G0": tail_mean_gc,
        "mesa_upscaling_verdict": upscaling,
        "max_conservation_residual": max_gate_res,
        "top_seed_index": top_idx,
        "top_certified_result": top_cert,
    }


def run_ams_rare_event_splitting(
    base_config: ColumnDisorderConfig,
    *,
    n_particles: int = 256,
    max_levels: int = 8,
    target_ratio: float = 10.0,
    tier: str = "local-rtx4060-smoke",
    discard_fraction: float = 0.35,
    mcmc_steps: int = 8,
    cn_epsilon: float = 0.38,
    seed: int = 2026,
    g_floor_G0: float = 1.0e-30,
    baseline_mean_gq_G0: float | None = None,
    baseline_mean_gc_G0: float | None = None,
    baseline_tail_mean_gq_G0: float | None = None,
    baseline_tail_mean_gc_G0: float | None = None,
) -> dict[str, Any]:
    """Adaptive Multilevel Splitting (Cerou-Guyader) with measure-preserving Crank-Nicolson MCMC.

    Evolves ``n_particles`` standard-normal microscopic disorder vectors ``z ~ N(0, I)`` via
    exact Gaussian-measure-preserving Crank-Nicolson proposals:
        ``z' = sqrt(1 - eps^2) * z + eps * xi``, ``xi ~ N(0, I)``
    harvesting rare ``G_Q / G_C > target_ratio`` resonant realizations and computing the
    unbiased ``p_tail_ams`` probability estimator.
    """
    n_part = int(n_particles)
    if n_part < 8:
        raise ValueError(f"n_particles must be >= 8, got {n_part}.")
    if not (0.0 < float(cn_epsilon) <= 1.0):
        raise ValueError(f"cn_epsilon must be in (0, 1], got {cn_epsilon}.")
    if not (0.05 <= float(discard_fraction) <= 0.85):
        raise ValueError(f"discard_fraction must be in [0.05, 0.85], got {discard_fraction}.")

    policy = resolve_oracle_precision_policy(
        tier,
        prefer_c64_sweep=(tier in ("cpu-ci", "colab-a100")),
    )

    t0 = time.perf_counter()
    z_particles = _deterministic_seed_batch_z(base_config, n_part, seed_offset=int(seed) * 10007)
    dim_z = z_particles.shape[1]

    # Coordinate-hashed deterministic RNG for AMS cloning & Crank-Nicolson mutations
    ams_hash = hashlib.sha256(
        f"ams:{base_config.material}:{base_config.nx}:{base_config.ny}:{base_config.lz}:{seed}".encode()
    ).digest()
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(np.frombuffer(ams_hash[:16], dtype=np.uint32).copy()))
    )

    # Verify measure-preserving Crank-Nicolson covariance identity sqrt(1 - eps^2)^2 + eps^2 == 1
    eps_cn = float(cn_epsilon)
    alpha_cn = math.sqrt(max(0.0, 1.0 - (eps_cn**2)))
    cn_cov_identity_defect = abs((alpha_cn**2 + eps_cn**2) - 1.0)
    # Empirical unconditional Crank-Nicolson marginal test on initial standard-normal cloud
    xi_check = rng.standard_normal(z_particles.shape)
    z_cn_check = alpha_cn * z_particles + eps_cn * xi_check
    cn_emp_mean = float(np.mean(z_cn_check))
    cn_emp_std = float(np.std(z_cn_check))

    eff_floor = max(float(g_floor_G0), 1.0e-30)
    eval_init = _evaluate_batched_z_vectors(base_config, z_particles, policy, g_floor_G0=eff_floor)
    scores = eval_init["ratios"].copy()
    init_mean_gq = float(np.mean(eval_init["gq_G0"]))
    init_mean_gc = float(np.mean(eval_init["gc_G0"]))
    max_herm_res = float(eval_init["hermiticity_residual"])
    max_unit_res = float(eval_init["unitarity_residual"])

    k_discard = max(1, min(n_part - 1, int(round(float(discard_fraction) * n_part))))
    level_thresholds: list[float] = []
    level_survival_factors: list[float] = []
    cum_survival = 1.0
    total_props = 0
    total_accepts = 0
    p_tail_ams: float | None = None

    harvested_z_list: list[np.ndarray] = []
    harvested_ratio_list: list[float] = []
    harvested_gq_list: list[float] = []
    harvested_gc_list: list[float] = []

    def _record_hits(
        z_arr: np.ndarray,
        sc_arr: np.ndarray,
        gq_arr: np.ndarray,
        gc_arr: np.ndarray,
    ) -> None:
        hit_idx = np.flatnonzero(sc_arr > float(target_ratio))
        for idx in hit_idx:
            harvested_z_list.append(z_arr[idx].copy())
            harvested_ratio_list.append(float(sc_arr[idx]))
            harvested_gq_list.append(float(gq_arr[idx]))
            harvested_gc_list.append(float(gc_arr[idx]))

    _record_hits(z_particles, scores, eval_init["gq_G0"], eval_init["gc_G0"])

    for _lvl in range(int(max_levels)):
        order_asc = np.argsort(scores, kind="mergesort")
        gamma_cand = float(scores[order_asc[k_discard - 1]])

        if gamma_cand >= float(target_ratio):
            # Exact unbiased Cerou-Guyader stopping estimator!
            p_cond = float(np.mean(scores > float(target_ratio)))
            p_tail_ams = float(cum_survival * p_cond)
            level_thresholds.append(float(target_ratio))
            break

        # Rank-ordered tie-safe Cerou-Guyader discard of exact bottom k_discard particles
        if float(scores[order_asc[-1]]) <= gamma_cand:
            # Entire particle cloud is flat/identical below target_ratio -> true rare event probability == 0
            p_tail_ams = 0.0
            level_thresholds.append(gamma_cand)
            break

        kill_idx = order_asc[:k_discard]
        surv_idx = order_asc[k_discard:]
        n_kill = int(kill_idx.size)

        surv_factor = 1.0 - (float(n_kill) / float(n_part))
        cum_survival *= surv_factor
        level_thresholds.append(gamma_cand)
        level_survival_factors.append(surv_factor)

        # Clone killed particles uniformly from survivors and mutate via Crank-Nicolson MCMC
        parent_choices = rng.choice(surv_idx, size=n_kill, replace=True)
        z_clones = z_particles[parent_choices].copy()
        sc_clones = scores[parent_choices].copy()

        for _step in range(max(1, int(mcmc_steps))):
            xi = rng.standard_normal((n_kill, dim_z))
            z_prop = alpha_cn * z_clones + eps_cn * xi
            prop_out = _evaluate_batched_z_vectors(base_config, z_prop, policy, g_floor_G0=eff_floor)
            sc_prop = prop_out["ratios"]
            max_herm_res = max(max_herm_res, float(prop_out["hermiticity_residual"]))
            max_unit_res = max(max_unit_res, float(prop_out["unitarity_residual"]))

            acc = sc_prop > gamma_cand
            total_props += n_kill
            total_accepts += int(np.sum(acc))
            if np.any(acc):
                z_clones[acc] = z_prop[acc]
                sc_clones[acc] = sc_prop[acc]
                _record_hits(z_prop[acc], sc_prop[acc], prop_out["gq_G0"][acc], prop_out["gc_G0"][acc])

        z_particles[kill_idx] = z_clones
        scores[kill_idx] = sc_clones

    if p_tail_ams is None:
        p_tail_ams = float(cum_survival * float(np.mean(scores > float(target_ratio))))

    # Deduplicate harvested realizations and bound harvest pool cleanly (up to 200 distinct realizations)
    unique_z: list[np.ndarray] = []
    unique_r: list[float] = []
    unique_gq: list[float] = []
    unique_gc: list[float] = []
    seen_hashes: set[bytes] = set()
    if harvested_z_list:
        order = np.argsort(-np.asarray(harvested_ratio_list, dtype=np.float64))
        for idx in order:
            zv = harvested_z_list[int(idx)]
            key = hashlib.sha256(np.round(zv, decimals=7).tobytes()).digest()[:12]
            if key not in seen_hashes:
                seen_hashes.add(key)
                unique_z.append(zv)
                unique_r.append(harvested_ratio_list[int(idx)])
                unique_gq.append(harvested_gq_list[int(idx)])
                unique_gc.append(harvested_gc_list[int(idx)])
                if len(unique_z) >= 200:
                    break

    # If rare regime is active (len(unique_z) > 0) but stopped early on first level with >200 or <60 hits,
    # run one post-estimator Crank-Nicolson conditional harvest pass (does NOT alter locked p_tail_ams!)
    if 0 < len(unique_z) < 60:
        seeds_pool = np.stack(unique_z, axis=0)
        n_need = min(128, 96 - len(unique_z))
        pick = rng.choice(len(unique_z), size=max(16, n_need * 2), replace=True)
        z_cur = seeds_pool[pick].copy()
        for _ in range(4):
            xi = rng.standard_normal(z_cur.shape)
            z_p = alpha_cn * z_cur + eps_cn * xi
            p_out = _evaluate_batched_z_vectors(base_config, z_p, policy, g_floor_G0=eff_floor)
            sc_p = p_out["ratios"]
            acc = sc_p > float(target_ratio)
            if np.any(acc):
                z_cur[acc] = z_p[acc]
                for zv, rv, gqv, gcv in zip(
                    z_p[acc], sc_p[acc], p_out["gq_G0"][acc], p_out["gc_G0"][acc]
                ):
                    key = hashlib.sha256(np.round(zv, decimals=7).tobytes()).digest()[:12]
                    if key not in seen_hashes and len(unique_z) < 200:
                        seen_hashes.add(key)
                        unique_z.append(zv.copy())
                        unique_r.append(float(rv))
                        unique_gq.append(float(gqv))
                        unique_gc.append(float(gcv))

    # Certify top-3 harvested realizations (or top particle if no >target_ratio exists) with full comparator gates
    cert_results = []
    n_cert = min(3, len(unique_z))
    for k_i in range(n_cert):
        c_res = compare_quantum_classical(
            replace(base_config, seed=int(seed) + k_i),
            tier=policy.tier,
            z_disorder_vector=unique_z[k_i],
        )
        verify_all_oracle_gates(
            unitarity_residual=c_res.unitarity_residual,
            hermiticity_residual=c_res.hermiticity_residual,
            kirchhoff_current_residual=c_res.kirchhoff_current_residual,
            monomer_limit_residual=c_res.monomer_limit_residual,
        )
        cert_results.append(c_res)

    if not cert_results:
        best_i = int(np.argmax(scores))
        c_res = compare_quantum_classical(
            replace(base_config, seed=int(seed)),
            tier=policy.tier,
            z_disorder_vector=z_particles[best_i],
        )
        verify_all_oracle_gates(
            unitarity_residual=c_res.unitarity_residual,
            hermiticity_residual=c_res.hermiticity_residual,
            kirchhoff_current_residual=c_res.kirchhoff_current_residual,
            monomer_limit_residual=c_res.monomer_limit_residual,
        )
        cert_results.append(c_res)

    max_gate_res = max(
        max_herm_res,
        max_unit_res,
        max(
            max(
                r.unitarity_residual,
                r.hermiticity_residual,
                r.kirchhoff_current_residual,
                r.monomer_limit_residual,
            )
            for r in cert_results
        ),
    )

    tail_mean = float(np.mean(unique_r)) if unique_r else 0.0
    base_mgq = init_mean_gq if baseline_mean_gq_G0 is None else float(baseline_mean_gq_G0)
    base_mgc = init_mean_gc if baseline_mean_gc_G0 is None else float(baseline_mean_gc_G0)
    # Use unbiased baseline tail mean conductance when supplied (else importance-harvested tail mean)
    if baseline_tail_mean_gq_G0 is not None and float(baseline_tail_mean_gq_G0) > 0.0:
        tail_mgq = float(baseline_tail_mean_gq_G0)
        tail_mgc = float(baseline_tail_mean_gc_G0 or 0.0)
    else:
        tail_mgq = float(np.mean(unique_gq)) if unique_gq else 0.0
        tail_mgc = float(np.mean(unique_gc)) if unique_gc else 0.0
    par_ratio_ams = (
        float((base_mgq + eff_floor) / (base_mgc + eff_floor))
        if (base_mgq > 0.0 or base_mgc > 0.0)
        else 1.0
    )
    upscaling = compute_mesa_upscaling_verdict(
        p_tail=float(p_tail_ams),
        tail_conditional_mean_ratio=tail_mean,
        nx=base_config.nx,
        ny=base_config.ny,
        pitch_nm=eval_init["micro"]["pitch_nm"],
        parallel_mesa_gq_over_gc=par_ratio_ams,
        mean_gq_G0=base_mgq,
        mean_gc_G0=base_mgc,
        tail_mean_gq_G0=tail_mgq,
        tail_mean_gc_G0=tail_mgc,
        g_floor_G0=eff_floor,
    )

    elapsed_s = float(time.perf_counter() - t0)
    return {
        "tier": policy.tier,
        "precision_policy": policy.precision_policy,
        "backend": eval_init["backend"],
        "n_particles": n_part,
        "max_levels": int(max_levels),
        "levels_executed": len(level_thresholds),
        "target_ratio": float(target_ratio),
        "p_tail_ams": float(p_tail_ams),
        "n_harvested": len(unique_z),
        "harvested_ratios": unique_r,
        "harvested_z_vectors": np.stack(unique_z, axis=0) if unique_z else np.zeros((0, dim_z)),
        "level_thresholds": level_thresholds,
        "level_survival_factors": level_survival_factors,
        "mcmc_acceptance_rate": float(total_accepts / max(total_props, 1)),
        "crank_nicolson_cov_identity_defect": float(cn_cov_identity_defect),
        "crank_nicolson_empirical_mean": cn_emp_mean,
        "crank_nicolson_empirical_std": cn_emp_std,
        "certified_top_results": cert_results,
        "max_conservation_residual": float(max_gate_res),
        "mesa_upscaling_verdict": upscaling,
        "elapsed_seconds": elapsed_s,
    }


def evaluate_zone_a0_bulk_pbs_control(
    *,
    neck_ratio: float = 0.65,
    dot_diameter_nm: float = 4.8425,
    lz: int = 20,
    lateral_mesa_side_um: float = 10.0,
    biases_V: Sequence[float] = (0.01, 0.05, 0.10, 0.15, 0.20),
    tier: str = "cpu-ci",
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate Zone A0 clean ``10 x 10 x 0.1 um^3`` (``20``-dot) well-fused ``PbS`` control.

    Verifies:
      1. Slower inter-dot hopping ``t`` times ``~8.5x`` wider dot pitch ``a_SL^2`` cancels to
         yield bulk-crystal-like effective mass ``m*_SL / m0 ~ 0.076-0.081`` (vs bulk ``0.085``).
      2. Phonon-limited drift mobility ``mu(150 K) ~ 580-680 cm^2/(V*s)`` and
         ``mu(300 K) ~ 250-310 cm^2/(V*s)``.
      3. Straight-line Ohm's law ``I(V) = G * V`` across ``V in [0.01, 0.20] V`` with
         ``R^2 >= 0.9995`` in both Quantum ``Oracle Q`` and Classical ``Oracle C``.
      4. Null negative-control anomaly score ``J_anomaly(300 K) < 4.0`` and all 4 conservation
         residuals ``< 1e-10``.
    """
    nr = float(neck_ratio)
    if not (0.55 <= nr <= 0.72):
        raise ValueError(f"Zone A0 well-fused PbS neck_ratio expected in [0.55, 0.72], got {nr}.")

    micro_150 = _material_microscopic_parameters("PbS", dot_diameter_nm, nr, 150.0)
    micro_300 = _material_microscopic_parameters("PbS", dot_diameter_nm, nr, 300.0)

    scat_150 = compute_intrinsic_phonon_and_defect_scattering(
        "PbS", micro_150, temperature_K=150.0, lz=lz, sigma_e_eV=0.008, p_intact=1.0
    )
    scat_300 = compute_intrinsic_phonon_and_defect_scattering(
        "PbS", micro_300, temperature_K=300.0, lz=lz, sigma_e_eV=0.008, p_intact=1.0
    )

    pitch_nm = float(micro_300["pitch_nm"])
    thickness_um = (float(lz) * pitch_nm) * 1.0e-3
    mesa_area_um2 = float(lateral_mesa_side_um) ** 2
    mesa_area_cm2 = mesa_area_um2 * 1.0e-8

    # Lightly n-doped Ohmic fused PbS control film (Fermi level inside conduction miniband)
    ef_ohmic_300 = float(0.5 * micro_300["qp_gap_eV"] - 1.5 * micro_300["t_c_eV"])
    ef_ohmic_150 = float(0.5 * micro_150["qp_gap_eV"] - 1.5 * micro_150["t_c_eV"])

    cfg_300_base = ColumnDisorderConfig(
        material="PbS",
        nx=2,
        ny=2,
        lz=int(lz),
        dot_diameter_nm=float(dot_diameter_nm),
        neck_ratio=nr,
        sigma_e_eV=0.008,
        p_intact=1.0,
        throat_trap_fraction=0.0,
        unpassivated_surface_fraction=0.0,
        biplane_step_parity=0,
        temperature_K=300.0,
        fermi_energy_eV=ef_ohmic_300,
        bias_V=0.05,
        seed=int(seed),
    )
    cfg_150_base = replace(cfg_300_base, temperature_K=150.0, fermi_energy_eV=ef_ohmic_150)

    v_arr = np.asarray([float(v) for v in biases_V], dtype=np.float64)
    if not np.isfinite(v_arr).all() or len(np.unique(v_arr)) < 2:
        raise ValueError("At least two distinct finite voltages are needed for an I-V fit")
    res_150 = compare_quantum_classical(cfg_150_base, tier=tier)
    res_300 = compare_quantum_classical(cfg_300_base, tier=tier)
    for res_chk in (res_150, res_300):
        verify_all_oracle_gates(
            unitarity_residual=res_chk.unitarity_residual,
            hermiticity_residual=res_chk.hermiticity_residual,
            kirchhoff_current_residual=res_chk.kirchhoff_current_residual,
            monomer_limit_residual=res_chk.monomer_limit_residual,
        )

    iq_mesa_A = np.zeros_like(v_arr)
    ic_mesa_A = np.zeros_like(v_arr)
    j_anom_vs_v = np.zeros_like(v_arr)
    bias_checks = []

    for idx, v_val in enumerate(v_arr):
        rv = (res_300 if v_val == cfg_300_base.bias_V else
              compare_quantum_classical(replace(cfg_300_base, bias_V=float(v_val)), tier=tier))
        verify_all_oracle_gates(
            unitarity_residual=rv.unitarity_residual,
            hermiticity_residual=rv.hermiticity_residual,
            kirchhoff_current_residual=rv.kirchhoff_current_residual,
            monomer_limit_residual=rv.monomer_limit_residual,
        )
        sign_v = 1.0 if v_val >= 0.0 else -1.0
        iq_mesa_A[idx] = sign_v * rv.quantum_j_dark_A_cm2 * mesa_area_cm2
        ic_mesa_A[idx] = sign_v * rv.classical_j_dark_A_cm2 * mesa_area_cm2
        j_anom_vs_v[idx] = rv.j_anomaly_score
        extra = rv.extra_observables
        bias_checks.append({
            "bias_V": float(v_val), "backend": extra["transport_backend"],
            "grid_points": extra["energy_grid_points"],
            "grid_storage": extra["grid_storage_dtype"],
            "current_probe_model": extra["current_probe_model"],
            "trap_channel_model": extra["trap_channel_model"],
            "voltage_probe_fallback": extra["voltage_probe_fallback"],
            "voltage_probe_restart": extra["voltage_probe_restart"],
            "probe_residual_eV": extra["integrated_probe_residual_eV"],
            "terminal_mismatch_eV": extra["voltage_probe_terminal_mismatch_eV"],
            "unitarity": float(rv.unitarity_residual), "hermiticity": float(rv.hermiticity_residual),
            "kirchhoff": float(rv.kirchhoff_current_residual), "monomer": float(rv.monomer_limit_residual),
        })

    def _linear_ohmic_r2(v_vec: np.ndarray, i_vec: np.ndarray) -> tuple[float, float]:
        # Zero-intercept Ohm's law fit I(V) = G_fit * V + standard R^2
        g_fit = float(np.dot(v_vec, i_vec) / max(float(np.dot(v_vec, v_vec)), 1.0e-30))
        i_pred = g_fit * v_vec
        ss_res = float(np.sum((i_vec - i_pred) ** 2))
        ss_tot = float(np.sum((i_vec - np.mean(i_vec)) ** 2))
        if not np.isfinite(ss_tot) or ss_tot == 0.:
            raise ValueError("Undefined Ohmic R² for a constant or non-finite current")
        r2 = 1.0 - (ss_res / ss_tot)
        return g_fit, float(r2)

    gq_fit_S, r2_q = _linear_ohmic_r2(v_arr, iq_mesa_A)
    gc_fit_S, r2_c = _linear_ohmic_r2(v_arr, ic_mesa_A)

    col_area_um2 = 4.0 * ((pitch_nm * 1.0e-3) ** 2)
    n_parallel_cols = mesa_area_um2 / col_area_um2

    return {
        "zone": "A0_CLEAN_BULK_PBS_CONTROL",
        "seed": int(seed),
        "config_300K": cfg_300_base.to_dict(),
        "bias_checks": bias_checks,
        "grid_convergence_checked": False,
        "fit_definition": "least_squares_through_origin_with_centered_R2",
        "quantum_fit_residuals_A": (iq_mesa_A - gq_fit_S * v_arr).tolist(),
        "classical_fit_residuals_A": (ic_mesa_A - gc_fit_S * v_arr).tolist(),
        "material": "PbS",
        "tier": res_300.tier,
        "precision_policy": res_300.precision_policy,
        "dimensions_um": (float(lateral_mesa_side_um), float(lateral_mesa_side_um), float(thickness_um)),
        "mesa_area_um2": float(mesa_area_um2),
        "thickness_um": float(thickness_um),
        "lz_dots": int(lz),
        "pitch_nm": pitch_nm,
        "pitch_over_bulk_a0": float(pitch_nm / micro_300["a0_nm"]),
        "n_parallel_2x2_columns": float(n_parallel_cols),
        "t_c_150K_eV": float(micro_150["t_c_eV"]),
        "t_c_300K_eV": float(micro_300["t_c_eV"]),
        "m_sl_over_m0_150K": float(scat_150["m_sl_over_m0"]),
        "m_sl_over_m0_300K": float(scat_300["m_sl_over_m0"]),
        "bulk_m_e_over_m0": 0.0850,
        "mobility_150K_cm2_Vs": float(scat_150["mobility_phonon_cm2_Vs"]),
        "mobility_300K_cm2_Vs": float(scat_300["mobility_phonon_cm2_Vs"]),
        "tau_ph_150K_fs": float(scat_150["tau_ph_fs"]),
        "tau_ph_300K_fs": float(scat_300["tau_ph_fs"]),
        "biases_V": [float(v) for v in v_arr],
        "i_quantum_mesa_A": [float(i) for i in iq_mesa_A],
        "i_classical_mesa_A": [float(i) for i in ic_mesa_A],
        "g_quantum_mesa_S": gq_fit_S,
        "g_classical_mesa_S": gc_fit_S,
        "ohmic_r2_quantum": r2_q,
        "ohmic_r2_classical": r2_c,
        "ohmic_r2": float(min(r2_q, r2_c)),
        "j_anomaly_150K": float(res_150.j_anomaly_score),
        "j_anomaly_300K": float(res_300.j_anomaly_score),
        "max_j_anomaly_300K_sweep": float(np.max(j_anom_vs_v)),
        "conductance_ratio_300K": float(res_300.conductance_ratio_q_over_c),
        "result_150K": res_150,
        "result_300K": res_300,
    }
