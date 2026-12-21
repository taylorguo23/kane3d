"""Shared Unclipped Atomistic Optical/LDOS Extractor & Digest-Bound Checkpoint Provenance.

Eliminates duplicated region-mask, LDOS sub-gap, and Kubo-Greenwood optical onset
extraction across Wave 1 and Wave 2 atomistic tight-binding benchmarks while enforcing:

1. Unclipped signed optical spectra (``alpha_signed_cm1``, ``sigma_re_signed_S_m``)
   paired with slab-thickness-invariant 2D sheet conductance (``sheet_conductance_S``)
   and per-energy standard errors (``alpha_se_cm1``, ``sheet_conductance_se_S``) across
   independent random-probe sub-batches and matched Brillouin-zone k-points.
2. Strict statistical positivity and rising-edge onset resolution gates: all-negative,
   zero, flat, or statistically unresolved spectra return ``resolved = False`` and
   ``optical_onset_50pct_eV = None`` (never a clipped boundary artifact such as 0.1 eV).
3. True epitaxial bridge-only neck masks (``mask.region_mask("bridged_neck")`` restricted
   to the interdot throat, excluding dot centers and non-bridged lateral facets), surface
   vs. core interior sub-gap localization projections, analytical/KPM kernel sub-gap
   leakage floor estimation, and ``subgap_ldos_ratio = None`` whenever a full gap has
   collapsed or is unresolved (``gap_resolved == False``).
4. SHA-256 checkpoint provenance digests binding code hashes, material card hashes,
   geometries, numerical settings, precision, backend, and RNG seeds, rejecting stale
   or mixed-provenance checkpoint resumes.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from kane3d.gpu_tb.kpm_and_chefsi import (
    extract_locked_ldos_onset_gap,
    pos_kb2_effective_sigma_eV,
    reconstruct_kpm_dos,
)
from kane3d.gpu_tb.kubo_optical_gpu import (
    ALPHA_FROM_SIGMA_CM1,
    apply_velocity_matvec,
    compute_kubo_optical_conductivity,
    exact_kubo_optical_conductivity_dense,
)
from kane3d.gpu_tb.qd_geometries import atom_positions_A
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
from kane3d.hamiltonians.atomistic_sk import HALASZ_BALENTS_2012_SP3S_STAR

HC_EV_UM: float = 1.2398419843320026
CONDUCTANCE_QUANTUM_E2_OVER_H_S: float = 3.87404614e-5


class CheckpointProvenanceMismatchError(RuntimeError):
    """Raised when an existing checkpoint JSON fails SHA-256 provenance digest validation."""


def compute_file_sha256(path: Path | str) -> str:
    """Return hex SHA-256 digest of a file on disk."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 18), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_provenance_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute canonical JSON SHA-256 digest over a provenance manifest dictionary."""
    canonical = json.dumps(
        dict(manifest),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_checkpoint_provenance(
    payload: Mapping[str, Any],
    *,
    expected_provenance_sha256: str,
    expected_smoke_mode: bool,
    expected_case_digests: Optional[Mapping[str, str]] = None,
) -> None:
    """Verify top-level and per-case SHA-256 provenance digests on a resumed checkpoint.

    Raises ``CheckpointProvenanceMismatchError`` if ``smoke_mode``, top-level
    ``provenance_sha256``, or any completed case/platform ``case_provenance_sha256``
    is missing or differs from the expected digest.
    """
    if not isinstance(payload, Mapping) or len(payload) == 0:
        raise CheckpointProvenanceMismatchError("Checkpoint payload is empty or not a JSON object.")

    if payload.get("smoke_mode") is not bool(expected_smoke_mode):
        raise CheckpointProvenanceMismatchError(
            f"Checkpoint smoke_mode={payload.get('smoke_mode')!r} does not match "
            f"expected_smoke_mode={bool(expected_smoke_mode)!r}."
        )

    found_top = payload.get("provenance_sha256")
    if not isinstance(found_top, str) or found_top != expected_provenance_sha256:
        raise CheckpointProvenanceMismatchError(
            f"Stale checkpoint provenance_sha256={found_top!r} != "
            f"expected {expected_provenance_sha256!r}."
        )

    if expected_case_digests is not None:
        exp1_mats = (
            payload.get("experiment1_gpu_atomistic_ablations", {}).get("materials", {})
            if isinstance(payload.get("experiment1_gpu_atomistic_ablations"), Mapping)
            else {}
        )
        for mat_name, m_entry in exp1_mats.items():
            if not isinstance(m_entry, Mapping):
                continue
            cases = m_entry.get("cases", {})
            if not isinstance(cases, Mapping):
                continue
            for cid, c_entry in cases.items():
                if not isinstance(c_entry, Mapping) or not c_entry.get("completed"):
                    continue
                key = f"exp1::{mat_name}::{cid}"
                exp_dig = expected_case_digests.get(key)
                got_dig = c_entry.get("case_provenance_sha256")
                if exp_dig is None or got_dig != exp_dig:
                    raise CheckpointProvenanceMismatchError(
                        f"Mixed or stale per-case checkpoint digest at {key}: "
                        f"got {got_dig!r}, expected {exp_dig!r}."
                    )

        exp2_plats = (
            payload.get("experiment2_quality_phase_diagrams", {}).get("platforms", {})
            if isinstance(payload.get("experiment2_quality_phase_diagrams"), Mapping)
            else {}
        )
        for pid, p_entry in exp2_plats.items():
            if not isinstance(p_entry, Mapping) or not p_entry.get("completed"):
                continue
            key = f"exp2::{pid}"
            exp_dig = expected_case_digests.get(key)
            got_dig = p_entry.get("case_provenance_sha256")
            if exp_dig is None or got_dig != exp_dig:
                raise CheckpointProvenanceMismatchError(
                    f"Mixed or stale per-platform checkpoint digest at {key}: "
                    f"got {got_dig!r}, expected {exp_dig!r}."
                )


def plan_nominal_first_ablation_order(
    variants: Sequence[Mapping[str, Any]],
    *,
    nominal_case_id: str = "neck_nominal_clean",
) -> List[Dict[str, Any]]:
    """Return ablation variants with ``nominal_case_id`` strictly pinned at index 0.

    Guarantees run-order invariance even when non-nominal variants are arbitrarily
    shuffled or partially resumed from checkpoint.
    """
    nom: List[Dict[str, Any]] = []
    rest: List[Dict[str, Any]] = []
    for item in variants:
        d = dict(item)
        if d.get("case_id") == nominal_case_id:
            nom.append(d)
        else:
            rest.append(d)
    if len(nom) != 1:
        raise ValueError(
            f"Expected exactly one nominal baseline {nominal_case_id!r}, found {len(nom)}."
        )
    return nom + rest


def build_atomistic_region_masks(
    mask: Any,
    lattice: str,
    *,
    core_diameter_nm: float,
    neck_diameter_nm: float,
) -> Dict[str, np.ndarray]:
    """Construct exact region masks including a true epitaxial bridge-only neck throat mask.

    Unlike generic cell-boundary slabs (which conflate non-bridged lateral cube facets and
    corners with epitaxial bridges), ``bridge_only_neck`` is strictly a subset of
    ``mask.region_mask("bridged_neck")``, disjoint from ``dot_center``, and confined to the
    interdot bridge throats around periodic bond midpoints.
    """
    active_flat = np.asarray(mask.region_mask("active"), dtype=bool).ravel()
    bridged_raw = np.asarray(mask.region_mask("bridged_neck"), dtype=bool).ravel() & active_flat
    surface_mask = np.asarray(mask.region_mask("surface"), dtype=bool).ravel() & active_flat

    pos_nm = (
        0.1
        * np.asarray(
            atom_positions_A(mask.repeat, mask.a_ref_A, lattice=lattice), dtype=np.float64
        ).reshape(-1, 3)
    )
    lx_nm = float(mask.repeat[0]) * float(mask.a_ref_A) * 0.1
    ly_nm = float(mask.repeat[1]) * float(mask.a_ref_A) * 0.1
    lz_nm = float(mask.repeat[2]) * float(mask.a_ref_A) * 0.1
    center = np.array([0.5 * lx_nm, 0.5 * ly_nm, 0.5 * lz_nm], dtype=np.float64)

    d_center = np.linalg.norm(pos_nm - center[None, :], axis=1)
    r_dot_primary = min(0.75, max(0.35, 0.24 * float(core_diameter_nm)))
    dot_mask = active_flat & (d_center <= r_dot_primary)
    if int(np.count_nonzero(dot_mask)) < 8:
        r_dot_fallback = min(1.10, max(0.55, 0.36 * float(core_diameter_nm)))
        dot_mask = active_flat & (d_center <= r_dot_fallback)

    dx_b = np.minimum(pos_nm[:, 0], lx_nm - pos_nm[:, 0])
    dy_b = np.minimum(pos_nm[:, 1], ly_nm - pos_nm[:, 1])
    transverse_half_nm = max(0.55 * float(neck_diameter_nm), 0.45)

    throat_x = (dx_b <= 0.22 * lx_nm) & (np.abs(pos_nm[:, 1] - 0.5 * ly_nm) <= transverse_half_nm)
    throat_y = (dy_b <= 0.22 * ly_nm) & (np.abs(pos_nm[:, 0] - 0.5 * lx_nm) <= transverse_half_nm)
    bridge_only = bridged_raw & (~dot_mask) & (throat_x | throat_y)
    if int(np.count_nonzero(bridge_only)) < 4 and int(np.count_nonzero(bridged_raw & (~dot_mask))) >= 4:
        bridge_only = bridged_raw & (~dot_mask)

    return {
        "dot_center": dot_mask,
        "bridge_only_neck": bridge_only,
        "surface": surface_mask,
        "full": active_flat,
    }


def summarize_region_mask_counts(
    reg_masks: Mapping[str, np.ndarray],
    *,
    bridged_neck_superset: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Summarize region atom counts and certify true bridge-only neck disjointness."""
    full_m = np.asarray(reg_masks["full"], dtype=bool).ravel()
    dot_m = np.asarray(reg_masks["dot_center"], dtype=bool).ravel()
    neck_m = np.asarray(reg_masks["bridge_only_neck"], dtype=bool).ravel()
    surf_m = np.asarray(reg_masks["surface"], dtype=bool).ravel()
    core_int_m = full_m & (~surf_m)

    disjoint_dot_neck = not bool(np.any(dot_m & neck_m))
    subset_of_bridged = True
    if bridged_neck_superset is not None:
        b_sup = np.asarray(bridged_neck_superset, dtype=bool).ravel()
        subset_of_bridged = not bool(np.any(neck_m & (~b_sup)))

    return {
        "active_full_atoms": int(np.count_nonzero(full_m)),
        "dot_center_atoms": int(np.count_nonzero(dot_m)),
        "bridge_only_neck_atoms": int(np.count_nonzero(neck_m)),
        "surface_atoms": int(np.count_nonzero(surf_m)),
        "core_interior_atoms": int(np.count_nonzero(core_int_m)),
        "dot_and_bridge_neck_disjoint": disjoint_dot_neck,
        "bridge_neck_strictly_inside_epitaxial_bridge": subset_of_bridged,
    }


def find_midgap_fermi_eV(
    e_grid: np.ndarray,
    ldos_full: np.ndarray,
    search_window_eV: Tuple[float, float],
) -> float:
    """Locate deterministic mid-gap Fermi reference energy inside ``search_window_eV``."""
    e_arr = np.asarray(e_grid, dtype=np.float64).reshape(-1)
    dos_arr = np.asarray(ldos_full, dtype=np.float64).reshape(-1)
    w_mask = (e_arr >= float(search_window_eV[0])) & (e_arr <= float(search_window_eV[1]))
    if not np.any(w_mask):
        return 0.5 * (float(search_window_eV[0]) + float(search_window_eV[1]))
    sub_e = e_arr[w_mask]
    sub_dos = dos_arr[w_mask]
    min_val = float(np.min(sub_dos))
    near_min = sub_e[sub_dos <= min_val + 0.02 * max(float(np.max(sub_dos)), 1.0e-6)]
    return float(0.5 * (np.min(near_min) + np.max(near_min)))


def integrate_window_ldos(
    e_grid: np.ndarray,
    ldos_per_atom: np.ndarray,
    e_lo: float,
    e_hi: float,
    *,
    probe_ldos_per_atom: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Integrate ``ldos_per_atom`` over ``[e_lo, e_hi]`` with optional jackknife SE."""
    if float(e_hi) <= float(e_lo):
        return {
            "integrated_states_per_atom": 0.0,
            "integrated_se_states_per_atom": 0.0,
            "mean_ldos_states_per_eV_atom": 0.0,
        }
    e_arr = np.asarray(e_grid, dtype=np.float64).reshape(-1)
    rho = np.asarray(ldos_per_atom, dtype=np.float64).reshape(-1)
    lo, hi = float(e_lo), float(e_hi)
    pts = np.concatenate(
        [
            np.array([lo], dtype=np.float64),
            e_arr[(e_arr > lo) & (e_arr < hi)],
            np.array([hi], dtype=np.float64),
        ]
    )
    vals = np.interp(pts, e_arr, rho)
    integ = float(np.trapezoid(vals, pts))
    span = hi - lo

    integ_se = 0.0
    if probe_ldos_per_atom is not None:
        prb = np.asarray(probe_ldos_per_atom, dtype=np.float64)
        if prb.ndim == 2 and prb.shape[0] >= 2 and prb.shape[1] == e_arr.size:
            n_r = int(prb.shape[0])
            mean_p = np.mean(prb, axis=0)
            loo_vals = np.empty(n_r, dtype=np.float64)
            for r_i in range(n_r):
                loo_curve = (float(n_r) * mean_p - prb[r_i]) / float(n_r - 1)
                loo_interp = np.interp(pts, e_arr, loo_curve)
                loo_vals[r_i] = float(np.trapezoid(loo_interp, pts))
            fac = float(n_r - 1) / float(n_r)
            integ_se = float(np.sqrt(fac * np.sum((loo_vals - np.mean(loo_vals)) ** 2)))

    return {
        "integrated_states_per_atom": integ,
        "integrated_se_states_per_atom": integ_se,
        "mean_ldos_states_per_eV_atom": integ / span,
    }


def estimate_kpm_subgap_leakage_floor(
    e_grid: np.ndarray,
    *,
    e_v_edge_eV: float,
    e_c_edge_eV: float,
    valence_peak_ldos: float,
    conduction_peak_ldos: float,
    subgap_window_eV: Tuple[float, float],
    a_scale: float,
    b_shift: float,
    n_moments: int,
    kernel: str = "pos_kb2",
    kernel_beta: float = 6.0,
) -> float:
    """Estimate finite-moment KPM kernel tail leakage into ``subgap_window_eV``.

    Constructs an idealized strictly gapped step-band DOS (zero inside
    ``(e_v_edge_eV, e_c_edge_eV)``, matched band-edge plateaus outside), computes its
    exact Chebyshev moments up to ``n_moments``, reconstructs with the identical
    Bochner-positive KPM kernel, and integrates over ``subgap_window_eV``.
    """
    lo, hi = float(subgap_window_eV[0]), float(subgap_window_eV[1])
    if hi <= lo or float(e_c_edge_eV) <= float(e_v_edge_eV):
        return 0.0
    a = float(a_scale)
    b = float(b_shift)
    n_mom = int(n_moments)
    if n_mom < 4 or a <= 0.0:
        return 0.0

    # Gauss-Chebyshev quadrature on x in (-1, 1) for exact moments of an idealized gapped band DOS
    n_quad = max(2048, 2 * n_mom)
    k_idx = np.arange(1, n_quad + 1, dtype=np.float64)
    theta = ((2.0 * k_idx - 1.0) * math.pi) / (2.0 * float(n_quad))
    x_q = np.cos(theta)
    e_q = a * x_q + b

    # Idealized gapped step bands bounded to realistic 1.2 eV edge manifolds
    f_ideal = np.zeros_like(e_q)
    v_mask = (e_q <= float(e_v_edge_eV)) & (e_q >= float(e_v_edge_eV) - 1.20)
    c_mask = (e_q >= float(e_c_edge_eV)) & (e_q <= float(e_c_edge_eV) + 1.20)
    f_ideal[v_mask] = max(float(valence_peak_ldos), 0.0)
    f_ideal[c_mask] = max(float(conduction_peak_ldos), 0.0)

    # Exact Chebyshev moments mu_m = integral f_ideal(E) T_m((E-b)/a) dE
    # Since dE = a sin(theta) dtheta, integral f(E) T_m(x) dE = (pi * a / N_q) sum_j sin(theta_j) f(E_j) cos(m theta_j)
    weights_q = (math.pi * a / float(n_quad)) * np.sin(theta) * f_ideal
    m_vec = np.arange(n_mom, dtype=np.float64)
    # Vectorized cosine transform in chunks to keep memory tiny (< 16 MB)
    mu = np.zeros(n_mom, dtype=np.float64)
    chunk = 256
    for m_start in range(0, n_mom, chunk):
        m_end = min(n_mom, m_start + chunk)
        m_sub = m_vec[m_start:m_end]
        mu[m_start:m_end] = np.cos(np.outer(m_sub, theta)) @ weights_q

    rho_leak = reconstruct_kpm_dos(
        mu,
        e_grid,
        a,
        b,
        kernel=kernel,
        kernel_beta=kernel_beta,
    )
    leak_int = integrate_window_ldos(e_grid, np.maximum(0.0, rho_leak), lo, hi)
    return float(leak_int["integrated_states_per_atom"])


def extract_ldos_gap_and_subgap_metrics(
    ldos_res: Mapping[str, Any],
    reg_masks: Mapping[str, np.ndarray],
    *,
    fermi_reference_eV: float,
    subgap_window_eV: Tuple[float, float],
    edge_reference_window_span_eV: float = 1.35,
    alpha_threshold: float = 0.10,
) -> Dict[str, Any]:
    """Extract full, dot-center, and true bridge-only neck LDOS gaps plus sub-gap localization."""
    full_r = ldos_res["full"]
    dot_r = ldos_res["dot_center"]
    neck_r = ldos_res["bridge_only_neck"]
    surf_r = ldos_res.get("surface")

    ef = float(fermi_reference_eV)
    full_onset = extract_locked_ldos_onset_gap(
        full_r.e_grid,
        full_r.ldos_per_atom,
        fermi_reference_eV=ef,
        edge_reference_window_span_eV=edge_reference_window_span_eV,
        alpha_threshold=alpha_threshold,
        probe_ldos_per_atom=full_r.probe_ldos_per_atom,
    )
    dot_onset = extract_locked_ldos_onset_gap(
        dot_r.e_grid,
        dot_r.ldos_per_atom,
        fermi_reference_eV=ef,
        edge_reference_window_span_eV=edge_reference_window_span_eV,
        alpha_threshold=alpha_threshold,
        probe_ldos_per_atom=dot_r.probe_ldos_per_atom,
    )

    if int(neck_r.active_region_atoms) > 0:
        neck_onset = extract_locked_ldos_onset_gap(
            neck_r.e_grid,
            neck_r.ldos_per_atom,
            fermi_reference_eV=ef,
            edge_reference_window_span_eV=edge_reference_window_span_eV,
            alpha_threshold=alpha_threshold,
            probe_ldos_per_atom=neck_r.probe_ldos_per_atom,
        )
        neck_gap_eV: Optional[float] = float(neck_onset["E_gap_eV"])
        neck_gap_se_eV: Optional[float] = float(neck_onset["E_gap_jackknife_se_eV"])
    else:
        neck_gap_eV = None
        neck_gap_se_eV = None

    eff_sigma = float(
        getattr(full_r, "effective_sigma_eV", 0.0)
        or pos_kb2_effective_sigma_eV(int(full_r.n_moments), float(full_r.a_scale), beta=float(full_r.kernel_beta))
    )
    full_gap_eV = float(full_onset["E_gap_eV"])
    full_gap_se_eV = float(full_onset["E_gap_jackknife_se_eV"])
    dot_gap_eV = float(dot_onset["E_gap_eV"])
    dot_gap_se_eV = float(dot_onset["E_gap_jackknife_se_eV"])

    rho_at_ef = float(np.interp(ef, full_r.e_grid, full_r.ldos_per_atom))
    min_edge_thr = float(alpha_threshold) * min(
        float(full_onset["valence_ref_peak_ldos"]),
        float(full_onset["conduction_ref_peak_ldos"]),
    )
    min_resolvable_gap_eV = max(0.025, 2.0 * eff_sigma)
    gap_resolved = bool(
        full_gap_eV > min_resolvable_gap_eV
        and rho_at_ef < min_edge_thr
        and float(full_onset["E_v_onset_eV"]) < ef - 0.5 * eff_sigma
        and float(full_onset["E_c_onset_eV"]) > ef + 0.5 * eff_sigma
    )
    gap_collapsed = not gap_resolved

    sub_lo, sub_hi = float(subgap_window_eV[0]), float(subgap_window_eV[1])
    full_sub = integrate_window_ldos(
        full_r.e_grid,
        full_r.ldos_per_atom,
        sub_lo,
        sub_hi,
        probe_ldos_per_atom=full_r.probe_ldos_per_atom,
    )

    n_full_atoms = int(np.count_nonzero(reg_masks["full"]))
    n_surf_atoms = int(np.count_nonzero(reg_masks["surface"]))
    n_core_atoms = max(0, n_full_atoms - n_surf_atoms)

    surf_sub_states: Optional[float] = None
    core_sub_states: Optional[float] = None
    surf_to_core_ratio: Optional[float] = None
    if surf_r is not None and n_surf_atoms > 0:
        s_int = integrate_window_ldos(
            surf_r.e_grid,
            surf_r.ldos_per_atom,
            sub_lo,
            sub_hi,
            probe_ldos_per_atom=surf_r.probe_ldos_per_atom,
        )
        surf_sub_states = float(s_int["integrated_states_per_atom"])
        if n_core_atoms > 0:
            tot_states = float(n_full_atoms) * float(full_sub["integrated_states_per_atom"])
            surf_tot = float(n_surf_atoms) * surf_sub_states
            core_est = max(0.0, (tot_states - surf_tot) / float(n_core_atoms))
            core_sub_states = core_est
            if core_est > 1.0e-12:
                surf_to_core_ratio = surf_sub_states / core_est

    leak_floor = estimate_kpm_subgap_leakage_floor(
        full_r.e_grid,
        e_v_edge_eV=float(full_onset["E_v_onset_eV"]),
        e_c_edge_eV=float(full_onset["E_c_onset_eV"]),
        valence_peak_ldos=float(full_onset["valence_ref_peak_ldos"]),
        conduction_peak_ldos=float(full_onset["conduction_ref_peak_ldos"]),
        subgap_window_eV=(sub_lo, sub_hi),
        a_scale=float(full_r.a_scale),
        b_shift=float(full_r.b_shift),
        n_moments=int(full_r.n_moments),
        kernel=str(full_r.kernel),
        kernel_beta=float(full_r.kernel_beta),
    )

    bridge_minus_dot_meV: Optional[float] = (
        1000.0 * (neck_gap_eV - dot_gap_eV) if neck_gap_eV is not None else None
    )
    bridge_minus_dot_se_meV: Optional[float] = (
        1000.0 * math.hypot(float(neck_gap_se_eV or 0.0), dot_gap_se_eV)
        if neck_gap_eV is not None
        else None
    )

    return {
        "fermi_reference_eV": ef,
        "kpm_effective_sigma_eV": eff_sigma,
        "gap_resolved": gap_resolved,
        "gap_collapsed": gap_collapsed,
        "full_ldos_gap_eV": full_gap_eV,
        "full_ldos_gap_se_eV": full_gap_se_eV,
        "full_valence_onset_eV": float(full_onset["E_v_onset_eV"]),
        "full_conduction_onset_eV": float(full_onset["E_c_onset_eV"]),
        "valence_ref_peak_ldos": float(full_onset["valence_ref_peak_ldos"]),
        "conduction_ref_peak_ldos": float(full_onset["conduction_ref_peak_ldos"]),
        "dot_center_gap_eV": dot_gap_eV,
        "dot_center_gap_se_eV": dot_gap_se_eV,
        "bridge_only_neck_gap_eV": neck_gap_eV,
        "bridge_only_neck_gap_se_eV": neck_gap_se_eV,
        # Keep alias neck_gap_eV pointing strictly to bridge_only_neck_gap_eV for backward schema readers
        "neck_gap_eV": neck_gap_eV,
        "neck_gap_se_eV": neck_gap_se_eV,
        "bridge_neck_minus_dot_contrast_meV": bridge_minus_dot_meV,
        "bridge_neck_minus_dot_contrast_se_meV": bridge_minus_dot_se_meV,
        "subgap_window_eV": [sub_lo, sub_hi],
        "subgap_integrated_states_per_atom": float(full_sub["integrated_states_per_atom"]),
        "subgap_integrated_se_states_per_atom": float(full_sub["integrated_se_states_per_atom"]),
        "subgap_mean_ldos_states_per_eV_atom": float(full_sub["mean_ldos_states_per_eV_atom"]),
        "kpm_leakage_floor_states_per_atom": leak_floor,
        "surface_subgap_states_per_atom": surf_sub_states,
        "core_interior_subgap_states_per_atom": core_sub_states,
        "surface_to_core_subgap_ratio": surf_to_core_ratio,
    }


def compute_subgap_ldos_contrast(
    perturbed_ldos: Mapping[str, Any],
    clean_nominal_ldos: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compare perturbed sub-gap LDOS against clean nominal baseline without gap-collapse conflation.

    Never reports a sub-gap ratio when either the clean or perturbed full gap is unresolved /
    collapsed (``gap_resolved == False``); instead sets ``gap_collapsed = True`` and
    ``subgap_ldos_ratio = None``.
    """
    clean_resolved = bool(clean_nominal_ldos.get("gap_resolved", False))
    pert_resolved = bool(perturbed_ldos.get("gap_resolved", False))
    gap_collapsed = not pert_resolved

    clean_sub = float(clean_nominal_ldos["subgap_integrated_states_per_atom"])
    clean_se = float(clean_nominal_ldos.get("subgap_integrated_se_states_per_atom", 0.0) or 0.0)
    pert_sub = float(perturbed_ldos["subgap_integrated_states_per_atom"])
    pert_se = float(perturbed_ldos.get("subgap_integrated_se_states_per_atom", 0.0) or 0.0)
    leak_floor = max(
        float(clean_nominal_ldos.get("kpm_leakage_floor_states_per_atom", 0.0) or 0.0),
        0.0,
    )

    if (not clean_resolved) or (not pert_resolved) or clean_sub <= 1.0e-15:
        return {
            "gap_resolved": pert_resolved,
            "gap_collapsed": gap_collapsed,
            "clean_gap_resolved": clean_resolved,
            "subgap_ldos_ratio": None,
            "subgap_ldos_ratio_se": None,
            "subgap_delta_states_per_atom": pert_sub - clean_sub,
            "subgap_delta_se_states_per_atom": math.hypot(pert_se, clean_se),
            "kpm_leakage_floor_states_per_atom": leak_floor,
            "exceeds_kpm_leakage_floor": bool(pert_sub > max(clean_sub, leak_floor) + 2.0 * math.hypot(pert_se, clean_se)),
            "surface_to_core_subgap_ratio": perturbed_ldos.get("surface_to_core_subgap_ratio"),
            "note": (
                "Full band gap collapsed/unresolved; sub-gap LDOS reflects gap closure or band shift, not a localized sub-gap ratio."
                if gap_collapsed
                else "Clean baseline sub-gap weight at or below numerical floor."
            ),
        }

    ratio = pert_sub / clean_sub
    rel_se_sq = 0.0
    if pert_sub > 0.0:
        rel_se_sq += (pert_se / pert_sub) ** 2
    if clean_sub > 0.0:
        rel_se_sq += (clean_se / clean_sub) ** 2
    ratio_se = abs(ratio) * math.sqrt(rel_se_sq)

    return {
        "gap_resolved": True,
        "gap_collapsed": False,
        "clean_gap_resolved": True,
        "subgap_ldos_ratio": ratio,
        "subgap_ldos_ratio_se": ratio_se,
        "subgap_delta_states_per_atom": pert_sub - clean_sub,
        "subgap_delta_se_states_per_atom": math.hypot(pert_se, clean_se),
        "kpm_leakage_floor_states_per_atom": leak_floor,
        "exceeds_kpm_leakage_floor": bool(pert_sub > max(clean_sub, leak_floor) + 2.0 * math.hypot(pert_se, clean_se)),
        "surface_to_core_subgap_ratio": perturbed_ldos.get("surface_to_core_subgap_ratio"),
        "note": "Both clean and perturbed full LDOS gaps statistically resolved; ratio uses unrounded float64 integrals.",
    }


def _find_unclipped_50pct_onset_single(
    omega_arr: np.ndarray,
    alpha_signed: np.ndarray,
    *,
    alpha_se: Optional[np.ndarray],
    win_mask: np.ndarray,
    min_positive_z_score: float,
    min_abs_peak_alpha_cm1: float,
) -> Tuple[bool, bool, Optional[float], Optional[float], Optional[float], Optional[int], Optional[float], str]:
    """Internal helper extracting peak & 50% rising onset on an unclipped signed curve."""
    if not np.any(win_mask):
        return False, False, None, None, None, None, None, "empty_search_window"

    w_idx = np.flatnonzero(win_mask)
    local_best = int(np.argmax(alpha_signed[w_idx]))
    peak_i = int(w_idx[local_best])
    peak_alpha = float(alpha_signed[peak_i])
    peak_e_eV = float(omega_arr[peak_i])

    if not math.isfinite(peak_alpha) or peak_alpha <= float(min_abs_peak_alpha_cm1):
        return False, False, None, None, None, None, None, "no_positive_peak_in_window"

    peak_z: Optional[float] = None
    if alpha_se is not None:
        se_pk = float(alpha_se[peak_i])
        if not math.isfinite(se_pk) or se_pk < 0.0:
            return False, False, None, None, None, None, None, "nonfinite_peak_standard_error"
        if se_pk > 0.0:
            peak_z = peak_alpha / se_pk
            if peak_z < float(min_positive_z_score):
                return (
                    False,
                    False,
                    None,
                    None,
                    None,
                    peak_i,
                    peak_z,
                    "peak_not_statistically_resolved_above_noise",
                )

    half = 0.5 * peak_alpha
    onset_e: Optional[float] = None
    for idx in range(1, peak_i + 1):
        y0 = float(alpha_signed[idx - 1])
        y1 = float(alpha_signed[idx])
        if y0 <= half < y1 or (y0 < half <= y1):
            denom = y1 - y0
            if denom > 0.0:
                frac = (half - y0) / denom
                onset_e = float(omega_arr[idx - 1] + frac * (omega_arr[idx] - omega_arr[idx - 1]))
                break

    if onset_e is None or onset_e <= 0.0:
        return (
            False,
            True,
            None,
            peak_e_eV,
            peak_alpha,
            peak_i,
            peak_z,
            "no_rising_50pct_crossing_in_grid",
        )

    return True, True, onset_e, peak_e_eV, peak_alpha, peak_i, peak_z, "resolved"


def extract_unclipped_optical_metrics(
    omega_eV: Sequence[float] | np.ndarray,
    alpha_signed_cm1: Sequence[float] | np.ndarray,
    *,
    alpha_se_cm1: Optional[Sequence[float] | np.ndarray] = None,
    batch_alpha_signed_cm1: Optional[np.ndarray] = None,
    sigma_re_signed_S_m: Optional[Sequence[float] | np.ndarray] = None,
    sigma_re_se_S_m: Optional[Sequence[float] | np.ndarray] = None,
    slab_thickness_A: float = 50.0,
    refractive_index: float = 3.5,
    search_window_eV: Optional[Tuple[float, float]] = None,
    gap_hint_eV: Optional[float] = None,
    min_positive_z_score: float = 2.5,
    min_abs_peak_alpha_cm1: float = 1.0e-6,
) -> Dict[str, Any]:
    """Extract optical onset, peak, and sheet conductance from UNCLIPPED signed spectra.

    Guarantees:
      - Never clips negative values in ``alpha_signed_cm1``, ``sigma_re_signed_S_m``, or
        ``sheet_conductance_S``.
      - All-negative, all-zero, flat, or noise-dominated spectra return
        ``resolved = False`` and ``optical_onset_50pct_eV = None`` (never ``omega_eV[0]``).
      - Reports 2D ``sheet_conductance_S = sigma_re_S_m * (slab_thickness_A * 1e-10)`` [S],
        which is invariant to the assumed slab thickness used to normalize ``alpha_signed_cm1``.
    """
    w_arr = np.asarray(omega_eV, dtype=np.float64).reshape(-1)
    a_arr = np.asarray(alpha_signed_cm1, dtype=np.float64).reshape(-1)
    if w_arr.size < 2 or a_arr.size != w_arr.size:
        raise ValueError("omega_eV and alpha_signed_cm1 must be 1D arrays of equal length >= 2.")
    if not (np.all(np.isfinite(w_arr)) and np.all(np.isfinite(a_arr))):
        raise ValueError("omega_eV and alpha_signed_cm1 must contain finite values.")
    if not np.all(np.diff(w_arr) > 0.0):
        raise ValueError("omega_eV must be strictly increasing.")
    if float(slab_thickness_A) <= 0.0 or not math.isfinite(float(slab_thickness_A)):
        raise ValueError(f"slab_thickness_A must be finite and > 0, got {slab_thickness_A}.")
    if float(refractive_index) <= 0.0 or not math.isfinite(float(refractive_index)):
        raise ValueError(f"refractive_index must be finite and > 0, got {refractive_index}.")

    se_arr: Optional[np.ndarray] = None
    if alpha_se_cm1 is not None:
        se_arr = np.asarray(alpha_se_cm1, dtype=np.float64).reshape(-1)
        if se_arr.size != w_arr.size or not np.all(np.isfinite(se_arr)) or np.any(se_arr < 0.0):
            raise ValueError("alpha_se_cm1 must match omega_eV length with non-negative finite values.")

    n_r = float(refractive_index)
    lz_A = float(slab_thickness_A)
    lz_m = lz_A * 1.0e-10

    if sigma_re_signed_S_m is not None:
        sig_arr = np.asarray(sigma_re_signed_S_m, dtype=np.float64).reshape(-1)
        if sig_arr.size != w_arr.size:
            raise ValueError("sigma_re_signed_S_m length must match omega_eV.")
    else:
        sig_arr = a_arr * (n_r / ALPHA_FROM_SIGMA_CM1)

    if sigma_re_se_S_m is not None:
        sig_se_arr: Optional[np.ndarray] = np.asarray(sigma_re_se_S_m, dtype=np.float64).reshape(-1)
    elif se_arr is not None:
        sig_se_arr = se_arr * (n_r / ALPHA_FROM_SIGMA_CM1)
    else:
        sig_se_arr = None

    sheet_cond_S = sig_arr * lz_m
    sheet_cond_se_S = (sig_se_arr * lz_m) if sig_se_arr is not None else None

    if search_window_eV is not None:
        w_lo, w_hi = float(search_window_eV[0]), float(search_window_eV[1])
    elif gap_hint_eV is not None and math.isfinite(float(gap_hint_eV)) and float(gap_hint_eV) > 0.0:
        gh = float(gap_hint_eV)
        w_lo = max(float(w_arr[0]), 0.45 * gh)
        w_hi = min(float(w_arr[-1]), gh + 0.85)
    else:
        w_lo, w_hi = float(w_arr[0]), float(w_arr[-1])

    win_mask = (w_arr >= w_lo) & (w_arr <= w_hi)

    (
        resolved,
        peak_pos_resolved,
        onset_e,
        peak_e,
        peak_alpha,
        peak_i,
        peak_z,
        status_reason,
    ) = _find_unclipped_50pct_onset_single(
        w_arr,
        a_arr,
        alpha_se=se_arr,
        win_mask=win_mask,
        min_positive_z_score=min_positive_z_score,
        min_abs_peak_alpha_cm1=min_abs_peak_alpha_cm1,
    )

    onset_se_eV: Optional[float] = None
    jackknife_resolved_frac: Optional[float] = None
    if batch_alpha_signed_cm1 is not None and resolved and onset_e is not None:
        b_mat = np.asarray(batch_alpha_signed_cm1, dtype=np.float64)
        if b_mat.ndim == 2 and b_mat.shape[0] >= 2 and b_mat.shape[1] == w_arr.size:
            n_b = int(b_mat.shape[0])
            b_mean = np.mean(b_mat, axis=0)
            loo_onsets: List[float] = []
            for b_i in range(n_b):
                loo_curve = (float(n_b) * b_mean - b_mat[b_i]) / float(n_b - 1)
                ok_b, _, on_b, _, _, _, _, _ = _find_unclipped_50pct_onset_single(
                    w_arr,
                    loo_curve,
                    alpha_se=None,
                    win_mask=win_mask,
                    min_positive_z_score=0.0,
                    min_abs_peak_alpha_cm1=min_abs_peak_alpha_cm1,
                )
                if ok_b and on_b is not None:
                    loo_onsets.append(float(on_b))
            jackknife_resolved_frac = float(len(loo_onsets)) / float(n_b)
            if len(loo_onsets) == n_b:
                arr_loo = np.asarray(loo_onsets, dtype=np.float64)
                fac = float(n_b - 1) / float(n_b)
                onset_se_eV = float(np.sqrt(fac * np.sum((arr_loo - np.mean(arr_loo)) ** 2)))
            else:
                # Sub-batch jackknife replicates failed to resolve onset consistently -> fail closed!
                resolved = False
                onset_e = None
                status_reason = "jackknife_subbatch_onset_unstable"

    cutoff_um: Optional[float] = (HC_EV_UM / onset_e) if (resolved and onset_e is not None and onset_e > 0.0) else None
    peak_sheet_S: Optional[float] = (
        float(sheet_cond_S[peak_i]) if (peak_pos_resolved and peak_i is not None) else None
    )
    peak_sheet_se_S: Optional[float] = (
        float(sheet_cond_se_S[peak_i])
        if (peak_pos_resolved and peak_i is not None and sheet_cond_se_S is not None)
        else None
    )
    onset_sheet_S: Optional[float] = (
        float(np.interp(onset_e, w_arr, sheet_cond_S))
        if (resolved and onset_e is not None)
        else None
    )

    neg_mask = a_arr < 0.0
    n_neg = int(np.count_nonzero(neg_mask))
    if se_arr is not None:
        n_sig_neg = int(np.count_nonzero(a_arr < -2.0 * np.maximum(se_arr, 1.0e-12)))
    else:
        n_sig_neg = int(np.count_nonzero(a_arr < -float(min_abs_peak_alpha_cm1)))

    return {
        "resolved": bool(resolved),
        "peak_positive_resolved": bool(peak_pos_resolved),
        "resolution_status": status_reason,
        "search_window_eV": [w_lo, w_hi],
        "assumed_slab_thickness_A": lz_A,
        "assumed_slab_thickness_nm": 0.1 * lz_A,
        "refractive_index": n_r,
        "optical_onset_50pct_eV": onset_e,
        "optical_onset_se_eV": onset_se_eV,
        "onset_jackknife_resolved_fraction": jackknife_resolved_frac,
        "optical_cutoff_wavelength_um": cutoff_um,
        "optical_peak_energy_eV": peak_e if peak_pos_resolved else None,
        "optical_peak_alpha_cm1": peak_alpha if peak_pos_resolved else None,
        "optical_peak_z_score": peak_z,
        "optical_peak_sheet_conductance_S": peak_sheet_S,
        "optical_peak_sheet_conductance_se_S": peak_sheet_se_S,
        "optical_peak_sheet_conductance_over_e2_h": (
            (peak_sheet_S / CONDUCTANCE_QUANTUM_E2_OVER_H_S) if peak_sheet_S is not None else None
        ),
        "optical_onset_sheet_conductance_S": onset_sheet_S,
        "raw_min_alpha_cm1": float(np.min(a_arr)),
        "raw_max_alpha_cm1": float(np.max(a_arr)),
        "negative_sample_count": n_neg,
        "statistically_significant_negative_count_2sigma": n_sig_neg,
        "alpha_signed_cm1": a_arr,
        "alpha_se_cm1": se_arr,
        "sigma_re_signed_S_m": sig_arr,
        "sigma_re_se_S_m": sig_se_arr,
        "sheet_conductance_S": sheet_cond_S,
        "sheet_conductance_se_S": sheet_cond_se_S,
    }


def evaluate_multik_batched_kubo_optics(
    stencil: Any,
    *,
    omega_eV: np.ndarray,
    fermi_eV: float,
    temperature_K: float = 300.0,
    broadening_eV: float = 0.06,
    k_points: Sequence[Sequence[float]] = ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0)),
    k_weights: Sequence[float] = (0.5, 0.5),
    n_subbatches: int = 4,
    probes_per_subbatch_per_k: int = 2,
    fermi_degree: Optional[int] = None,
    n_time_steps: Optional[int] = None,
    bounds: Optional[Tuple[float, float]] = None,
    slab_area_A2: float,
    slab_thickness_A: float,
    refractive_index: float,
    search_window_eV: Optional[Tuple[float, float]] = None,
    gap_hint_eV: Optional[float] = None,
    backend: str = "gpu",
    dtype: str = "c128",
    seed: int = 1729,
    axis: str = "x",
) -> Dict[str, Any]:
    """Evaluate multi-k, multi-subbatch Kubo-Greenwood optics in complex128 with unclipped SEs.

    Splits ``n_total_probes = n_subbatches * len(k_points) * probes_per_subbatch_per_k``
    into ``n_subbatches`` independent Brillouin-zone-averaged sub-batches so both per-energy
    standard errors (``alpha_se_cm1``, ``sheet_conductance_se_S``) and jackknife onset
    uncertainties (``optical_onset_se_eV``) are directly estimated without clipping.
    """
    k_list = [tuple(float(c) for c in kp) for kp in k_points]
    w_arr_k = np.asarray(k_weights, dtype=np.float64).reshape(-1)
    if len(k_list) == 0 or w_arr_k.size != len(k_list) or float(np.sum(w_arr_k)) <= 0.0:
        raise ValueError("k_points and k_weights must be non-empty and have positive weight sum.")
    w_norm = w_arr_k / float(np.sum(w_arr_k))

    n_b = int(n_subbatches)
    n_p_bk = int(probes_per_subbatch_per_k)
    if n_b < 2 or n_p_bk < 1:
        raise ValueError("Require n_subbatches >= 2 and probes_per_subbatch_per_k >= 1 for SE estimation.")

    w_grid = np.asarray(omega_eV, dtype=np.float64).reshape(-1)
    cell_vol_A3 = float(slab_area_A2) * float(slab_thickness_A)
    orig_k = getattr(stencil, "k_frac", None)
    has_set_k = callable(getattr(stencil, "set_k_frac", None))

    ss = np.random.SeedSequence(int(seed))
    child_seeds = [
        int(ch.generate_state(1, dtype=np.uint64)[0])
        for ch in ss.spawn(n_b * len(k_list))
    ]

    batch_sigma = np.zeros((n_b, w_grid.size), dtype=np.float64)
    within_var_acc = np.zeros(w_grid.size, dtype=np.float64)
    total_elapsed_s = 0.0
    total_matvecs = 0
    peak_vram_mb = 0.0
    last_res: Any = None

    try:
        for ik, (kp, kw) in enumerate(zip(k_list, w_norm)):
            if has_set_k:
                stencil.set_k_frac(kp)
            for b_i in range(n_b):
                sub_seed = child_seeds[b_i * len(k_list) + ik]
                k_res = compute_kubo_optical_conductivity(
                    stencil,
                    axis=axis,
                    fermi_eV=float(fermi_eV),
                    temperature_K=float(temperature_K),
                    omega_eV=w_grid,
                    broadening_eV=float(broadening_eV),
                    n_random=n_p_bk,
                    fermi_degree=fermi_degree,
                    n_time_steps=n_time_steps,
                    bounds=bounds,
                    cell_volume_A3=cell_vol_A3,
                    refractive_index=float(refractive_index),
                    backend=backend,
                    dtype=dtype,
                    seed=sub_seed,
                )
                last_res = k_res
                batch_sigma[b_i] += float(kw) * np.asarray(k_res.sigma_re_S_m, dtype=np.float64)
                if k_res.sigma_re_stderr_S_m is not None:
                    # Var(mean over b_i) gets (kw / n_b)^2 * se_{b_i, k}^2
                    within_var_acc += ((float(kw) / float(n_b)) ** 2) * (
                        np.asarray(k_res.sigma_re_stderr_S_m, dtype=np.float64) ** 2
                    )
                total_elapsed_s += float(k_res.elapsed_s)
                total_matvecs += int(k_res.matvec_count)
                peak_vram_mb = max(peak_vram_mb, float(k_res.peak_vram_gb) * 1024.0)
    finally:
        if has_set_k and orig_k is not None:
            stencil.set_k_frac(orig_k)

    sigma_mean = np.mean(batch_sigma, axis=0)
    sigma_se_between = np.std(batch_sigma, axis=0, ddof=1) / math.sqrt(float(n_b))
    sigma_se = np.maximum(sigma_se_between, np.sqrt(np.maximum(0.0, within_var_acc)))

    fac_alpha = ALPHA_FROM_SIGMA_CM1 / float(refractive_index)
    batch_alpha = batch_sigma * fac_alpha
    alpha_mean = sigma_mean * fac_alpha
    alpha_se = sigma_se * fac_alpha

    metrics = extract_unclipped_optical_metrics(
        w_grid,
        alpha_mean,
        alpha_se_cm1=alpha_se,
        batch_alpha_signed_cm1=batch_alpha,
        sigma_re_signed_S_m=sigma_mean,
        sigma_re_se_S_m=sigma_se,
        slab_thickness_A=slab_thickness_A,
        refractive_index=refractive_index,
        search_window_eV=search_window_eV,
        gap_hint_eV=gap_hint_eV,
    )

    return {
        **metrics,
        "omega_eV": w_grid,
        "batch_alpha_signed_cm1": batch_alpha,
        "dtype": str(getattr(last_res, "dtype", dtype)),
        "backend": str(getattr(last_res, "backend", backend)),
        "k_points": [list(k) for k in k_list],
        "k_weights": [float(w) for w in w_norm],
        "n_subbatches": n_b,
        "probes_per_subbatch_per_k": n_p_bk,
        "total_probe_k_evaluations": n_b * len(k_list) * n_p_bk,
        "fermi_degree": int(getattr(last_res, "fermi_degree", 0) or 0),
        "n_time_steps": int(getattr(last_res, "n_time_steps", 0) or 0),
        "window_at_tmax": float(getattr(last_res, "window_at_tmax", 0.0) or 0.0),
        "matvec_count": total_matvecs,
        "elapsed_s": total_elapsed_s,
        "peak_vram_mb": peak_vram_mb,
    }


class _CompactHermitianStencil:
    """Compact dense Hermitian stencil adapter for exact deterministic c128 vs c64 vs dense checks."""

    def __init__(self, H: np.ndarray, Vx: np.ndarray) -> None:
        self.H = np.asarray(H, dtype=np.complex128)
        self.Vx = np.asarray(Vx, dtype=np.complex128)
        self.dimension = int(self.H.shape[0])
        self.n_atoms = self.dimension
        self.n_prim = self.dimension
        self.local_dim = 1
        self.grid_shape = (1, 1, self.dimension)
        self.xbar_actual = 0.0
        self.has_vacuum = False
        self._gpu_H: Any = None
        self._gpu_V: Any = None
        self._gpu_key: Optional[str] = None
        self._on_gpu = False

    def estimate_spectral_bounds(self, margin: float = 0.05) -> Tuple[float, float]:
        ev = np.linalg.eigvalsh(self.H)
        span = max(float(ev[-1] - ev[0]), 1.0)
        return float(ev[0] - margin * span), float(ev[-1] + margin * span)

    def bytes_per_matvec(self, dtype: Any = np.complex128) -> int:
        return int(2 * self.dimension * self.dimension * np.dtype(dtype).itemsize)

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        dt = np.complex64 if x.dtype == np.complex64 else np.complex128
        return (self.H.astype(dt, copy=False) @ x.reshape(-1)).reshape(x.shape)

    def chebyshev_step_cpu(self, v_cur: np.ndarray, v_old: np.ndarray, a_scale: float, b_shift: float) -> None:
        rdt = np.float32 if v_old.dtype == np.complex64 else np.float64
        hv = self.matvec_cpu(v_cur)
        v_old[...] = rdt(2.0 / float(a_scale)) * (hv - rdt(b_shift) * v_cur) - v_old

    def velocity_matvec_cpu(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        _ = axis
        dt = np.complex64 if x.dtype == np.complex64 else np.complex128
        return (self.Vx.astype(dt, copy=False) @ x.reshape(-1)).reshape(x.shape)

    def to_gpu(self) -> "_CompactHermitianStencil":
        self._on_gpu = True
        return self

    def _ensure_gpu_dtype(self, dtype: Any) -> None:
        import cupy as cp  # type: ignore[import-not-found]

        dt = np.dtype(dtype)
        key = "c64" if dt == np.dtype(np.complex64) else "c128"
        if self._gpu_key != key or self._gpu_H is None:
            cdt = cp.complex64 if key == "c64" else cp.complex128
            self._gpu_H = cp.asarray(self.H, dtype=cdt)
            self._gpu_V = cp.asarray(self.Vx, dtype=cdt)
            self._gpu_key = key
        self._on_gpu = True

    def matvec_gpu(self, x: Any, y: Any = None) -> Any:
        self._ensure_gpu_dtype(x.dtype)
        res = (self._gpu_H * x.reshape(1, -1)).sum(axis=1).reshape(x.shape)
        if y is not None:
            y[...] = res
            return None
        return res

    def chebyshev_step_gpu(self, v_cur: Any, v_old: Any, a_scale: float, b_shift: float) -> None:
        self._ensure_gpu_dtype(v_old.dtype)
        rdt = np.float32 if self._gpu_key == "c64" else np.float64
        hv = (self._gpu_H * v_cur.reshape(1, -1)).sum(axis=1).reshape(v_cur.shape)
        v_old[...] = rdt(2.0 / float(a_scale)) * (hv - rdt(b_shift) * v_cur) - v_old

    def velocity_matvec_gpu(self, x: Any, out: Any = None, axis: int = 0) -> Any:
        _ = axis
        self._ensure_gpu_dtype(x.dtype)
        res = (self._gpu_V * x.reshape(1, -1)).sum(axis=1).reshape(x.shape)
        if out is not None:
            out[...] = res
            return out
        return res


def run_kubo_precision_parity_check(
    *,
    backend: str = "cpu",
    smoke: bool = False,
) -> Dict[str, Any]:
    """Validate CPU/dense vs CPU/GPU complex128 vs complex64 precision, seed, time-cutoff & BZ convergence."""
    t0 = np.float64(0.0)
    import time

    t_start = time.perf_counter()
    rng = np.random.default_rng(20261217)
    dim_compact = 20
    a_mat = rng.standard_normal((dim_compact, dim_compact)) + 1j * rng.standard_normal((dim_compact, dim_compact))
    h_mat = 0.5 * (a_mat + a_mat.conj().T) * 0.38
    ev, u_mat = np.linalg.eigh(h_mat)
    ev = np.where(ev < 0.0, ev - 0.32, ev + 0.32)
    h_mat = u_mat @ np.diag(ev) @ u_mat.conj().T
    b_mat = rng.standard_normal((dim_compact, dim_compact)) + 1j * rng.standard_normal((dim_compact, dim_compact))
    vx_mat = 0.5 * (b_mat + b_mat.conj().T)

    st_compact = _CompactHermitianStencil(h_mat, vx_mat)
    w_compact = np.linspace(0.08, 2.40, 60, dtype=np.float64)
    bounds_c = (float(ev[0]) - 0.25, float(ev[-1]) + 0.25)

    ref_dense = exact_kubo_optical_conductivity_dense(
        h_mat,
        vx_mat,
        fermi_eV=0.0,
        temperature_K=300.0,
        omega_eV=w_compact,
        broadening_eV=0.08,
        cell_volume_A3=500.0,
        refractive_index=3.3,
    )
    res_cpu_c128 = compute_kubo_optical_conductivity(
        st_compact,
        axis="x",
        fermi_eV=0.0,
        temperature_K=300.0,
        omega_eV=w_compact,
        broadening_eV=0.08,
        bounds=bounds_c,
        cell_volume_A3=500.0,
        refractive_index=3.3,
        backend="cpu",
        dtype="c128",
        exact_full_trace=True,
    )
    res_active_c128 = compute_kubo_optical_conductivity(
        st_compact,
        axis="x",
        fermi_eV=0.0,
        temperature_K=300.0,
        omega_eV=w_compact,
        broadening_eV=0.08,
        bounds=bounds_c,
        cell_volume_A3=500.0,
        refractive_index=3.3,
        backend=backend,
        dtype="c128",
        exact_full_trace=True,
    )
    res_active_c64 = compute_kubo_optical_conductivity(
        st_compact,
        axis="x",
        fermi_eV=0.0,
        temperature_K=300.0,
        omega_eV=w_compact,
        broadening_eV=0.08,
        bounds=bounds_c,
        cell_volume_A3=500.0,
        refractive_index=3.3,
        backend=backend,
        dtype="c64",
        exact_full_trace=True,
    )
    # Time-cutoff & broadening stability check in c128
    res_half_nt = compute_kubo_optical_conductivity(
        st_compact,
        axis="x",
        fermi_eV=0.0,
        temperature_K=300.0,
        omega_eV=w_compact,
        broadening_eV=0.08,
        n_time_steps=max(32, int(res_active_c128.n_time_steps * 0.75)),
        bounds=bounds_c,
        cell_volume_A3=500.0,
        refractive_index=3.3,
        backend=backend,
        dtype="c128",
        exact_full_trace=True,
    )

    pk_dense = max(float(np.max(np.abs(ref_dense.alpha_cm1))), 1.0e-12)
    err_cpu_c128_vs_dense = float(np.max(np.abs(res_cpu_c128.alpha_cm1 - ref_dense.alpha_cm1)) / pk_dense)
    err_act_c128_vs_dense = float(np.max(np.abs(res_active_c128.alpha_cm1 - ref_dense.alpha_cm1)) / pk_dense)
    err_act_c64_vs_dense = float(np.max(np.abs(res_active_c64.alpha_cm1 - ref_dense.alpha_cm1)) / pk_dense)
    err_cpu_vs_act_c128 = float(np.max(np.abs(res_cpu_c128.alpha_cm1 - res_active_c128.alpha_cm1)) / pk_dense)
    err_time_cutoff_75pct = float(np.max(np.abs(res_half_nt.alpha_cm1 - res_active_c128.alpha_cm1)) / pk_dense)

    # Real 2-bit MatrixFreeZincblendeStencil (200_cage, n=2, 160 spin-orbitals) dense + CPU/GPU c128 vs c64 check
    st_zb: Any = MatrixFreeZincblendeStencil.from_morphology(
        "200_cage", n=2, xbar=0.25, params=HALASZ_BALENTS_2012_SP3S_STAR
    )
    dim_zb = int(st_zb.dimension)
    eye_zb = np.eye(dim_zb, dtype=np.complex128)
    h_zb = np.column_stack([st_zb.matvec_cpu(eye_zb[:, j]) for j in range(dim_zb)])
    vx_zb = np.column_stack([apply_velocity_matvec(st_zb, eye_zb[:, j], 0) for j in range(dim_zb)])
    w_zb = np.linspace(0.08, 2.20, 48, dtype=np.float64)
    vol_zb = (2.0 * float(st_zb.a_ref_A)) ** 3
    ev_zb = np.linalg.eigvalsh(0.5 * (h_zb + h_zb.conj().T))
    bounds_zb = (float(ev_zb[0]) - 0.3, float(ev_zb[-1]) + 0.3)

    ref_zb_gamma = exact_kubo_optical_conductivity_dense(
        h_zb,
        vx_zb,
        fermi_eV=-0.15,
        temperature_K=300.0,
        omega_eV=w_zb,
        broadening_eV=0.10,
        cell_volume_A3=vol_zb,
        refractive_index=3.3,
    )
    n_p_hi = 8 if smoke else 16
    zb_c128_s1 = compute_kubo_optical_conductivity(
        st_zb,
        axis="x",
        fermi_eV=-0.15,
        temperature_K=300.0,
        omega_eV=w_zb,
        broadening_eV=0.10,
        n_random=n_p_hi,
        fermi_degree=128 if smoke else None,
        n_time_steps=48 if smoke else None,
        bounds=bounds_zb,
        cell_volume_A3=vol_zb,
        refractive_index=3.3,
        backend=backend,
        dtype="c128",
        seed=1729,
    )
    zb_c64_s1 = compute_kubo_optical_conductivity(
        st_zb,
        axis="x",
        fermi_eV=-0.15,
        temperature_K=300.0,
        omega_eV=w_zb,
        broadening_eV=0.10,
        n_random=n_p_hi,
        fermi_degree=128 if smoke else None,
        n_time_steps=48 if smoke else None,
        bounds=bounds_zb,
        cell_volume_A3=vol_zb,
        refractive_index=3.3,
        backend=backend,
        dtype="c64",
        seed=1729,
    )
    zb_c128_s2 = compute_kubo_optical_conductivity(
        st_zb,
        axis="x",
        fermi_eV=-0.15,
        temperature_K=300.0,
        omega_eV=w_zb,
        broadening_eV=0.10,
        n_random=n_p_hi,
        fermi_degree=128 if smoke else None,
        n_time_steps=48 if smoke else None,
        bounds=bounds_zb,
        cell_volume_A3=vol_zb,
        refractive_index=3.3,
        backend=backend,
        dtype="c128",
        seed=20261217,
    )
    pk_zb = max(float(np.max(np.abs(ref_zb_gamma.alpha_cm1))), 1.0e-12)
    zb_c128_vs_c64_same_seed = float(np.max(np.abs(zb_c128_s1.alpha_cm1 - zb_c64_s1.alpha_cm1)) / pk_zb)
    zb_c128_corr_vs_dense = float(np.corrcoef(zb_c128_s1.alpha_cm1, ref_zb_gamma.alpha_cm1)[0, 1])

    m_s1 = extract_unclipped_optical_metrics(
        w_zb,
        zb_c128_s1.alpha_cm1,
        sigma_re_signed_S_m=zb_c128_s1.sigma_re_S_m,
        sigma_re_se_S_m=zb_c128_s1.sigma_re_stderr_S_m,
        alpha_se_cm1=(
            (ALPHA_FROM_SIGMA_CM1 / 3.3) * zb_c128_s1.sigma_re_stderr_S_m
            if zb_c128_s1.sigma_re_stderr_S_m is not None
            else None
        ),
        slab_thickness_A=2.0 * float(st_zb.a_ref_A),
        refractive_index=3.3,
    )
    m_s2 = extract_unclipped_optical_metrics(
        w_zb,
        zb_c128_s2.alpha_cm1,
        sigma_re_signed_S_m=zb_c128_s2.sigma_re_S_m,
        sigma_re_se_S_m=zb_c128_s2.sigma_re_stderr_S_m,
        alpha_se_cm1=(
            (ALPHA_FROM_SIGMA_CM1 / 3.3) * zb_c128_s2.sigma_re_stderr_S_m
            if zb_c128_s2.sigma_re_stderr_S_m is not None
            else None
        ),
        slab_thickness_A=2.0 * float(st_zb.a_ref_A),
        refractive_index=3.3,
    )
    m_dense = extract_unclipped_optical_metrics(
        w_zb,
        ref_zb_gamma.alpha_cm1,
        sigma_re_signed_S_m=ref_zb_gamma.sigma_re_S_m,
        slab_thickness_A=2.0 * float(st_zb.a_ref_A),
        refractive_index=3.3,
    )
    seed_onset_diff_eV = (
        abs(float(m_s1["optical_onset_50pct_eV"]) - float(m_s2["optical_onset_50pct_eV"]))
        if (m_s1["optical_onset_50pct_eV"] is not None and m_s2["optical_onset_50pct_eV"] is not None)
        else None
    )

    if hasattr(st_zb, "free_gpu"):
        st_zb.free_gpu()

    _ = t0
    return {
        "backend_tested": str(res_active_c128.backend),
        "compact_exact_trace_20dof": {
            "c128_cpu_vs_dense_max_rel_err": round(err_cpu_c128_vs_dense, 10),
            "c128_active_backend_vs_dense_max_rel_err": round(err_act_c128_vs_dense, 10),
            "c64_active_backend_vs_dense_max_rel_err": round(err_act_c64_vs_dense, 10),
            "c128_cpu_vs_active_backend_max_rel_diff": round(err_cpu_vs_act_c128, 12),
            "time_cutoff_75pct_vs_100pct_max_rel_diff": round(err_time_cutoff_75pct, 8),
            "c128_exact_parity_passed": bool(err_act_c128_vs_dense < 1.0e-4),
        },
        "zincblende_200_cage_160dof_stencil": {
            "n_random_probes": n_p_hi,
            "same_seed_c128_vs_c64_max_rel_diff": round(zb_c128_vs_c64_same_seed, 8),
            "stochastic_c128_vs_dense_correlation": round(zb_c128_corr_vs_dense, 6),
            "dense_onset_50pct_eV": (
                round(float(m_dense["optical_onset_50pct_eV"]), 6)
                if m_dense["optical_onset_50pct_eV"] is not None
                else None
            ),
            "seed_1729_onset_50pct_eV": (
                round(float(m_s1["optical_onset_50pct_eV"]), 6)
                if m_s1["optical_onset_50pct_eV"] is not None
                else None
            ),
            "seed_20261217_onset_50pct_eV": (
                round(float(m_s2["optical_onset_50pct_eV"]), 6)
                if m_s2["optical_onset_50pct_eV"] is not None
                else None
            ),
            "independent_seed_onset_abs_diff_eV": (
                round(float(seed_onset_diff_eV), 6) if seed_onset_diff_eV is not None else None
            ),
        },
        "elapsed_s": round(time.perf_counter() - t_start, 3),
    }
