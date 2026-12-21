"""Closed-form C^1-tangent toroidal meniscus bond-vector necking SDF engine.

Eliminates unphysical full-cell cylindrical nanowire rods between colloidal quantum
dots as well as radial catenoid flanges and out-of-plane 2D necks by localizing an
exact externally tangent concave toroidal meniscus strictly to the nearest-neighbor
unit bond vectors of each supported superlattice topology:

- ``sc_necked`` (Z = 6): ``{+-x, +-y, +-z}``
- ``110_edge`` (Z = 12): ``(1/sqrt(2)) {+-x+-y, +-x+-z, +-y+-z}``
- ``square_2d`` (Z = 4, strictly in-plane z = 0): ``{+-x, +-y}``
- ``honeycomb_2d`` (Z = 3, strictly in-plane z = 0): 120-degree planar triad
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_SQRT2: float = math.sqrt(2.0)
_SQRT3: float = math.sqrt(3.0)
_HALF_SQRT3: float = 0.5 * _SQRT3

TOPOLOGY_BOND_VECTORS: Dict[str, Tuple[Tuple[float, float, float], ...]] = {
    "sc_necked": (
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
    ),
    "110_edge": (
        (_INV_SQRT2, _INV_SQRT2, 0.0),
        (_INV_SQRT2, -_INV_SQRT2, 0.0),
        (-_INV_SQRT2, _INV_SQRT2, 0.0),
        (-_INV_SQRT2, -_INV_SQRT2, 0.0),
        (_INV_SQRT2, 0.0, _INV_SQRT2),
        (_INV_SQRT2, 0.0, -_INV_SQRT2),
        (-_INV_SQRT2, 0.0, _INV_SQRT2),
        (-_INV_SQRT2, 0.0, -_INV_SQRT2),
        (0.0, _INV_SQRT2, _INV_SQRT2),
        (0.0, _INV_SQRT2, -_INV_SQRT2),
        (0.0, -_INV_SQRT2, _INV_SQRT2),
        (0.0, -_INV_SQRT2, -_INV_SQRT2),
    ),
    "square_2d": (
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
    ),
    "honeycomb_2d": (
        (0.0, 1.0, 0.0),
        (_HALF_SQRT3, -0.5, 0.0),
        (-_HALF_SQRT3, -0.5, 0.0),
    ),
}

_TOPOLOGY_PITCH_FACTORS: Dict[str, float] = {
    "sc_necked": 1.0,
    "110_edge": _SQRT2,
    "square_2d": 1.0,
    "honeycomb_2d": _SQRT3,
}

_TWO_D_TOPOLOGIES: Tuple[str, ...] = ("square_2d", "honeycomb_2d")
VALID_NECK_MODES: Tuple[str, ...] = (
    "epitaxial_contact",
    "meniscus_threshold",
    "legacy_cylinder",
    "ligand_gap",
)

# Minimum out-of-plane vacuum margin (nm) at z = +-P/2 for 2D slabs when auto-sizing n_uc
_MIN_2D_Z_VACUUM_MARGIN_NM: float = 0.16
# Boundary guard used ONLY when an unphysical neck radius r_neck >= r_dot is supplied;
# every valid 0 <= r_neck < r_dot is preserved identically without modification.
_INVALID_NECK_BOUNDARY_RATIO: float = 1.0 - 1e-6


@dataclass(frozen=True)
class EpitaxialNeckDiagnostics:
    """Resolved epitaxial superlattice geometry and C^1 toroidal meniscus parameters."""

    topology: str
    neck_mode: str
    n_uc: int
    a0_A: float
    a0_nm: float
    pitch_factor: float
    pitch_nm: float
    d_nn_nm: float
    r_core_eff_nm: float
    shell_thickness_eff_nm: float
    r_dot_eff_nm: float
    r_neck_eff_nm: float
    contact_distance_nm: float
    surface_gap_nm: float
    max_meniscus_gap_nm: float
    meniscus_active: bool
    neck_bridged: bool
    meniscus_rho_nm: float
    tangency_x_nm: float
    tangency_r_nm: float
    meniscus_half_span_nm: float
    exposed_rod_length_nm: float
    budget_scale_factor: float
    coordination_number: int
    is_2d: bool
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got bool {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return fval


def _require_optional_positive_int(value: Optional[int], name: str, minimum: int = 2) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {minimum}, got bool {value!r}.")
    ival = int(value)
    if ival != value or ival < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return ival


def _compute_toroidal_meniscus_params(
    r_dot_nm: float,
    r_neck_nm: float,
    d_nn_nm: float,
) -> Tuple[bool, float, float, float, float]:
    """Compute exact externally tangent toroidal circle ``(active, rho, x_t, r_t, u_t)``.

    Returns ``active=False`` when spheres already intersect with chord radius ``>= r_neck_nm``
    (``0.25 * d_nn^2 + r_neck^2 - r_dot^2 <= 0``) or when ``r_neck_nm <= 0``.
    """
    if r_neck_nm <= 0.0 or r_dot_nm <= 0.0:
        return False, 0.0, 0.0, 0.0, 0.0
    r_n = r_neck_nm if r_neck_nm < r_dot_nm else (_INVALID_NECK_BOUNDARY_RATIO * r_dot_nm)
    half_d = 0.5 * d_nn_nm
    disc = half_d * half_d + r_n * r_n - r_dot_nm * r_dot_nm
    if disc <= 0.0:
        return (
            False,
            0.0,
            min(half_d, r_dot_nm),
            math.sqrt(max(0.0, (r_dot_nm - half_d) * (r_dot_nm + half_d))),
            0.0,
        )
    denom = 2.0 * (r_dot_nm - r_n)
    if denom <= 0.0:
        return False, 0.0, 0.0, 0.0, 0.0
    rho = disc / denom
    total_r = r_dot_nm + rho
    x_t = (r_dot_nm / total_r) * half_d
    u_t = max(0.0, (rho / total_r) * half_d)
    r_t = math.sqrt(max(0.0, (r_dot_nm - x_t) * (r_dot_nm + x_t)))
    return True, rho, x_t, r_t, u_t


def resolve_epitaxial_qdsl_geometry(
    *,
    topology: str = "sc_necked",
    core_diameter_nm: float = 3.4,
    shell_thickness_nm: float = 0.4,
    neck_diameter_nm: float = 1.4,
    a0_A: float = 6.4615,
    n_uc: Optional[int] = None,
    max_n_uc: Optional[int] = None,
    neck_mode: str = "epitaxial_contact",
    max_meniscus_gap_uc: float = 1.0,
) -> EpitaxialNeckDiagnostics:
    """Resolve pitch-quantized epitaxial QDSL geometry and C^1 toroidal meniscus parameters."""
    topo = str(topology).strip().lower()
    if topo not in TOPOLOGY_BOND_VECTORS:
        raise ValueError(
            f"Unsupported topology {topology!r}. Supported: {tuple(TOPOLOGY_BOND_VECTORS.keys())}."
        )
    mode = str(neck_mode).strip().lower()
    if mode not in VALID_NECK_MODES:
        raise ValueError(f"Unsupported neck_mode {neck_mode!r}. Supported: {VALID_NECK_MODES}.")

    d_core = _require_finite_float(core_diameter_nm, "core_diameter_nm")
    t_shell = _require_finite_float(shell_thickness_nm, "shell_thickness_nm")
    d_neck = _require_finite_float(neck_diameter_nm, "neck_diameter_nm")
    a0_ang = _require_finite_float(a0_A, "a0_A")
    gap_uc = _require_finite_float(max_meniscus_gap_uc, "max_meniscus_gap_uc")

    if d_core <= 0.0:
        raise ValueError(f"core_diameter_nm must be > 0, got {core_diameter_nm!r}.")
    if t_shell < 0.0:
        raise ValueError(f"shell_thickness_nm must be >= 0, got {shell_thickness_nm!r}.")
    if d_neck < 0.0:
        raise ValueError(f"neck_diameter_nm must be >= 0, got {neck_diameter_nm!r}.")
    if a0_ang <= 0.0:
        raise ValueError(f"a0_A must be > 0, got {a0_A!r}.")
    if gap_uc < 0.0:
        raise ValueError(f"max_meniscus_gap_uc must be >= 0, got {max_meniscus_gap_uc!r}.")

    n_req = _require_optional_positive_int(n_uc, "n_uc", minimum=2)
    n_cap = _require_optional_positive_int(max_n_uc, "max_n_uc", minimum=2)

    a0_nm = 0.1 * a0_ang
    pitch_factor = _TOPOLOGY_PITCH_FACTORS[topo]
    is_2d = topo in _TWO_D_TOPOLOGIES
    warnings: List[str] = []

    r_core = 0.5 * d_core
    r_dot = r_core + t_shell
    if mode == "ligand_gap":
        req_r_neck = 0.0
    else:
        req_r_neck = 0.5 * d_neck if d_neck > 0.0 else 0.0
    if req_r_neck < r_dot:
        r_neck = req_r_neck
    else:
        r_neck = _INVALID_NECK_BOUNDARY_RATIO * r_dot
        warnings.append(
            f"Clamped invalid neck radius {req_r_neck:.6f} nm >= R_dot ({r_dot:.6f} nm) "
            f"to {r_neck:.6f} nm."
        )

    budget_scale = 1.0
    if n_req is not None:
        n_resolved = n_req
        if n_cap is not None and n_resolved > n_cap:
            warnings.append(f"Clamped n_uc from {n_resolved} to max_n_uc={n_cap}.")
            n_resolved = n_cap
        if is_2d:
            min_n_2d = max(
                2,
                int(math.ceil(2.0 * (r_dot + _MIN_2D_Z_VACUUM_MARGIN_NM) / a0_nm - 1e-12)),
            )
            if n_resolved < min_n_2d:
                target_n_2d = min(min_n_2d, n_cap) if n_cap is not None else min_n_2d
                if target_n_2d > n_resolved:
                    warnings.append(
                        f"Raised 2D supercell n_uc from {n_resolved} to {target_n_2d} "
                        "to preserve out-of-plane z-vacuum > 0.15 nm."
                    )
                    n_resolved = target_n_2d
    else:
        if n_cap is not None:
            p_cap_nm = float(n_cap) * a0_nm
            max_dot_cap_nm = p_cap_nm / pitch_factor
            if is_2d:
                max_z_cap_nm = max(0.2 * p_cap_nm, p_cap_nm - 2.0 * _MIN_2D_Z_VACUUM_MARGIN_NM)
                max_dot_cap_nm = min(max_dot_cap_nm, max_z_cap_nm)
            if 2.0 * r_dot > max_dot_cap_nm + 1e-12:
                budget_scale = max_dot_cap_nm / (2.0 * r_dot)
                r_core *= budget_scale
                t_shell *= budget_scale
                r_dot *= budget_scale
                r_neck *= budget_scale
                warnings.append(
                    f"Scaled QD outer diameter by {budget_scale:.4f} (pitch_factor={pitch_factor:.4f}) "
                    f"to fit max_n_uc={n_cap} without inter-dot overlap."
                )

        contact_dist_init = 2.0 * math.sqrt(max(0.0, r_dot * r_dot - r_neck * r_neck))
        max_gap_init = gap_uc * a0_nm
        if mode == "epitaxial_contact":
            target_d_nn = contact_dist_init
        elif mode == "ligand_gap":
            target_d_nn = 2.0 * r_dot + max(0.35, 0.75 * a0_nm)
        else:
            target_d_nn = 2.0 * r_dot
        min_pitch_nm = pitch_factor * target_d_nn
        if is_2d:
            # Ensure out-of-plane vacuum sdf(0, 0, +-P/2) >= _MIN_2D_Z_VACUUM_MARGIN_NM (> +0.15 nm)
            min_pitch_nm = max(min_pitch_nm, 2.0 * (r_dot + _MIN_2D_Z_VACUUM_MARGIN_NM))
        n_resolved = max(2, int(math.ceil(min_pitch_nm / a0_nm - 1e-12)))
        if n_cap is not None and n_resolved > n_cap:
            n_resolved = n_cap

        if is_2d and mode in ("epitaxial_contact", "meniscus_threshold") and r_neck > 0.0:
            cand_d_nn = (float(n_resolved) * a0_nm) / pitch_factor
            if cand_d_nn - 2.0 * r_dot > max_gap_init + 1e-12 and n_resolved > 2:
                prev_pitch = float(n_resolved - 1) * a0_nm
                if (
                    0.5 * prev_pitch - r_dot > 0.15 + 1e-6
                    and (prev_pitch / pitch_factor) >= contact_dist_init - 1e-9
                ):
                    n_resolved -= 1

    # Enforce final resolved-pitch constraints (both CPU budget non-crushing on actual n_resolved
    # when max_n_uc is active, and mandatory 2D out-of-plane z-vacuum clearance).
    pitch_nm = float(n_resolved) * a0_nm
    allowed_diam_nm = float("inf")
    if n_cap is not None:
        allowed_diam_nm = min(allowed_diam_nm, pitch_nm / pitch_factor)
    if is_2d:
        max_z_diam_nm = pitch_nm - 2.0 * _MIN_2D_Z_VACUUM_MARGIN_NM
        if max_z_diam_nm <= 0.0:
            raise ValueError(
                f"2D pitch {pitch_nm:.4f} nm (n_uc={n_resolved}, a0_A={a0_ang}) is too small "
                f"to maintain > +0.15 nm out-of-plane z-vacuum."
            )
        allowed_diam_nm = min(allowed_diam_nm, max_z_diam_nm)

    if 2.0 * r_dot > allowed_diam_nm + 1e-12:
        step_scale = allowed_diam_nm / (2.0 * r_dot)
        budget_scale *= step_scale
        r_core *= step_scale
        t_shell *= step_scale
        r_dot *= step_scale
        r_neck *= step_scale
        warnings.append(
            f"Scaled QD outer diameter by {step_scale:.4f} against resolved n_uc={n_resolved} "
            f"(pitch_factor={pitch_factor:.4f}) to prevent inter-dot crush / 2D z-vacuum breach."
        )

    contact_dist_nm = 2.0 * math.sqrt(max(0.0, r_dot * r_dot - r_neck * r_neck))
    max_gap_nm = gap_uc * a0_nm
    d_nn_nm = pitch_nm / pitch_factor
    surface_gap_nm = d_nn_nm - 2.0 * r_dot

    meniscus_active = False
    neck_bridged = False
    rho_nm = 0.0
    x_t_nm = 0.0
    r_t_nm = 0.0
    u_t_nm = 0.0
    exposed_rod_nm = 0.0

    if mode == "legacy_cylinder":
        neck_bridged = r_neck > 0.0
        exposed_rod_nm = max(0.0, d_nn_nm - contact_dist_nm) if r_neck > 0.0 else 0.0
    elif mode == "ligand_gap":
        # Ligand-spaced dots suppress meniscus/cylinder neck bridges; bridged iff direct dot overlap.
        exposed_rod_nm = 0.0
        meniscus_active = False
        neck_bridged = bool(surface_gap_nm <= 0.0)
        if neck_bridged:
            half_d_nn = 0.5 * d_nn_nm
            x_t_nm = min(half_d_nn, r_dot)
            r_t_nm = math.sqrt(max(0.0, (r_dot - x_t_nm) * (r_dot + x_t_nm)))
    else:
        # Both epitaxial_contact and meniscus_threshold eliminate exposed cylindrical rods (0.0 nm).
        exposed_rod_nm = 0.0
        if r_neck > 0.0:
            half_d_nn = 0.5 * d_nn_nm
            disc_nn = half_d_nn * half_d_nn + r_neck * r_neck - r_dot * r_dot
            if disc_nn <= 0.0:
                # Direct sphere-sphere intersection already achieves chord radius >= r_neck.
                neck_bridged = True
                meniscus_active = False
                x_t_nm = min(half_d_nn, r_dot)
                r_t_nm = math.sqrt(max(0.0, (r_dot - x_t_nm) * (r_dot + x_t_nm)))
            elif surface_gap_nm <= max_gap_nm:
                active, rho_nm, x_t_nm, r_t_nm, u_t_nm = _compute_toroidal_meniscus_params(
                    r_dot, r_neck, d_nn_nm
                )
                meniscus_active = active
                neck_bridged = active
            else:
                meniscus_active = False
                neck_bridged = False
                warnings.append(
                    f"Inter-dot surface gap {surface_gap_nm:.4f} nm exceeds meniscus limit "
                    f"{max_gap_nm:.4f} nm; neck bridge suppressed (0.0 nm rod)."
                )
        elif surface_gap_nm <= 0.0:
            neck_bridged = True

    return EpitaxialNeckDiagnostics(
        topology=topo,
        neck_mode=mode,
        n_uc=n_resolved,
        a0_A=a0_ang,
        a0_nm=a0_nm,
        pitch_factor=pitch_factor,
        pitch_nm=pitch_nm,
        d_nn_nm=d_nn_nm,
        r_core_eff_nm=r_core,
        shell_thickness_eff_nm=t_shell,
        r_dot_eff_nm=r_dot,
        r_neck_eff_nm=r_neck,
        contact_distance_nm=contact_dist_nm,
        surface_gap_nm=surface_gap_nm,
        max_meniscus_gap_nm=max_gap_nm,
        meniscus_active=meniscus_active,
        neck_bridged=neck_bridged,
        meniscus_rho_nm=rho_nm,
        tangency_x_nm=x_t_nm,
        tangency_r_nm=r_t_nm,
        meniscus_half_span_nm=u_t_nm,
        exposed_rod_length_nm=exposed_rod_nm,
        budget_scale_factor=budget_scale,
        coordination_number=len(TOPOLOGY_BOND_VECTORS[topo]),
        is_2d=is_2d,
        warnings=tuple(warnings),
    )


def evaluate_epitaxial_bond_sdf_nm(
    dx_nm: np.ndarray,
    dy_nm: np.ndarray,
    dz_nm: np.ndarray,
    *,
    r_dot_nm: float,
    diag: EpitaxialNeckDiagnostics,
) -> np.ndarray:
    """Evaluate closed-form C^1-tangent toroidal meniscus SDF (nm, <= 0 inside).

    Localizes necking bridges strictly to ``TOPOLOGY_BOND_VECTORS[diag.topology]``,
    preventing radial catenoid flanges for ``s <= x_t`` and guaranteeing strict
    out-of-plane vacuum positivity along ``z`` for 2D ``square_2d`` and ``honeycomb_2d``
    topologies.
    """
    r_call = _require_finite_float(r_dot_nm, "r_dot_nm")
    if r_call <= 0.0:
        raise ValueError(f"r_dot_nm must be > 0, got {r_dot_nm!r}.")
    if diag.topology not in TOPOLOGY_BOND_VECTORS:
        raise ValueError(f"Unknown diag.topology {diag.topology!r}.")

    dx, dy, dz = np.broadcast_arrays(
        np.asarray(dx_nm, dtype=np.float64),
        np.asarray(dy_nm, dtype=np.float64),
        np.asarray(dz_nm, dtype=np.float64),
    )

    r_sq = dx * dx + dy * dy + dz * dz
    sdf = np.sqrt(r_sq) - r_call

    bond_vecs = TOPOLOGY_BOND_VECTORS[diag.topology]
    d_nn = float(diag.d_nn_nm)
    half_d = 0.5 * d_nn

    # Map neck waist radius consistently if r_dot_nm is shifted (e.g. core vs outer shell radius);
    # preserve every valid 0 <= r_neck_call < r_call identically.
    radial_offset = float(diag.r_dot_eff_nm) - r_call
    shifted_r_neck = max(0.0, float(diag.r_neck_eff_nm) - radial_offset)
    r_neck_call = (
        shifted_r_neck
        if shifted_r_neck < r_call
        else (_INVALID_NECK_BOUNDARY_RATIO * r_call)
    )

    if diag.neck_mode == "legacy_cylinder":
        if r_neck_call <= 0.0:
            return sdf
        for ux, uy, uz in bond_vecs:
            s = dx * ux + dy * uy + dz * uz
            # Half-ray along +u_b so opposite +-u_b pairs form a full-axis cylinder
            perp_sq = np.maximum(0.0, r_sq - s * s)
            d_cyl = np.where(s >= 0.0, np.sqrt(perp_sq) - r_neck_call, np.inf)
            sdf = np.minimum(sdf, d_cyl)
        return sdf

    # Include nearest-neighbor sphere image at d_nn * u_b so direct sphere overlap (d_nn < 2*R)
    # and multi-dot non-cubic cells (110_edge, honeycomb_2d) are exact across s = d_nn / 2.
    use_meniscus = False
    rho = 0.0
    r_t = 0.0
    u_t = 0.0
    if r_neck_call > 0.0 and diag.neck_mode != "ligand_gap":
        if radial_offset == 0.0:
            if diag.meniscus_active:
                use_meniscus = True
                rho = float(diag.meniscus_rho_nm)
                r_t = float(diag.tangency_r_nm)
                u_t = float(diag.meniscus_half_span_nm)
        elif (d_nn - 2.0 * r_call) <= float(diag.max_meniscus_gap_nm):
            use_meniscus, rho, _xt, r_t, u_t = _compute_toroidal_meniscus_params(
                r_call, r_neck_call, d_nn
            )

    rho_sq = rho * rho

    for ux, uy, uz in bond_vecs:
        s = dx * ux + dy * uy + dz * uz
        perp_sq = np.maximum(0.0, r_sq - s * s)

        # Neighbor sphere centered at d_nn * u_b (never affects s <= d_nn / 2 since |s - d_nn| >= |s|)
        ds_nb = d_nn - s
        d_nb_sphere = np.sqrt(ds_nb * ds_nb + perp_sq) - r_call
        sdf = np.minimum(sdf, d_nb_sphere)

        if use_meniscus and u_t > 0.0:
            r_perp = np.sqrt(perp_sq)
            abs_u = np.abs(s - half_d)
            clamped_u_sq = np.minimum(rho_sq, abs_u * abs_u)
            # Cancellation-free equivalent of (r_neck_call + rho) - sqrt(rho^2 - u^2)
            rad_term = np.sqrt(np.maximum(0.0, rho_sq - clamped_u_sq))
            r_meniscus = r_neck_call + (clamped_u_sq / np.maximum(1e-300, rho + rad_term))
            d_inside_span = np.maximum(r_perp - r_meniscus, abs_u - u_t)
            # Outside |u| <= u_t, measure true Euclidean distance to the tangency end-cap disk
            # {s = x_t, r_perp <= r_t} U {s = d_nn - x_t, r_perp <= r_t}, which lies inside
            # the two spheres and therefore never artificially reduces exterior vacuum SDFs.
            d_outside_span = np.hypot(
                np.maximum(0.0, abs_u - u_t),
                np.maximum(0.0, r_perp - r_t),
            )
            d_bridge = np.where(abs_u <= u_t, d_inside_span, d_outside_span)
            sdf = np.minimum(sdf, d_bridge)

    return sdf


__all__ = [
    "TOPOLOGY_BOND_VECTORS",
    "VALID_NECK_MODES",
    "EpitaxialNeckDiagnostics",
    "resolve_epitaxial_qdsl_geometry",
    "evaluate_epitaxial_bond_sdf_nm",
]
