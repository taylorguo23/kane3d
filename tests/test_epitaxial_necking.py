"""Epitaxial C1 meniscus necks for the sc_necked QDSL (v2.2.1 Unit 1)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from kane3d.gpu_tb.qd_geometries import (
    atom_positions_A,
    auto_epitaxial_repeat,
    build_qdsl_mask,
    resolve_meniscus_bond,
)
from kane3d.hamiltonians.atomistic_sk import GEOMETRY_TOL_A

# Studio qdsl_3d_necked defaults (HgTe/CdTe card lattice constant).
A0 = 6.4615
D_CORE_NM = 2.6
D_NECK_NM = 1.2
R = 5.0 * D_CORE_NM
R_N = 5.0 * D_NECK_NM
STUDIO = dict(geometry="sc_necked", core_diameter_nm=D_CORE_NM, neck_diameter_nm=D_NECK_NM, a_ref_A=A0)


def _tangent_circle(d: float) -> tuple[float, float]:
    """Meridional circle (waist R_N) externally tangent to both spheres, solved numerically.

    Returns ``(rho, u_t)``: the circle radius and the axial distance of the tangent point
    from the bond midplane (similar triangles along the center-to-center line).
    """
    rho = brentq(lambda p: math.hypot(0.5 * d, R_N + p) - (R + p), 1e-9, 1e3, xtol=1e-14)
    return rho, 0.5 * d * rho / (R + rho)


def _active_positions(mask) -> np.ndarray:
    pos = atom_positions_A(mask.repeat, mask.a_ref_A, mask.lattice)
    act = mask.region_mask_slice("active", 0, mask.grid_shape[0])
    return pos[act]


def _rod_atom_count(mask, u_bound: float) -> int:
    """Active atoms outside the core sphere and farther than ``u_bound`` from every cell face."""
    L = np.asarray(mask.metadata["box_A"])
    d = _active_positions(mask) - 0.5 * L
    d -= np.round(d / L) * L
    outside = np.linalg.norm(d, axis=1) > R + GEOMETRY_TOL_A
    u = np.abs(np.abs(d) - 0.5 * L)  # distance from each face midplane
    near_face = (u <= u_bound + GEOMETRY_TOL_A).any(axis=1)
    return int(np.count_nonzero(outside & ~near_face))


def _neck_count(mask) -> int:
    return int(mask.region_mask_slice("neck", 0, mask.grid_shape[0]).sum())


def test_default_neck_mode_is_bit_identical_legacy_cylinder() -> None:
    default = build_qdsl_mask(n=6, **STUDIO)
    legacy = build_qdsl_mask(n=6, neck_mode="legacy_cylinder", **STUDIO)
    assert np.array_equal(default.anion_codes, legacy.anion_codes)
    assert np.array_equal(default.cation_codes, legacy.cation_codes)
    assert default.n_active_atoms == 416
    assert _neck_count(default) == 135
    chord = 2.0 * math.sqrt(R * R - R_N * R_N)
    for rod in default.metadata["exposed_rod_length_A"]:
        assert rod == pytest.approx(6 * A0 - chord, abs=1e-9)  # 15.704 A rod at n=6


def test_auto_epitaxial_repeat_studio_params() -> None:
    n = auto_epitaxial_repeat(core_diameter_nm=D_CORE_NM, neck_diameter_nm=D_NECK_NM, a_ref_A=A0)
    assert n == 4
    chord = 2.0 * math.sqrt(R * R - R_N * R_N)
    assert n * A0 >= chord > (n - 1) * A0
    assert n * A0 - 2.0 * R < A0


def test_epitaxial_mask_has_no_rod_and_check_discriminates_legacy() -> None:
    n = auto_epitaxial_repeat(core_diameter_nm=D_CORE_NM, neck_diameter_nm=D_NECK_NM, a_ref_A=A0)
    _, u_t = _tangent_circle(n * A0)
    epi = build_qdsl_mask(n=n, neck_mode="epitaxial_contact", **STUDIO)
    assert epi.metadata["neck_mode"] == "epitaxial_contact"
    assert epi.metadata["exposed_rod_length_A"] == (0.0, 0.0, 0.0)
    assert _neck_count(epi) > 0  # the contacts exist
    assert _rod_atom_count(epi, u_t) == 0

    legacy = build_qdsl_mask(n=6, **STUDIO)
    assert _rod_atom_count(legacy, u_t) > 0


def test_meniscus_is_c1_tangent_to_both_spheres() -> None:
    d = 4 * A0
    bond = resolve_meniscus_bond(r_dot_A=R, r_neck_A=R_N, d_nn_A=d, mode="epitaxial_contact", max_gap_A=A0)
    assert bond.status == "meniscus"
    rho_ref, u_t_ref = _tangent_circle(d)
    assert bond.rho_A == pytest.approx(rho_ref, rel=1e-10)
    assert bond.u_t_A == pytest.approx(u_t_ref, rel=1e-10)

    def r_meniscus(u: float) -> float:
        return bond.r_neck_A + bond.rho_A - math.sqrt(bond.rho_A ** 2 - u * u)

    def r_sphere(u: float) -> float:  # sphere centered at u = d/2
        return math.sqrt(R * R - (0.5 * d - u) ** 2)

    h = 1e-5
    u_t = bond.u_t_A
    assert r_meniscus(0.0) == pytest.approx(R_N, abs=1e-12)
    assert r_meniscus(u_t) == pytest.approx(r_sphere(u_t), abs=1e-9)
    slope_m = (r_meniscus(u_t + h) - r_meniscus(u_t - h)) / (2 * h)
    slope_s = (r_sphere(u_t + h) - r_sphere(u_t - h)) / (2 * h)
    assert slope_m == pytest.approx(slope_s, abs=1e-9)


def test_epitaxial_contact_rejects_open_gap_and_threshold_isolates_dots() -> None:
    with pytest.raises(ValueError, match="auto_epitaxial_repeat"):
        build_qdsl_mask(n=6, neck_mode="epitaxial_contact", **STUDIO)

    iso = build_qdsl_mask(n=6, neck_mode="meniscus_threshold", **STUDIO)
    assert [b["status"] for b in iso.metadata["bonds"]] == ["open_gap"] * 3
    assert _neck_count(iso) == 0
    L = np.asarray(iso.metadata["box_A"])
    d = _active_positions(iso) - 0.5 * L
    assert np.all(np.linalg.norm(d, axis=1) <= R + GEOMETRY_TOL_A)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        resolve_meniscus_bond(r_dot_A=6.0, r_neck_A=6.0, d_nn_A=20.0, mode="epitaxial_contact", max_gap_A=A0)
    with pytest.raises(ValueError):
        resolve_meniscus_bond(r_dot_A=6.0, r_neck_A=0.0, d_nn_A=20.0, mode="epitaxial_contact", max_gap_A=A0)
    with pytest.raises(ValueError, match="sc_necked"):
        build_qdsl_mask(
            geometry="200_cage", n=4, core_diameter_nm=D_CORE_NM, neck_diameter_nm=D_NECK_NM,
            a_ref_A=A0, neck_mode="epitaxial_contact",
        )
