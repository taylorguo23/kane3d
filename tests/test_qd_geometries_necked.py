"""Analytical, C^1 continuity, 2D z-vacuum, and budget-scaling verification for PR 2."""
from __future__ import annotations

import math
import unittest

import numpy as np

from kane3d.gpu_tb.qd_geometries_necked import (
    TOPOLOGY_BOND_VECTORS,
    EpitaxialNeckDiagnostics,
    evaluate_epitaxial_bond_sdf_nm,
    resolve_epitaxial_qdsl_geometry,
)


def _cross_section_radius_nm(
    x_val: float,
    r_dot_nm: float,
    diag: EpitaxialNeckDiagnostics,
    n_samples: int = 20001,
) -> float:
    """Measure zero-level-set radial extent perpendicular to +x inside the Wigner-Seitz cell.

    Sampling along the transverse diagonal ``y = z = r / sqrt(2)`` avoids intersecting
    orthogonal ``+y`` / ``+z`` necks at ``x ~ 0`` while keeping ``r_perp = sqrt(y^2 + z^2) = r``.
    """
    r_max = min(0.5 * diag.d_nn_nm, r_dot_nm + 0.12)
    r = np.linspace(0.0, r_max, n_samples, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    x = np.full_like(r, x_val)
    y = r * inv_sqrt2
    z = r * inv_sqrt2
    s = evaluate_epitaxial_bond_sdf_nm(x, y, z, r_dot_nm=r_dot_nm, diag=diag)
    inside = r[s <= 0.0]
    if inside.size == 0:
        return 0.0
    return float(inside.max())


class TestToroidalBondNeckingSDF(unittest.TestCase):
    """Loop 1/2 analytical & continuity gate for C^1 toroidal meniscus bond-vector SDF."""

    def test_topology_bond_vectors_unit_norms_and_2d_planarity(self) -> None:
        self.assertEqual(
            set(TOPOLOGY_BOND_VECTORS.keys()),
            {"sc_necked", "110_edge", "square_2d", "honeycomb_2d"},
        )
        expected_counts = {
            "sc_necked": 6,
            "110_edge": 12,
            "square_2d": 4,
            "honeycomb_2d": 3,
        }
        for topo, expected_z in expected_counts.items():
            vecs = TOPOLOGY_BOND_VECTORS[topo]
            self.assertEqual(len(vecs), expected_z)
            for vx, vy, vz in vecs:
                norm = math.sqrt(vx * vx + vy * vy + vz * vz)
                self.assertAlmostEqual(norm, 1.0, places=14)
                if topo in ("square_2d", "honeycomb_2d"):
                    self.assertEqual(vz, 0.0)

        # Honeycomb 120-degree triad sums to zero
        hc = np.asarray(TOPOLOGY_BOND_VECTORS["honeycomb_2d"], dtype=np.float64)
        np.testing.assert_allclose(hc.sum(axis=0), np.zeros(3), atol=1e-15)

    def test_zero_exposed_rod_length_across_epitaxial_and_meniscus_modes(self) -> None:
        for mode in ("epitaxial_contact", "meniscus_threshold"):
            for topo in ("sc_necked", "110_edge", "square_2d", "honeycomb_2d"):
                for n_uc in (None, 4, 6, 16):
                    diag = resolve_epitaxial_qdsl_geometry(
                        topology=topo,
                        core_diameter_nm=2.6,
                        shell_thickness_nm=0.0,
                        neck_diameter_nm=1.2,
                        a0_A=6.4615,
                        n_uc=n_uc,
                        neck_mode=mode,
                    )
                    self.assertEqual(diag.exposed_rod_length_nm, 0.0)

        # Opt-in legacy_cylinder still reports the exposed rod for regression comparisons
        legacy = resolve_epitaxial_qdsl_geometry(
            topology="sc_necked",
            core_diameter_nm=2.6,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.2,
            a0_A=6.4615,
            n_uc=6,
            neck_mode="legacy_cylinder",
        )
        self.assertAlmostEqual(legacy.exposed_rod_length_nm, 1.570, places=2)

    def test_f4_c1_tangency_zero_flange_and_exact_waist_radius(self) -> None:
        # Exact F4 interrogation benchmark: D = 2.20 nm (R = 1.10 nm), d_neck = 1.00 nm (r_n = 0.50 nm), n = 4
        diag = resolve_epitaxial_qdsl_geometry(
            topology="sc_necked",
            core_diameter_nm=2.20,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.00,
            a0_A=6.4615,
            n_uc=4,
            neck_mode="meniscus_threshold",
        )
        self.assertTrue(diag.meniscus_active)
        self.assertEqual(diag.exposed_rod_length_nm, 0.0)
        self.assertAlmostEqual(diag.pitch_nm, 2.5846, places=4)
        self.assertAlmostEqual(diag.tangency_r_nm, 0.70984, places=4)

        x_t = diag.tangency_x_nm
        r_minus = _cross_section_radius_nm(x_t - 1e-4, 1.10, diag)
        r_plus = _cross_section_radius_nm(x_t + 1e-4, 1.10, diag)
        self.assertLessEqual(abs(r_minus - r_plus), 0.002)
        self.assertLessEqual(abs(r_minus - diag.tangency_r_nm), 0.002)
        self.assertLessEqual(abs(r_plus - diag.tangency_r_nm), 0.002)

        # Zero radial flange outside the sphere for ALL x <= x_t (including F4 x = 0.82 nm)
        for x_probe in (0.0, 0.35, 0.65, 0.82, x_t - 1e-3, x_t):
            sphere_r = math.sqrt(max(0.0, 1.10 ** 2 - x_probe ** 2))
            sdf_r = _cross_section_radius_nm(x_probe, 1.10, diag)
            self.assertLessEqual(sdf_r - sphere_r, 1e-4)
            self.assertLessEqual(abs(sdf_r - sphere_r), 0.002)

        # Exact waist radius r_n = 0.50000 nm at midplane x = P / 2
        waist_r = _cross_section_radius_nm(0.5 * diag.pitch_nm, 1.10, diag)
        self.assertAlmostEqual(waist_r, 0.5000, places=3)

    def test_2d_out_of_plane_z_vacuum_positivity(self) -> None:
        # F4 reproduction point (D = 2.20 nm, n = 4, P = 2.5846 nm -> sdf(0, 0, +P/2) = +0.19230 nm)
        for topo in ("square_2d", "honeycomb_2d"):
            d_fixed = resolve_epitaxial_qdsl_geometry(
                topology=topo,
                core_diameter_nm=2.20,
                shell_thickness_nm=0.0,
                neck_diameter_nm=1.00,
                a0_A=6.4615,
                n_uc=4,
                neck_mode="meniscus_threshold",
            )
            val_fixed = float(
                evaluate_epitaxial_bond_sdf_nm(
                    np.array([0.0]),
                    np.array([0.0]),
                    np.array([0.5 * d_fixed.pitch_nm]),
                    r_dot_nm=1.10,
                    diag=d_fixed,
                )[0]
            )
            self.assertAlmostEqual(val_fixed, 0.19230, places=5)
            self.assertGreater(val_fixed, 0.15)

            # Auto-resolved n_uc (D = 2.60 nm, d_neck = 1.20 nm, r_dot = 1.30 nm)
            d_auto = resolve_epitaxial_qdsl_geometry(
                topology=topo,
                core_diameter_nm=2.60,
                shell_thickness_nm=0.0,
                neck_diameter_nm=1.20,
                a0_A=6.4615,
            )
            for z_sign in (+1.0, -1.0):
                val_auto = float(
                    evaluate_epitaxial_bond_sdf_nm(
                        np.array([0.0]),
                        np.array([0.0]),
                        np.array([z_sign * 0.5 * d_auto.pitch_nm]),
                        r_dot_nm=1.30,
                        diag=d_auto,
                    )[0]
                )
                self.assertGreater(val_auto, 0.15)

    def test_honeycomb_and_110_cpu_budget_pitch_factor_scaling(self) -> None:
        # Under max_n_uc=6, honeycomb_2d scales max dot diameter by 1/sqrt(3) relative to sc_necked
        d_sc = resolve_epitaxial_qdsl_geometry(
            topology="sc_necked",
            core_diameter_nm=4.20,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.40,
            a0_A=6.4615,
            max_n_uc=6,
        )
        d_hc = resolve_epitaxial_qdsl_geometry(
            topology="honeycomb_2d",
            core_diameter_nm=4.20,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.40,
            a0_A=6.4615,
            max_n_uc=6,
        )
        self.assertAlmostEqual(d_hc.r_dot_eff_nm / d_sc.r_dot_eff_nm, 1.0 / math.sqrt(3.0), places=12)
        min_noncrush_hc = 2.0 * math.sqrt(d_hc.r_dot_eff_nm ** 2 - d_hc.r_neck_eff_nm ** 2)
        self.assertGreaterEqual(d_hc.d_nn_nm + 1e-12, min_noncrush_hc)

        # Exact PbSe honeycomb_2d F4 crush case (a0 = 6.124 A, D = 3.40 nm, max_n_uc = 6)
        d_pbse_hc = resolve_epitaxial_qdsl_geometry(
            topology="honeycomb_2d",
            core_diameter_nm=3.40,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.20,
            a0_A=6.124,
            max_n_uc=6,
        )
        min_noncrush_pbse = 2.0 * math.sqrt(d_pbse_hc.r_dot_eff_nm ** 2 - d_pbse_hc.r_neck_eff_nm ** 2)
        self.assertGreaterEqual(d_pbse_hc.d_nn_nm + 1e-12, min_noncrush_pbse)
        self.assertAlmostEqual(2.0 * d_pbse_hc.r_dot_eff_nm, (6 * 0.6124) / math.sqrt(3.0), places=10)

        # 110_edge scales by 1/sqrt(2) under max_n_uc=6
        d_110 = resolve_epitaxial_qdsl_geometry(
            topology="110_edge",
            core_diameter_nm=4.20,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.40,
            a0_A=6.4615,
            max_n_uc=6,
        )
        self.assertAlmostEqual(d_110.r_dot_eff_nm / d_sc.r_dot_eff_nm, 1.0 / math.sqrt(2.0), places=12)
        min_noncrush_110 = 2.0 * math.sqrt(d_110.r_dot_eff_nm ** 2 - d_110.r_neck_eff_nm ** 2)
        self.assertGreaterEqual(d_110.d_nn_nm + 1e-12, min_noncrush_110)

    def test_direct_sphere_intersection_and_validation_guards(self) -> None:
        # Direct sphere overlap (d_nn <= 2*sqrt(R^2 - r_n^2)) adds no meniscus flange
        diag_overlap = resolve_epitaxial_qdsl_geometry(
            topology="sc_necked",
            core_diameter_nm=3.20,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.00,
            a0_A=6.4615,
            n_uc=4,
            neck_mode="epitaxial_contact",
        )
        self.assertTrue(diag_overlap.neck_bridged)
        self.assertFalse(diag_overlap.meniscus_active)
        self.assertEqual(diag_overlap.exposed_rod_length_nm, 0.0)
        mid_r = _cross_section_radius_nm(0.5 * diag_overlap.pitch_nm, 1.60, diag_overlap)
        expected_chord = math.sqrt(1.60 ** 2 - (0.5 * diag_overlap.pitch_nm) ** 2)
        self.assertAlmostEqual(mid_r, expected_chord, places=3)

        with self.assertRaises(ValueError):
            resolve_epitaxial_qdsl_geometry(topology="invalid_topo")
        with self.assertRaises(ValueError):
            resolve_epitaxial_qdsl_geometry(neck_mode="bad_mode")
        with self.assertRaises(ValueError):
            resolve_epitaxial_qdsl_geometry(core_diameter_nm=-1.0)
        with self.assertRaises(ValueError):
            resolve_epitaxial_qdsl_geometry(n_uc=True)  # type: ignore[arg-type]

    def test_explicit_n_uc_preserves_2d_z_vacuum_and_cpu_budget_noncrush(self) -> None:
        # Blocker 1 regression: explicit n_uc=4 with D=2.60 nm on square_2d and honeycomb_2d
        for topo in ("square_2d", "honeycomb_2d"):
            d_exp = resolve_epitaxial_qdsl_geometry(
                topology=topo,
                core_diameter_nm=2.60,
                shell_thickness_nm=0.0,
                neck_diameter_nm=1.20,
                a0_A=6.4615,
                n_uc=4,
            )
            self.assertGreaterEqual(d_exp.n_uc, 5)
            z_sdf = float(
                evaluate_epitaxial_bond_sdf_nm(
                    np.array([0.0]),
                    np.array([0.0]),
                    np.array([0.5 * d_exp.pitch_nm]),
                    r_dot_nm=d_exp.r_dot_eff_nm,
                    diag=d_exp,
                )[0]
            )
            self.assertGreater(z_sdf, 0.15)

            # Also when capped by max_n_uc=4 so n_uc cannot increase above 4
            d_capped = resolve_epitaxial_qdsl_geometry(
                topology=topo,
                core_diameter_nm=2.60,
                shell_thickness_nm=0.0,
                neck_diameter_nm=1.20,
                a0_A=6.4615,
                n_uc=4,
                max_n_uc=4,
            )
            self.assertEqual(d_capped.n_uc, 4)
            z_sdf_capped = float(
                evaluate_epitaxial_bond_sdf_nm(
                    np.array([0.0]),
                    np.array([0.0]),
                    np.array([0.5 * d_capped.pitch_nm]),
                    r_dot_nm=d_capped.r_dot_eff_nm,
                    diag=d_capped,
                )[0]
            )
            self.assertGreater(z_sdf_capped, 0.15)
            min_noncrush_capped = 2.0 * math.sqrt(
                d_capped.r_dot_eff_nm ** 2 - d_capped.r_neck_eff_nm ** 2
            )
            self.assertGreaterEqual(d_capped.d_nn_nm + 1e-12, min_noncrush_capped)

        # Blocker 2 regression: explicit n_uc < max_n_uc enforces non-crushing against actual n_uc
        for topo in ("sc_necked", "110_edge"):
            d_sub = resolve_epitaxial_qdsl_geometry(
                topology=topo,
                core_diameter_nm=3.80,
                shell_thickness_nm=0.20,
                neck_diameter_nm=1.40,
                a0_A=6.4615,
                n_uc=3,
                max_n_uc=6,
            )
            self.assertEqual(d_sub.n_uc, 3)
            self.assertLess(d_sub.n_uc, 6)
            min_noncrush = 2.0 * math.sqrt(d_sub.r_dot_eff_nm ** 2 - d_sub.r_neck_eff_nm ** 2)
            self.assertGreaterEqual(d_sub.d_nn_nm + 1e-12, min_noncrush)

        for topo_2d in ("square_2d", "honeycomb_2d"):
            d_sub_2d = resolve_epitaxial_qdsl_geometry(
                topology=topo_2d,
                core_diameter_nm=2.20,
                shell_thickness_nm=0.0,
                neck_diameter_nm=1.00,
                a0_A=6.4615,
                n_uc=4,
                max_n_uc=6,
            )
            self.assertEqual(d_sub_2d.n_uc, 4)
            self.assertLess(d_sub_2d.n_uc, 6)
            min_noncrush_2d = 2.0 * math.sqrt(
                d_sub_2d.r_dot_eff_nm ** 2 - d_sub_2d.r_neck_eff_nm ** 2
            )
            self.assertGreaterEqual(d_sub_2d.d_nn_nm + 1e-12, min_noncrush_2d)

        # Small-dot wide-neck 2D z-vacuum counterexample (x_t < 0.15 nm must not undercut z-face SDF)
        for topo_2d in ("square_2d", "honeycomb_2d"):
            d_small = resolve_epitaxial_qdsl_geometry(
                topology=topo_2d,
                core_diameter_nm=0.88,
                shell_thickness_nm=0.0,
                neck_diameter_nm=0.72,
                a0_A=6.0,
                n_uc=2,
                neck_mode="meniscus_threshold",
            )
            for z_sign in (+1.0, -1.0):
                z_face_sdf = float(
                    evaluate_epitaxial_bond_sdf_nm(
                        np.array([0.0]),
                        np.array([0.0]),
                        np.array([z_sign * 0.5 * d_small.pitch_nm]),
                        r_dot_nm=d_small.r_dot_eff_nm,
                        diag=d_small,
                    )[0]
                )
                self.assertGreater(z_face_sdf, 0.15)

        # Near-unity neck ratio (0.95 * R < r_n = 0.99 * R < R) preserves exact requested waist
        d_wide = resolve_epitaxial_qdsl_geometry(
            topology="square_2d",
            core_diameter_nm=2.20,
            shell_thickness_nm=0.0,
            neck_diameter_nm=0.99 * 2.20,
            a0_A=6.4615,
            n_uc=4,
            neck_mode="meniscus_threshold",
        )
        expected_r_n = 0.5 * 0.99 * 2.20
        self.assertAlmostEqual(d_wide.r_neck_eff_nm, expected_r_n, places=14)
        self.assertTrue(d_wide.meniscus_active)

        # Probe waist along out-of-plane z at the +x bond midpoint (x = +P/2, y = 0, z >= 0)
        z_probe = np.linspace(0.0, 1.30, 26001, dtype=np.float64)
        x_mid = np.full_like(z_probe, 0.5 * d_wide.pitch_nm)
        y_zero = np.zeros_like(z_probe)
        s_waist = evaluate_epitaxial_bond_sdf_nm(
            x_mid, y_zero, z_probe, r_dot_nm=1.10, diag=d_wide
        )
        measured_waist = float(z_probe[s_waist <= 0.0].max())
        self.assertAlmostEqual(measured_waist, expected_r_n, places=3)

        # Verify tangency continuity, zero flange for x <= x_t, and 2D z-face vacuum
        xt_w = d_wide.tangency_x_nm
        s_xm = evaluate_epitaxial_bond_sdf_nm(
            np.full_like(z_probe, xt_w - 1e-4), y_zero, z_probe, r_dot_nm=1.10, diag=d_wide
        )
        s_xp = evaluate_epitaxial_bond_sdf_nm(
            np.full_like(z_probe, xt_w + 1e-4), y_zero, z_probe, r_dot_nm=1.10, diag=d_wide
        )
        rm_w = float(z_probe[s_xm <= 0.0].max())
        rp_w = float(z_probe[s_xp <= 0.0].max())
        self.assertLessEqual(abs(rm_w - rp_w), 0.002)
        for x_check in (0.0, 0.02, xt_w):
            s_chk = evaluate_epitaxial_bond_sdf_nm(
                np.full_like(z_probe, x_check), y_zero, z_probe, r_dot_nm=1.10, diag=d_wide
            )
            r_chk = float(z_probe[s_chk <= 0.0].max())
            self.assertLessEqual(r_chk - math.sqrt(max(0.0, 1.10 ** 2 - x_check ** 2)), 1e-4)
        z_vac_wide = float(
            evaluate_epitaxial_bond_sdf_nm(
                np.array([0.0]),
                np.array([0.0]),
                np.array([0.5 * d_wide.pitch_nm]),
                r_dot_nm=1.10,
                diag=d_wide,
            )[0]
        )
        self.assertGreater(z_vac_wide, 0.15)

        # Nearest representable float64 below D_dot (nextafter(2.20, 0.0)) stays active without cancellation
        near_d_neck = math.nextafter(2.20, 0.0)
        d_ulp = resolve_epitaxial_qdsl_geometry(
            topology="square_2d",
            core_diameter_nm=2.20,
            shell_thickness_nm=0.0,
            neck_diameter_nm=near_d_neck,
            a0_A=6.4615,
            n_uc=4,
            neck_mode="meniscus_threshold",
        )
        self.assertTrue(d_ulp.meniscus_active)
        self.assertTrue(d_ulp.neck_bridged)
        self.assertEqual(d_ulp.r_neck_eff_nm, 0.5 * near_d_neck)
        s_waist_ulp = evaluate_epitaxial_bond_sdf_nm(
            x_mid, y_zero, z_probe, r_dot_nm=1.10, diag=d_ulp
        )
        measured_waist_ulp = float(z_probe[s_waist_ulp <= 0.0].max())
        self.assertAlmostEqual(measured_waist_ulp, 0.5 * near_d_neck, places=3)
        # Exact zero-level check directly at z = r_neck_eff_nm and z = r_neck_eff_nm + 1e-6
        s_exact_waist = evaluate_epitaxial_bond_sdf_nm(
            np.array([0.5 * d_ulp.pitch_nm, 0.5 * d_ulp.pitch_nm]),
            np.array([0.0, 0.0]),
            np.array([d_ulp.r_neck_eff_nm, d_ulp.r_neck_eff_nm + 1e-6]),
            r_dot_nm=1.10,
            diag=d_ulp,
        )
        self.assertAlmostEqual(float(s_exact_waist[0]), 0.0, places=14)
        self.assertGreater(float(s_exact_waist[1]), 0.0)
        z_vac_ulp = float(
            evaluate_epitaxial_bond_sdf_nm(
                np.array([0.0]),
                np.array([0.0]),
                np.array([0.5 * d_ulp.pitch_nm]),
                r_dot_nm=1.10,
                diag=d_ulp,
            )[0]
        )
        self.assertGreater(z_vac_ulp, 0.15)

        # Exact meniscus gap and direct-intersection 1-ULP boundary regressions
        d_above_gap = resolve_epitaxial_qdsl_geometry(
            topology="sc_necked",
            core_diameter_nm=math.nextafter(2.0, 0.0),
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.0,
            a0_A=5.0,
            n_uc=5,
            neck_mode="meniscus_threshold",
            max_meniscus_gap_uc=1.0,
        )
        self.assertGreater(d_above_gap.surface_gap_nm, d_above_gap.max_meniscus_gap_nm)
        self.assertFalse(d_above_gap.meniscus_active)
        self.assertFalse(d_above_gap.neck_bridged)
        mid_gap_sdf = float(
            evaluate_epitaxial_bond_sdf_nm(
                np.array([0.5 * d_above_gap.pitch_nm]),
                np.array([0.0]),
                np.array([0.0]),
                r_dot_nm=d_above_gap.r_dot_eff_nm,
                diag=d_above_gap,
            )[0]
        )
        self.assertGreater(mid_gap_sdf, 0.0)

        # Exact-threshold diag evaluated at exact r_dot_eff_nm vs 1-ULP shifted r_call
        d_exact_gap = resolve_epitaxial_qdsl_geometry(
            topology="sc_necked",
            core_diameter_nm=2.0,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.0,
            a0_A=5.0,
            n_uc=5,
            neck_mode="meniscus_threshold",
            max_meniscus_gap_uc=1.0,
        )
        self.assertTrue(d_exact_gap.meniscus_active)
        mid_at_exact = float(
            evaluate_epitaxial_bond_sdf_nm(
                np.array([0.5 * d_exact_gap.pitch_nm]),
                np.array([0.0]),
                np.array([0.0]),
                r_dot_nm=d_exact_gap.r_dot_eff_nm,
                diag=d_exact_gap,
            )[0]
        )
        self.assertLessEqual(mid_at_exact, 0.0)
        mid_shifted_1ulp = float(
            evaluate_epitaxial_bond_sdf_nm(
                np.array([0.5 * d_exact_gap.pitch_nm]),
                np.array([0.0]),
                np.array([0.0]),
                r_dot_nm=math.nextafter(d_exact_gap.r_dot_eff_nm, 0.0),
                diag=d_exact_gap,
            )[0]
        )
        self.assertGreater(mid_shifted_1ulp, 0.0)

        # Reverse 1-ULP shifted radius: d_above_gap evaluated at d_exact_gap.r_dot_eff_nm bridges cleanly
        mid_reverse_1ulp = float(
            evaluate_epitaxial_bond_sdf_nm(
                np.array([0.5 * d_above_gap.pitch_nm]),
                np.array([0.0]),
                np.array([0.0]),
                r_dot_nm=d_exact_gap.r_dot_eff_nm,
                diag=d_above_gap,
            )[0]
        )
        self.assertLessEqual(mid_reverse_1ulp, 0.0)

        # Exact 3-4-5 direct-intersection boundary: half_d = 1.0, r_n = 0.75 -> R_crit = 1.25 (D = 2.50)
        d_at_contact = resolve_epitaxial_qdsl_geometry(
            topology="sc_necked",
            core_diameter_nm=2.50,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.50,
            a0_A=5.0,
            n_uc=4,
            neck_mode="meniscus_threshold",
        )
        self.assertFalse(d_at_contact.meniscus_active)
        self.assertTrue(d_at_contact.neck_bridged)

        d_above_contact = resolve_epitaxial_qdsl_geometry(
            topology="sc_necked",
            core_diameter_nm=math.nextafter(2.50, 0.0),
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.50,
            a0_A=5.0,
            n_uc=4,
            neck_mode="meniscus_threshold",
        )
        self.assertTrue(d_above_contact.meniscus_active)
        self.assertTrue(d_above_contact.neck_bridged)


if __name__ == "__main__":
    unittest.main()
