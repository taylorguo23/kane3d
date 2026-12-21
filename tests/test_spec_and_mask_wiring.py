"""Unit, backward-compatibility, and isolated peak-RSS n=64 performance gates for PR 3."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from typing import Any
import unittest

import numpy as np
import yaml

from kane3d.geometry.fields import SUPPORTED_MORPHOLOGIES, generate_composition_field
from kane3d.gpu_tb.qd_geometries import (
    REFERENCE_A_ANGSTROM,
    _axis_coord_luts_A,
    _choose_chunk_p1,
    _finalize_2bit_masks,
    atom_positions_A,
    build_2d_qdsl_mask,
    build_qdsl_mask,
)
from kane3d.gpu_tb.stencil_cuda import SITE_CORE, SITE_SHELL, SITE_VACUUM, pack_2bit
from kane3d.schema.spec import (
    VALID_NECK_MODES,
    VALID_SOLVER_BACKENDS,
    GeometrySpec,
    SimulationSpec,
    SolverSpec,
)


def _reference_v21_sc_necked_mask(
    *,
    n: int,
    core_diameter_nm: float,
    shell_thickness_nm: float = 0.0,
    neck_diameter_nm: float = 1.2,
    vacuum_pores: bool = True,
    a_ref_A: float = REFERENCE_A_ANGSTROM,
    lattice: str = "zincblende",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact v2.1.0 sphere + full-cell cylinder reference bitmask builder."""
    nx = ny = nz = int(n)
    grid_shape = (2 * nx, 2 * ny, nz)
    n1, n2, n0 = grid_shape
    n_prim = n1 * n2 * n0
    n_bytes = (n_prim + 3) // 4
    Lx = Ly = Lz = nx * a_ref_A
    r_core_A = 5.0 * core_diameter_nm
    t_shell_A = 10.0 * shell_thickness_nm
    r_neck_A = 5.0 * neck_diameter_nm

    (ax, ay, az), (cx, cy, cz) = _axis_coord_luts_A((nx, ny, nz), a_ref_A, lattice)
    wrap_c = lambda arr, L: (arr - 0.5 * L) - np.round((arr - 0.5 * L) / L) * L
    ax_c, ay_c, az_c = wrap_c(ax, Lx), wrap_c(ay, Ly), wrap_c(az, Lz)
    cx_c, cy_c, cz_c = wrap_c(cx, Lx), wrap_c(cy, Ly), wrap_c(cz, Lz)

    mod_z = 2 * nz
    base_uz = np.mod(
        (2 * np.arange(n0, dtype=np.int32))[None, :] - np.arange(n2, dtype=np.int32)[:, None],
        mod_z,
    )
    chunk_p1 = _choose_chunk_p1(n1, n2, n0)
    anion_codes = np.empty(n_bytes, dtype=np.uint8)
    cation_codes = np.empty(n_bytes, dtype=np.uint8)
    tol = 1e-6
    byte_cur = 0

    def _sdf(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
        d_dot = np.sqrt(dx * dx + dy * dy + dz * dz) - r_core_A
        if r_neck_A > 0.0:
            dnx = np.sqrt(dy * dy + dz * dz) - r_neck_A
            dny = np.sqrt(dx * dx + dz * dz) - r_neck_A
            dnz = np.sqrt(dx * dx + dy * dy) - r_neck_A
            return np.minimum(d_dot, np.minimum(dnx, np.minimum(dny, dnz)))
        return d_dot

    for p1_s in range(0, n1, chunk_p1):
        p1_e = min(n1, p1_s + chunk_p1)
        p1_vec = np.arange(p1_s, p1_e, dtype=np.int32)[:, None, None]
        uz_idx = np.mod(base_uz[None, :, :] - p1_vec, mod_z)
        da = _sdf(ax_c[p1_s:p1_e, None, None], ay_c[None, :, None], az_c[uz_idx])
        dc = _sdf(cx_c[p1_s:p1_e, None, None], cy_c[None, :, None], cz_c[uz_idx])
        if vacuum_pores:
            an_sl = np.zeros(da.shape, dtype=np.uint8)
            cat_sl = np.zeros(dc.shape, dtype=np.uint8)
            an_sl[da <= tol] = SITE_CORE
            cat_sl[dc <= tol] = SITE_CORE
            if t_shell_A > 0.0:
                an_sl[(da > tol) & (da <= t_shell_A + tol)] = SITE_SHELL
                cat_sl[(dc > tol) & (dc <= t_shell_A + tol)] = SITE_SHELL
        else:
            an_sl = np.where(da <= tol, np.uint8(SITE_CORE), np.uint8(SITE_SHELL))
            cat_sl = np.where(dc <= tol, np.uint8(SITE_CORE), np.uint8(SITE_SHELL))
        p_an = pack_2bit(an_sl)
        p_cat = pack_2bit(cat_sl)
        anion_codes[byte_cur : byte_cur + len(p_an)] = p_an
        cation_codes[byte_cur : byte_cur + len(p_cat)] = p_cat
        byte_cur += len(p_an)

    if vacuum_pores:
        anion_codes, cation_codes = _finalize_2bit_masks(
            anion_codes,
            cation_codes,
            grid_shape,
            lattice,
            min_coordination=1,
            mark_surface_sites=True,
        )
    return anion_codes, cation_codes


def run_isolated_n64_peak_rss_benchmark() -> dict[str, float | int | bool]:
    """Run n=64 mask generation in an isolated child process vs a controlled warmup baseline.

    Measures kernel-tracked high-water-mark RSS (``VmHWM`` / ``ru_maxrss``) so any
    transient C/NumPy page allocations released before ``build_qdsl_mask`` returns
    are still captured accurately.
    """
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    probe_code = """
import gc, json, resource, sys, time, tracemalloc
from kane3d.gpu_tb.qd_geometries import build_qdsl_mask

def read_vm_mib():
    hwm = rss = None
    try:
        with open('/proc/self/status', 'r', encoding='ascii') as fh:
            for line in fh:
                if line.startswith('VmHWM:'):
                    hwm = float(line.split()[1]) / 1024.0
                elif line.startswith('VmRSS:'):
                    rss = float(line.split()[1]) / 1024.0
    except OSError:
        pass
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    return (hwm if hwm is not None else ru), (rss if rss is not None else ru)

mode = sys.argv[1]
_ = build_qdsl_mask(geometry='sc_necked', n=4, core_diameter_nm=2.2, neck_diameter_nm=1.0)
gc.collect()
hwm0, rss0 = read_vm_mib()
if mode == 'baseline':
    print(json.dumps({'hwm_mib': hwm0, 'rss_mib': rss0}))
    sys.exit(0)

tracemalloc.start()
t0 = time.perf_counter()
res = build_qdsl_mask(
    geometry='sc_necked',
    n=64,
    core_diameter_nm=41.2,
    shell_thickness_nm=0.0,
    neck_diameter_nm=16.0,
    neck_mode='epitaxial_contact',
    vacuum_pores=True,
    lattice='zincblende',
)
elapsed_s = time.perf_counter() - t0
_, peak_traced_b = tracemalloc.get_traced_memory()
tracemalloc.stop()
hwm1, rss1 = read_vm_mib()
print(json.dumps({
    'elapsed_s': elapsed_s,
    'hwm_before_mib': hwm0,
    'hwm_after_mib': hwm1,
    'rss_before_mib': rss0,
    'rss_after_mib': rss1,
    'peak_traced_mib': peak_traced_b / (1024.0 * 1024.0),
    'n_atoms': int(res.n_atoms),
    'n_active_atoms': int(res.n_active_atoms),
    'mask_nbytes': int(res.mask_nbytes),
    'meniscus_active': bool(res.metadata['meniscus_active']),
    'exposed_rod_length_nm': float(res.metadata['exposed_rod_length_nm']),
}))
"""
    base_out = subprocess.check_output([sys.executable, "-c", probe_code, "baseline"], env=env, text=True)
    run_out = subprocess.check_output([sys.executable, "-c", probe_code, "n64"], env=env, text=True)
    base = json.loads(base_out.strip().splitlines()[-1])
    run = json.loads(run_out.strip().splitlines()[-1])
    peak_hwm_delta_mib = max(
        0.0,
        float(run["hwm_after_mib"]) - float(run["hwm_before_mib"]),
        float(run["hwm_after_mib"]) - float(base["hwm_mib"]),
    )
    run["baseline_proc_hwm_mib"] = float(base["hwm_mib"])
    run["peak_rss_increase_mib"] = peak_hwm_delta_mib
    return run


class TestSimulationSpecSchemaWiring(unittest.TestCase):
    def test_defaults_and_orthogonality_of_backend_and_compute_device(self) -> None:
        spec = SimulationSpec()
        self.assertEqual(spec.geometry.neck_mode, "epitaxial_contact")
        self.assertEqual(spec.solver.compute_device, "auto")
        self.assertEqual(spec.solver.backend, "kane8_pw")

        for mode in VALID_NECK_MODES:
            gs = GeometrySpec(neck_mode=mode)
            self.assertEqual(gs.neck_mode, mode)

        for dev in ("auto", "cpu", "cuda:0", "cuda:1", "cuda:12"):
            for backend in VALID_SOLVER_BACKENDS:
                ss = SolverSpec(backend=backend, compute_device=dev)
                self.assertEqual(ss.backend, backend)
                self.assertEqual(ss.compute_device, dev)

        with self.assertRaises(ValueError):
            SolverSpec(backend="cuda:0")
        for bad_dev in ("", "mps", "cuda", "cuda:", "cuda:-1", "cuda:01", "cuda:abc"):
            with self.assertRaises(ValueError):
                SolverSpec(compute_device=bad_dev)
        for bad_mode in ("", "catenoid", "cylinder", 123):  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                GeometrySpec(neck_mode=bad_mode)  # type: ignore[arg-type]

    def test_from_dict_ignores_studio_extension_and_round_trips_yaml_json(self) -> None:
        raw_doc = {
            "name": "studio_exported_qdsl",
            "material_preset": "hgte_cdte_novik_2005",
            "geometry": {
                "morphology": "triple_neck",
                "a_nm": 12.0,
                "xbar": 0.30,
                "w_inter_nm": 0.4,
                "lam": 1.0,
                "eta": 0.65,
                "grid_n": 24,
                "neck_mode": "meniscus_threshold",
            },
            "solver": {
                "backend": "kane8_pw_mffft",
                "compute_device": "cuda:0",
                "pw_cutoff_M": 5,
                "e_window_eV": [-0.30, 0.40],
            },
            "points_per_segment": 4,
            "compute_optics": True,
            "studio_extension": {
                "schema_version": "2.2.1",
                "active_source": "parametric",
                "tier": "gpu_workstation",
                "active_atoms_tiled": 3328,
            },
            "extra_top_level_metadata": {"author": "studio"},
        }
        spec = SimulationSpec.from_dict(raw_doc)
        self.assertEqual(spec.name, "studio_exported_qdsl")
        self.assertEqual(spec.geometry.neck_mode, "meniscus_threshold")
        self.assertEqual(spec.solver.backend, "kane8_pw_mffft")
        self.assertEqual(spec.solver.compute_device, "cuda:0")
        self.assertEqual(spec.solver.e_window_eV, (-0.30, 0.40))

        self.assertEqual(SimulationSpec.from_dict(spec.to_dict()), spec)
        self.assertEqual(SimulationSpec.from_dict(json.loads(spec.to_json())), spec)

        with tempfile.TemporaryDirectory() as td:
            yaml_path = Path(td) / "studio_spec.yaml"
            json_path = Path(td) / "studio_spec.json"
            yaml_path.write_text(yaml.safe_dump(raw_doc, sort_keys=False), encoding="utf-8")
            json_path.write_text(json.dumps(raw_doc, indent=2), encoding="utf-8")

            from_yaml = SimulationSpec.from_file(yaml_path)
            from_json = SimulationSpec.from_file(json_path)
            self.assertEqual(from_yaml.geometry.neck_mode, "meniscus_threshold")
            self.assertEqual(from_yaml.solver.compute_device, "cuda:0")
            self.assertEqual(from_json, from_yaml)


class TestMaskAndCompositionFieldWiring(unittest.TestCase):
    def test_build_qdsl_mask_default_rod_free_vs_legacy_cylinder_bit_exact(self) -> None:
        m_default = build_qdsl_mask(n=6, core_diameter_nm=2.6, neck_diameter_nm=1.2)
        m_legacy = build_qdsl_mask(
            n=6,
            core_diameter_nm=2.6,
            neck_diameter_nm=1.2,
            neck_mode="legacy_cylinder",
        )
        ref_an, ref_cat = _reference_v21_sc_necked_mask(
            n=6,
            core_diameter_nm=2.6,
            neck_diameter_nm=1.2,
        )

        self.assertTrue(np.array_equal(m_legacy.anion_codes, ref_an))
        self.assertTrue(np.array_equal(m_legacy.cation_codes, ref_cat))
        self.assertEqual(m_legacy.metadata["neck_mode"], "legacy_cylinder")
        self.assertGreater(m_legacy.metadata["exposed_rod_length_nm"], 1.5)

        self.assertEqual(m_default.metadata["neck_mode"], "epitaxial_contact")
        self.assertEqual(m_default.metadata["exposed_rod_length_nm"], 0.0)
        self.assertFalse(m_default.metadata["neck_bridged"])
        self.assertLess(m_default.n_active_atoms, m_legacy.n_active_atoms)
        self.assertFalse(np.array_equal(m_default.anion_codes, m_legacy.anion_codes))

        # Verify zero occupied sites outside r_dot in unbridged vacuum_pores=True mode
        pos_def = atom_positions_A(m_default.repeat, m_default.a_ref_A, m_default.lattice)
        L = m_default.repeat[0] * m_default.a_ref_A
        d = (pos_def - 0.5 * L) - np.round((pos_def - 0.5 * L) / L) * L
        r_dist = np.linalg.norm(d, axis=-1)
        act_def = m_default.region_mask("active")
        self.assertEqual(int(np.count_nonzero(act_def & (r_dist > 13.0 + 1e-4))), 0)

        # Negative neck-diameter regression with vacuum_pores=False -> strictly 0 neck sites
        m_zero_neck = build_qdsl_mask(
            n=4, core_diameter_nm=1.8, neck_diameter_nm=0.0, vacuum_pores=False
        )
        self.assertEqual(int(np.count_nonzero(m_zero_neck.region_mask("neck"))), 0)

        # Auto-quantized n=None puts 2.6 nm dots into bridged epitaxial contact with 0.0 nm rod
        m_auto = build_qdsl_mask(n=None, core_diameter_nm=2.6, neck_diameter_nm=1.2)
        self.assertEqual(m_auto.repeat, (4, 4, 4))
        self.assertEqual(m_auto.metadata["exposed_rod_length_nm"], 0.0)
        self.assertTrue(m_auto.metadata["neck_bridged"])
        self.assertGreater(int(np.count_nonzero(m_auto.region_mask("neck"))), 0)
        self.assertGreater(int(np.count_nonzero(m_auto.region_mask("bridged_neck"))), 0)

        # Unbridged excessive-gap 3D QDSL with vacuum_pores=False:
        # bridged_neck is strictly empty, and region_mask('neck') never leaks into matrix sites outside r_dot!
        m_mat_unbridged = build_qdsl_mask(
            geometry="sc_necked",
            n=6,
            core_diameter_nm=2.2,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.0,
            vacuum_pores=False,
        )
        self.assertFalse(m_mat_unbridged.metadata["neck_bridged"])
        self.assertEqual(int(np.count_nonzero(m_mat_unbridged.region_mask("bridged_neck"))), 0)
        pos_mat = atom_positions_A(m_mat_unbridged.repeat, m_mat_unbridged.a_ref_A, m_mat_unbridged.lattice)
        L_mat = m_mat_unbridged.repeat[0] * m_mat_unbridged.a_ref_A
        d_mat = (pos_mat - 0.5 * L_mat) - np.round((pos_mat - 0.5 * L_mat) / L_mat) * L_mat
        r_mat = np.linalg.norm(d_mat, axis=-1)
        neck_mat = m_mat_unbridged.region_mask("neck")
        self.assertEqual(int(np.count_nonzero(neck_mat & (r_mat > 11.0 + 1e-4))), 0)

        # Bit-for-bit legacy_cylinder equivalence across 200_cage and 110_edge against canonical v2.1.0 formulas
        SQRT2 = np.sqrt(2.0)
        for geom_name in ("200_cage", "110_edge"):
            m_g_leg = build_qdsl_mask(
                geometry=geom_name,
                n=5,
                core_diameter_nm=2.1,
                shell_thickness_nm=0.25,
                neck_diameter_nm=0.9,
                neck_mode="legacy_cylinder",
            )
            pos_g = atom_positions_A(m_g_leg.repeat, m_g_leg.a_ref_A, m_g_leg.lattice)
            Lg = m_g_leg.repeat[0] * m_g_leg.a_ref_A
            dg = (pos_g - 0.5 * Lg) - np.round((pos_g - 0.5 * Lg) / Lg) * Lg
            gx, gy, gz = dg[..., 0], dg[..., 1], dg[..., 2]
            rc_A, ts_A, rn_A = 10.5, 2.5, 4.5
            if geom_name == "200_cage":
                ddot = np.maximum(np.maximum(np.abs(gx), np.abs(gy)), np.abs(gz)) - rc_A
                dnx = np.maximum(np.abs(gy), np.abs(gz)) - rn_A
                dny = np.maximum(np.abs(gx), np.abs(gz)) - rn_A
                dnz = np.maximum(np.abs(gx), np.abs(gy)) - rn_A
                dsdf = np.minimum(ddot, np.minimum(dnx, np.minimum(dny, dnz)))
            else:
                ax_, ay_, az_ = np.abs(gx), np.abs(gy), np.abs(gz)
                ddot = np.maximum(np.maximum(ax_ + ay_, ay_ + az_), az_ + ax_) / SQRT2 - rc_A
                dn = np.minimum.reduce([
                    np.sqrt(0.5 * (gx - gy) ** 2 + gz * gz) - rn_A,
                    np.sqrt(0.5 * (gx + gy) ** 2 + gz * gz) - rn_A,
                    np.sqrt(0.5 * (gy - gz) ** 2 + gx * gx) - rn_A,
                    np.sqrt(0.5 * (gy + gz) ** 2 + gx * gx) - rn_A,
                    np.sqrt(0.5 * (gz - gx) ** 2 + gy * gy) - rn_A,
                    np.sqrt(0.5 * (gz + gx) ** 2 + gy * gy) - rn_A,
                ])
                dsdf = np.minimum(ddot, dn)
            tol = 1e-6
            an_raw = np.zeros(dsdf.shape[:-1], dtype=np.uint8)
            cat_raw = np.zeros(dsdf.shape[:-1], dtype=np.uint8)
            an_raw[dsdf[..., 0] <= tol] = SITE_CORE
            cat_raw[dsdf[..., 1] <= tol] = SITE_CORE
            an_raw[(dsdf[..., 0] > tol) & (dsdf[..., 0] <= ts_A + tol)] = SITE_SHELL
            cat_raw[(dsdf[..., 1] > tol) & (dsdf[..., 1] <= ts_A + tol)] = SITE_SHELL
            ref_g_an, ref_g_cat = _finalize_2bit_masks(
                pack_2bit(an_raw),
                pack_2bit(cat_raw),
                m_g_leg.grid_shape,
                m_g_leg.lattice,
                min_coordination=1,
                mark_surface_sites=True,
            )
            self.assertTrue(np.array_equal(m_g_leg.anion_codes, ref_g_an))
            self.assertTrue(np.array_equal(m_g_leg.cation_codes, ref_g_cat))

        # Exact bit-for-bit regression against legacy reference commit when full pre-release git history is present
        # (gracefully skipped in clean v1.0.0 repositories or exported release tarballs)
        repo_root = Path(__file__).resolve().parents[1]
        has_legacy_blob = (
            (repo_root / ".git").exists()
            and subprocess.run(
                ["git", "-C", str(repo_root), "cat-file", "-e", "ecd4280:src/kane3d/gpu_tb/qd_geometries.py"],
                capture_output=True,
                check=False,
            ).returncode
            == 0
        )
        if has_legacy_blob:
            v21_src = subprocess.check_output(
                ["git", "-C", str(repo_root), "show", "ecd4280:src/kane3d/gpu_tb/qd_geometries.py"],
                text=True,
            )
            mod_name = "_kane3d_v21_ref_qd_geometries"
            v21_mod = types.ModuleType(mod_name)
            sys.modules[mod_name] = v21_mod
            try:
                exec(compile(v21_src, "ecd4280_qd_geometries.py", "exec"), v21_mod.__dict__)
                v21_build_qdsl: Any = getattr(v21_mod, "build_qdsl_mask")
                v21_build_2d: Any = getattr(v21_mod, "build_2d_qdsl_mask")
                for g3 in ("sc_necked", "200_cage", "110_edge"):
                    cur_3d = build_qdsl_mask(
                        geometry=g3,
                        n=4,
                        core_diameter_nm=1.9,
                        shell_thickness_nm=0.2,
                        neck_diameter_nm=0.85,
                        neck_mode="legacy_cylinder",
                    )
                    old_3d = v21_build_qdsl(
                        geometry=g3,
                        n=4,
                        core_diameter_nm=1.9,
                        shell_thickness_nm=0.2,
                        neck_diameter_nm=0.85,
                    )
                    self.assertTrue(np.array_equal(cur_3d.anion_codes, old_3d.anion_codes), g3)
                    self.assertTrue(np.array_equal(cur_3d.cation_codes, old_3d.cation_codes), g3)

                cur_sq = build_2d_qdsl_mask(
                    geometry="square_2d",
                    n=(4, 4, 4),
                    core_diameter_nm=1.35,
                    shell_thickness_nm=0.15,
                    neck_diameter_nm=0.65,
                    neck_mode="legacy_cylinder",
                )
                old_sq = v21_build_2d(
                    geometry="square_2d",
                    n=(4, 4, 4),
                    core_diameter_nm=1.35,
                    shell_thickness_nm=0.15,
                    neck_diameter_nm=0.65,
                )
                self.assertTrue(np.array_equal(cur_sq.anion_codes, old_sq.anion_codes))
                self.assertTrue(np.array_equal(cur_sq.cation_codes, old_sq.cation_codes))

                for hc_c in ("orthorhombic_4dot", "rectangular_2dot"):
                    cur_hc = build_2d_qdsl_mask(
                        geometry="honeycomb_2d",
                        honeycomb_cell=hc_c,
                        n=(8, 8, 4),
                        core_diameter_nm=1.25,
                        shell_thickness_nm=0.15,
                        neck_diameter_nm=0.60,
                        buckling_nm=0.10,
                        neck_mode="legacy_cylinder",
                    )
                    old_hc = v21_build_2d(
                        geometry="honeycomb_2d",
                        honeycomb_cell=hc_c,
                        n=(8, 8, 4),
                        core_diameter_nm=1.25,
                        shell_thickness_nm=0.15,
                        neck_diameter_nm=0.60,
                        buckling_nm=0.10,
                    )
                    self.assertTrue(np.array_equal(cur_hc.anion_codes, old_hc.anion_codes), hc_c)
                    self.assertTrue(np.array_equal(cur_hc.cation_codes, old_hc.cation_codes), hc_c)
            finally:
                sys.modules.pop(mod_name, None)

    def test_anisotropic_3d_repeat_rejected_in_epitaxial_modes_preserved_in_legacy(self) -> None:
        for mode in ("epitaxial_contact", "meniscus_threshold"):
            for geom in ("sc_necked", "200_cage", "110_edge"):
                with self.assertRaises(ValueError):
                    build_qdsl_mask(
                        geometry=geom,
                        n=(8, 4, 4),
                        core_diameter_nm=2.2,
                        neck_diameter_nm=1.0,
                        neck_mode=mode,
                    )
        m_leg_aniso = build_qdsl_mask(
            geometry="sc_necked",
            n=(8, 4, 4),
            core_diameter_nm=2.2,
            neck_diameter_nm=1.0,
            neck_mode="legacy_cylinder",
        )
        self.assertEqual(m_leg_aniso.repeat, (8, 4, 4))
        self.assertGreater(m_leg_aniso.n_active_atoms, 0)

    def test_2d_qdsl_bridged_vs_excessive_gap_occupied_sites(self) -> None:
        from kane3d.gpu_tb.qd_geometries_necked import (
            evaluate_epitaxial_bond_sdf_nm,
            resolve_epitaxial_qdsl_geometry,
        )

        # Sub-monolayer gap square_2d (n=(4,4,4), D=2.2 nm, P=2.5846 nm -> gap=0.3846 nm <= a0) bridges
        # and matches PR 2 evaluate_epitaxial_bond_sdf_nm directly (including core + shell outer-waist semantics!)
        m_sq_ok = build_qdsl_mask(
            geometry="square_2d",
            n=(4, 4, 4),
            core_diameter_nm=1.7,
            shell_thickness_nm=0.25,
            neck_diameter_nm=1.0,
            dot_shape="sphere",
            neck_mode="epitaxial_contact",
            mark_surface_sites=False,
            min_coordination=0,
        )
        self.assertTrue(m_sq_ok.metadata["neck_bridged"])
        self.assertTrue(m_sq_ok.metadata["meniscus_active"])
        self.assertEqual(m_sq_ok.metadata["exposed_rod_length_nm"], 0.0)
        self.assertAlmostEqual(
            m_sq_ok.metadata["epitaxial_diagnostics"].r_neck_eff_nm, 0.5, places=12
        )
        self.assertGreater(int(np.count_nonzero(m_sq_ok.region_mask("neck"))), 0)

        diag_pr2 = resolve_epitaxial_qdsl_geometry(
            topology="square_2d",
            core_diameter_nm=1.7,
            shell_thickness_nm=0.25,
            neck_diameter_nm=1.0,
            a0_A=m_sq_ok.a_ref_A,
            n_uc=4,
            neck_mode="epitaxial_contact",
        )
        pos_sq_ok = atom_positions_A(m_sq_ok.repeat, m_sq_ok.a_ref_A, m_sq_ok.lattice)
        Lx_ok, Ly_ok, Lz_ok = m_sq_ok.metadata["box_A"]
        dx_nm = 0.1 * ((pos_sq_ok[..., 0] - 0.5 * Lx_ok) - np.round((pos_sq_ok[..., 0] - 0.5 * Lx_ok) / Lx_ok) * Lx_ok)
        dy_nm = 0.1 * ((pos_sq_ok[..., 1] - 0.5 * Ly_ok) - np.round((pos_sq_ok[..., 1] - 0.5 * Ly_ok) / Ly_ok) * Ly_ok)
        dz_nm = 0.1 * (pos_sq_ok[..., 2] - 0.5 * Lz_ok)
        sdf_core_pr2 = evaluate_epitaxial_bond_sdf_nm(dx_nm, dy_nm, dz_nm, r_dot_nm=0.85, diag=diag_pr2)
        sdf_out_pr2 = evaluate_epitaxial_bond_sdf_nm(dx_nm, dy_nm, dz_nm, r_dot_nm=1.10, diag=diag_pr2)
        self.assertTrue(np.array_equal(m_sq_ok.region_mask("core"), sdf_core_pr2 <= 1e-7))
        self.assertTrue(np.array_equal(m_sq_ok.region_mask("active"), sdf_out_pr2 <= 1e-7))

        # Excessive physical gap square_2d (n=(8,8,4), D=1.6 nm, P=5.169 nm -> gap=3.569 nm >> a0):
        # MUST NOT construct a meniscus or cylinder in epitaxial_contact OR meniscus_threshold!
        for mode in ("epitaxial_contact", "meniscus_threshold"):
            m_sq_gap = build_qdsl_mask(
                geometry="square_2d",
                n=(8, 8, 4),
                core_diameter_nm=1.6,
                neck_diameter_nm=0.75,
                dot_shape="sphere",
                neck_mode=mode,
            )
            self.assertFalse(m_sq_gap.metadata["neck_bridged"])
            self.assertFalse(m_sq_gap.metadata["meniscus_active"])
            self.assertEqual(m_sq_gap.metadata["exposed_rod_length_nm"], 0.0)
            self.assertEqual(int(np.count_nonzero(m_sq_gap.region_mask("neck"))), 0)
            # Inspect actual occupied sites: zero active atoms outside the central dot radius (8.0 A)
            pos_sq = atom_positions_A(m_sq_gap.repeat, m_sq_gap.a_ref_A, m_sq_gap.lattice)
            dc0 = np.asarray(m_sq_gap.metadata["dot_centers_A"][0], dtype=np.float64)
            Lx, Ly, _ = m_sq_gap.metadata["box_A"]
            dx = (pos_sq[..., 0] - dc0[0]) - np.round((pos_sq[..., 0] - dc0[0]) / Lx) * Lx
            dy = (pos_sq[..., 1] - dc0[1]) - np.round((pos_sq[..., 1] - dc0[1]) / Ly) * Ly
            dz = pos_sq[..., 2] - dc0[2]
            dist_from_dot_A = np.sqrt(dx * dx + dy * dy + dz * dz)
            act_sq = m_sq_gap.region_mask("active")
            self.assertEqual(int(np.count_nonzero(act_sq & (dist_from_dot_A > 8.05))), 0)

        # Excessive physical gap honeycomb_2d (n=(12,16,4), D=1.3 nm -> bond len > 3.8 nm, gap > 2.5 nm >> a0)
        for mode in ("epitaxial_contact", "meniscus_threshold"):
            m_hc_gap = build_2d_qdsl_mask(
                geometry="honeycomb_2d",
                honeycomb_cell="orthorhombic_4dot",
                n=(12, 16, 4),
                core_diameter_nm=1.3,
                neck_diameter_nm=0.65,
                dot_shape="sphere",
                neck_mode=mode,
            )
            self.assertFalse(m_hc_gap.metadata["neck_bridged"])
            self.assertFalse(m_hc_gap.metadata["meniscus_active"])
            self.assertEqual(m_hc_gap.metadata["exposed_rod_length_nm"], 0.0)
            self.assertEqual(int(np.count_nonzero(m_hc_gap.region_mask("neck"))), 0)
            pos_hc = atom_positions_A(m_hc_gap.repeat, m_hc_gap.a_ref_A, m_hc_gap.lattice)
            Lx_h, Ly_h, _ = m_hc_gap.metadata["box_A"]
            min_dist_A = np.full(pos_hc.shape[:-1], np.inf, dtype=np.float64)
            for dc in m_hc_gap.metadata["dot_centers_A"]:
                dx = (pos_hc[..., 0] - dc[0]) - np.round((pos_hc[..., 0] - dc[0]) / Lx_h) * Lx_h
                dy = (pos_hc[..., 1] - dc[1]) - np.round((pos_hc[..., 1] - dc[1]) / Ly_h) * Ly_h
                dz = pos_hc[..., 2] - dc[2]
                min_dist_A = np.minimum(min_dist_A, np.sqrt(dx * dx + dy * dy + dz * dz))
            act_hc = m_hc_gap.region_mask("active")
            self.assertEqual(int(np.count_nonzero(act_hc & (min_dist_A > 6.55))), 0)

        # Legacy cylinder on the same excessive-gap square_2d still bridges & reports positive rod length
        m_sq_leg = build_2d_qdsl_mask(
            geometry="square_2d",
            n=(8, 8, 4),
            core_diameter_nm=1.6,
            neck_diameter_nm=0.75,
            dot_shape="sphere",
            neck_mode="legacy_cylinder",
        )
        self.assertTrue(m_sq_leg.metadata["neck_bridged"])
        self.assertGreater(m_sq_leg.metadata["exposed_rod_length_nm"], 3.0)
        self.assertGreater(m_sq_leg.n_active_atoms, m_sq_gap.n_active_atoms)

        # Multi-dot 2x2 square_2d slab (n=8, n_dots_xy=(2,2), D=2.4 nm, a0=6.4615 A):
        # physical bond pitch is 4*a0 = 2.58460 nm (surface gap 0.18460 nm <= a0) while Lz = 8*a0 = 5.16920 nm;
        # segment resolution MUST preserve exact physical pitch 2.58460 nm and bridge!
        m_sq_2x2 = build_2d_qdsl_mask(
            geometry="square_2d",
            n=8,
            n_dots_xy=(2, 2),
            core_diameter_nm=2.4,
            neck_diameter_nm=1.0,
            dot_shape="sphere",
            a_ref_A=6.4615,
            neck_mode="epitaxial_contact",
        )
        self.assertTrue(m_sq_2x2.metadata["neck_bridged"])
        self.assertTrue(m_sq_2x2.metadata["meniscus_active"])
        self.assertEqual(m_sq_2x2.metadata["exposed_rod_length_nm"], 0.0)
        self.assertAlmostEqual(
            m_sq_2x2.metadata["epitaxial_diagnostics"].d_nn_nm, 4.0 * 0.64615, places=12
        )
        self.assertAlmostEqual(
            m_sq_2x2.metadata["epitaxial_diagnostics"].r_dot_eff_nm, 1.2, places=12
        )
        self.assertAlmostEqual(
            m_sq_2x2.metadata["epitaxial_diagnostics"].r_neck_eff_nm, 0.5, places=12
        )
        self.assertTrue(m_sq_2x2.metadata["z_clearance_ok"])
        self.assertEqual(m_sq_2x2.metadata["epitaxial_diagnostics"].warnings, ())
        self.assertGreater(int(np.count_nonzero(m_sq_2x2.region_mask("neck"))), 0)

        # Auto-sized square_2d (n=None, D=2.0 nm, vacuum_z_nm=1.0, a0=6.4615 A) must preserve
        # requested out-of-plane z vacuum (Lz - D >= 1.0 nm) AND epitaxial bridging simultaneously!
        m_sq_auto = build_2d_qdsl_mask(
            geometry="square_2d",
            n=None,
            core_diameter_nm=2.0,
            neck_diameter_nm=0.9,
            vacuum_z_nm=1.0,
            dot_shape="sphere",
            a_ref_A=6.4615,
            neck_mode="epitaxial_contact",
        )
        self.assertTrue(m_sq_auto.metadata["neck_bridged"])
        self.assertEqual(m_sq_auto.metadata["exposed_rod_length_nm"], 0.0)
        Lz_auto_nm = 0.1 * m_sq_auto.metadata["box_A"][2]
        self.assertGreaterEqual(Lz_auto_nm - 2.0, 1.0 - 1e-12)
        self.assertTrue(m_sq_auto.metadata["has_z_vacuum_slab"])

        # Incompatible explicit n_dots_xy=(1,1) with vacuum_z_nm=1.0 at n_ep=4 raises ValueError
        with self.assertRaises(ValueError):
            build_2d_qdsl_mask(
                geometry="square_2d",
                n=None,
                n_dots_xy=(1, 1),
                core_diameter_nm=2.0,
                neck_diameter_nm=0.9,
                vacuum_z_nm=1.0,
                a_ref_A=6.4615,
                neck_mode="epitaxial_contact",
            )

        # Thin explicit z-slab lacking z-vacuum isolation raises ValueError in epitaxial modes
        # while legacy_cylinder preserves historical behavior separately
        for mode_thin in ("epitaxial_contact", "meniscus_threshold"):
            with self.assertRaises(ValueError):
                build_2d_qdsl_mask(
                    geometry="square_2d",
                    n=(8, 8, 2),
                    n_dots_xy=(2, 2),
                    core_diameter_nm=2.4,
                    neck_diameter_nm=1.0,
                    dot_shape="sphere",
                    a_ref_A=6.4615,
                    neck_mode=mode_thin,
                )
        m_sq_thin_leg = build_2d_qdsl_mask(
            geometry="square_2d",
            n=(8, 8, 2),
            n_dots_xy=(2, 2),
            core_diameter_nm=2.4,
            neck_diameter_nm=1.0,
            dot_shape="sphere",
            a_ref_A=6.4615,
            neck_mode="legacy_cylinder",
        )
        self.assertFalse(m_sq_thin_leg.metadata["has_z_vacuum_slab"])

    def test_generate_composition_field_neck_mode_and_110_edge_wiring(self) -> None:
        for morph in ("sc_necked", "square_2d", "honeycomb_2d", "110_edge", "triple_neck"):
            self.assertIn(morph, SUPPORTED_MORPHOLOGIES)

        # triple_neck epitaxial vs legacy_cylinder
        spec_epi = GeometrySpec(
            morphology="triple_neck",
            a_nm=4.0,
            xbar=0.45,
            eta=0.65,
            w_inter_nm=0.0,
            grid_n=24,
            neck_mode="epitaxial_contact",
        )
        spec_leg = GeometrySpec(
            morphology="triple_neck",
            a_nm=4.0,
            xbar=0.45,
            eta=0.65,
            w_inter_nm=0.0,
            grid_n=24,
            neck_mode="legacy_cylinder",
        )
        cf_epi = generate_composition_field(spec_epi)
        cf_leg = generate_composition_field(spec_leg)
        cf_override = generate_composition_field(spec_epi, neck_mode="legacy_cylinder")

        self.assertEqual(cf_epi.diagnostics["neck_mode"], "epitaxial_contact")
        self.assertEqual(cf_epi.diagnostics["exposed_rod_length_nm"], 0.0)
        self.assertLess(cf_epi.diagnostics["mean_error"], 1e-10)
        self.assertTrue(np.allclose(cf_leg.field_x, cf_override.field_x, atol=1e-14))
        self.assertFalse(np.allclose(cf_epi.field_x, cf_leg.field_x))

        # 110_edge continuum routing: epitaxial_contact & meniscus_threshold route through PR2,
        # differing from legacy_cylinder while preserving legacy_cylinder bit-exactness.
        spec_110_epi = GeometrySpec(
            morphology="110_edge",
            a_nm=5.5,
            qd_radius_nm=1.75,
            eta=0.55,
            w_inter_nm=0.0,
            grid_n=24,
            neck_mode="epitaxial_contact",
        )
        spec_110_leg = GeometrySpec(
            morphology="110_edge",
            a_nm=5.5,
            xbar=0.30,
            eta=0.55,
            w_inter_nm=0.0,
            grid_n=24,
            neck_mode="legacy_cylinder",
        )
        cf_110_epi = generate_composition_field(spec_110_epi)
        cf_110_xbar_epi = generate_composition_field(
            GeometrySpec(
                morphology="110_edge",
                a_nm=5.5,
                xbar=0.30,
                eta=0.55,
                w_inter_nm=0.0,
                grid_n=24,
                neck_mode="epitaxial_contact",
            )
        )
        cf_110_leg = generate_composition_field(spec_110_leg)
        self.assertEqual(cf_110_epi.diagnostics["exposed_rod_length_nm"], 0.0)
        self.assertTrue(cf_110_epi.diagnostics["neck_bridged"])
        self.assertEqual(cf_110_xbar_epi.diagnostics["exposed_rod_length_nm"], 0.0)
        self.assertTrue(cf_110_xbar_epi.diagnostics["neck_bridged"])
        self.assertTrue(cf_110_xbar_epi.diagnostics["meniscus_active"])
        self.assertLess(cf_110_xbar_epi.diagnostics["mean_error"], 1e-10)
        self.assertNotIn("neck_bridged", cf_110_leg.diagnostics)
        self.assertFalse(np.allclose(cf_110_xbar_epi.field_x, cf_110_leg.field_x))

        # Verify actual periodic core connectivity on xbar-matched 110_edge (bridged vs unbridged)
        # and explicit rejection of incompatible targets inside the meniscus-nucleation jump.
        from kane3d.geometry.fields import _periodic_network_is_connected

        self.assertTrue(_periodic_network_is_connected(cf_110_xbar_epi.field_x, "110_edge"))
        cf_110_unbridged = generate_composition_field(
            GeometrySpec(
                morphology="110_edge",
                a_nm=5.5,
                xbar=0.60,
                eta=0.55,
                w_inter_nm=0.0,
                lam=1.0,
                grid_n=24,
                neck_mode="epitaxial_contact",
            )
        )
        self.assertLess(cf_110_unbridged.diagnostics["mean_error"], 1e-10)
        self.assertFalse(cf_110_unbridged.diagnostics["neck_bridged"])
        self.assertFalse(cf_110_unbridged.diagnostics["meniscus_active"])
        self.assertFalse(_periodic_network_is_connected(cf_110_unbridged.field_x, "110_edge"))
        with self.assertRaises(ValueError):
            generate_composition_field(
                GeometrySpec(
                    morphology="110_edge",
                    a_nm=5.5,
                    xbar=0.40,
                    eta=0.55,
                    w_inter_nm=0.0,
                    lam=1.0,
                    grid_n=24,
                    neck_mode="epitaxial_contact",
                )
            )

        # Contrast-scaled (lam < 1.0) final-field connectivity diagnostics and unreachable
        # high-xbar / sub-voxel composition target rejection (B3 & B4 regressions):
        cf_low_lam = generate_composition_field(
            GeometrySpec(
                morphology="honeycomb_2d",
                a_nm=5.0,
                grid_n=24,
                xbar=0.73,
                eta=0.55,
                lam=0.1,
                w_inter_nm=0.0,
                neck_mode="epitaxial_contact",
            )
        )
        self.assertGreater(float(cf_low_lam.field_x.min()), 0.5)
        self.assertFalse(_periodic_network_is_connected(cf_low_lam.field_x, "honeycomb_2d"))
        self.assertFalse(cf_low_lam.diagnostics["neck_bridged"])
        self.assertFalse(cf_low_lam.diagnostics["meniscus_active"])

        for unreach_morph in ("honeycomb_2d", "sc_necked", "110_edge"):
            with self.assertRaises(ValueError):
                generate_composition_field(
                    GeometrySpec(
                        morphology=unreach_morph,
                        a_nm=5.0,
                        grid_n=15,
                        xbar=0.9999,
                        eta=0.6,
                        lam=1.0,
                        w_inter_nm=0.0,
                        neck_mode="epitaxial_contact",
                    )
                )

        # Degenerate endpoint composition fields (qd_radius_nm=0, xbar=0, xbar=1) must emit
        # rod-free epitaxial diagnostics (exposed_rod_length_nm == 0.0, meniscus_active == False)
        # with neck_bridged evaluated directly from actual periodic core connectivity of field_x.
        for deg_spec, expected_bridged in (
            (GeometrySpec(morphology="sc_necked", a_nm=4.0, qd_radius_nm=0.0, grid_n=12, neck_mode="epitaxial_contact"), False),
            (GeometrySpec(morphology="triple_neck", a_nm=4.0, xbar=0.0, grid_n=12, neck_mode="epitaxial_contact"), True),
            (GeometrySpec(morphology="110_edge", a_nm=4.0, xbar=1.0, grid_n=12, neck_mode="meniscus_threshold"), False),
        ):
            cf_deg = generate_composition_field(deg_spec)
            self.assertEqual(cf_deg.diagnostics["exposed_rod_length_nm"], 0.0)
            self.assertEqual(cf_deg.diagnostics["neck_bridged"], expected_bridged)
            self.assertFalse(cf_deg.diagnostics["meniscus_active"])

        # 110_edge continuum FCC translation invariance across all 4 FCC basis shifts
        for sh_fcc in ((0, 12, 12), (12, 0, 12), (12, 12, 0)):
            self.assertTrue(
                np.allclose(
                    cf_110_epi.field_x,
                    np.roll(cf_110_epi.field_x, shift=sh_fcc, axis=(0, 1, 2)),
                    atol=1e-13,
                )
            )
            self.assertTrue(
                np.allclose(
                    cf_110_xbar_epi.field_x,
                    np.roll(cf_110_xbar_epi.field_x, shift=sh_fcc, axis=(0, 1, 2)),
                    atol=1e-13,
                )
            )

        # 2D continuum z-boundary isolation: reject incompatible z-breaching parameters (including
        # negative ramp_shift expansion and post-lam contrast collapse) while accepting valid
        # positive ramp_shift shrinking configurations.
        for bad_2d_spec in (
            GeometrySpec(morphology="square_2d", a_nm=4.0, grid_n=49, w_inter_nm=0.0, neck_mode="epitaxial_contact"),
            GeometrySpec(morphology="square_2d", a_nm=4.0, grid_n=49, w_inter_nm=0.0, neck_mode="meniscus_threshold"),
            GeometrySpec(
                morphology="square_2d",
                a_nm=4.0,
                grid_n=32,
                eta=0.55,
                xbar=0.50,
                w_inter_nm=0.0,
                neck_mode="epitaxial_contact",
            ),
            GeometrySpec(
                morphology="honeycomb_2d",
                a_nm=4.0,
                grid_n=33,
                xbar=0.40,
                eta=0.55,
                w_inter_nm=0.1,
                lam=0.1,
                neck_mode="epitaxial_contact",
            ),
            GeometrySpec(
                morphology="square_2d",
                a_nm=2.5846,
                qd_radius_nm=1.3,
                grid_n=32,
                w_inter_nm=0.0,
                neck_mode="epitaxial_contact",
            ),
            GeometrySpec(morphology="honeycomb_2d", a_nm=4.0, xbar=0.0, grid_n=16, neck_mode="epitaxial_contact"),
        ):
            with self.assertRaises(ValueError):
                generate_composition_field(bad_2d_spec)

        for ok_2d_spec in (
            GeometrySpec(
                morphology="square_2d",
                a_nm=4.0,
                qd_radius_nm=1.6,
                eta=0.55,
                w_inter_nm=0.0,
                grid_n=32,
                neck_mode="epitaxial_contact",
            ),
            GeometrySpec(
                morphology="square_2d",
                a_nm=4.0,
                xbar=0.82,
                eta=0.55,
                w_inter_nm=0.0,
                grid_n=32,
                neck_mode="epitaxial_contact",
            ),
            GeometrySpec(
                morphology="square_2d",
                a_nm=4.0,
                xbar=0.94,
                eta=0.55,
                w_inter_nm=0.0,
                grid_n=32,
                neck_mode="epitaxial_contact",
            ),
            GeometrySpec(
                morphology="honeycomb_2d",
                a_nm=5.0,
                qd_radius_nm=1.5,
                eta=0.55,
                w_inter_nm=0.0,
                grid_n=32,
                neck_mode="meniscus_threshold",
            ),
        ):
            cf_2d = generate_composition_field(ok_2d_spec)
            self.assertEqual(cf_2d.diagnostics["exposed_rod_length_nm"], 0.0)
            self.assertEqual(int(np.count_nonzero((cf_2d.field_x[:, :, 0] < 0.5) & (cf_2d.field_x[:, :, -1] < 0.5))), 0)
            self.assertTrue(np.all(cf_2d.field_x[:, :, 0] >= 1.0 - 1e-12))
            self.assertTrue(np.all(cf_2d.field_x[:, :, -1] >= 1.0 - 1e-12))

        self.assertEqual(cf_110_epi.diagnostics["nominal"]["origin_convention"], "cell_centered")
        self.assertEqual(
            cf_110_epi.diagnostics["nominal"]["dot_centers_box_frac"],
            ((0.5, 0.5, 0.5), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
        )

        # Continuum honeycomb_2d lattice-consistent 4-dot orthorhombic periodic basis
        # (Lx = a, Ly = sqrt(3)*a, Lz = a) generated by hexagonal Bravais vectors
        # L1 = (a, 0), L2 = (a/2, sqrt(3)*a/2):
        # 1) Minimum periodic center separation across all 4 basis centers and all periodic
        #    (m*Lx, n*Ly) images must equal d_nn = a / sqrt(3) (never 5.0 - d_nn = 2.113249 nm).
        # 2) Unbridged dots (a=5.0, R=1.2 -> 2*R=2.4 < d_nn=2.886751 nm, eta=1.0) must form
        #    4 strictly disconnected periodic core components with neck_bridged=False.
        # 3) Bridged honeycomb field (a=5.0, R=1.5, eta=0.55) must populate all 4 centers and
        #    all 6 unique nearest-neighbor bond midpoints AND be invariant under primitive
        #    hexagonal translation L2 = (0.5*Lx, 0.5*Ly).
        sqrt3 = float(np.sqrt(3.0))
        d_nn_hc = 5.0 / sqrt3
        Lx_hc, Ly_hc, Lz_hc = 5.0, 5.0 * sqrt3, 5.0

        for hc_mode_unb in ("epitaxial_contact", "meniscus_threshold"):
            cf_hc_unb = generate_composition_field(
                GeometrySpec(
                    morphology="honeycomb_2d",
                    a_nm=5.0,
                    qd_radius_nm=1.2,
                    eta=1.0,
                    w_inter_nm=0.0,
                    grid_n=51,
                    neck_mode=hc_mode_unb,
                )
            )
            self.assertFalse(cf_hc_unb.diagnostics["neck_bridged"])
            self.assertFalse(cf_hc_unb.diagnostics["meniscus_active"])
            nom_hc = cf_hc_unb.diagnostics["nominal"]
            self.assertEqual(nom_hc["origin_convention"], "cell_centered")
            self.assertTrue(np.allclose(nom_hc["cell_lengths_nm"], (Lx_hc, Ly_hc, Lz_hc), atol=1e-14))
            hc_fracs = nom_hc["dot_centers_box_frac"]
            self.assertEqual(len(hc_fracs), 4)
            hc_ctrs = [
                ((fx_c - 0.5) * Lx_hc, (fy_c - 0.5) * Ly_hc, (fz_c - 0.5) * Lz_hc)
                for fx_c, fy_c, fz_c in hc_fracs
            ]
            min_per_sep = float("inf")
            for idx_i, (xi, yi, zi) in enumerate(hc_ctrs):
                for idx_j, (xj, yj, zj) in enumerate(hc_ctrs):
                    for mx_i in (-1, 0, 1):
                        for my_i in (-1, 0, 1):
                            if idx_i == idx_j and mx_i == 0 and my_i == 0:
                                continue
                            sep = float(
                                np.sqrt(
                                    (xi - (xj + mx_i * Lx_hc)) ** 2
                                    + (yi - (yj + my_i * Ly_hc)) ** 2
                                    + (zi - zj) ** 2
                                )
                            )
                            if sep < min_per_sep:
                                min_per_sep = sep
            self.assertAlmostEqual(min_per_sep, d_nn_hc, places=13)

            # Periodic (x, y) 6-neighbor flood-fill on core occupancy (field_x < 0.5):
            # must find 4 disconnected spherical dots with zero inter-dot pure-core bridge.
            core_occ = cf_hc_unb.field_x < 0.5
            visited = np.zeros(core_occ.shape, dtype=bool)
            n_gn = 51
            comp_labels = np.full(core_occ.shape, -1, dtype=np.int32)
            n_comps = 0
            for ix0 in range(n_gn):
                for iy0 in range(n_gn):
                    for iz0 in range(n_gn):
                        if core_occ[ix0, iy0, iz0] and not visited[ix0, iy0, iz0]:
                            stack = [(ix0, iy0, iz0)]
                            visited[ix0, iy0, iz0] = True
                            comp_labels[ix0, iy0, iz0] = n_comps
                            while stack:
                                ux_i, uy_i, uz_i = stack.pop()
                                for dx_i, dy_i, dz_i in (
                                    (1, 0, 0),
                                    (-1, 0, 0),
                                    (0, 1, 0),
                                    (0, -1, 0),
                                    (0, 0, 1),
                                    (0, 0, -1),
                                ):
                                    nz_i = uz_i + dz_i
                                    if nz_i < 0 or nz_i >= n_gn:
                                        continue
                                    nx_i = (ux_i + dx_i) % n_gn
                                    ny_i = (uy_i + dy_i) % n_gn
                                    if core_occ[nx_i, ny_i, nz_i] and not visited[nx_i, ny_i, nz_i]:
                                        visited[nx_i, ny_i, nz_i] = True
                                        comp_labels[nx_i, ny_i, nz_i] = n_comps
                                        stack.append((nx_i, ny_i, nz_i))
                            n_comps += 1
            self.assertEqual(n_comps, 4)

            cx_51 = (np.arange(n_gn, dtype=np.float64) + 0.5) * (Lx_hc / n_gn) - 0.5 * Lx_hc
            cy_51 = (np.arange(n_gn, dtype=np.float64) + 0.5) * (Ly_hc / n_gn) - 0.5 * Ly_hc
            cz_51 = (np.arange(n_gn, dtype=np.float64) + 0.5) * (Lz_hc / n_gn) - 0.5 * Lz_hc
            X51, Y51, Z51 = np.meshgrid(cx_51, cy_51, cz_51, indexing="ij")
            seen_ctr_labels = set()
            for wx_c, wy_c, wz_c in hc_ctrs:
                dx_w = (X51 - wx_c) - np.round((X51 - wx_c) / Lx_hc) * Lx_hc
                dy_w = (Y51 - wy_c) - np.round((Y51 - wy_c) / Ly_hc) * Ly_hc
                dz_w = Z51 - wz_c
                idx_min = np.unravel_index(int(np.argmin(dx_w ** 2 + dy_w ** 2 + dz_w ** 2)), X51.shape)
                self.assertAlmostEqual(float(cf_hc_unb.field_x[idx_min]), 0.0, places=14)
                seen_ctr_labels.add(int(comp_labels[idx_min]))
            self.assertEqual(len(seen_ctr_labels), 4)

        cx_32 = (np.arange(32, dtype=np.float64) + 0.5) * (Lx_hc / 32.0) - 0.5 * Lx_hc
        cy_32 = (np.arange(32, dtype=np.float64) + 0.5) * (Ly_hc / 32.0) - 0.5 * Ly_hc
        cz_32 = (np.arange(32, dtype=np.float64) + 0.5) * (Lz_hc / 32.0) - 0.5 * Lz_hc
        Xg, Yg, Zg = np.meshgrid(cx_32, cy_32, cz_32, indexing="ij")
        hc_ctrs_32 = (
            (0.0, 0.0, 0.0),
            (0.0, Ly_hc / 3.0, 0.0),
            (-0.5 * Lx_hc, -0.5 * Ly_hc, 0.0),
            (-0.5 * Lx_hc, -Ly_hc / 6.0, 0.0),
        )
        hc_mids_32 = (
            (0.0, Ly_hc / 6.0, 0.0),
            (0.25 * Lx_hc, -Ly_hc / 12.0, 0.0),
            (-0.25 * Lx_hc, -Ly_hc / 12.0, 0.0),
            (-0.5 * Lx_hc, -Ly_hc / 3.0, 0.0),
            (-0.25 * Lx_hc, 5.0 * Ly_hc / 12.0, 0.0),
            (0.25 * Lx_hc, 5.0 * Ly_hc / 12.0, 0.0),
        )
        for hc_mode_cont in ("epitaxial_contact", "meniscus_threshold"):
            cf_hc_per = generate_composition_field(
                GeometrySpec(
                    morphology="honeycomb_2d",
                    a_nm=5.0,
                    qd_radius_nm=1.5,
                    eta=0.55,
                    w_inter_nm=0.0,
                    grid_n=32,
                    neck_mode=hc_mode_cont,
                )
            )
            self.assertTrue(cf_hc_per.diagnostics["neck_bridged"])
            for wx_c, wy_c, wz_c in hc_ctrs_32 + hc_mids_32:
                dx_w = (Xg - wx_c) - np.round((Xg - wx_c) / Lx_hc) * Lx_hc
                dy_w = (Yg - wy_c) - np.round((Yg - wy_c) / Ly_hc) * Ly_hc
                dz_w = Zg - wz_c
                idx_min = np.unravel_index(int(np.argmin(dx_w ** 2 + dy_w ** 2 + dz_w ** 2)), Xg.shape)
                self.assertAlmostEqual(float(cf_hc_per.field_x[idx_min]), 0.0, places=14)
            # Exact primitive hexagonal Bravais translation invariance under L2 = (0.5*Lx, 0.5*Ly, 0)
            rolled_L2 = np.roll(cf_hc_per.field_x, shift=(16, 16, 0), axis=(0, 1, 2))
            self.assertTrue(np.allclose(cf_hc_per.field_x, rolled_L2, atol=1e-14))

    def test_110_edge_complete_fcc_bridge_network_and_direct_overlap_neck_regions(self) -> None:
        # 1) 110_edge complete 4-center FCC periodic bridge network & exact FCC translation invariance
        for mode in ("epitaxial_contact", "meniscus_threshold"):
            m_110 = build_qdsl_mask(
                geometry="110_edge",
                n=8,
                core_diameter_nm=3.2,
                neck_diameter_nm=1.2,
                neck_mode=mode,
            )
            self.assertTrue(m_110.metadata["neck_bridged"])
            self.assertTrue(m_110.metadata["meniscus_active"])
            self.assertEqual(m_110.metadata["exposed_rod_length_nm"], 0.0)

            act = m_110.region_mask("active")
            bneck = m_110.region_mask("bridged_neck")
            pos = atom_positions_A(m_110.repeat, m_110.a_ref_A, m_110.lattice)
            L_box = m_110.repeat[0] * m_110.a_ref_A

            self.assertEqual(m_110.metadata["origin_convention"], "cell_centered")
            self.assertEqual(
                m_110.metadata["dot_centers_box_frac"],
                ((0.5, 0.5, 0.5), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
            )
            for frac_ctr in m_110.metadata["dot_centers_box_frac"]:
                ctr_A = np.array(frac_ctr, dtype=np.float64) * L_box
                dc_vec = pos - ctr_A[None, None, None, None, :]
                dc_vec -= np.round(dc_vec / L_box) * L_box
                near_ctr = np.linalg.norm(dc_vec, axis=-1) <= 0.35 * m_110.a_ref_A
                self.assertGreater(int(np.count_nonzero(act & near_ctr)), 0)

            # Both FCC-equivalent <110> midpoints (0.5, 0.25, 0.25) and (0.0, 0.25, 0.25) must be active & neck-tagged
            for frac_mid in ((0.5, 0.25, 0.25), (0.0, 0.25, 0.25), (0.25, 0.0, 0.25), (0.25, 0.25, 0.0)):
                target_A = np.array(frac_mid, dtype=np.float64) * L_box
                dvec = pos - target_A[None, None, None, None, :]
                dvec -= np.round(dvec / L_box) * L_box
                near = np.linalg.norm(dvec, axis=-1) <= 0.35 * m_110.a_ref_A
                self.assertGreater(int(np.count_nonzero(act & near)), 0)
                self.assertGreater(int(np.count_nonzero(bneck & near)), 0)

            # Exact primitive-FCC grid translation invariance under (-0.5, 0, -0.5), (0, -0.5, -0.5), (-0.5, -0.5, 0)
            n_rep = m_110.repeat[0]
            n1, n2, n0 = m_110.grid_shape
            p1_g, p2_g, p0_g = np.meshgrid(
                np.arange(n1, dtype=np.int32),
                np.arange(n2, dtype=np.int32),
                np.arange(n0, dtype=np.int32),
                indexing="ij",
            )
            uz_g = (2 * p0_g - p1_g - p2_g) % (2 * n_rep)
            for dux, duy, duz in ((-n_rep, 0, -n_rep), (0, -n_rep, -n_rep), (-n_rep, -n_rep, 0)):
                p1_t = (p1_g + dux) % n1
                p2_t = (p2_g + duy) % n2
                uz_t = (uz_g + duz) % (2 * n_rep)
                p0_t = ((uz_t + p1_t + p2_t) % (2 * n_rep)) // 2
                self.assertEqual(int(np.count_nonzero(act != act[p1_t, p2_t, p0_t])), 0)
                self.assertEqual(int(np.count_nonzero(bneck != bneck[p1_t, p2_t, p0_t])), 0)

        # 2) Direct sphere-sphere overlap (D=2.9 nm, neck=1.0 nm, pitch=2.5846 nm -> neck_bridged=True,
        # meniscus_active=False) must match the EXACT intersection lens Dot_0 ∩ Dot_1 with 0 false positives!
        m_direct_2d = build_2d_qdsl_mask(
            geometry="square_2d",
            n=(8, 8, 8),
            n_dots_xy=(2, 2),
            core_diameter_nm=2.9,
            neck_diameter_nm=1.0,
            dot_shape="sphere",
            a_ref_A=6.4615,
            neck_mode="epitaxial_contact",
        )
        self.assertTrue(m_direct_2d.metadata["neck_bridged"])
        self.assertFalse(m_direct_2d.metadata["meniscus_active"])
        bneck_2d = m_direct_2d.region_mask("bridged_neck")
        neck_2d = m_direct_2d.region_mask("neck")
        pos_2d = atom_positions_A(m_direct_2d.repeat, m_direct_2d.a_ref_A, m_direct_2d.lattice)
        Lx_2d, Ly_2d, _ = m_direct_2d.metadata["box_A"]
        r_lens_A = 14.5 + 1e-6
        lens_2d = np.zeros(pos_2d.shape[:-1], dtype=bool)
        for p0_raw, p1_raw in m_direct_2d.metadata["bridged_neck_segments_A"]:
            p0 = np.asarray(p0_raw, dtype=np.float64)
            p1 = np.asarray(p1_raw, dtype=np.float64)
            pm = 0.5 * (p0 + p1)
            half_vec = 0.5 * (p1 - p0)
            wx = (pos_2d[..., 0] - pm[0]) - np.round((pos_2d[..., 0] - pm[0]) / Lx_2d) * Lx_2d
            wy = (pos_2d[..., 1] - pm[1]) - np.round((pos_2d[..., 1] - pm[1]) / Ly_2d) * Ly_2d
            wz = pos_2d[..., 2] - pm[2]
            d0_sq = (wx + half_vec[0]) ** 2 + (wy + half_vec[1]) ** 2 + (wz + half_vec[2]) ** 2
            d1_sq = (wx - half_vec[0]) ** 2 + (wy - half_vec[1]) ** 2 + (wz - half_vec[2]) ** 2
            lens_2d |= (d0_sq <= r_lens_A ** 2) & (d1_sq <= r_lens_A ** 2)
        expected_2d = lens_2d & m_direct_2d.region_mask("active")
        self.assertGreater(int(np.count_nonzero(expected_2d)), 0)
        self.assertTrue(np.array_equal(bneck_2d, expected_2d))
        self.assertTrue(np.array_equal(neck_2d, expected_2d))

        m_direct_3d = build_qdsl_mask(
            geometry="sc_necked",
            n=4,
            core_diameter_nm=2.9,
            neck_diameter_nm=1.0,
            a_ref_A=6.4615,
            neck_mode="epitaxial_contact",
        )
        self.assertTrue(m_direct_3d.metadata["neck_bridged"])
        self.assertFalse(m_direct_3d.metadata["meniscus_active"])
        bneck_3d = m_direct_3d.region_mask("bridged_neck")
        neck_3d = m_direct_3d.region_mask("neck")
        pos_3d = atom_positions_A(m_direct_3d.repeat, m_direct_3d.a_ref_A, m_direct_3d.lattice)
        L_3d = m_direct_3d.repeat[0] * m_direct_3d.a_ref_A
        dx3 = np.mod(pos_3d[..., 0] - 0.5 * L_3d + 0.5 * L_3d, L_3d) - 0.5 * L_3d
        dy3 = np.mod(pos_3d[..., 1] - 0.5 * L_3d + 0.5 * L_3d, L_3d) - 0.5 * L_3d
        dz3 = np.mod(pos_3d[..., 2] - 0.5 * L_3d + 0.5 * L_3d, L_3d) - 0.5 * L_3d
        r0_sq = dx3 ** 2 + dy3 ** 2 + dz3 ** 2
        lens_3d = np.zeros(pos_3d.shape[:-1], dtype=bool)
        for ux, uy, uz in ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)):
            r1_sq = (dx3 - L_3d * ux) ** 2 + (dy3 - L_3d * uy) ** 2 + (dz3 - L_3d * uz) ** 2
            lens_3d |= (r0_sq <= r_lens_A ** 2) & (r1_sq <= r_lens_A ** 2)
        expected_3d = lens_3d & m_direct_3d.region_mask("active")
        self.assertGreater(int(np.count_nonzero(expected_3d)), 0)
        self.assertTrue(np.array_equal(bneck_3d, expected_3d))
        self.assertTrue(np.array_equal(neck_3d, expected_3d))

        # 3) Faceted truncated_cube direct-overlap (square_2d, n=8, n_dots_xy=(2,2), D=2.9 nm, neck=1.0 nm):
        # per Fix Architecture Proposal §2.4, must add ZERO material outside the faceted dot union!
        m_facet_dot_only = build_2d_qdsl_mask(
            geometry="square_2d",
            n=8,
            n_dots_xy=(2, 2),
            core_diameter_nm=2.9,
            neck_diameter_nm=0.0,
            dot_shape="truncated_cube",
            a_ref_A=6.4615,
            neck_mode="epitaxial_contact",
        )
        for mode_facet in ("epitaxial_contact", "meniscus_threshold"):
            m_facet_ov = build_2d_qdsl_mask(
                geometry="square_2d",
                n=8,
                n_dots_xy=(2, 2),
                core_diameter_nm=2.9,
                neck_diameter_nm=1.0,
                dot_shape="truncated_cube",
                a_ref_A=6.4615,
                neck_mode=mode_facet,
            )
            self.assertTrue(m_facet_ov.metadata["neck_bridged"])
            self.assertFalse(m_facet_ov.metadata["meniscus_active"])
            self.assertEqual(m_facet_ov.n_active_atoms, m_facet_dot_only.n_active_atoms)
            self.assertTrue(np.array_equal(m_facet_ov.anion_codes, m_facet_dot_only.anion_codes))
            self.assertTrue(np.array_equal(m_facet_ov.cation_codes, m_facet_dot_only.cation_codes))
            self.assertGreater(int(np.count_nonzero(m_facet_ov.region_mask("bridged_neck"))), 0)

        # 4) Zero-diameter direct-overlap (neck_diameter_nm=0.0 with overlapping spheres) must report
        # neck_bridged=True AND select the exact non-empty intersection lens in bridged_neck & neck!
        m_zero_3d = build_qdsl_mask(
            geometry="sc_necked",
            n=4,
            core_diameter_nm=2.9,
            neck_diameter_nm=0.0,
            a_ref_A=6.4615,
            neck_mode="epitaxial_contact",
        )
        self.assertTrue(m_zero_3d.metadata["neck_bridged"])
        self.assertFalse(m_zero_3d.metadata["meniscus_active"])
        self.assertTrue(np.array_equal(m_zero_3d.region_mask("bridged_neck"), expected_3d))
        self.assertTrue(np.array_equal(m_zero_3d.region_mask("neck"), expected_3d))

        m_zero_2d = build_2d_qdsl_mask(
            geometry="square_2d",
            n=(8, 8, 8),
            n_dots_xy=(2, 2),
            core_diameter_nm=2.9,
            neck_diameter_nm=0.0,
            dot_shape="sphere",
            a_ref_A=6.4615,
            neck_mode="epitaxial_contact",
        )
        self.assertTrue(m_zero_2d.metadata["neck_bridged"])
        self.assertFalse(m_zero_2d.metadata["meniscus_active"])
        self.assertTrue(np.array_equal(m_zero_2d.region_mask("bridged_neck"), expected_2d))
        self.assertTrue(np.array_equal(m_zero_2d.region_mask("neck"), expected_2d))

        # 5) Active-meniscus faceted dot regression (truncated_octahedron & truncated_cube):
        # meniscus_active=True must add ONLY localized bridge sites inside [tangency_x_nm, d_nn - tangency_x_nm],
        # with ZERO spherical protrusions outside the faceted dot union before tangency_x_nm!
        for facet_shape in ("truncated_octahedron", "truncated_cube"):
            m_fac_base = build_2d_qdsl_mask(
                geometry="square_2d",
                n=4,
                core_diameter_nm=2.2,
                neck_diameter_nm=0.0,
                dot_shape=facet_shape,
                a_ref_A=6.4615,
                neck_mode="epitaxial_contact",
            )
            pos_fac = atom_positions_A(m_fac_base.repeat, m_fac_base.a_ref_A, m_fac_base.lattice)
            dc0_fac = np.asarray(m_fac_base.metadata["dot_centers_A"][0], dtype=np.float64)
            Lx_f, Ly_f, _ = m_fac_base.metadata["box_A"]
            dx_f = (pos_fac[..., 0] - dc0_fac[0]) - np.round((pos_fac[..., 0] - dc0_fac[0]) / Lx_f) * Lx_f
            dy_f = (pos_fac[..., 1] - dc0_fac[1]) - np.round((pos_fac[..., 1] - dc0_fac[1]) / Ly_f) * Ly_f
            max_xy_nm = 0.1 * np.maximum(np.abs(dx_f), np.abs(dy_f))

            for mode_men in ("epitaxial_contact", "meniscus_threshold"):
                m_fac_men = build_2d_qdsl_mask(
                    geometry="square_2d",
                    n=4,
                    core_diameter_nm=2.2,
                    neck_diameter_nm=1.0,
                    dot_shape=facet_shape,
                    a_ref_A=6.4615,
                    neck_mode=mode_men,
                )
                diag_men = m_fac_men.metadata["epitaxial_diagnostics"]
                self.assertTrue(diag_men.neck_bridged)
                self.assertTrue(diag_men.meniscus_active)
                extra_sites = m_fac_men.region_mask("active") & (~m_fac_base.region_mask("active"))
                self.assertGreater(int(np.count_nonzero(extra_sites)), 0)
                protrusions_before_tangency = extra_sites & (max_xy_nm < float(diag_men.tangency_x_nm) - 1e-9)
                self.assertEqual(int(np.count_nonzero(protrusions_before_tangency)), 0)
                bneck_before_tangency = m_fac_men.region_mask("bridged_neck") & (
                    max_xy_nm < float(diag_men.tangency_x_nm) - 1e-9
                )
                self.assertEqual(int(np.count_nonzero(bneck_before_tangency)), 0)

        # 6) General faceted direct-overlap throats on honeycomb_2d diagonal contacts (where
        # Euclidean d_nn > 2 * R_sphere yet polyhedra overlap along 60-deg bonds) at both zero
        # and non-zero neck_diameter_nm: diagnostics and bridged_neck/neck masks must agree!
        for shape_hc, diam_hc in (
            ("cube", 3.0),
            ("truncated_cube", 3.2),
            ("cuboctahedron", 3.2),
            ("tetrahedron", 3.4),
        ):
            m_hc_zero = build_2d_qdsl_mask(
                geometry="honeycomb_2d",
                honeycomb_cell="orthorhombic_4dot",
                n=(8, 16, 8),
                dot_shape=shape_hc,
                core_diameter_nm=diam_hc,
                shell_thickness_nm=0.0,
                neck_diameter_nm=0.0,
                vacuum_z_nm=1.0,
                a_ref_A=6.4615,
                neck_mode="epitaxial_contact",
            )
            self.assertTrue(m_hc_zero.metadata["neck_bridged"], shape_hc)
            self.assertFalse(m_hc_zero.metadata["meniscus_active"], shape_hc)
            self.assertTrue(m_hc_zero.metadata["epitaxial_diagnostics"].neck_bridged, shape_hc)
            b_zero = m_hc_zero.region_mask("bridged_neck")
            n_zero = m_hc_zero.region_mask("neck")
            self.assertGreater(int(np.count_nonzero(b_zero)), 0, shape_hc)
            self.assertTrue(np.array_equal(b_zero, n_zero), shape_hc)

            m_hc_pos = build_2d_qdsl_mask(
                geometry="honeycomb_2d",
                honeycomb_cell="orthorhombic_4dot",
                n=(8, 16, 8),
                dot_shape=shape_hc,
                core_diameter_nm=diam_hc,
                shell_thickness_nm=0.0,
                neck_diameter_nm=0.2,
                vacuum_z_nm=1.0,
                a_ref_A=6.4615,
                neck_mode="epitaxial_contact",
            )
            self.assertTrue(m_hc_pos.metadata["neck_bridged"], shape_hc)
            self.assertTrue(m_hc_pos.metadata["epitaxial_diagnostics"].neck_bridged, shape_hc)
            b_pos = m_hc_pos.region_mask("bridged_neck")
            self.assertGreaterEqual(int(np.count_nonzero(b_pos)), int(np.count_nonzero(b_zero)), shape_hc)
            self.assertTrue(np.all(b_pos | (~b_zero)), shape_hc)

        # 7) Shell-bearing faceted direct-overlap containment (B1 regression): core meniscus
        # must NEVER protrude outside the exact outer-shell faceted union (tetrahedron & truncated_cube q=1.0).
        for shp_sh, q_sh in (("tetrahedron", 0.45), ("truncated_cube", 1.0)):
            m_sh_ref = build_2d_qdsl_mask(
                geometry="square_2d",
                n=8,
                n_dots_xy=(2, 2),
                dot_shape=shp_sh,
                truncation_q=q_sh,
                core_diameter_nm=2.2,
                shell_thickness_nm=0.3,
                neck_diameter_nm=0.0,
                a_ref_A=6.4615,
                neck_mode="epitaxial_contact",
            )
            for mode_sh in ("epitaxial_contact", "meniscus_threshold"):
                m_sh_neck = build_2d_qdsl_mask(
                    geometry="square_2d",
                    n=8,
                    n_dots_xy=(2, 2),
                    dot_shape=shp_sh,
                    truncation_q=q_sh,
                    core_diameter_nm=2.2,
                    shell_thickness_nm=0.3,
                    neck_diameter_nm=1.0,
                    a_ref_A=6.4615,
                    neck_mode=mode_sh,
                )
                self.assertFalse(m_sh_neck.metadata["meniscus_active"])
                self.assertEqual(m_sh_neck.n_active_atoms, m_sh_ref.n_active_atoms)
                self.assertEqual(
                    int(np.count_nonzero(m_sh_neck.region_mask("active") & (~m_sh_ref.region_mask("active")))),
                    0,
                )

        # 8) Discrete empty-throat reconciliation in 3D direct overlaps and sub-lattice 2D menisci (B2 regression):
        m_110_empty_lens = build_qdsl_mask(
            geometry="110_edge",
            n=5,
            core_diameter_nm=2.3,
            neck_diameter_nm=0.0,
            a_ref_A=6.4615,
            neck_mode="epitaxial_contact",
        )
        self.assertEqual(int(np.count_nonzero(m_110_empty_lens.region_mask("bridged_neck"))), 0)
        self.assertFalse(m_110_empty_lens.metadata["neck_bridged"])
        self.assertFalse(m_110_empty_lens.metadata["meniscus_active"])
        self.assertFalse(m_110_empty_lens.metadata["epitaxial_diagnostics"].neck_bridged)

        m_sq_empty_men = build_2d_qdsl_mask(
            geometry="square_2d",
            n=4,
            dot_shape="sphere",
            core_diameter_nm=2.2,
            neck_diameter_nm=0.2,
            a_ref_A=6.4615,
            neck_mode="epitaxial_contact",
        )
        self.assertEqual(int(np.count_nonzero(m_sq_empty_men.region_mask("bridged_neck"))), 0)
        self.assertEqual(int(np.count_nonzero(m_sq_empty_men.region_mask("neck"))), 0)
        self.assertFalse(m_sq_empty_men.metadata["neck_bridged"])
        self.assertFalse(m_sq_empty_men.metadata["meniscus_active"])
        self.assertFalse(m_sq_empty_men.metadata["epitaxial_diagnostics"].neck_bridged)
        self.assertFalse(m_sq_empty_men.metadata["epitaxial_diagnostics"].meniscus_active)

    def test_n64_slice_mask_performance_and_isolated_peak_rss_gate(self) -> None:
        """n=64 (2,097,152 box atoms) completes in < 0.80 s on CPU with < 32 MiB peak host RSS increase."""
        bench = run_isolated_n64_peak_rss_benchmark()
        print(
            f"\n[PR3 n=64 perf] elapsed_s={bench['elapsed_s']:.4f}s, "
            f"peak_rss_increase_mib={bench['peak_rss_increase_mib']:.2f} MiB, "
            f"peak_traced_mib={bench['peak_traced_mib']:.2f} MiB, "
            f"n_active_atoms={bench['n_active_atoms']}"
        )
        self.assertEqual(int(bench["n_atoms"]), 8 * (64 ** 3))
        self.assertEqual(int(bench["mask_nbytes"]), 524_288)
        self.assertTrue(bool(bench["meniscus_active"]))
        self.assertEqual(float(bench["exposed_rod_length_nm"]), 0.0)
        self.assertLess(
            float(bench["elapsed_s"]),
            0.80,
            f"n=64 2-bit mask generation took {bench['elapsed_s']:.4f} s (gate < 0.80 s)",
        )
        self.assertLess(
            float(bench["peak_rss_increase_mib"]),
            32.0,
            f"n=64 kernel VmHWM peak host RSS increased by {bench['peak_rss_increase_mib']:.2f} MiB (gate < 32.0 MiB)",
        )


if __name__ == "__main__":
    unittest.main()
