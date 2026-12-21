"""Parser, governor and live HTTP contract tests (unittest and pytest)."""
import concurrent.futures
import http.client
import json
import math
import os
from pathlib import Path
import socket
import sys
import threading
from typing import Any
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kane3d.system.hardware_governor import GPUDeviceInfo, VALID_SOLVER_BACKENDS, compute_tiled_cell_count
from kane3d.web.structure_parsers import ParsedStructure, parse_atomic_structure_text
from kane3d.web.studio_audit import MATERIAL_CARDS_META, evaluate_studio_scene_and_audit
from kane3d.web.studio_server import MAX_REQUEST_BODY_BYTES, StudioHTTPServer, create_studio_server, main

CPU = dict(mock_gpus=[], override_host_params=(2, 7.7, 5.0))


class ParserTests(unittest.TestCase):
    def test_xyz_centering_counts_and_diameter(self):
        # Mass-weighted Center of Mass (C=12.011, O=15.999) at x=10 A (1.0 nm) and x=12 A (1.2 nm)
        parsed = parse_atomic_structure_text("a.xyz", "2\ncomment\nC 10 20 30\nO 12 20 30\n")
        self.assertEqual(parsed.format_name, "xyz")
        self.assertEqual(parsed.species_counts, {"C": 1, "O": 1})
        self.assertEqual(parsed.atoms[0]["xyz_A"], (10.0, 20.0, 30.0))
        self.assertEqual(parsed.atoms[1]["xyz_A"], (12.0, 20.0, 30.0))
        m_c, m_o = 12.011, 15.999
        com_x = (m_c * 1.0 + m_o * 1.2) / (m_c + m_o)
        self.assertAlmostEqual(parsed.atoms[0]["xyz_nm"][0], 1.0 - com_x, places=12)
        self.assertAlmostEqual(parsed.atoms[1]["xyz_nm"][0], 1.2 - com_x, places=12)
        self.assertAlmostEqual(
            m_c * parsed.atoms[0]["xyz_nm"][0] + m_o * parsed.atoms[1]["xyz_nm"][0], 0.0, places=14
        )
        self.assertAlmostEqual(parsed.atoms[0]["xyz_nm"][1], 0.0)
        self.assertAlmostEqual(parsed.bounding_diameter_nm, 2.0 * abs(1.0 - com_x), places=12)

    def test_extxyz_signature_and_extension(self):
        for name in ("a.xyz", "a.extxyz"):
            parsed = parse_atomic_structure_text(name, "1\nLattice=\"1 0 0 0 1 0 0 0 1\" Properties=species:S:1:pos:R:3\nH 0 0 0\n")
            self.assertEqual(parsed.format_name, "extxyz")
            self.assertEqual(parsed.bounding_diameter_nm, 0.0)
        # Non-default Properties= column order (extra property before pos:R:3) parses exact coordinates
        reordered = (
            '1\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:charge:R:1:pos:R:3:role:S:1\n'
            "Cd 0.42 1.5 2.5 3.5 shell\n"
        )
        p_ord = parse_atomic_structure_text("reordered.extxyz", reordered)
        self.assertEqual(p_ord.atoms[0]["xyz_A"], (1.5, 2.5, 3.5))
        self.assertEqual(p_ord.atoms[0]["role"], "shell")
        # Invalid Lattice= or Properties= declarations (including duplicates, trailing chars, type mismatches) must raise ValueError
        for bad_ext in (
            '1\nLattice="1 0 0 0 1 0" Properties=species:S:1:pos:R:3\nH 0 0 0\n',
            '1\nLattice="1 0 0 0 NaN 0 0 0 1" Properties=species:S:1:pos:R:3\nH 0 0 0\n',
            '1\nLattice="1 0 0 0 1 0 0 0 1"junk Properties=species:S:1:pos:R:3\nH 0 0 0\n',
            '1\nLattice="1 0 0 0 1 0 0 0 1" Lattice="2 0 0 0 2 0 0 0 2" Properties=species:S:1:pos:R:3\nH 0 0 0\n',
            "1\nProperties=species:S:1:pos:R:3 Properties=species:S:1:pos:R:3\nH 0 0 0\n",
            "1\nProperties=species:S:1:pos:R:3:pos:I:1\nH 0 0 0 1\n",
            "1\nProperties=species:S:1:element:S:1:pos:R:3\nH H 0 0 0\n",
            "1\nProperties=species:S:1:charge:R:1:charge:R:1:pos:R:3\nH 0.1 0.2 0 0 0\n",
            "1\nProperties=species:S:1:pos:R:3:idx:I:1\nH 0 0 0 1.5\n",
            "1\nProperties=species:S:1:charge:R:1\nH 0.1\n",
            "1\nProperties=species:S:1:pos:R:2\nH 0 1\n",
            "1\nProperties=species:S:1:charge:R:1:pos:R:3\nH 0.1 1.0 2.0\n",
        ):
            with self.subTest(bad_ext=bad_ext), self.assertRaises(ValueError):
                parse_atomic_structure_text("bad.extxyz", bad_ext)
        # Overflowing derived coordinates must normalize to ValueError
        with self.assertRaises(ValueError):
            parse_atomic_structure_text(
                "overflow.json", json.dumps({"units": "nm", "atoms": [{"element": "C", "x": 1e308, "y": 0, "z": 0}]})
            )
        with self.assertRaises(ValueError):
            parse_atomic_structure_text(
                "POSCAR", self.poscar(symbols="Si", counts="1", scale="1e200", coords="1e200 0 0\n", mode="Cartesian")
            )

    def test_xyz_rejections_never_fall_back(self):
        cases = ["", "2\nc\nH 0 0 0\n", "0\nc\n", "x\nc\n", "1\nc\nXx 0 0 0\n",
                 "1\nc\nH NaN 0 0\n", "1\nc\nH Inf 0 0\n", "1\nc\nH 0 0\nH 1 1 1\n"]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_atomic_structure_text("a.xyz", text)

    @staticmethod
    def poscar(
        symbols="Si O",
        counts="1 1",
        coords="0 0 0\n0.5 0.5 0.5\n",
        scale="1.0",
        selective=False,
        mode="Direct",
        title=None,
        lattice="2 0 0\n0 2 0\n0 0 2",
    ):
        header_title = title if title is not None else (f"title {symbols}" if symbols else "title")
        lines = [header_title, str(scale), lattice]
        if symbols is not None:
            lines.append(symbols)
        lines.append(counts)
        if selective:
            lines.append("Selective dynamics")
        lines.append(mode)
        return "\n".join(lines) + "\n" + coords

    def test_parsed_structure_frozen_dataclass_contract(self):
        p = parse_atomic_structure_text("a.xyz", "1\nc\nH 0 0 0\n")
        self.assertIsInstance(p, ParsedStructure)
        self.assertEqual(
            tuple(ParsedStructure.__dataclass_fields__.keys()),
            ("filename", "format_name", "atoms", "species_counts", "bounding_diameter_nm"),
        )
        with self.assertRaises(Exception):
            setattr(p, "format_name", "json")

    def test_poscar_v5_direct_exact_and_non_orthogonal(self):
        p = parse_atomic_structure_text("POSCAR", self.poscar())
        self.assertEqual(p.format_name, "poscar")
        self.assertEqual(p.species_counts, {"O": 1, "Si": 1})
        self.assertEqual(p.atoms[1]["xyz_A"], (1.0, 1.0, 1.0))
        triclinic = self.poscar(
            symbols="Si",
            counts="1",
            coords="0.5 0.5 0.5\n",
            lattice="2 1 0\n0 3 0\n0 0 4",
        )
        pt = parse_atomic_structure_text("POSCAR", triclinic)
        self.assertEqual(pt.atoms[0]["xyz_A"], (1.0, 2.0, 2.0))

    def test_poscar_v4_true_format_and_rejections(self):
        # Authentic VASP 4: line 5 is counts directly (no species line, no blank line).
        v4_text = self.poscar(symbols=None, counts="1 1", title="Si O")
        p = parse_atomic_structure_text("a.vasp", v4_text)
        self.assertEqual(p.format_name, "poscar")
        self.assertEqual(p.species_counts, {"O": 1, "Si": 1})
        self.assertEqual(p.atoms[1]["xyz_A"], (1.0, 1.0, 1.0))
        # VASP 4 comment with no matching real chemical symbols must raise (never invent elements).
        for bad_title in ("title", "HgTe QD", "Xx Yy"):
            with self.subTest(bad_title=bad_title), self.assertRaises(ValueError):
                parse_atomic_structure_text("a.vasp", self.poscar(symbols=None, counts="2", title=bad_title))
        # Blank line 5 must also be rejected.
        with self.assertRaises(ValueError):
            parse_atomic_structure_text("a.vasp", self.poscar(symbols="", counts="2", title="Si"))

    def test_poscar_cartesian_scaling_and_selective_validation(self):
        # Positive scale factor s > 0 scales Cartesian coordinates by s.
        pos_cart = self.poscar(symbols="Si", counts="1", scale="2.5", coords="1.0 2.0 4.0\n", mode="Cartesian")
        self.assertEqual(parse_atomic_structure_text("CONTCAR", pos_cart).atoms[0]["xyz_A"], (2.5, 5.0, 10.0))
        # Negative volume-mode scale s < 0 scales Cartesian by (|s|/|det(A)|)^(1/3).
        # det(2*I) = 8; s = -64 -> factor = (64/8)^(1/3) = 2.0.
        neg_cart = self.poscar(symbols="Si", counts="1", scale="-64", coords="1.0 0.5 0.25\n", mode="Cartesian")
        xyz = parse_atomic_structure_text("CONTCAR", neg_cart).atoms[0]["xyz_A"]
        self.assertAlmostEqual(xyz[0], 2.0)
        self.assertAlmostEqual(xyz[1], 1.0)
        self.assertAlmostEqual(xyz[2], 0.5)
        # Selective dynamics validates T/F tokens and column count strictly.
        text = self.poscar(counts="1", symbols="Si", coords="0.25 0.5 0.75 T T F\n", selective=True, mode="Cartesian")
        self.assertEqual(parse_atomic_structure_text("CONTCAR", text).atoms[0]["xyz_A"], (0.25, 0.5, 0.75))
        with self.assertRaises(ValueError):
            parse_atomic_structure_text("CONTCAR", text.replace("T T F", "T X F"))
        # Selective dynamics header with only 3 columns must fail.
        with self.assertRaises(ValueError):
            parse_atomic_structure_text("CONTCAR", self.poscar(counts="1", symbols="Si", coords="0.25 0.5 0.75\n", selective=True, mode="Cartesian"))
        # Non-selective row with trailing garbage columns must fail.
        with self.assertRaises(ValueError):
            parse_atomic_structure_text("CONTCAR", self.poscar(counts="1", symbols="Si", coords="0.25 0.5 0.75 garbage foo bar\n", selective=False, mode="Cartesian"))

    def test_negative_volume_scale_and_singular_lattice(self):
        p = parse_atomic_structure_text("POSCAR", self.poscar(scale="-8", counts="1", symbols="Si", coords="0.5 0 0\n"))
        self.assertAlmostEqual(p.atoms[0]["xyz_A"][0], 1.0)
        with self.assertRaises(ValueError):
            parse_atomic_structure_text("POSCAR", self.poscar(scale="0"))
        for scale in ("-8", "1.0"):
            singular = self.poscar(scale=scale).replace("2 0 0", "0 0 0")
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                parse_atomic_structure_text("POSCAR", singular)

    def test_poscar_bad_numbers_and_rows(self):
        for old, new in (
            ("0 0 0", "NaN 0 0"),
            ("0 0 0", "Inf 0 0"),
            ("0 0 0", "0 0"),
            ("0 0 0\n0.5 0.5 0.5", "0 0 0"),
            ("0.5 0.5 0.5\n", "0.5 0.5 0.5\n0.1 0.2 0.3\n"),
        ):
            with self.subTest(new=new), self.assertRaises(ValueError):
                parse_atomic_structure_text("POSCAR", self.poscar().replace(old, new))

    def test_json_all_coordinate_forms(self):
        payloads = [
            {"atoms": [{"element": "C", "xyz_A": [1, 2, 3], "role": "shell"}]},
            {"sites": [{"species": "C", "xyz_nm": [0.1, 0.2, 0.3]}]},
            {"units": "nm", "atoms": [{"symbol": "C", "x": 0.1, "y": 0.2, "z": 0.3}]},
        ]
        for payload in payloads:
            p = parse_atomic_structure_text("a.json", json.dumps(payload))
            self.assertEqual(p.atoms[0]["xyz_A"], (1.0, 2.0, 3.0))
        self.assertEqual(parse_atomic_structure_text("a.json", json.dumps(payloads[0])).atoms[0]["role"], "shell")

    def test_json_rejections_and_bool_coordinates(self):
        for payload in (
            [],
            {},
            {"atoms": []},
            {"atoms": [{"xyz_A": [0, 0, 0]}]},
            {"atoms": [{"element": "bad", "xyz_A": [0, 0, 0]}]},
            {"atoms": [{"element": "C", "xyz_A": [0, 0]}]},
            {"atoms": [{"element": "C", "xyz_A": [True, 0, 0]}]},
            {"atoms": [{"element": "C", "xyz_nm": [0, False, 0]}]},
            {"atoms": [{"element": "C", "x": 0, "y": 0, "z": True}]},
            {"units": "bohr", "atoms": [{"element": "C", "x": 0, "y": 0, "z": 0}]},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_atomic_structure_text("a.json", json.dumps(payload))
        for constant in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(ValueError):
                parse_atomic_structure_text("a.json", '{"atoms":[{"element":"C","xyz_A":[0,0,' + constant + ']}]}')

    def test_unsupported_format(self):
        with self.assertRaises(ValueError):
            parse_atomic_structure_text("a.pdb", "H 0 0 0")


class AuditTests(unittest.TestCase):
    def evaluate(self, params, **kwargs):
        cfg = dict(CPU)
        cfg.update(kwargs)
        return evaluate_studio_scene_and_audit(params, **cfg)

    def test_material_constants_and_brus_confinement_physics(self):
        meta = MATERIAL_CARDS_META["HgTe/CdTe"]
        self.assertEqual(meta["conf_d0_nm"], 1.35)
        self.assertEqual(meta["conf_alpha_eV_nm2"], 11.68)
        self.assertEqual(meta["a0_A"], 6.4615)
        self.assertEqual(len(MATERIAL_CARDS_META), 9)
        # Verify physical quantum confinement scaling: smaller dot -> larger optical gap, never UV (+5 eV).
        small = self.evaluate({"material": "HgTe/CdTe", "core_diameter_nm": 2.0})["audit"]
        mid = self.evaluate({"material": "HgTe/CdTe", "core_diameter_nm": 3.4})["audit"]
        huge = self.evaluate({"material": "HgTe/CdTe", "core_diameter_nm": 50.0})["audit"]
        self.assertGreater(small["screened_brus_gap_eV"], mid["screened_brus_gap_eV"])
        self.assertGreater(mid["screened_brus_gap_eV"], huge["screened_brus_gap_eV"])
        self.assertLess(mid["screened_brus_gap_eV"], 0.5)
        self.assertGreaterEqual(huge["screened_brus_gap_eV"], 0.0)
        self.assertLess(mid["brus_shift_eV"], 0.0)
        # Cross-material isolation: PbTe never leaks onto HgTe/CdTe and vice versa.
        pbte = self.evaluate({"material": "PbTe", "core_diameter_nm": 5.0})["audit"]
        self.assertEqual(pbte["material"], "PbTe")
        self.assertEqual(pbte["conf_alpha_eV_nm2"], 0.0)
        self.assertIsNone(pbte["screened_brus_gap_eV"])
        self.assertAlmostEqual(pbte["bulk_gap_eV"], 0.1894, places=4)

    def test_cpu_total_atom_cap_across_all_topologies_and_edge_inputs(self):
        for topology in ("sc_necked", "110_edge", "square_2d", "honeycomb_2d", "single_qd", "perovskite_cube"):
            with self.subTest(topology=topology):
                extra = {"material": "CsPbBr3", "perovskite_n_uc": 6} if topology == "perovskite_cube" else {}
                result = self.evaluate({
                    "topology": topology,
                    "periodic_tiling": 2,
                    "core_diameter_nm": 3.4,
                    "shell_thickness_nm": 0.3,
                    **extra,
                })
                audit = result["audit"]
                self.assertLessEqual(audit["active_atoms_tiled"], 1800)
                expected = compute_tiled_cell_count(topology, audit["periodic_tiling"])
                self.assertEqual(audit["tiled_cell_count"], expected)
                if topology == "single_qd":
                    self.assertEqual(audit["tiled_cell_count"], 1)
                    self.assertEqual(audit["periodic_tiling"], 1)
                self.assertEqual(result["params"]["compute_device"], "cpu")
                self.assertIn(result["params"]["backend"], VALID_SOLVER_BACKENDS)
                self.assertNotEqual(result["params"]["backend"], "cuda:0")
        # 2D square_2d QD uses 3D sphere atom count (not wrongly capped at 8*n_uc^2 = 288).
        sq = self.evaluate({"topology": "square_2d", "n_uc": 6, "periodic_tiling": 2, "core_diameter_nm": 3.4, "shell_thickness_nm": 0.3})
        self.assertGreater(sq["audit"]["active_atoms_per_cell"], 288)
        self.assertLessEqual(sq["audit"]["active_atoms_tiled"], 1800)
        # Perovskite respects explicit perovskite_n_uc=3 (5 * 3^3 = 135 atoms).
        pv = self.evaluate({"material": "CsPbBr3", "topology": "perovskite_cube", "perovskite_n_uc": 3, "periodic_tiling": 1})
        self.assertEqual(pv["audit"]["n_uc"], 3)
        self.assertEqual(pv["audit"]["perovskite_n_uc"], 3)
        self.assertEqual(pv["audit"]["active_atoms_tiled"], 135)
        # Null, negative, and boolean parameters handled safely without crashing.
        for params in (
            {"n_uc": None},
            {"periodic_tiling": -2},
            {"n_uc": None, "periodic_tiling": -2},
            {"n_uc": True, "periodic_tiling": False},
            {"perovskite_n_uc": True, "topology": "perovskite_pm3m"},
        ):
            with self.subTest(params=params):
                audit = self.evaluate(params)["audit"]
                self.assertGreaterEqual(audit["active_atoms_tiled"], 0)
                self.assertLessEqual(audit["active_atoms_tiled"], 1800)

    def test_gpu_mock_never_sets_backend_to_cuda_zero(self):
        l4 = [GPUDeviceInfo(0, "cuda:0", "L4", 22.0, 21.8, "8.9", "mock")]
        res = self.evaluate({"requested_device": "cuda:0", "backend": "cuda:0"}, mock_gpus=l4)
        self.assertEqual(res["params"]["compute_device"], "cuda:0")
        self.assertIn(res["params"]["backend"], VALID_SOLVER_BACKENDS)
        self.assertNotEqual(res["params"]["backend"], "cuda:0")
        res2 = self.evaluate({"requested_device": "cuda:0", "backend": "kane8_pw"}, mock_gpus=l4)
        self.assertEqual(res2["params"]["compute_device"], "cuda:0")
        self.assertEqual(res2["params"]["backend"], "kane8_pw")

    def test_upload_budget_and_decimation(self):
        text = str(len(range(50000))) + "\ncomment\n" + "\n".join(f"H {i % 100} 0 0" for i in range(50000))
        result = self.evaluate({"active_source": "upload", "filename": "a.xyz", "structure_text": text})
        audit = result["audit"]
        self.assertEqual(audit["uploaded_n_atoms"], 50000)
        self.assertEqual(audit["required_active_atoms_tiled"], 50000)
        self.assertTrue(audit["solver_blocked_by_governor"])
        self.assertEqual(audit["active_atoms_tiled"], 0)
        self.assertTrue(any("Mount a CUDA GPU or downsample" in w for w in result["warnings"]))
        self.assertLessEqual(result["geometry"]["preview_atom_count"], 1800)
        small = self.evaluate({"active_source": "upload", "uploaded_n_atoms": 10})
        self.assertFalse(small["audit"]["solver_blocked_by_governor"])
        self.assertEqual(small["audit"]["active_atoms_tiled"], 10)
        self.assertEqual(small["audit"]["required_active_atoms_tiled"], 10)
        missing = self.evaluate({"active_source": "upload"})
        self.assertTrue(missing["audit"]["solver_blocked_by_governor"])
        self.assertEqual(missing["audit"]["active_atoms_tiled"], 0)

    def test_discrete_atom_guarantee_and_resolved_geometry_confinement(self):
        import inspect
        from kane3d.gpu_tb.qd_geometries import (
            atom_positions_A,
            build_2d_qdsl_mask,
            build_qdsl_mask,
            build_single_qd_mask,
        )
        from kane3d.gpu_tb.qd_geometries_necked import (
            evaluate_epitaxial_bond_sdf_nm,
            resolve_epitaxial_qdsl_geometry,
        )

        qdsl_leg_kw: dict[str, Any] = (
            {"neck_mode": "legacy_cylinder"}
            if "neck_mode" in inspect.signature(build_qdsl_mask).parameters
            else {}
        )
        qdsl2d_leg_kw: dict[str, Any] = (
            {"neck_mode": "legacy_cylinder"}
            if "neck_mode" in inspect.signature(build_2d_qdsl_mask).parameters
            else {}
        )

        # 1. Legacy cylinder QDSL: studio_audit discrete site count is a conservative upper bound
        #    on build_qdsl_mask (which only differs by optional 0-coordination surface pruning).
        res_leg = self.evaluate(
            {
                "topology": "sc_necked",
                "neck_mode": "legacy_cylinder",
                "n_uc": 4,
                "core_diameter_nm": 2.2,
                "shell_thickness_nm": 0.0,
                "neck_diameter_nm": 1.0,
            }
        )
        m_legacy = build_qdsl_mask(
            geometry="sc_necked",
            n=res_leg["audit"]["n_uc"],
            core_diameter_nm=2.2,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.0,
            a_ref_A=6.4615,
            **qdsl_leg_kw,
        )
        self.assertGreaterEqual(res_leg["audit"]["active_atoms_per_cell"], m_legacy.n_active_atoms)

        # 2. Epitaxial toroidal-meniscus QDSL: flares wider than straight cylinder (210 > 186 sites)
        #    and matches independent full-box discrete SDF site counting while staying <= 1800 tiled.
        res_epi = self.evaluate(
            {
                "topology": "sc_necked",
                "neck_mode": "epitaxial_contact",
                "n_uc": 4,
                "core_diameter_nm": 2.2,
                "shell_thickness_nm": 0.0,
                "neck_diameter_nm": 1.0,
            }
        )
        n_eff = res_epi["audit"]["n_uc"]
        diag_ind = resolve_epitaxial_qdsl_geometry(
            topology="sc_necked",
            core_diameter_nm=2.2,
            shell_thickness_nm=0.0,
            neck_diameter_nm=1.0,
            a0_A=6.4615,
            n_uc=n_eff,
            neck_mode="epitaxial_contact",
        )
        pos_nm = 0.1 * atom_positions_A((n_eff, n_eff, n_eff), 6.4615, "zincblende")
        L_nm = n_eff * 0.64615
        d_nm = (pos_nm - 0.5 * L_nm) - (
            ((pos_nm - 0.5 * L_nm) / L_nm).round() * L_nm
        )
        sdf_ind = evaluate_epitaxial_bond_sdf_nm(
            d_nm[..., 0], d_nm[..., 1], d_nm[..., 2], r_dot_nm=diag_ind.r_dot_eff_nm, diag=diag_ind
        )
        ind_sites = int((sdf_ind <= 1e-7).sum())
        self.assertEqual(res_epi["audit"]["active_atoms_per_cell"], ind_sites)
        self.assertGreater(res_epi["audit"]["active_atoms_per_cell"], m_legacy.n_active_atoms)
        self.assertLessEqual(res_epi["audit"]["active_atoms_tiled"], 1800)

        # 3. 2D Honeycomb (both default orthorhombic_4dot and rectangular_2dot, with/without necks)
        #    and 2D Square production-mask conservative upper-bound guarantees + <= 1800 tiled cap!
        res_hc_default = self.evaluate(
            {
                "topology": "honeycomb_2d",
                "neck_mode": "legacy_cylinder",
                "n_uc": 6,
                "core_diameter_nm": 2.2,
                "shell_thickness_nm": 0.0,
                "neck_diameter_nm": 0.0,
                "dot_shape": "sphere",
                "periodic_tiling": 2,
            }
        )
        self.assertLessEqual(res_hc_default["audit"]["active_atoms_tiled"], 1800)
        n_hc_def = res_hc_default["audit"]["n_uc"]
        d_hc_def = res_hc_default["audit"]["effective_core_diameter_nm"]
        m_hc_def = build_2d_qdsl_mask(
            geometry="honeycomb_2d",
            honeycomb_cell="orthorhombic_4dot",
            n=(n_hc_def, n_hc_def, n_hc_def),
            core_diameter_nm=d_hc_def,
            shell_thickness_nm=0.0,
            neck_diameter_nm=0.0,
            dot_shape="sphere",
            a_ref_A=6.4615,
            **qdsl2d_leg_kw,
        )
        self.assertGreaterEqual(res_hc_default["audit"]["active_atoms_per_cell"], m_hc_def.n_active_atoms)
        self.assertGreaterEqual(
            res_hc_default["audit"]["active_atoms_tiled"],
            m_hc_def.n_active_atoms * res_hc_default["audit"]["tiled_cell_count"],
        )

        for hc_variant in ("orthorhombic_4dot", "rectangular_2dot"):
            res_hc_neck = self.evaluate(
                {
                    "topology": "honeycomb_2d",
                    "honeycomb_cell": hc_variant,
                    "neck_mode": "legacy_cylinder",
                    "n_uc": 5,
                    "core_diameter_nm": 1.4,
                    "shell_thickness_nm": 0.0,
                    "neck_diameter_nm": 0.65,
                    "periodic_tiling": 2,
                }
            )
            self.assertLessEqual(res_hc_neck["audit"]["active_atoms_tiled"], 1800)
            n_v = res_hc_neck["audit"]["n_uc"]
            d_v = res_hc_neck["audit"]["effective_core_diameter_nm"]
            rn_v = 2.0 * float(res_hc_neck["geometry"]["r_neck_eff_nm"])
            m_hc_v = build_2d_qdsl_mask(
                geometry="honeycomb_2d",
                honeycomb_cell=hc_variant,
                n=(n_v, n_v, n_v),
                core_diameter_nm=d_v,
                shell_thickness_nm=0.0,
                neck_diameter_nm=rn_v,
                a_ref_A=6.4615,
                **qdsl2d_leg_kw,
            )
            self.assertGreaterEqual(res_hc_neck["audit"]["active_atoms_per_cell"], m_hc_v.n_active_atoms)

        # 4. Single QD conservative guarantee vs build_single_qd_mask
        res_sqd = self.evaluate({"topology": "single_qd", "n_uc": 4, "core_diameter_nm": 1.8, "shell_thickness_nm": 0.0})
        m_sqd = build_single_qd_mask(shape="sphere", n=4, core_diameter_nm=1.8, shell_thickness_nm=0.0, a_ref_A=6.4615)
        self.assertGreaterEqual(res_sqd["audit"]["active_atoms_per_cell"], m_sqd.n_active_atoms)

        # 5. Budget-induced dot scaling must drive confinement & Brus observables strictly (zero artificial floor!)
        oversized = self.evaluate(
            {"material": "HgTe/CdTe", "topology": "honeycomb_2d", "core_diameter_nm": 8.0, "shell_thickness_nm": 0.0, "neck_diameter_nm": 1.2}
        )
        d_resolved = 2.0 * float(oversized["geometry"]["r_core_eff_nm"])
        self.assertLess(d_resolved, 8.0)
        self.assertEqual(oversized["audit"]["effective_core_diameter_nm"], d_resolved)
        direct_at_resolved = self.evaluate(
            {"material": "HgTe/CdTe", "topology": "single_qd", "n_uc": 6, "core_diameter_nm": d_resolved, "shell_thickness_nm": 0.0}
        )
        self.assertAlmostEqual(
            oversized["audit"]["screened_brus_gap_eV"],
            direct_at_resolved["audit"]["screened_brus_gap_eV"],
            places=12,
        )

        from kane3d.web.studio_audit import compute_brus_exciton_correction

        extreme_shell = self.evaluate(
            {"material": "HgTe/CdTe", "topology": "sc_necked", "n_uc": 6, "core_diameter_nm": 0.4, "shell_thickness_nm": 10000.0}
        )
        d_ext = 2.0 * float(extreme_shell["geometry"]["r_core_eff_nm"])
        self.assertLess(d_ext, 1e-4)
        self.assertEqual(extreme_shell["audit"]["effective_core_diameter_nm"], d_ext)
        expected_brus_shift = float(compute_brus_exciton_correction(d_ext, 15.2)["net_shift_eV"])
        floored_brus_shift = float(compute_brus_exciton_correction(1e-4, 15.2)["net_shift_eV"])
        self.assertEqual(extreme_shell["audit"]["brus_shift_eV"], expected_brus_shift)
        self.assertNotAlmostEqual(extreme_shell["audit"]["brus_shift_eV"], floored_brus_shift, places=2)

    def test_invalid_params_and_environment_immutable(self):
        before = dict(os.environ)
        with self.assertRaises(ValueError):
            evaluate_studio_scene_and_audit([], **CPU)
        with self.assertRaises(ValueError):
            evaluate_studio_scene_and_audit({"active_source": "upload", "structure_text": "bad"}, **CPU)
        with self.assertRaises(ValueError):
            evaluate_studio_scene_and_audit({"topology": "unknown_topology"}, **CPU)
        with self.assertRaises(ValueError):
            evaluate_studio_scene_and_audit({"max_meniscus_gap_uc": True}, **CPU)
        result = self.evaluate({"requested_device": "cpu", "material": "HgTe/CdTe"})
        self.assertEqual(dict(os.environ), before)
        self.assertLess(result["audit"]["bulk_gap_eV"], 0)
        self.assertNotEqual(result["audit"]["material"], "PbTe")
        json.dumps(result, allow_nan=False)

    def test_minimum_cell_blocks_never_exceeds_cap(self):
        result = self.evaluate({"active_atoms_per_cell": 50000})
        self.assertTrue(result["audit"]["solver_blocked_by_governor"])
        self.assertLessEqual(result["audit"]["active_atoms_tiled"], 1800)


class LiveServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_studio_server("127.0.0.1", 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, response.getheader("Content-Type"), response.read()
        finally:
            conn.close()

    def raw_exchange(self, raw_request: bytes) -> tuple[int, dict[str, Any]]:
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as sock:
            sock.sendall(raw_request)
            chunks = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
        raw = b"".join(chunks)
        head, _, body = raw.partition(b"\r\n\r\n")
        status_line = head.split(b"\r\n", 1)[0].decode("ascii")
        status = int(status_line.split()[1])
        return status, json.loads(body.decode("utf-8"))

    def test_server_reuse_address_and_index_and_unknown(self):
        self.assertIsInstance(self.server, StudioHTTPServer)
        self.assertTrue(self.server.allow_reuse_address)
        status, content_type, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", content_type)
        self.assertIn(b"<html", body.lower())
        status, _, body = self.request("GET", "/missing")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"ok": False, "error": "Not found"})

    def test_hardware_stateless_and_environment(self):
        before = dict(os.environ)
        for device in ("cpu", "cuda:0", "auto"):
            status, _, body = self.request("GET", f"/api/hardware?device={device}")
            data = json.loads(body)
            self.assertEqual(status, 200)
            self.assertTrue(data["ok"])
            self.assertIn("HgTe/CdTe", data["materials"])
        self.assertEqual(dict(os.environ), before)

    def test_bad_json_keeps_connection_alive(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            conn.request("POST", "/api/evaluate", body=b"{bad json", headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            self.assertEqual(response.status, 400)
            self.assertFalse(json.loads(response.read())["ok"])
            conn.request("POST", "/api/evaluate", body=b'{"requested_device":"cpu"}', headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertTrue(json.loads(response.read())["ok"])
        finally:
            conn.close()

    def test_invalid_payloads_and_non_dict_json(self):
        for body in (
            b"[1, 2, 3]",
            b"null",
            b'"str"',
            b"123",
            b'{"active_source":"upload","filename":"a.xyz","structure_text":"bad"}',
            b'{"n_uc":NaN}',
            b'{"n_uc":Infinity}',
            b'{"n_uc":-Infinity}',
        ):
            with self.subTest(body=body):
                status, _, raw = self.request("POST", "/api/evaluate", body=body)
                self.assertEqual(status, 400)
                self.assertFalse(json.loads(raw)["ok"])

    def test_content_length_framing_edge_cases(self):
        # Missing Content-Length without Transfer-Encoding -> 400
        status, data = self.raw_exchange(b"POST /api/evaluate HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        self.assertEqual(status, 400)
        self.assertFalse(data["ok"])
        # Multiple / conflicting Content-Length headers -> 400
        for hdrs in (
            b"Content-Length: 2\r\nContent-Length: 4\r\n",
            b"Content-Length: 2\r\nContent-Length: 2\r\n",
            b"Content-Length: -5\r\n",
            b"Content-Length: +5\r\n",
            b"Content-Length: abc\r\n",
            b"Transfer-Encoding: chunked\r\nContent-Length: 2\r\n",
        ):
            with self.subTest(hdrs=hdrs):
                status, data = self.raw_exchange(
                    b"POST /api/evaluate HTTP/1.1\r\nHost: 127.0.0.1\r\n" + hdrs + b"\r\n{}"
                )
                self.assertEqual(status, 400)
                self.assertFalse(data["ok"])
        # 10 GB declared Content-Length without sending body -> immediate 413 JSON without hanging.
        status, data = self.raw_exchange(
            b"POST /api/evaluate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 10000000000\r\n\r\n"
        )
        self.assertEqual(status, 413)
        self.assertFalse(data["ok"])

    def test_payload_limit(self):
        payload = json.dumps({"requested_device": "cpu", "padding": "x" * (MAX_REQUEST_BODY_BYTES + 100)}).encode()
        status, content_type, raw = self.request("POST", "/api/evaluate", body=payload)
        self.assertEqual(status, 413)
        self.assertIn("application/json", content_type)
        self.assertEqual(json.loads(raw), {"ok": False, "error": "Payload exceeds 64 KiB limit (65536 bytes)."})
        # Exactly at the limit is accepted; the body remains valid JSON via whitespace.
        base = b'{"requested_device":"cpu"}'
        payload = base + b" " * (MAX_REQUEST_BODY_BYTES - len(base))
        self.assertEqual(self.request("POST", "/api/evaluate", body=payload)[0], 200)

    def test_chunked_limit_malformed_and_parse(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            conn.request("POST", "/api/evaluate", body=iter([b"x" * 70000]), encode_chunked=True)
            response = conn.getresponse()
            self.assertEqual(response.status, 413)
            self.assertFalse(json.loads(response.read())["ok"])
        finally:
            conn.close()
        # Malformed chunk sizes (+2, 0x2, zz) and malformed trailer header -> 400
        for bad_chunk in (
            b"+2\r\n{}\r\n0\r\n\r\n",
            b"0x2\r\n{}\r\n0\r\n\r\n",
            b"zz\r\n{}\r\n0\r\n\r\n",
            b"2\r\n{}\r\n0\r\nnot-a-valid-trailer\r\n\r\n",
        ):
            with self.subTest(bad_chunk=bad_chunk):
                status, data = self.raw_exchange(
                    b"POST /api/evaluate HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n" + bad_chunk
                )
                self.assertEqual(status, 400)
                self.assertFalse(data["ok"])
        # Valid chunked request with valid trailer -> 200
        good_chunk = b"1a\r\n{\"requested_device\":\"cpu\"}\r\n0\r\nX-Check: ok\r\n\r\n"
        status, data = self.raw_exchange(
            b"POST /api/evaluate HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n" + good_chunk
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        status, _, raw = self.request("POST", "/api/parse", body=json.dumps({"filename": "a.xyz", "content": "1\nc\nH 0 0 0"}))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["format_name"], "xyz")

    def test_concurrent_requests(self):
        before = dict(os.environ)
        def task(index):
            if index % 2:
                return self.request("GET", "/api/hardware?device=cpu")[0]
            return self.request("POST", "/api/evaluate", body=b'{"requested_device":"cpu","periodic_tiling":2}')[0]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(task, range(24)))
        self.assertEqual(set(statuses), {200})
        self.assertEqual(dict(os.environ), before)

    def test_print_limits_only(self):
        self.assertEqual(main(["--device", "cpu", "--print-limits-only"]), 0)


if __name__ == "__main__":
    unittest.main()
