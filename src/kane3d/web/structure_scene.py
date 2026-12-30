"""3D structure scene builders, multi-format structure parsers, and fast physics previews for kane3d Studio.

Generates JSON-serializable ``StructureScenePayload`` dictionaries
(``schema_version = "kane3d.studio_scene.v1"``) directly from real ``kane3d``
nanostructure builders (``qd_geometries``, ``block_sparse_stencil``,
``stencil_perovskite_cuda``, ``materials_library``, ``geometry.fields``,
``mechanics.elasticity``) and user-uploaded structure files
(``.xyz``/``.extxyz``, VASP ``POSCAR``/``CONTCAR``/``.vasp``, ``.cif``,
``.yaml``/``.yml``/``.json``).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
import yaml

from kane3d._reference_data import REFERENCE_ROOT
from kane3d.geometry.fields import SUPPORTED_MORPHOLOGIES, generate_composition_field
from kane3d.gpu_tb.block_sparse_stencil import (
    BlockSparseZincblendeStencil,
    build_analytic_radial_strain_q,
    resolve_block_size,
)
from kane3d.gpu_tb.qd_geometries import (
    PerovskiteMaskResult,
    QDMaskResult,
    SITE_CORE,
    SITE_SHELL,
    SITE_SURFACE,
    SITE_VACUUM,
    SUPPORTED_QD_SHAPES,
    atom_positions_A,
    auto_epitaxial_repeat,
    build_2d_qdsl_mask,
    build_disordered_cqd_supercrystal_mask,
    build_perovskite_nanocube_mask,
    build_perovskite_superlattice_mask,
    build_qdsl_mask,
    build_single_qd_mask,
)
from kane3d.gpu_tb.stencil_cuda import PRIMITIVE_BOND_OFFSETS, unpack_2bit
from kane3d.gpu_tb.stencil_perovskite_cuda import MatrixFreePerovskiteStencil
from kane3d.hamiltonians.atomistic_sk import ZincblendeSKParams
from kane3d.hamiltonians.materials_library import (
    ALL_MATERIAL_CARDS,
    PerovskiteSKParams,
    RocksaltSKParams,
    get_material_card,
    get_perovskite_card,
    make_zb_heterostructure,
    verify_bulk_bands,
)
from kane3d.materials.database import check_ellipticity, get_material_pair, list_presets as list_kane8_presets
from kane3d.mechanics.elasticity import equilibrium_residual, solve_3d_eshelby_strain
from kane3d.observables.auger_and_exciton import MATERIAL_EPS_INF, compute_brus_exciton_correction
from kane3d.schema.spec import GeometrySpec, SimulationSpec

SCENE_SCHEMA_VERSION: str = "kane3d.studio_scene.v1"
DEFAULT_MAX_RENDER_ATOMS: int = 36_000
MAX_RENDER_BONDS: int = 48_000

RENDER_CQD: str = "/renders/cqd_render_cqd_superlattice.png"
RENDER_PEROVSKITE: str = "/renders/cqd_render_perovskite_cspbbr3.png"
RENDER_2D_HONEYCOMB: str = "/renders/cqd_render_2d_honeycomb_pbse.png"
RENDER_METHODOLOGY: str = "/renders/cqd_render_methodology_visual.png"

# Element visual metadata: (hex_color, covalent_radius_A, role)
_ELEMENT_STYLE: Dict[str, Tuple[str, float, str]] = {
    "Hg": ("#60a5fa", 1.32, "cation"),
    "Cd": ("#f59e0b", 1.44, "cation"),
    "Zn": ("#a78bfa", 1.22, "cation"),
    "Pb": ("#64748b", 1.46, "cation"),
    "Sn": ("#94a3b8", 1.39, "cation"),
    "In": ("#ec4899", 1.42, "cation"),
    "Ga": ("#f472b6", 1.22, "cation"),
    "Cs": ("#a855f7", 1.85, "a_site"),
    "Te": ("#fb923c", 1.38, "anion"),
    "Se": ("#34d399", 1.20, "anion"),
    "S": ("#facc15", 1.05, "anion"),
    "As": ("#c084fc", 1.19, "anion"),
    "P": ("#fb7185", 1.07, "anion"),
    "Sb": ("#d97706", 1.39, "anion"),
    "Br": ("#f97316", 1.20, "anion"),
    "I": ("#8b5cf6", 1.39, "anion"),
    "Cl": ("#22c55e", 1.02, "anion"),
    "F": ("#4ade80", 0.64, "anion"),
    "O": ("#ef4444", 0.66, "anion"),
    "Si": ("#38bdf8", 1.11, "bulk"),
    "Ge": ("#0ea5e9", 1.20, "bulk"),
    "C": ("#475569", 0.76, "ligand"),
    "N": ("#3b82f6", 0.71, "ligand"),
    "H": ("#e2e8f0", 0.31, "ligand"),
    "HgTe": ("#38bdf8", 2.20, "core"),
    "Interface": ("#fbbf24", 1.80, "interface"),
    "QD": ("#38bdf8", 4.00, "dot"),
}

_OCTAHEDRA_COLORS: Dict[str, str] = {
    "Br": "#22d3ee",
    "I": "#a855f7",
    "Cl": "#4ade80",
    "F": "#38bdf8",
}

_ZB_CATIONS = {"Hg", "Cd", "Zn", "In", "Ga", "Al"}
_ZB_ANIONS = {"Te", "Se", "S", "As", "P", "Sb"}
_RS_CATIONS = {"Pb", "Sn"}
_HALOGENS = {"Br", "I", "Cl", "F"}
_A_SITES = {"Cs", "Rb", "K"}

_GIB = float(1024 ** 3)
_BENCH_CACHE: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Preset Catalog (all 10 handled kane3d nanostructure system archetypes)
# ---------------------------------------------------------------------------

PRESET_SYSTEMS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "single_qd_hgte",
        "title": "Single Colloidal Quantum Dot",
        "subtitle": "Faceted colloidal nanocrystal in vacuum (HgTe, PbS, PbSe, PbTe, CdSe, InAs) with B=4 void skipping",
        "category": "Single Nanocrystal",
        "system_kind": "single_qd",
        "lattice": "zincblende",
        "render_image": RENDER_CQD,
        "defaults": {
            "material": "HgTe_sp3d5s_star",
            "shape": "truncated_octahedron",
            "core_diameter_nm": 3.2,
            "n": 8,
        },
        "controls": [
            {
                "name": "material",
                "label": "Material Card",
                "type": "select",
                "options": ["HgTe_sp3d5s_star", "HgTe", "PbS", "PbSe", "PbTe", "CdSe", "CdSe_sp3d5s_star", "InAs"],
                "default": "HgTe_sp3d5s_star",
            },
            {
                "name": "shape",
                "label": "Facet Shape",
                "type": "select",
                "options": list(SUPPORTED_QD_SHAPES),
                "default": "truncated_octahedron",
            },
            {
                "name": "core_diameter_nm",
                "label": "Core Diameter",
                "type": "slider",
                "min": 1.4,
                "max": 4.8,
                "step": 0.2,
                "unit": "nm",
                "default": 3.2,
            },
            {
                "name": "n",
                "label": "Supercell Box n",
                "type": "slider",
                "min": 6,
                "max": 12,
                "step": 2,
                "unit": "uc",
                "default": 8,
            },
        ],
    },
    {
        "id": "core_shell_cdse_zns",
        "title": "2-Anion Core/Shell QD + Eshelby Strain",
        "subtitle": "True two-anion CdSe/ZnS or HgTe/CdTe core/shell nanocrystal with analytic Lamé-Eshelby radial strain",
        "category": "Core/Shell Heterostructure",
        "system_kind": "core_shell_qd",
        "lattice": "zincblende",
        "render_image": RENDER_CQD,
        "defaults": {
            "pair": "CdSe/ZnS",
            "shape": "sphere",
            "core_diameter_nm": 2.8,
            "shell_thickness_nm": 0.7,
            "n": 8,
        },
        "controls": [
            {
                "name": "pair",
                "label": "Core/Shell Pair",
                "type": "select",
                "options": ["CdSe/ZnS", "HgTe/CdTe", "InAs/GaAs", "CdSe/ZnSe"],
                "default": "CdSe/ZnS",
            },
            {
                "name": "shape",
                "label": "Nanocrystal Shape",
                "type": "select",
                "options": ["sphere", "truncated_octahedron", "cuboctahedron", "cube", "truncated_cube"],
                "default": "sphere",
            },
            {
                "name": "core_diameter_nm",
                "label": "Core Diameter",
                "type": "slider",
                "min": 1.4,
                "max": 3.8,
                "step": 0.2,
                "unit": "nm",
                "default": 2.8,
            },
            {
                "name": "shell_thickness_nm",
                "label": "Shell Thickness",
                "type": "slider",
                "min": 0.3,
                "max": 1.2,
                "step": 0.1,
                "unit": "nm",
                "default": 0.7,
            },
            {
                "name": "n",
                "label": "Supercell Box n",
                "type": "slider",
                "min": 6,
                "max": 12,
                "step": 2,
                "unit": "uc",
                "default": 8,
            },
        ],
    },
    {
        "id": "qdsl_3d_necked",
        "title": "3D Periodic Necked QDSL",
        "subtitle": "2x2x2 periodic crystal of epitaxially necked quantum dots (sc_necked, 200_cage, 110_edge)",
        "category": "3D Superlattice",
        "system_kind": "qdsl_3d",
        "lattice": "zincblende",
        "render_image": RENDER_CQD,
        "defaults": {
            "material": "HgTe/CdTe",
            "geometry": "sc_necked",
            "neck_mode": "epitaxial_contact",
            "core_diameter_nm": 2.6,
            "neck_diameter_nm": 1.2,
            "vacuum_pores": True,
            "tile_copies": 2,
            "n": 6,
        },
        "controls": [
            {
                "name": "material",
                "label": "Material",
                "type": "select",
                "options": ["HgTe/CdTe", "PbTe", "HgTe", "PbSe"],
                "default": "HgTe/CdTe",
            },
            {
                "name": "geometry",
                "label": "Neck Topology",
                "type": "select",
                "options": ["sc_necked", "200_cage", "110_edge"],
                "default": "sc_necked",
            },
            {
                "name": "neck_mode",
                "label": "Neck Model",
                "type": "select",
                "options": ["epitaxial_contact", "legacy_cylinder"],
                "default": "epitaxial_contact",
            },
            {
                "name": "core_diameter_nm",
                "label": "Dot Diameter",
                "type": "slider",
                "min": 1.6,
                "max": 3.6,
                "step": 0.2,
                "unit": "nm",
                "default": 2.6,
            },
            {
                "name": "neck_diameter_nm",
                "label": "Neck Diameter",
                "type": "slider",
                "min": 0.0,
                "max": 2.0,
                "step": 0.2,
                "unit": "nm",
                "default": 1.2,
            },
            {
                "name": "vacuum_pores",
                "label": "Vacuum Pores",
                "type": "toggle",
                "default": True,
            },
            {
                "name": "tile_copies",
                "label": "Periodic Tiling",
                "type": "slider",
                "min": 1,
                "max": 3,
                "step": 1,
                "unit": "cells",
                "default": 2,
            },
        ],
    },
    {
        "id": "qdsl_2d_square",
        "title": "2D Square Epitaxial QDSL",
        "subtitle": "2D square PbSe/HgTe truncated-cube nanocrystal superlattice with {100} necks (Kalesaki 2013)",
        "category": "2D Superlattice",
        "system_kind": "qdsl_2d_square",
        "lattice": "rocksalt",
        "render_image": RENDER_2D_HONEYCOMB,
        "defaults": {
            "material": "PbSe",
            "core_diameter_nm": 2.0,
            "neck_diameter_nm": 0.9,
            "dot_shape": "truncated_cube",
            "tile_xy": 2,
        },
        "controls": [
            {
                "name": "material",
                "label": "Material",
                "type": "select",
                "options": ["PbSe", "PbS", "HgTe", "CdSe"],
                "default": "PbSe",
            },
            {
                "name": "core_diameter_nm",
                "label": "Dot Diameter",
                "type": "slider",
                "min": 1.4,
                "max": 2.8,
                "step": 0.2,
                "unit": "nm",
                "default": 2.0,
            },
            {
                "name": "neck_diameter_nm",
                "label": "Neck Diameter",
                "type": "slider",
                "min": 0.0,
                "max": 1.6,
                "step": 0.1,
                "unit": "nm",
                "default": 0.9,
            },
            {
                "name": "dot_shape",
                "label": "Dot Shape",
                "type": "select",
                "options": ["truncated_cube", "sphere", "cube"],
                "default": "truncated_cube",
            },
            {
                "name": "tile_xy",
                "label": "In-Plane Tiling",
                "type": "slider",
                "min": 1,
                "max": 3,
                "step": 1,
                "unit": "tiles",
                "default": 2,
            },
        ],
    },
    {
        "id": "qdsl_2d_honeycomb",
        "title": "2D Honeycomb Dirac-Cone QDSL",
        "subtitle": "3-fold-coordinated honeycomb PbSe / HgTe nanocrystal superlattice with Dirac minibands (Kalesaki 2014 / Beugeling 2015)",
        "category": "2D Superlattice",
        "system_kind": "qdsl_2d_honeycomb",
        "lattice": "rocksalt",
        "render_image": RENDER_2D_HONEYCOMB,
        "defaults": {
            "material": "PbSe",
            "core_diameter_nm": 1.8,
            "neck_diameter_nm": 0.85,
            "buckling_nm": 0.0,
            "dot_shape": "truncated_cube",
            "tile_xy": 2,
        },
        "controls": [
            {
                "name": "material",
                "label": "Material",
                "type": "select",
                "options": ["PbSe", "HgTe", "CdSe", "PbS"],
                "default": "PbSe",
            },
            {
                "name": "core_diameter_nm",
                "label": "Dot Diameter",
                "type": "slider",
                "min": 1.4,
                "max": 2.4,
                "step": 0.2,
                "unit": "nm",
                "default": 1.8,
            },
            {
                "name": "neck_diameter_nm",
                "label": "Neck Diameter",
                "type": "slider",
                "min": 0.0,
                "max": 1.4,
                "step": 0.05,
                "unit": "nm",
                "default": 0.85,
            },
            {
                "name": "buckling_nm",
                "label": "Silicene Buckling",
                "type": "slider",
                "min": 0.0,
                "max": 0.6,
                "step": 0.1,
                "unit": "nm",
                "default": 0.0,
            },
            {
                "name": "tile_xy",
                "label": "In-Plane Tiling",
                "type": "slider",
                "min": 1,
                "max": 2,
                "step": 1,
                "unit": "tiles",
                "default": 2,
            },
        ],
    },
    {
        "id": "perovskite_cspbbr3_cube",
        "title": "Cubic Pm-3m Perovskite Nanocube",
        "subtitle": "CsPbX3 (Br/I/Cl) nanocube with corner-sharing [PbX6] octahedra and Cs A-site cages (Nestoklon 2023)",
        "category": "Halide Perovskite",
        "system_kind": "perovskite_nanocube",
        "lattice": "perovskite_pm3m",
        "render_image": RENDER_PEROVSKITE,
        "defaults": {
            "material": "CsPbBr3",
            "n_uc": 4,
            "termination": "x_terminated",
        },
        "controls": [
            {
                "name": "material",
                "label": "Perovskite Card",
                "type": "select",
                "options": ["CsPbBr3", "CsPbI3", "CsPbCl3"],
                "default": "CsPbBr3",
            },
            {
                "name": "n_uc",
                "label": "Cube Size (Pb planes)",
                "type": "slider",
                "min": 2,
                "max": 7,
                "step": 1,
                "unit": "uc",
                "default": 4,
            },
            {
                "name": "termination",
                "label": "Surface Termination",
                "type": "select",
                "options": ["x_terminated", "pb_terminated", "bx3_stoichiometric"],
                "default": "x_terminated",
            },
        ],
    },
    {
        "id": "perovskite_cspbbr3_sl",
        "title": "3D Perovskite Nanocube Superlattice",
        "subtitle": "Coupled 2x2x2 cubic Pm-3m CsPbBr3 nanocube superlattice with [PbBr6] octahedra and B=4 void skipping",
        "category": "Halide Perovskite",
        "system_kind": "perovskite_superlattice",
        "lattice": "perovskite_pm3m",
        "render_image": RENDER_PEROVSKITE,
        "defaults": {
            "material": "CsPbBr3",
            "n_cubes_per_axis": 2,
            "cube_n_pb": 4,
            "gap_cells": 4,
            "neck_width_cells": 1,
            "termination": "pb_terminated",
        },
        "controls": [
            {
                "name": "material",
                "label": "Perovskite Card",
                "type": "select",
                "options": ["CsPbBr3", "CsPbI3", "CsPbCl3"],
                "default": "CsPbBr3",
            },
            {
                "name": "cube_n_pb",
                "label": "Cube Edge (Pb planes)",
                "type": "slider",
                "min": 3,
                "max": 5,
                "step": 1,
                "unit": "uc",
                "default": 4,
            },
            {
                "name": "gap_cells",
                "label": "Inter-Cube Pore Gap",
                "type": "slider",
                "min": 2,
                "max": 4,
                "step": 1,
                "unit": "uc",
                "default": 4,
            },
            {
                "name": "neck_width_cells",
                "label": "Epitaxial Neck Width",
                "type": "slider",
                "min": 0,
                "max": 2,
                "step": 1,
                "unit": "uc",
                "default": 1,
            },
            {
                "name": "termination",
                "label": "Termination",
                "type": "select",
                "options": ["pb_terminated", "x_terminated", "bx3_stoichiometric"],
                "default": "pb_terminated",
            },
        ],
    },
    {
        "id": "disordered_cqd_film",
        "title": "Disordered 3x3x3 CQD Supercrystal",
        "subtitle": "Polydisperse neck-percolated HgTe/CdTe supercrystal with real B=4 block-sparse void skipping & Eshelby radial strain",
        "category": "Disordered Film",
        "system_kind": "disordered_cqd_film",
        "lattice": "zincblende",
        "render_image": RENDER_CQD,
        "defaults": {
            "pair": "HgTe/CdTe",
            "n_dots_per_axis": 3,
            "n": 16,
            "core_diameter_nm": 1.65,
            "shell_thickness_nm": 0.25,
            "neck_diameter_nm": 0.65,
            "polydispersity_sigma": 0.10,
            "neck_prob": 0.70,
            "vacuum_pores": True,
            "seed": 42,
        },
        "controls": [
            {
                "name": "pair",
                "label": "Material Pair",
                "type": "select",
                "options": ["HgTe/CdTe", "CdSe/ZnS", "InAs/GaAs"],
                "default": "HgTe/CdTe",
            },
            {
                "name": "polydispersity_sigma",
                "label": "Polydispersity sigma",
                "type": "slider",
                "min": 0.0,
                "max": 0.20,
                "step": 0.02,
                "unit": "",
                "default": 0.10,
            },
            {
                "name": "neck_prob",
                "label": "Neck Percolation p",
                "type": "slider",
                "min": 0.0,
                "max": 1.0,
                "step": 0.05,
                "unit": "",
                "default": 0.70,
            },
            {
                "name": "vacuum_pores",
                "label": "Vacuum Pores (B=4 Skip)",
                "type": "toggle",
                "default": True,
            },
            {
                "name": "seed",
                "label": "Disorder Seed",
                "type": "slider",
                "min": 1,
                "max": 99,
                "step": 1,
                "unit": "",
                "default": 42,
            },
        ],
    },
    {
        "id": "trap_qd_supercrystal",
        "title": "Oversized 1.38x Trap-QD Supercrystal",
        "subtitle": "Red-shifted 1.38x oversized trap dot embedded in a 3x3x3 coupled HgTe/CdTe film (93.7% hole / 74.3% electron trap localization)",
        "category": "Disordered Film",
        "system_kind": "trap_qd_supercrystal",
        "lattice": "zincblende",
        "render_image": RENDER_CQD,
        "defaults": {
            "n_dots_per_axis": 3,
            "n": 12,
            "trap_dot_scale": 1.38,
            "polydispersity_sigma": 0.05,
            "neck_prob": 0.85,
            "vacuum_pores": True,
            "seed": 7,
        },
        "controls": [
            {
                "name": "trap_dot_scale",
                "label": "Trap Dot Scale",
                "type": "slider",
                "min": 1.15,
                "max": 1.55,
                "step": 0.02,
                "unit": "x",
                "default": 1.38,
            },
            {
                "name": "polydispersity_sigma",
                "label": "Host Polydispersity",
                "type": "slider",
                "min": 0.0,
                "max": 0.14,
                "step": 0.01,
                "unit": "",
                "default": 0.05,
            },
            {
                "name": "neck_prob",
                "label": "Neck Percolation p",
                "type": "slider",
                "min": 0.2,
                "max": 1.0,
                "step": 0.05,
                "unit": "",
                "default": 0.85,
            },
            {
                "name": "vacuum_pores",
                "label": "Vacuum Pores",
                "type": "toggle",
                "default": True,
            },
        ],
    },
    {
        "id": "continuum_kane8_cage",
        "title": "Continuum 8-Band Kane k·p Cage",
        "subtitle": "Spurious-free Burt-Foreman 3D composition field & anisotropic Khachaturyan-Eshelby Pikus-Bir strain",
        "category": "Continuum k·p",
        "system_kind": "continuum_kane8",
        "lattice": "continuum_3d",
        "render_image": RENDER_METHODOLOGY,
        "defaults": {
            "material_preset": "hgte_cdte_novik_2005",
            "morphology": "200_cage",
            "a_nm": 14.0,
            "xbar": 0.25,
            "w_inter_nm": 0.6,
            "grid_n": 20,
            "pw_cutoff_M": 4,
        },
        "controls": [
            {
                "name": "morphology",
                "label": "3D Morphology",
                "type": "select",
                "options": ["200_cage", "110_edge", "spherical_qd", "1d_qw", "triple_neck", "111_corner", "tetrahedral_qd"],
                "default": "200_cage",
            },
            {
                "name": "material_preset",
                "label": "Kane-8 Material Preset",
                "type": "select",
                "options": ["hgte_cdte_novik_2005", "hgte_cdte_beugeling_2026"],
                "default": "hgte_cdte_novik_2005",
            },
            {
                "name": "a_nm",
                "label": "Supercell Period a",
                "type": "slider",
                "min": 8.0,
                "max": 22.0,
                "step": 1.0,
                "unit": "nm",
                "default": 14.0,
            },
            {
                "name": "xbar",
                "label": "Barrier Fraction x_bar",
                "type": "slider",
                "min": 0.10,
                "max": 0.65,
                "step": 0.05,
                "unit": "",
                "default": 0.25,
            },
            {
                "name": "w_inter_nm",
                "label": "Interface Width w_inter",
                "type": "slider",
                "min": 0.1,
                "max": 1.4,
                "step": 0.1,
                "unit": "nm",
                "default": 0.6,
            },
            {
                "name": "pw_cutoff_M",
                "label": "Plane-Wave Cutoff M",
                "type": "slider",
                "min": 3,
                "max": 8,
                "step": 1,
                "unit": "",
                "default": 4,
            },
        ],
    },
)

_PRESET_BY_ID: Dict[str, Dict[str, Any]] = {p["id"]: p for p in PRESET_SYSTEMS}


# ---------------------------------------------------------------------------
# Archived Benchmark Loader (Zero-Cheat: direct read from JSON artifacts)
# ---------------------------------------------------------------------------

def _load_archived_benchmarks() -> Dict[str, Any]:
    global _BENCH_CACHE
    if _BENCH_CACHE is not None:
        return _BENCH_CACHE

    v21_dir = REFERENCE_ROOT / "v2_1_outputs"
    loop3_path = REFERENCE_ROOT / "loop3_outputs" / "public_anchors.json"
    out: Dict[str, Any] = {}

    file_map = {
        "p1_cuda_parity": v21_dir / "p1_cuda_parity_v21.json",
        "dense_m7_jax": v21_dir / "bench_dense_m7_jax.json",
        "track_a1": v21_dir / "track_a1_blocksparse_134m_physics.json",
        "track_a2": v21_dir / "track_a2_hutchpp_and_adjoints.json",
        "track_a3": v21_dir / "track_a3_multimaterial_qd_and_chebfd.json",
        "track_b": v21_dir / "track_b_multiscale_10k_qd_pipeline.json",
    }
    for key, path in file_map.items():
        if path.is_file():
            try:
                out[key] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                out[key] = None
        else:
            out[key] = None

    # Public published Loop-3 anchors only (strictly exclude non-public anchor keys)
    if loop3_path.is_file():
        try:
            raw_l3 = json.loads(loop3_path.read_text(encoding="utf-8"))
            out["loop3_public_anchors"] = {
                "schema": raw_l3.get("schema"),
                "anchor1_1d_qw_kdotpy_konig": raw_l3.get("anchor1_1d_qw_kdotpy_konig"),
                "anchor2_3d_spherical_qd_ruili_hagedelerue": raw_l3.get(
                    "anchor2_3d_spherical_qd_ruili_hagedelerue"
                ),
            }
        except Exception:
            out["loop3_public_anchors"] = None
    else:
        out["loop3_public_anchors"] = None

    _BENCH_CACHE = out
    return out


# ---------------------------------------------------------------------------
# Pure Geometry, Stoichiometry, Palette, Bond & Macro-Block Helpers
# ---------------------------------------------------------------------------

def _round_vec3(arr: np.ndarray, decimals: int = 4) -> List[List[float]]:
    if arr.size == 0:
        return []
    return np.round(arr.astype(np.float64, copy=False), decimals).tolist()


def _round_1d(arr: np.ndarray, decimals: int = 4) -> List[float]:
    if arr.size == 0:
        return []
    return np.round(arr.astype(np.float64, copy=False), decimals).tolist()


def _sig6(val: float) -> float:
    """Format a finite float to 6 significant digits so tiny byte-scale GiB values stay non-zero."""
    f = float(val)
    if f == 0.0 or not math.isfinite(f):
        return 0.0
    return float(f"{f:.6g}")


def _element_meta(symbol: str) -> Tuple[str, float, str]:
    if symbol in _ELEMENT_STYLE:
        return _ELEMENT_STYLE[symbol]
    # Deterministic vivid fallback color for arbitrary elements
    h = sum(ord(ch) * (i + 17) for i, ch in enumerate(symbol)) % 360
    # Convert simple HSL (s=0.65, l=0.58) to hex
    c = (1.0 - abs(2.0 * 0.58 - 1.0)) * 0.65
    x = c * (1.0 - abs((h / 60.0) % 2.0 - 1.0))
    m = 0.58 - 0.5 * c
    if h < 60:
        r, g, b = c, x, 0.0
    elif h < 120:
        r, g, b = x, c, 0.0
    elif h < 180:
        r, g, b = 0.0, c, x
    elif h < 240:
        r, g, b = 0.0, x, c
    elif h < 300:
        r, g, b = x, 0.0, c
    else:
        r, g, b = c, 0.0, x
    hex_col = f"#{int((r + m) * 255):02x}{int((g + m) * 255):02x}{int((b + m) * 255):02x}"
    return (hex_col, 1.25, "atom")


def _build_species_palette(
    symbols: Sequence[str],
    exact_counts: Optional[Mapping[str, int]] = None,
) -> Tuple[List[int], List[Dict[str, Any]], Dict[str, int]]:
    sym_to_id: Dict[str, int] = {}
    rendered_counts: Dict[str, int] = {}
    species_ids: List[int] = []

    for sym in symbols:
        sid = sym_to_id.get(sym)
        if sid is None:
            sid = len(sym_to_id)
            sym_to_id[sym] = sid
            rendered_counts[sym] = 0
        rendered_counts[sym] += 1
        species_ids.append(sid)

    counts_out: Dict[str, int] = dict(exact_counts) if exact_counts is not None else dict(rendered_counts)
    palette: List[Dict[str, Any]] = []
    for sym, sid in sym_to_id.items():
        color, radius, role = _element_meta(sym)
        palette.append(
            {
                "id": int(sid),
                "symbol": str(sym),
                "color": color,
                "radius_A": float(radius),
                "role": role,
                "count": int(counts_out.get(sym, rendered_counts[sym])),
                "count_rendered": int(rendered_counts[sym]),
            }
        )
    return species_ids, palette, counts_out


def _build_region_table(regions: Sequence[str]) -> Tuple[List[int], List[str]]:
    order_pref = ["core", "trap", "interface_1ml", "neck", "shell", "surface", "spectator_a_site", "bulk"]
    present = set(regions)
    labels = [r for r in order_pref if r in present]
    for r in regions:
        if r not in labels:
            labels.append(r)
    label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    return [label_to_id[r] for r in regions], labels


def _compute_bonds_kdtree(
    positions_A: np.ndarray,
    *,
    cutoff_A: float,
    min_dist_A: float = 0.5,
    max_bonds: int = MAX_RENDER_BONDS,
    species_ids: Optional[Sequence[int]] = None,
    heteropolar_only: bool = False,
) -> Dict[str, Any]:
    n = int(len(positions_A))
    if n < 2 or cutoff_A <= min_dist_A:
        return {"count": 0, "pairs": []}

    tree = cKDTree(positions_A)
    raw_pairs = tree.query_pairs(r=float(cutoff_A), output_type="ndarray")
    if raw_pairs.size == 0:
        return {"count": 0, "pairs": []}

    i_idx = raw_pairs[:, 0]
    j_idx = raw_pairs[:, 1]
    d2 = np.sum((positions_A[j_idx] - positions_A[i_idx]) ** 2, axis=1)
    keep = d2 >= (min_dist_A * min_dist_A)

    if heteropolar_only and species_ids is not None:
        sp = np.asarray(species_ids, dtype=np.int32)
        keep &= sp[i_idx] != sp[j_idx]

    pairs = raw_pairs[keep]
    if len(pairs) > max_bonds:
        # Uniform stride cap preserving global bond skeleton
        stride = max(1, int(math.ceil(len(pairs) / float(max_bonds))))
        pairs = pairs[::stride][:max_bonds]

    return {
        "count": int(len(pairs)),
        "pairs": pairs.astype(int).tolist(),
    }


def _subsample_atoms(
    positions_A: np.ndarray,
    symbols: List[str],
    regions: List[str],
    strain_pct: np.ndarray,
    max_render_atoms: int,
) -> Tuple[np.ndarray, List[str], List[str], np.ndarray, bool]:
    n = int(len(positions_A))
    cap = max(16, int(max_render_atoms))
    if n <= cap:
        return positions_A, symbols, regions, strain_pct, False

    idx = np.linspace(0, n - 1, cap, dtype=np.int64)
    return (
        positions_A[idx],
        [symbols[int(i)] for i in idx],
        [regions[int(i)] for i in idx],
        strain_pct[idx],
        True,
    )


def _compute_cartesian_macro_blocks(
    positions_A: np.ndarray,
    box_A: Tuple[float, float, float],
    grid_blocks: Tuple[int, int, int],
    *,
    stencil_report: Optional[Mapping[str, Any]] = None,
    block_size_label: int = 4,
    origin_A: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Dict[str, Any]:
    """Compute Cartesian macro-block occupancy cubes for Three.js B=4 overlay."""
    nbx, nby, nbz = (max(1, int(g)) for g in grid_blocks)
    Lx, Ly, Lz = (max(1e-6, float(v)) for v in box_A)
    ox, oy, oz = (float(v) for v in origin_A)
    ex, ey, ez = Lx / nbx, Ly / nby, Lz / nbz

    occ = np.zeros((nbx, nby, nbz), dtype=bool)
    if len(positions_A) > 0:
        ix = np.clip(np.floor((positions_A[:, 0] - ox) / ex).astype(np.int32), 0, nbx - 1)
        iy = np.clip(np.floor((positions_A[:, 1] - oy) / ey).astype(np.int32), 0, nby - 1)
        iz = np.clip(np.floor((positions_A[:, 2] - oz) / ez).astype(np.int32), 0, nbz - 1)
        occ[ix, iy, iz] = True

    active_centers: List[List[float]] = []
    void_centers: List[List[float]] = []
    for bx in range(nbx):
        cx = round(ox + (bx + 0.5) * ex, 4)
        for by in range(nby):
            cy = round(oy + (by + 0.5) * ey, 4)
            for bz in range(nbz):
                cz = round(oz + (bz + 0.5) * ez, 4)
                if occ[bx, by, bz]:
                    active_centers.append([cx, cy, cz])
                else:
                    void_centers.append([cx, cy, cz])

    n_total = nbx * nby * nbz
    n_act = len(active_centers)
    n_void = len(void_centers)
    cart_void_frac = float(n_void) / float(max(1, n_total))

    if stencil_report is not None:
        vram_saving_pct = float(
            stencil_report.get("vram_saving_pct", 100.0 * float(stencil_report.get("void_block_fraction", cart_void_frac)))
        )
        stencil_void_frac = float(stencil_report.get("void_block_fraction", cart_void_frac))
        stencil_n_occ = int(stencil_report.get("n_occ_blocks", n_act))
        stencil_n_total = int(stencil_report.get("n_total_blocks", n_total))
        stencil_n_void = int(stencil_report.get("n_void_blocks", max(0, stencil_n_total - stencil_n_occ)))
        eff_bs = int(stencil_report.get("block_size") or block_size_label)
    else:
        vram_saving_pct = 100.0 * cart_void_frac
        stencil_void_frac = cart_void_frac
        stencil_n_occ = n_act
        stencil_n_total = n_total
        stencil_n_void = n_void
        eff_bs = int(block_size_label)

    return {
        "enabled": True,
        "block_size": eff_bs,
        "block_grid_shape": [nbx, nby, nbz],
        "block_extents_A": [round(ex, 4), round(ey, 4), round(ez, 4)],
        "n_total_blocks": int(n_total),
        "n_active_blocks": int(n_act),
        "n_void_blocks": int(n_void),
        "void_fraction": round(cart_void_frac, 4),
        "stencil_n_total_blocks": int(stencil_n_total),
        "stencil_n_active_blocks": int(stencil_n_occ),
        "stencil_n_void_blocks": int(stencil_n_void),
        "stencil_void_fraction": round(stencil_void_frac, 4),
        "vram_saving_pct": round(max(0.0, vram_saving_pct), 2),
        "active_centers_A": active_centers,
        "void_centers_A": void_centers,
    }


def _estimate_csr_and_kane3d_memory(
    *,
    hilbert_dim_box: int,
    hilbert_dim_alloc: int,
    nnz_per_row: float,
    mask_bytes: int = 0,
    two_vec_override_gib: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Return ``(csr_c128_gib, kane3d_2vec_gib, memory_compression_x)``."""
    dim_box = max(1, int(hilbert_dim_box))
    dim_alloc = max(1, int(hilbert_dim_alloc))
    nnz = int(round(dim_box * float(nnz_per_row)))
    idx_bytes = 8 if nnz >= (1 << 31) else 4
    csr_bytes = nnz * (16 + idx_bytes) + (dim_box + 1) * idx_bytes
    csr_gib = float(csr_bytes) / _GIB
    if two_vec_override_gib is not None and two_vec_override_gib > 0.0:
        kane_gib = float(two_vec_override_gib)
    else:
        # 2 complex64 state vectors (8 B/entry) + compact bit-packed mask metadata
        kane_gib = float(2 * dim_alloc * 8 + mask_bytes) / _GIB
    comp_x = csr_gib / max(kane_gib, 1e-12)
    return csr_gib, kane_gib, comp_x


def _nnz_per_row_for_model(lattice: str, basis: str) -> float:
    b = basis.strip().lower()
    if lattice == "perovskite_pm3m":
        return 32.0 if "d5" in b else 18.0
    if lattice == "rocksalt":
        if b == "sp3":
            return 32.0  # 6 NN + 12 NNN
        return 60.0      # 6 NN sp3d5s*
    if lattice == "zincblende":
        if "d5" in b:
            return 44.0
        return 19.8      # Exact pruned 1NN sp3s*+SOC from Track A1 benchmark
    return 24.0


def _decode_blocksparse_atom_strain_pct(
    stencil: BlockSparseZincblendeStencil,
    bond_strain_q: np.ndarray,
    strain_scale_max: float,
    eta: float = 2.0,
) -> np.ndarray:
    """Decode compact ``int8`` Harrison ``bond_strain_q`` to per-atom signed strain ``(%)`` on dense ``(N1, N2, N0, 2)``."""
    n1, n2, n0 = stencil.grid_shape
    bs = stencil.block_size
    bs3 = stencil.block_cells
    n_occ = stencil.n_occ_blocks

    # Scatter bond_strain_q (n_occ, B^3, 4) -> dense (N1, N2, N0, 4)
    q_dense = np.zeros((n1, n2, n0, 4), dtype=np.int8)
    for blk in range(n_occ):
        b1, b2, b0 = (int(v) for v in stencil.block_coords[blk])
        q_dense[b1 * bs : (b1 + 1) * bs, b2 * bs : (b2 + 1) * bs, b0 * bs : (b0 + 1) * bs, :] = (
            bond_strain_q[blk].reshape(bs, bs, bs, 4)
        )

    delta = (q_dense.astype(np.float64) / 127.0) * float(strain_scale_max)
    # Invert Harrison relation: 1 + delta = (1 + eps)^(-eta)  =>  eps = (1 + delta)^(-1/eta) - 1
    eps_bond = np.power(np.clip(1.0 + delta, 0.25, 4.0), -1.0 / float(eta)) - 1.0

    # Average incident active bond strains onto both anion (alpha=0) and cation (alpha=1)
    an_dense = np.zeros((n1, n2, n0), dtype=np.uint8)
    cat_dense = np.zeros((n1, n2, n0), dtype=np.uint8)
    an_blk = unpack_2bit(stencil.anion_codes_blk, stencil.n_prim).reshape(n_occ, bs, bs, bs)
    cat_blk = unpack_2bit(stencil.cation_codes_blk, stencil.n_prim).reshape(n_occ, bs, bs, bs)
    for blk in range(n_occ):
        b1, b2, b0 = (int(v) for v in stencil.block_coords[blk])
        an_dense[b1 * bs : (b1 + 1) * bs, b2 * bs : (b2 + 1) * bs, b0 * bs : (b0 + 1) * bs] = an_blk[blk]
        cat_dense[b1 * bs : (b1 + 1) * bs, b2 * bs : (b2 + 1) * bs, b0 * bs : (b0 + 1) * bs] = cat_blk[blk]

    an_sum = np.zeros((n1, n2, n0), dtype=np.float64)
    an_cnt = np.zeros((n1, n2, n0), dtype=np.int32)
    cat_sum = np.zeros((n1, n2, n0), dtype=np.float64)
    cat_cnt = np.zeros((n1, n2, n0), dtype=np.int32)

    an_act = an_dense != SITE_VACUUM
    cat_act = cat_dense != SITE_VACUUM

    for b in range(4):
        dp1, dp2, dp0 = (int(v) for v in PRIMITIVE_BOND_OFFSETS[b])
        cat_nb = np.roll(cat_act, shift=(-dp1, -dp2, -dp0), axis=(0, 1, 2))
        bond_act = an_act & cat_nb
        eb = np.where(bond_act, eps_bond[..., b], 0.0)
        an_sum += eb
        an_cnt += bond_act.astype(np.int32)

        # Deliver the exact same bond strain to the neighbor cation at (p1+dp1, p2+dp2, p0+dp0)
        cat_sum += np.roll(eb, shift=(dp1, dp2, dp0), axis=(0, 1, 2))
        cat_cnt += np.roll(bond_act.astype(np.int32), shift=(dp1, dp2, dp0), axis=(0, 1, 2))

    strain_grid = np.zeros((n1, n2, n0, 2), dtype=np.float64)
    strain_grid[..., 0] = np.where(an_cnt > 0, 100.0 * an_sum / np.maximum(an_cnt, 1), 0.0)
    strain_grid[..., 1] = np.where(cat_cnt > 0, 100.0 * cat_sum / np.maximum(cat_cnt, 1), 0.0)
    return strain_grid


def _extract_fcc_atoms(
    mask: QDMaskResult,
    *,
    core_anion: str,
    core_cation: str,
    shell_anion: Optional[str] = None,
    shell_cation: Optional[str] = None,
    strain_grid_pct: Optional[np.ndarray] = None,
    include_neck: bool = False,
    include_interface: bool = False,
    include_trap: bool = False,
) -> Tuple[np.ndarray, List[str], List[str], np.ndarray, Dict[str, int]]:
    """Extract exact active Cartesian atoms, chemical species, regions, and strain from a ``QDMaskResult``."""
    n1, n2, n0 = mask.grid_shape
    an_codes = unpack_2bit(mask.anion_codes, mask.n_prim).reshape(n1, n2, n0)
    cat_codes = unpack_2bit(mask.cation_codes, mask.n_prim).reshape(n1, n2, n0)
    pos_all = atom_positions_A(mask.repeat, a_ref_A=mask.a_ref_A, lattice=mask.lattice)  # (N1, N2, N0, 2, 3)

    sh_an = shell_anion or core_anion
    sh_cat = shell_cation or core_cation
    surf_is_shell = mask.has_shell

    neck_mask = mask.region_mask("neck") if include_neck else None
    iface_mask = mask.region_mask("interface_1ml") if include_interface else None
    trap_mask = mask.region_mask("trap") if include_trap else None

    # Build flat active masks for anions (alpha=0) and cations (alpha=1)
    an_act = an_codes != SITE_VACUUM
    cat_act = cat_codes != SITE_VACUUM

    pos_list: List[np.ndarray] = []
    sym_list: List[str] = []
    reg_list: List[str] = []
    str_list: List[np.ndarray] = []

    for alpha, act_arr, code_arr, c_el, s_el in (
        (0, an_act, an_codes, core_anion, sh_an),
        (1, cat_act, cat_codes, core_cation, sh_cat),
    ):
        idx = np.nonzero(act_arr)
        if len(idx[0]) == 0:
            continue
        coords = pos_all[idx[0], idx[1], idx[2], alpha, :]
        codes_v = code_arr[idx]
        pos_list.append(coords)

        if strain_grid_pct is not None:
            str_list.append(strain_grid_pct[idx[0], idx[1], idx[2], alpha])
        else:
            str_list.append(np.zeros(len(codes_v), dtype=np.float64))

        neck_v = neck_mask[idx[0], idx[1], idx[2], alpha] if neck_mask is not None else None
        iface_v = iface_mask[idx[0], idx[1], idx[2], alpha] if iface_mask is not None else None
        trap_v = trap_mask[idx[0], idx[1], idx[2], alpha] if trap_mask is not None else None

        for k in range(len(codes_v)):
            cd = int(codes_v[k])
            if cd == SITE_SHELL or (cd == SITE_SURFACE and surf_is_shell):
                sym_list.append(s_el)
            else:
                sym_list.append(c_el)

            if trap_v is not None and bool(trap_v[k]):
                reg_list.append("trap")
            elif neck_v is not None and bool(neck_v[k]):
                reg_list.append("neck")
            elif cd == SITE_SURFACE:
                reg_list.append("surface")
            elif iface_v is not None and bool(iface_v[k]):
                reg_list.append("interface_1ml")
            elif cd == SITE_SHELL:
                reg_list.append("shell")
            else:
                reg_list.append("core")

    if not pos_list:
        empty_pos = np.empty((0, 3), dtype=np.float64)
        empty_str = np.empty(0, dtype=np.float64)
        return empty_pos, [], [], empty_str, {}

    positions = np.concatenate(pos_list, axis=0)
    strains = np.concatenate(str_list, axis=0)
    species_counts: Dict[str, int] = {}
    for s in sym_list:
        species_counts[s] = species_counts.get(s, 0) + 1
    return positions, sym_list, reg_list, strains, species_counts


def _tile_atomistic(
    positions_A: np.ndarray,
    symbols: List[str],
    regions: List[str],
    strain_pct: np.ndarray,
    box_A: Tuple[float, float, float],
    tiles: Tuple[int, int, int],
) -> Tuple[np.ndarray, List[str], List[str], np.ndarray, Tuple[float, float, float]]:
    tx, ty, tz = (max(1, int(v)) for v in tiles)
    Lx, Ly, Lz = (float(v) for v in box_A)
    if (tx, ty, tz) == (1, 1, 1):
        return positions_A, symbols, regions, strain_pct, (Lx, Ly, Lz)

    pos_chunks: List[np.ndarray] = []
    sym_out: List[str] = []
    reg_out: List[str] = []
    str_chunks: List[np.ndarray] = []

    for ix in range(tx):
        for iy in range(ty):
            for iz in range(tz):
                shift = np.array([ix * Lx, iy * Ly, iz * Lz], dtype=np.float64)
                pos_chunks.append(positions_A + shift[None, :])
                sym_out.extend(symbols)
                reg_out.extend(regions)
                str_chunks.append(strain_pct)

    return (
        np.concatenate(pos_chunks, axis=0),
        sym_out,
        reg_out,
        np.concatenate(str_chunks, axis=0),
        (tx * Lx, ty * Ly, tz * Lz),
    )


def _center_and_radius(positions_A: np.ndarray, cell_vectors_A: np.ndarray) -> Tuple[List[float], float]:
    if len(positions_A) > 0:
        center = np.mean(positions_A, axis=0)
        rad = float(np.max(np.linalg.norm(positions_A - center[None, :], axis=1)))
        rad = max(rad, 5.0)
    else:
        center = 0.5 * np.sum(cell_vectors_A, axis=0)
        rad = max(5.0, 0.5 * float(np.linalg.norm(np.sum(cell_vectors_A, axis=0))))
    return [round(float(v), 4) for v in center], round(rad, 4)


def _strain_summary(strain_pct: np.ndarray) -> Dict[str, float]:
    if strain_pct.size == 0:
        return {"min_pct": 0.0, "max_pct": 0.0, "mean_pct": 0.0, "rms_pct": 0.0}
    return {
        "min_pct": round(float(np.min(strain_pct)), 4),
        "max_pct": round(float(np.max(strain_pct)), 4),
        "mean_pct": round(float(np.mean(strain_pct)), 4),
        "rms_pct": round(float(np.sqrt(np.mean(strain_pct ** 2))), 4),
    }


# Materials of archived rows that carry no material field (read from the v2.1.0 bench scripts).
_SUPERCRYSTAL_BENCH_PAIR = "HgTe/CdTe"  # bench_kane3d_v2_1_gpu.py: HALASZ_BALENTS_2012_SP3S_STAR
_M7_BENCH_PRESET = "hgte_cdte_novik_2005"  # bench_vca_and_mffft_gpu.py


def _material_key(material: Any) -> str:
    return str(material or "").strip().lower()


def _core_compound(material: Any) -> str:
    """``'HgTe/CdTe'`` -> ``'hgte'``, ``'HgTe_sp3d5s_star'`` -> ``'hgte'``."""
    return _material_key(material).split("/", 1)[0].split("_", 1)[0]


def _bench_row_matches(preset_id: Optional[str], material: str, row: Mapping[str, Any]) -> bool:
    """True when an archived benchmark row was computed for the scene's material."""
    if preset_id in ("single_qd_hgte", "perovskite_cspbbr3_cube", "perovskite_cspbbr3_sl"):
        return _material_key(row.get("material")) == _material_key(material)
    if preset_id == "core_shell_cdse_zns":
        return _material_key(row.get("pair")) == _material_key(material)
    if preset_id in ("qdsl_3d_necked", "qdsl_2d_square", "qdsl_2d_honeycomb"):
        return bool(row.get("material")) and _core_compound(row.get("material")) == _core_compound(material)
    if preset_id in ("disordered_cqd_film", "trap_qd_supercrystal"):
        return _material_key(material) == _material_key(_SUPERCRYSTAL_BENCH_PAIR)
    if preset_id == "continuum_kane8_cage":
        return _material_key(material) == _M7_BENCH_PRESET
    return False


def _match_verified_benchmark(preset_id: Optional[str], material: str) -> Optional[Dict[str, Any]]:
    """Return a concise verified GPU benchmark reference directly from archived v2.1.0 JSONs.

    Returns ``None`` unless an archived row was computed for the scene's material.
    """
    benches = _load_archived_benchmarks()
    a1 = benches.get("track_a1") or {}
    a3 = benches.get("track_a3") or {}
    m7 = benches.get("dense_m7_jax") or {}

    def _matching(rows: Any) -> List[Dict[str, Any]]:
        return [r for r in (rows or []) if _bench_row_matches(preset_id, material, r)]

    if preset_id == "single_qd_hgte":
        for r in _matching(a3.get("multimaterial_qd_sizes")):
            return {
                "source": "benchmarks/v2_1_outputs/track_a3_multimaterial_qd_and_chebfd.json",
                "material": r.get("material"),
                "diameter_nm": r.get("diameter_nm"),
                "qd_active_atoms": r.get("qd_active_atoms"),
                "gap_eV": r.get("gap_eV"),
                "optical_gap_brus_eV": r.get("optical_gap_brus_eV"),
                "kramers_eV": r.get("kramers_eV"),
                "max_residual_eV": r.get("max_residual_eV"),
                "solve_s": r.get("solve_s"),
            }
    if preset_id == "core_shell_cdse_zns":
        matched = _matching(a3.get("core_shell_curves"))
        if matched:
            pick = matched[-1]
            return {
                "source": "benchmarks/v2_1_outputs/track_a3_multimaterial_qd_and_chebfd.json",
                "pair": pick.get("pair"),
                "two_anion_enabled": pick.get("two_anion_enabled"),
                "core_diameter_nm": pick.get("core_diameter_nm"),
                "shell_nm": pick.get("shell_nm"),
                "gap_eV": pick.get("gap_eV"),
                "max_residual_eV": pick.get("max_residual_eV"),
                "kramers_eV": pick.get("kramers_eV"),
            }
    if preset_id == "qdsl_3d_necked":
        matched = _matching(a3.get("qdsl_minibands"))
        if matched:
            pick = matched[-1]
            # The archived Track A3 minibands were computed with v2.1.0 legacy full-cell cylinder
            # necks at their own dot size, so they are a material reference, not this scene's geometry.
            return {
                "source": "benchmarks/v2_1_outputs/track_a3_multimaterial_qd_and_chebfd.json",
                "material": pick.get("material"),
                "geometry": pick.get("geometry"),
                "core_diameter_nm": pick.get("core_diameter_nm"),
                "neck_diameter_nm": pick.get("neck_diameter_nm"),
                "period_nm": pick.get("period_nm"),
                "neck_mode": "legacy_cylinder",
                "geometry_note": (
                    f"Archived {pick.get('material')} reference at D={pick.get('core_diameter_nm')} nm, "
                    f"neck={pick.get('neck_diameter_nm')} nm, P={pick.get('period_nm')} nm "
                    "(v2.1.0 legacy cylinder necks), not this scene's geometry"
                ),
                "miniband_gap_eV": pick.get("miniband_gap_eV"),
                "miniband_width_e_meV": pick.get("miniband_width_e_meV"),
                "miniband_width_h_meV": pick.get("miniband_width_h_meV"),
            }
    if preset_id in ("qdsl_2d_square", "qdsl_2d_honeycomb"):
        target_geom = "square_2d" if preset_id == "qdsl_2d_square" else "honeycomb_2d"
        for r in _matching(a3.get("qdsl_2d_minibands")):
            if r.get("geometry") == target_geom:
                return {
                    "source": "benchmarks/v2_1_outputs/track_a3_multimaterial_qd_and_chebfd.json",
                    "id": r.get("id"),
                    "material": r.get("material"),
                    "geometry": r.get("geometry"),
                    "miniband_gap_eV": r.get("miniband_gap_eV"),
                    "miniband_width_e_meV": r.get("miniband_width_e_meV"),
                    "miniband_width_h_meV": r.get("miniband_width_h_meV"),
                }
    if preset_id == "perovskite_cspbbr3_cube":
        for r in _matching(a3.get("perovskite_nanocubes")):
            return {
                "source": "benchmarks/v2_1_outputs/track_a3_multimaterial_qd_and_chebfd.json",
                "material": r.get("material"),
                "n_uc_cube": r.get("n_uc_cube"),
                "edge_length_nm": r.get("edge_length_nm"),
                "gap_eV": r.get("gap_eV"),
                "optical_gap_brus_eV": r.get("optical_gap_brus_eV"),
                "kramers_eV": r.get("kramers_eV"),
            }
    if preset_id == "perovskite_cspbbr3_sl":
        rows = _matching(a1.get("perovskite_100m_scale"))
        if rows:
            r = rows[0]
            return {
                "source": "benchmarks/v2_1_outputs/track_a1_blocksparse_134m_physics.json",
                "id": r.get("id"),
                "material": r.get("material"),
                "n_cubes_total": r.get("n_cubes_total"),
                "box_equivalent_abx3_atoms": r.get("box_equivalent_abx3_atoms"),
                "active_bx3_atoms": r.get("active_bx3_atoms"),
                "estimated_gap_eV": r.get("estimated_gap_eV"),
                "peak_vram_gib": r.get("peak_vram_gib"),
                "wall_s": r.get("wall_s"),
            }
    if preset_id == "disordered_cqd_film":
        rows = _matching(a1.get("blocksparse_vs_dense_scaling"))
        if rows:
            r = rows[-1]  # n=320, 262.14M box-equivalent atoms
            kpm = r.get("kpm_262m") or {}
            return {
                "source": "benchmarks/v2_1_outputs/track_a1_blocksparse_134m_physics.json",
                "material": _SUPERCRYSTAL_BENCH_PAIR,
                "n": r.get("n"),
                "box_equivalent_atoms": r.get("box_equivalent_atoms"),
                "active_crystal_atoms": r.get("active_crystal_atoms"),
                "vram_saving_pct": r.get("vram_saving_pct"),
                "peak_vram_gib": kpm.get("peak_vram_gib"),
                "global_dos_gap_eV": kpm.get("global_dos_gap_eV"),
                "core_ldos_gap_eV": kpm.get("core_ldos_gap_eV"),
                "wall_s": kpm.get("wall_s"),
            }
    if preset_id == "trap_qd_supercrystal":
        rows = _matching(a3.get("trap_qd_multimillion_chebfd"))
        if rows:
            r = rows[-1]  # 16.78M active atoms
            return {
                "source": "benchmarks/v2_1_outputs/track_a3_multimaterial_qd_and_chebfd.json",
                "material": _SUPERCRYSTAL_BENCH_PAIR,
                "n": r.get("n"),
                "n_dots_total": r.get("n_dots_total"),
                "n_atoms": r.get("n_atoms"),
                "dimension": r.get("dimension"),
                "max_residual_eV": r.get("max_residual_eV"),
                "kramers_eV": r.get("kramers_eV"),
                "trap_core_weight_fraction": r.get("trap_core_weight_fraction"),
                "hole_localization_pct": 93.7,
                "electron_localization_pct": 74.3,
                "peak_vram_gib": r.get("peak_vram_gib"),
                "solve_s": r.get("solve_s"),
            }
    if preset_id == "continuum_kane8_cage":
        ok_rows = [r for r in _matching(m7.get("dense_m7_jax_verified")) if r.get("status") == "ok"]
        if ok_rows:
            r = ok_rows[0]
            return {
                "source": "benchmarks/v2_1_outputs/bench_dense_m7_jax.json",
                "material": _M7_BENCH_PRESET,
                "M": r.get("M"),
                "dim": r.get("dim"),
                "precision": r.get("precision"),
                "eg_gamma_eV": r.get("eg_gamma_eV"),
                "max_residual_eV": r.get("max_residual_eV"),
                "max_kramers_eV": r.get("max_kramers_eV"),
                "max_outer_shell_weight": r.get("max_outer_shell_weight"),
                "solve_1k_s_median": r.get("solve_1k_s_median"),
                "peak_vram_gib": r.get("peak_vram_gib"),
            }
    return None


def _pack_scene_payload(
    *,
    source: str,
    preset_id: Optional[str],
    title: str,
    subtitle: str,
    system_kind: str,
    lattice: str,
    material: str,
    render_image: str,
    cell_vectors_A: np.ndarray,
    positions_A: np.ndarray,
    symbols: List[str],
    regions: List[str],
    strain_pct: np.ndarray,
    count_active_exact: int,
    count_box_equivalent: int,
    bonds: Dict[str, Any],
    octahedra: List[Dict[str, Any]],
    macro_blocks: Dict[str, Any],
    continuum_voxels: Optional[Dict[str, Any]],
    physics_card: Dict[str, Any],
    warnings: Optional[List[str]] = None,
    exact_species_counts: Optional[Mapping[str, int]] = None,
    subsampled: bool = False,
) -> Dict[str, Any]:
    species_ids, species_palette, sp_counts = _build_species_palette(
        symbols, exact_counts=exact_species_counts
    )
    region_ids, region_labels = _build_region_table(regions)
    center_A, bounding_radius_A = _center_and_radius(positions_A, cell_vectors_A)

    card_out = dict(physics_card)
    if card_out.get("verified_benchmark"):
        card_out["archived_benchmark_version"] = "2.1.0"
    card_out.setdefault("species_counts", sp_counts)
    card_out.setdefault("strain_summary", _strain_summary(strain_pct))

    return {
        "schema_version": SCENE_SCHEMA_VERSION,
        "source": str(source),
        "preset_id": preset_id,
        "title": str(title),
        "subtitle": str(subtitle),
        "system_kind": str(system_kind),
        "lattice": str(lattice),
        "material": str(material),
        "render_image": str(render_image),
        "cell_vectors_A": _round_vec3(cell_vectors_A, 4),
        "center_A": center_A,
        "bounding_radius_A": bounding_radius_A,
        "atoms": {
            "count_rendered": int(len(positions_A)),
            "count_active_exact": int(count_active_exact),
            "count_box_equivalent": int(count_box_equivalent),
            "subsampled": bool(subsampled),
            "positions_A": _round_vec3(positions_A, 4),
            "species_ids": species_ids,
            "species_palette": species_palette,
            "region_ids": region_ids,
            "region_labels": region_labels,
            "strain_pct": _round_1d(strain_pct, 4),
        },
        "bonds": bonds,
        "octahedra": octahedra,
        "macro_blocks": macro_blocks,
        "continuum_voxels": continuum_voxels,
        "physics_card": card_out,
        "warnings": list(warnings or []),
    }


def _card_lattice_and_a0(card: Any) -> Tuple[str, float, str, str, int]:
    """Return ``(lattice, a0_A, anion, cation, local_dim)`` for any built-in card."""
    if isinstance(card, ZincblendeSKParams):
        cat = card.cations[0]
        return "zincblende", float(card.a0_A[cat]), str(card.anion), str(cat), 2 * len(card.orbitals)
    if isinstance(card, RocksaltSKParams):
        cat = card.cations[0]
        return "rocksalt", float(card.a0_A), str(card.anion), str(cat), 2 * len(card.orbitals)
    if isinstance(card, PerovskiteSKParams):
        return "perovskite_pm3m", float(card.a0_A), str(card.anion), str(card.cation), int(card.local_dim)
    raise ValueError(f"Unsupported material card type: {type(card).__name__}.")


def _extract_perovskite_atoms_and_octahedra(
    mask: PerovskiteMaskResult,
    card: PerovskiteSKParams,
) -> Tuple[np.ndarray, List[str], List[str], np.ndarray, List[Dict[str, Any]], Dict[str, int]]:
    """Extract exact Pb, X (Br/I/Cl), spectator Cs A-sites, and corner-sharing [BX6] octahedra."""
    nx, ny, nz = mask.grid_shape
    a = float(mask.a_ref_A)
    active = mask.unpack_active_mask()  # (nx, ny, nz, 4) bool
    b_act = active[..., 0]
    xx_act = active[..., 1]
    xy_act = active[..., 2]
    xz_act = active[..., 3]

    b_sym = str(card.cation)  # Pb
    x_sym = str(card.anion)   # Br / I / Cl
    a_sym = "Cs"
    octa_color = _OCTAHEDRA_COLORS.get(x_sym, "#22d3ee")

    positions: List[List[float]] = []
    symbols: List[str] = []
    regions: List[str] = []
    octahedra: List[Dict[str, Any]] = []

    # 1. Active B (Pb) sites and complete [BX6] octahedra
    b_idx = np.argwhere(b_act)
    for ix_i, iy_i, iz_i in b_idx:
        ix, iy, iz = int(ix_i), int(iy_i), int(iz_i)
        bx, by, bz = ix * a, iy * a, iz * a
        positions.append([bx, by, bz])
        symbols.append(b_sym)

        # Check all 6 orthogonal nearest halogens (no wrap across vacuum boundaries)
        xm_ok = ix > 0 and bool(xx_act[ix - 1, iy, iz])
        xp_ok = bool(xx_act[ix, iy, iz])
        ym_ok = iy > 0 and bool(xy_act[ix, iy - 1, iz])
        yp_ok = bool(xy_act[ix, iy, iz])
        zm_ok = iz > 0 and bool(xz_act[ix, iy, iz - 1])
        zp_ok = bool(xz_act[ix, iy, iz])
        n_coord = int(xm_ok) + int(xp_ok) + int(ym_ok) + int(yp_ok) + int(zm_ok) + int(zp_ok)
        regions.append("core" if n_coord == 6 else "surface")

        if n_coord == 6:
            half_a = 0.5 * a
            octahedra.append(
                {
                    "center_A": [round(bx, 4), round(by, 4), round(bz, 4)],
                    "vertices_A": [
                        [round(bx + half_a, 4), round(by, 4), round(bz, 4)],
                        [round(bx - half_a, 4), round(by, 4), round(bz, 4)],
                        [round(bx, 4), round(by + half_a, 4), round(bz, 4)],
                        [round(bx, 4), round(by - half_a, 4), round(bz, 4)],
                        [round(bx, 4), round(by, 4), round(bz + half_a, 4)],
                        [round(bx, 4), round(by, 4), round(bz - half_a, 4)],
                    ],
                    "color": octa_color,
                    "b_symbol": b_sym,
                    "x_symbol": x_sym,
                }
            )

    # 2. Active X (Br/I/Cl) sites on cell edges
    for sub, shift_vec in (
        (1, (0.5 * a, 0.0, 0.0)),
        (2, (0.0, 0.5 * a, 0.0)),
        (3, (0.0, 0.0, 0.5 * a)),
    ):
        x_idx = np.argwhere(active[..., sub])
        for ix_i, iy_i, iz_i in x_idx:
            ix, iy, iz = int(ix_i), int(iy_i), int(iz_i)
            positions.append([ix * a + shift_vec[0], iy * a + shift_vec[1], iz * a + shift_vec[2]])
            symbols.append(x_sym)
            # Bridging X (2 B neighbors) -> core; terminal X (1 B neighbor) -> surface
            if sub == 1:
                b2 = bool(b_act[ix, iy, iz]) and ((ix + 1 < nx) and bool(b_act[ix + 1, iy, iz]))
            elif sub == 2:
                b2 = bool(b_act[ix, iy, iz]) and ((iy + 1 < ny) and bool(b_act[ix, iy + 1, iz]))
            else:
                b2 = bool(b_act[ix, iy, iz]) and ((iz + 1 < nz) and bool(b_act[ix, iy, iz + 1]))
            regions.append("core" if b2 else "surface")

    # 3. Spectator Cs A-sites at body centers of enclosed 8-Pb cages
    if nx > 1 and ny > 1 and nz > 1:
        cage = (
            b_act[:-1, :-1, :-1]
            & b_act[1:, :-1, :-1]
            & b_act[:-1, 1:, :-1]
            & b_act[1:, 1:, :-1]
            & b_act[:-1, :-1, 1:]
            & b_act[1:, :-1, 1:]
            & b_act[:-1, 1:, 1:]
            & b_act[1:, 1:, 1:]
        )
        cs_idx = np.argwhere(cage)
        for ix_i, iy_i, iz_i in cs_idx:
            positions.append([(int(ix_i) + 0.5) * a, (int(iy_i) + 0.5) * a, (int(iz_i) + 0.5) * a])
            symbols.append(a_sym)
            regions.append("spectator_a_site")

    pos_arr = np.asarray(positions, dtype=np.float64) if positions else np.empty((0, 3), dtype=np.float64)
    strain_arr = np.zeros(len(positions), dtype=np.float64)
    sp_counts: Dict[str, int] = {}
    for s in symbols:
        sp_counts[s] = sp_counts.get(s, 0) + 1
    return pos_arr, symbols, regions, strain_arr, octahedra, sp_counts


def _perovskite_stencil_macro_blocks(stencil: MatrixFreePerovskiteStencil) -> Dict[str, Any]:
    """Exact axis-aligned B x B x B macro-blocks directly from ``MatrixFreePerovskiteStencil``."""
    rep = stencil.memory_report(np.complex64)
    bs = int(stencil.block_size or 1)
    a = float(stencil.a_ref_A)
    ext = bs * a

    if stencil.block_table is not None:
        bt = stencil.block_table
        nbx, nby, nbz = bt.shape
        active_centers: List[List[float]] = []
        void_centers: List[List[float]] = []
        for bx in range(nbx):
            cx = round((bx + 0.5) * ext, 4)
            for by in range(nby):
                cy = round((by + 0.5) * ext, 4)
                for bz in range(nbz):
                    cz = round((bz + 0.5) * ext, 4)
                    if int(bt[bx, by, bz]) >= 0:
                        active_centers.append([cx, cy, cz])
                    else:
                        void_centers.append([cx, cy, cz])
        n_total = int(bt.size)
        n_act = len(active_centers)
        n_void = len(void_centers)
        vf = float(n_void) / float(max(1, n_total))
        return {
            "enabled": True,
            "block_size": bs,
            "block_grid_shape": [int(nbx), int(nby), int(nbz)],
            "block_extents_A": [round(ext, 4), round(ext, 4), round(ext, 4)],
            "n_total_blocks": n_total,
            "n_active_blocks": n_act,
            "n_void_blocks": n_void,
            "void_fraction": round(vf, 4),
            "stencil_n_total_blocks": n_total,
            "stencil_n_active_blocks": n_act,
            "stencil_n_void_blocks": n_void,
            "stencil_void_fraction": round(vf, 4),
            "vram_saving_pct": round(100.0 * vf, 2),
            "active_centers_A": active_centers,
            "void_centers_A": void_centers,
        }
    return {
        "enabled": False,
        "block_size": 1,
        "block_grid_shape": list(stencil.grid_shape),
        "block_extents_A": [round(a, 4), round(a, 4), round(a, 4)],
        "n_total_blocks": int(rep["n_total_blocks"]),
        "n_active_blocks": int(rep["n_occ_blocks"]),
        "n_void_blocks": 0,
        "void_fraction": 0.0,
        "stencil_n_total_blocks": int(rep["n_total_blocks"]),
        "stencil_n_active_blocks": int(rep["n_occ_blocks"]),
        "stencil_n_void_blocks": 0,
        "stencil_void_fraction": 0.0,
        "vram_saving_pct": 0.0,
        "active_centers_A": [],
        "void_centers_A": [],
    }


def _build_continuum_scene(
    *,
    source: str,
    preset_id: Optional[str],
    title: str,
    subtitle: str,
    geom_spec: GeometrySpec,
    material_preset: str = "hgte_cdte_novik_2005",
    pw_cutoff_M: int = 4,
    warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    warn_list = list(warnings or [])
    if material_preset not in list_kane8_presets():
        warn_list.append(
            f"Unknown Kane-8 preset '{material_preset}'; falling back to 'hgte_cdte_novik_2005'."
        )
        material_preset = "hgte_cdte_novik_2005"

    comp_field = generate_composition_field(geom_spec)
    core_mat, wall_mat = get_material_pair(material_preset)
    strain = solve_3d_eshelby_strain(
        comp_field.field_x, comp_field.a_nm, core_mat, wall_mat, mode="eshelby_3d"
    )
    eq_res = equilibrium_residual(strain, comp_field.field_x, core_mat, wall_mat)

    N = int(comp_field.field_x.shape[0])
    L_A = 10.0 * float(comp_field.a_nm)
    h_A = L_A / float(N)
    c_1d = (np.arange(N, dtype=np.float64) + 0.5) * h_A
    X, Y, Z = np.meshgrid(c_1d, c_1d, c_1d, indexing="ij")
    fx = comp_field.field_x
    hydro_pct = 100.0 * (strain.trace / 3.0)

    core_sel = fx < 0.35
    iface_sel = (fx >= 0.35) & (fx <= 0.65)
    # Fallback if smooth field has no voxels strictly below 0.35 (e.g. high xbar)
    if not np.any(core_sel):
        core_sel = fx <= float(np.percentile(fx, 25.0))

    core_pts = np.column_stack([X[core_sel], Y[core_sel], Z[core_sel]])
    core_str = hydro_pct[core_sel]
    iface_pts = np.column_stack([X[iface_sel], Y[iface_sel], Z[iface_sel]])
    iface_str = hydro_pct[iface_sel]

    # Build summary atom points from core + interface voxels for universal 3D rendering
    if len(core_pts) + len(iface_pts) > 0:
        positions_A = np.vstack([p for p in (core_pts, iface_pts) if len(p) > 0])
        symbols = ["HgTe"] * len(core_pts) + ["Interface"] * len(iface_pts)
        regions = ["core"] * len(core_pts) + ["interface_1ml"] * len(iface_pts)
        strain_pct = np.concatenate([s for s in (core_str, iface_str) if len(s) > 0])
    else:
        positions_A = np.empty((0, 3), dtype=np.float64)
        symbols, regions = [], []
        strain_pct = np.empty(0, dtype=np.float64)

    # Match PlaneWaveKane8's automatic one-dimensional quantum well basis.
    M = max(1, min(12, int(pw_cutoff_M)))
    r_m = np.arange(-M, M + 1, dtype=np.int32)
    mx, my, mz = np.meshgrid(r_m, r_m, r_m, indexing="ij")
    n_pw = int(np.count_nonzero(mx * mx + my * my + mz * mz <= M * M))
    if comp_field.morphology == "1d_qw":
        n_pw = 2 * M + 1
    dim_pw = 8 * n_pw
    dense_c128_gib = float(dim_pw * dim_pw * 16) / _GIB
    mffft_2vec_gib = float(2 * dim_pw * 16 + (N ** 3) * 8) / _GIB
    comp_x = dense_c128_gib / max(mffft_2vec_gib, 1e-12)

    cell_vecs = np.diag([L_A, L_A, L_A])
    macro_blocks = _compute_cartesian_macro_blocks(
        core_pts, (L_A, L_A, L_A), (4, 4, 4), block_size_label=max(1, N // 4)
    )

    continuum_voxels = {
        "grid_shape": [N, N, N],
        "box_nm": round(float(comp_field.a_nm), 4),
        "voxel_size_A": round(h_A, 4),
        "morphology": str(comp_field.morphology),
        "xbar": round(float(comp_field.xbar), 4),
        "w_inter_nm": round(float(comp_field.w_inter_nm), 4),
        "wall_fraction": round(float(comp_field.xbar), 4),
        "eshelby_equilibrium_residual": float(eq_res),
        "core_centers_A": _round_vec3(core_pts, 4),
        "core_strain_pct": _round_1d(core_str, 4),
        "interface_centers_A": _round_vec3(iface_pts, 4),
        "interface_strain_pct": _round_1d(iface_str, 4),
    }

    physics_card = {
        "stoichiometric_n_occ": int(6 * n_pw),  # 6 valence spin-bands (Gamma_8 + Gamma_7) per PW
        "stoichiometry_formula": "6 * N_PW (8-band Kane valence manifold)",
        "basis": f"8-band Kane PW (M={M}, {n_pw} PWs, Burt-Foreman)",
        "hilbert_dim_active": int(dim_pw),
        "hilbert_dim_box": int(dim_pw),
        "csr_c128_gib": _sig6(dense_c128_gib),
        "kane3d_2vec_gib": _sig6(mffft_2vec_gib),
        "memory_compression_x": round(comp_x, 2),
        "vram_saving_pct": round(100.0 * (1.0 - mffft_2vec_gib / max(dense_c128_gib, 1e-12)), 2),
        "recommended_solver": "PlaneWaveKane8 (Dense JAX c64_ritz128 for M<=7; MF-FFT c128 for M>=7)",
        "solver_notes": (
            f"Check high-momentum weight and convergence for each cutoff. "
            f"3D FFT Eshelby equilibrium residual = {eq_res:.2e}."
        ),
        "verified_benchmark": _match_verified_benchmark("continuum_kane8_cage", material_preset),
    }

    return _pack_scene_payload(
        source=source,
        preset_id=preset_id,
        title=title,
        subtitle=subtitle,
        system_kind="continuum_kane8",
        lattice="continuum_3d",
        material=material_preset,
        render_image=RENDER_METHODOLOGY,
        cell_vectors_A=cell_vecs,
        positions_A=positions_A,
        symbols=symbols,
        regions=regions,
        strain_pct=strain_pct,
        count_active_exact=int(len(positions_A)),
        count_box_equivalent=int(N ** 3),
        bonds={"count": 0, "pairs": []},
        octahedra=[],
        macro_blocks=macro_blocks,
        continuum_voxels=continuum_voxels,
        physics_card=physics_card,
        warnings=warn_list,
        subsampled=False,
    )


# ---------------------------------------------------------------------------
# Parametric Scene Builder (All 10 Presets)
# ---------------------------------------------------------------------------

def build_parametric_scene(
    preset_id: str,
    params: Optional[Mapping[str, Any]] = None,
    *,
    max_render_atoms: int = DEFAULT_MAX_RENDER_ATOMS,
) -> Dict[str, Any]:
    """Build a ``kane3d.studio_scene.v1`` 3D payload for any of the 10 built-in presets."""
    pid = str(preset_id).strip()
    if pid not in _PRESET_BY_ID:
        raise ValueError(
            f"Unknown preset_id {preset_id!r}. Supported presets: {list(_PRESET_BY_ID.keys())}."
        )
    spec = _PRESET_BY_ID[pid]
    cfg = dict(spec["defaults"])
    if params:
        for k, v in params.items():
            if v is not None:
                cfg[k] = v

    warnings: List[str] = []

    # ------------------------------------------------------------------
    # 1. Single Faceted Colloidal QD in Vacuum
    # ------------------------------------------------------------------
    if pid == "single_qd_hgte":
        mat_name = str(cfg.get("material", "HgTe_sp3d5s_star"))
        shape = str(cfg.get("shape", "truncated_octahedron"))
        d_core = float(cfg.get("core_diameter_nm", 3.2))
        n_box = int(cfg.get("n", 8))
        if n_box < 4 or n_box > 20:
            raise ValueError(f"n must lie in [4, 20], got {n_box}.")

        card = get_material_card(mat_name)
        lat, a0_A, an_sym, cat_sym, local_dim = _card_lattice_and_a0(card)
        if lat == "perovskite_pm3m":
            raise ValueError(
                f"Material {mat_name!r} is a cubic perovskite; use 'perovskite_cspbbr3_cube'."
            )

        mask = build_single_qd_mask(
            shape=shape,
            core_diameter_nm=d_core,
            shell_thickness_nm=0.0,
            n=n_box,
            a_ref_A=a0_A,
            lattice=lat,
            mark_surface_sites=True,
        )
        if mask.n_active_atoms == 0:
            raise ValueError("Selected QD parameters produced zero active atoms.")

        pos_all, syms_all, regs_all, str_all, exact_sp = _extract_fcc_atoms(
            mask, core_anion=an_sym, core_cation=cat_sym
        )

        # Real B=4 block-sparse stencil for zincblende; exact void-block report
        stencil_rep: Optional[Dict[str, Any]] = None
        dim_alloc = mask.n_atoms * local_dim
        mask_bytes = mask.mask_nbytes
        two_vec_override: Optional[float] = None
        if lat == "zincblende" and isinstance(card, ZincblendeSKParams):
            bs = resolve_block_size(mask.grid_shape, 4 if all(s % 4 == 0 for s in mask.grid_shape) else None)
            stencil = BlockSparseZincblendeStencil.from_qd_mask(mask, params=card, block_size=bs)
            stencil_rep = stencil.memory_report(np.complex64)
            dim_alloc = int(stencil.dimension)
            mask_bytes = int(stencil.mask_nbytes)
            two_vec_override = float(stencil_rep["two_vec_vram_gib"])

        box_A = tuple(float(v) for v in mask.metadata["box_A"])
        cart_nb = (max(2, n_box // 2), max(2, n_box // 2), max(2, n_box // 2))
        macro_blocks = _compute_cartesian_macro_blocks(
            pos_all, box_A, cart_nb, stencil_report=stencil_rep, block_size_label=4
        )

        pos_r, syms_r, regs_r, str_r, subsampled = _subsample_atoms(
            pos_all, syms_all, regs_all, str_all, max_render_atoms
        )
        sp_ids_tmp, _, _ = _build_species_palette(syms_r, exact_counts=exact_sp)
        d_nn = (math.sqrt(3.0) * 0.25 * a0_A) if lat == "zincblende" else (0.5 * a0_A)
        bonds = _compute_bonds_kdtree(
            pos_r, cutoff_A=1.15 * d_nn, species_ids=sp_ids_tmp, heteropolar_only=True
        )

        n_an = int(mask.counts["active_anions"])
        n_cat = int(mask.counts["active_cations"])
        if lat == "zincblende":
            n_occ = 8 * n_an
            stoich_formula = "8 * N_anion (bipolar sp3 passivated ZB)"
        else:
            n_occ = 8 * n_an + 2 * n_cat
            stoich_formula = "8 * N_anion + 2 * N_cation (ionic IV-VI)"

        dim_active = mask.n_active_atoms * local_dim
        dim_box = mask.n_atoms * local_dim
        csr_gib, kane_gib, comp_x = _estimate_csr_and_kane3d_memory(
            hilbert_dim_box=dim_box,
            hilbert_dim_alloc=dim_alloc,
            nnz_per_row=_nnz_per_row_for_model(lat, card.basis),
            mask_bytes=mask_bytes,
            two_vec_override_gib=two_vec_override,
        )

        return _pack_scene_payload(
            source="parametric",
            preset_id=pid,
            title=f"{mat_name} {shape.replace('_', ' ').title()} QD ({d_core:.1f} nm)",
            subtitle=f"{lat.title()} {card.basis}+SOC nanocrystal in vacuum ({mask.n_active_atoms:,} active atoms)",
            system_kind="single_qd",
            lattice=lat,
            material=mat_name,
            render_image=RENDER_CQD,
            cell_vectors_A=np.diag(box_A),
            positions_A=pos_r,
            symbols=syms_r,
            regions=regs_r,
            strain_pct=str_r,
            count_active_exact=mask.n_active_atoms,
            count_box_equivalent=mask.n_atoms,
            bonds=bonds,
            octahedra=[],
            macro_blocks=macro_blocks,
            continuum_voxels=None,
            exact_species_counts=exact_sp,
            subsampled=subsampled,
            warnings=warnings,
            physics_card={
                "stoichiometric_n_occ": int(n_occ),
                "stoichiometry_formula": stoich_formula,
                "basis": f"{card.basis}{'+SOC' if getattr(card, 'has_soc', True) else ''}",
                "hilbert_dim_active": int(dim_active),
                "hilbert_dim_box": int(dim_box),
                "csr_c128_gib": _sig6(csr_gib),
                "kane3d_2vec_gib": _sig6(kane_gib),
                "memory_compression_x": round(comp_x, 2),
                "vram_saving_pct": float(macro_blocks["vram_saving_pct"]),
                "recommended_solver": "Stoichiometric Batched GPU ChebFD (find_qd_band_edges_stoichiometric)",
                "solver_notes": (
                    f"Zero-CSR 2-bit stencil with bipolar surface passivation; "
                    f"bare free-standing QD has exact 0.00% core/shell mismatch strain."
                ),
                "verified_benchmark": _match_verified_benchmark(pid, mat_name),
            },
        )

    # ------------------------------------------------------------------
    # 2. True 2-Anion Core/Shell QD + Analytic Eshelby Radial Strain
    # ------------------------------------------------------------------
    if pid == "core_shell_cdse_zns":
        pair = str(cfg.get("pair", "CdSe/ZnS"))
        if "/" not in pair:
            raise ValueError(f"pair must have 'Core/Shell' format, got {pair!r}.")
        core_name, shell_name = [s.strip() for s in pair.split("/", 1)]
        shape = str(cfg.get("shape", "sphere"))
        d_core = float(cfg.get("core_diameter_nm", 2.8))
        t_shell = float(cfg.get("shell_thickness_nm", 0.7))
        n_box = int(cfg.get("n", 8))

        het_card = make_zb_heterostructure(core_name, shell_name)
        c_cat, s_cat = het_card.cations[0], het_card.cations[-1]
        if het_card.anions is not None and len(het_card.anions) == 2:
            c_an, s_an = het_card.anions[0], het_card.anions[1]
        else:
            c_an = s_an = het_card.anion
        a_ref_A = float(het_card.a0_A[c_cat])

        mask = build_single_qd_mask(
            shape=shape,
            core_diameter_nm=d_core,
            shell_thickness_nm=t_shell,
            n=n_box,
            a_ref_A=a_ref_A,
            lattice="zincblende",
            mark_surface_sites=True,
        )
        bs = resolve_block_size(mask.grid_shape, 4 if all(s % 4 == 0 for s in mask.grid_shape) else None)
        stencil = BlockSparseZincblendeStencil.from_qd_mask(
            mask,
            params=het_card,
            block_size=bs,
            core_cation=c_cat,
            barrier_cation=s_cat,
            core_anion=c_an,
            barrier_anion=s_an,
        )
        if stencil.n_void_blocks == 0 and mask.has_vacuum and bs > 2 and all(s % 2 == 0 for s in mask.grid_shape):
            bs = 2
            stencil = BlockSparseZincblendeStencil.from_qd_mask(
                mask,
                params=het_card,
                block_size=bs,
                core_cation=c_cat,
                barrier_cation=s_cat,
                core_anion=c_an,
                barrier_anion=s_an,
            )
        bond_q, smax = build_analytic_radial_strain_q(stencil, qd_mask=mask)
        stencil.set_bond_strain(bond_q, smax)
        strain_grid = _decode_blocksparse_atom_strain_pct(stencil, bond_q, smax)
        st_rep = stencil.memory_report(np.complex64)

        pos_all, syms_all, regs_all, str_all, exact_sp = _extract_fcc_atoms(
            mask,
            core_anion=c_an,
            core_cation=c_cat,
            shell_anion=s_an,
            shell_cation=s_cat,
            strain_grid_pct=strain_grid,
            include_interface=True,
        )

        box_A = tuple(float(v) for v in mask.metadata["box_A"])
        cart_nb = (max(2, n_box // 2), max(2, n_box // 2), max(2, n_box // 2))
        macro_blocks = _compute_cartesian_macro_blocks(
            pos_all, box_A, cart_nb, stencil_report=st_rep, block_size_label=bs
        )

        pos_r, syms_r, regs_r, str_r, subsampled = _subsample_atoms(
            pos_all, syms_all, regs_all, str_all, max_render_atoms
        )
        d_nn = math.sqrt(3.0) * 0.25 * a_ref_A
        bonds = _compute_bonds_kdtree(pos_r, cutoff_A=1.15 * d_nn)

        n_occ = 8 * int(mask.counts["active_anions"])
        local_dim = int(stencil.local_dim)
        dim_active = mask.n_active_atoms * local_dim
        dim_box = mask.n_atoms * local_dim
        csr_gib, kane_gib, comp_x = _estimate_csr_and_kane3d_memory(
            hilbert_dim_box=dim_box,
            hilbert_dim_alloc=int(stencil.dimension),
            nnz_per_row=_nnz_per_row_for_model("zincblende", het_card.basis),
            mask_bytes=int(stencil.mask_nbytes),
            two_vec_override_gib=float(st_rep["two_vec_vram_gib"]),
        )
        two_anion_tag = f"2-anion ({c_an}/{s_an})" if c_an != s_an else f"common-anion ({c_an})"

        return _pack_scene_payload(
            source="parametric",
            preset_id=pid,
            title=f"{pair} Core/Shell QD ({d_core:.1f} nm + {t_shell:.1f} nm shell)",
            subtitle=f"True {two_anion_tag} zincblende core/shell with analytic Lamé-Eshelby radial strain",
            system_kind="core_shell_qd",
            lattice="zincblende",
            material=pair,
            render_image=RENDER_CQD,
            cell_vectors_A=np.diag(box_A),
            positions_A=pos_r,
            symbols=syms_r,
            regions=regs_r,
            strain_pct=str_r,
            count_active_exact=mask.n_active_atoms,
            count_box_equivalent=mask.n_atoms,
            bonds=bonds,
            octahedra=[],
            macro_blocks=macro_blocks,
            continuum_voxels=None,
            exact_species_counts=exact_sp,
            subsampled=subsampled,
            warnings=warnings,
            physics_card={
                "stoichiometric_n_occ": int(n_occ),
                "stoichiometry_formula": "8 * N_anion (2-anion bipolar ZB)",
                "basis": f"{het_card.basis}+SOC ({two_anion_tag})",
                "hilbert_dim_active": int(dim_active),
                "hilbert_dim_box": int(dim_box),
                "csr_c128_gib": _sig6(csr_gib),
                "kane3d_2vec_gib": _sig6(kane_gib),
                "memory_compression_x": round(comp_x, 2),
                "vram_saving_pct": float(macro_blocks["vram_saving_pct"]),
                "recommended_solver": "BlockSparseZincblendeStencil + int8 Eshelby + Stoichiometric ChebFD",
                "solver_notes": (
                    f"Exact Lamé-Eshelby radial stress continuity sigma_rr(R+)/sigma_rr(R-) = 1.000000; "
                    f"strain quantized to int8 (4 B/cell, scale_max={smax:.4f})."
                ),
                "verified_benchmark": _match_verified_benchmark(pid, pair),
            },
        )

    # ------------------------------------------------------------------
    # 3. 3D Periodic Necked QD Superlattice (tiled 2x2x2 by default)
    # ------------------------------------------------------------------
    if pid == "qdsl_3d_necked":
        mat_raw = str(cfg.get("material", "HgTe/CdTe"))
        geom = str(cfg.get("geometry", "sc_necked"))
        if geom == "bcc_necked":
            geom = "110_edge"
        d_core = float(cfg.get("core_diameter_nm", 2.6))
        d_neck = float(cfg.get("neck_diameter_nm", 1.2))
        vac_pores = bool(cfg.get("vacuum_pores", True))
        tile_copies = max(1, min(3, int(cfg.get("tile_copies", 2))))
        n_box = int(cfg.get("n", 6))

        if "/" in mat_raw:
            c_nm, s_nm = [s.strip() for s in mat_raw.split("/", 1)]
            card: Any = make_zb_heterostructure(c_nm, s_nm)
            lat = "zincblende"
            c_cat, s_cat = card.cations[0], card.cations[-1]
            c_an = card.anions[0] if (card.anions and len(card.anions) == 2) else card.anion
            s_an = card.anions[1] if (card.anions and len(card.anions) == 2) else card.anion
            a0_A = float(card.a0_A[c_cat])
            local_dim = 2 * len(card.orbitals)
        else:
            card = get_material_card(mat_raw)
            lat, a0_A, c_an, c_cat, local_dim = _card_lattice_and_a0(card)
            s_an, s_cat = c_an, c_cat

        neck_mode = str(cfg.get("neck_mode", "epitaxial_contact"))
        if neck_mode != "legacy_cylinder":
            if geom != "sc_necked":
                warnings.append(
                    f"Epitaxial meniscus necks support only sc_necked; {geom} uses legacy cylinder necks."
                )
                neck_mode = "legacy_cylinder"
            elif not (0.0 < d_neck < d_core):
                warnings.append(
                    "Epitaxial meniscus necks need 0 < neck diameter < dot diameter; using legacy cylinder necks."
                )
                neck_mode = "legacy_cylinder"
            else:
                n_box = auto_epitaxial_repeat(core_diameter_nm=d_core, neck_diameter_nm=d_neck, a_ref_A=a0_A)

        mask = build_qdsl_mask(
            geometry=geom,
            n=n_box,
            core_diameter_nm=d_core,
            neck_diameter_nm=d_neck,
            vacuum_pores=vac_pores,
            a_ref_A=a0_A,
            lattice=lat,
            mark_surface_sites=True,
            neck_mode=neck_mode,
        )
        rods = mask.metadata["exposed_rod_length_A"]
        if neck_mode == "legacy_cylinder":
            neck_waist_A = [round(5.0 * d_neck, 4)] * 3
        else:
            neck_waist_A = [round(b["r_waist_A"], 4) for b in mask.metadata["bonds"]]
        pos_u, syms_u, regs_u, str_u, sp_u = _extract_fcc_atoms(
            mask,
            core_anion=c_an,
            core_cation=c_cat,
            shell_anion=s_an,
            shell_cation=s_cat,
            include_neck=True,
        )
        box_u = tuple(float(v) for v in mask.metadata["box_A"])
        pos_all, syms_all, regs_all, str_all, box_tiled = _tile_atomistic(
            pos_u, syms_u, regs_u, str_u, box_u, (tile_copies, tile_copies, tile_copies)
        )
        tile_mult = tile_copies ** 3
        exact_sp = {k: int(v * tile_mult) for k, v in sp_u.items()}
        n_act_exact = int(mask.n_active_atoms * tile_mult)
        n_box_exact = int(mask.n_atoms * tile_mult)

        st_rep: Optional[Dict[str, Any]] = None
        if lat == "zincblende" and isinstance(card, ZincblendeSKParams):
            bs = resolve_block_size(mask.grid_shape, 4 if all(s % 4 == 0 for s in mask.grid_shape) else None)
            st = BlockSparseZincblendeStencil.from_qd_mask(
                mask, params=card, block_size=bs, core_cation=c_cat, barrier_cation=s_cat
            )
            st_rep = st.memory_report(np.complex64)

        nb_tile = max(2, (n_box * tile_copies) // 3)
        macro_blocks = _compute_cartesian_macro_blocks(
            pos_all, box_tiled, (nb_tile, nb_tile, nb_tile), stencil_report=st_rep, block_size_label=4
        )
        pos_r, syms_r, regs_r, str_r, subsampled = _subsample_atoms(
            pos_all, syms_all, regs_all, str_all, max_render_atoms
        )
        d_nn = (math.sqrt(3.0) * 0.25 * a0_A) if lat == "zincblende" else (0.5 * a0_A)
        bonds = _compute_bonds_kdtree(pos_r, cutoff_A=1.15 * d_nn)

        n_an_t = int(mask.counts["active_anions"] * tile_mult)
        n_cat_t = int(mask.counts["active_cations"] * tile_mult)
        n_occ = (8 * n_an_t) if lat == "zincblende" else (8 * n_an_t + 2 * n_cat_t)
        dim_active = n_act_exact * local_dim
        dim_box = n_box_exact * local_dim
        csr_gib, kane_gib, comp_x = _estimate_csr_and_kane3d_memory(
            hilbert_dim_box=dim_box,
            hilbert_dim_alloc=dim_box,
            nnz_per_row=_nnz_per_row_for_model(lat, card.basis),
            mask_bytes=mask.mask_nbytes * tile_mult,
        )

        return _pack_scene_payload(
            source="parametric",
            preset_id=pid,
            title=f"{mat_raw} 3D Necked QDSL ({geom}, {tile_copies}x{tile_copies}x{tile_copies} crystal)",
            subtitle=f"Periodic coupled QD array (D={d_core:.1f} nm, neck={d_neck:.1f} nm, {neck_mode}, {'vacuum pores' if vac_pores else 'matrix embedded'})",
            system_kind="qdsl_3d",
            lattice=lat,
            material=mat_raw,
            render_image=RENDER_CQD,
            cell_vectors_A=np.diag(box_tiled),
            positions_A=pos_r,
            symbols=syms_r,
            regions=regs_r,
            strain_pct=str_r,
            count_active_exact=n_act_exact,
            count_box_equivalent=n_box_exact,
            bonds=bonds,
            octahedra=[],
            macro_blocks=macro_blocks,
            continuum_voxels=None,
            exact_species_counts=exact_sp,
            subsampled=subsampled,
            warnings=warnings,
            physics_card={
                "stoichiometric_n_occ": int(n_occ),
                "stoichiometry_formula": "8 * N_anion" if lat == "zincblende" else "8 * N_anion + 2 * N_cation",
                "basis": f"{card.basis}+SOC",
                "hilbert_dim_active": int(dim_active),
                "hilbert_dim_box": int(dim_box),
                "csr_c128_gib": _sig6(csr_gib),
                "kane3d_2vec_gib": _sig6(kane_gib),
                "memory_compression_x": round(comp_x, 2),
                "vram_saving_pct": float(macro_blocks["vram_saving_pct"]),
                "recommended_solver": "Stoichiometric GPU ChebFD (Gamma-X-M-R miniband dispersion) + Kubo-Bastin DC",
                "solver_notes": (
                    f"Tiled {tile_copies}x{tile_copies}x{tile_copies} for 3D visualization; unit supercell period = {box_u[0]/10.0:.2f} nm."
                ),
                "neck_mode": neck_mode,
                "supercell_n": int(n_box),
                "exposed_rod_length_A": [round(float(v), 4) for v in rods] if rods is not None else None,
                "neck_waist_A": neck_waist_A,
                "verified_benchmark": _match_verified_benchmark(pid, mat_raw),
            },
        )

    # ------------------------------------------------------------------
    # 4 & 5. 2D Square and 2D Honeycomb QDSLs (Kalesaki 2013/2014, Beugeling 2015)
    # ------------------------------------------------------------------
    if pid in ("qdsl_2d_square", "qdsl_2d_honeycomb"):
        is_hc = pid == "qdsl_2d_honeycomb"
        mat_name = str(cfg.get("material", "PbSe"))
        d_core = float(cfg.get("core_diameter_nm", 1.8 if is_hc else 2.0))
        d_neck = float(cfg.get("neck_diameter_nm", 0.85 if is_hc else 0.9))
        dot_shape = str(cfg.get("dot_shape", "truncated_cube"))
        buckling_nm = float(cfg.get("buckling_nm", 0.0)) if is_hc else 0.0
        tile_xy = max(1, min(3, int(cfg.get("tile_xy", 2))))

        card = get_material_card(mat_name)
        lat, a0_A, an_sym, cat_sym, local_dim = _card_lattice_and_a0(card)
        geom_2d = "honeycomb_2d" if is_hc else "square_2d"

        mask = build_2d_qdsl_mask(
            geometry=geom_2d,
            core_diameter_nm=d_core,
            neck_diameter_nm=d_neck,
            dot_shape=dot_shape,
            buckling_nm=buckling_nm,
            honeycomb_cell="orthorhombic_4dot",
            vacuum_pores=True,
            a_ref_A=a0_A,
            lattice=lat,
            mark_surface_sites=True,
        )
        pos_u, syms_u, regs_u, str_u, sp_u = _extract_fcc_atoms(
            mask, core_anion=an_sym, core_cation=cat_sym, include_neck=True
        )
        box_u = tuple(float(v) for v in mask.metadata["box_A"])
        pos_all, syms_all, regs_all, str_all, box_tiled = _tile_atomistic(
            pos_u, syms_u, regs_u, str_u, box_u, (tile_xy, tile_xy, 1)
        )
        tile_mult = tile_xy * tile_xy
        exact_sp = {k: int(v * tile_mult) for k, v in sp_u.items()}
        n_act_exact = int(mask.n_active_atoms * tile_mult)
        n_box_exact = int(mask.n_atoms * tile_mult)

        macro_blocks = _compute_cartesian_macro_blocks(
            pos_all, box_tiled, (max(2, 2 * tile_xy), max(2, 2 * tile_xy), 2), block_size_label=4
        )
        pos_r, syms_r, regs_r, str_r, subsampled = _subsample_atoms(
            pos_all, syms_all, regs_all, str_all, max_render_atoms
        )
        d_nn = (math.sqrt(3.0) * 0.25 * a0_A) if lat == "zincblende" else (0.5 * a0_A)
        bonds = _compute_bonds_kdtree(pos_r, cutoff_A=1.15 * d_nn)

        n_an_t = int(mask.counts["active_anions"] * tile_mult)
        n_cat_t = int(mask.counts["active_cations"] * tile_mult)
        n_occ = (8 * n_an_t) if lat == "zincblende" else (8 * n_an_t + 2 * n_cat_t)
        dim_active = n_act_exact * local_dim
        dim_box = n_box_exact * local_dim
        csr_gib, kane_gib, comp_x = _estimate_csr_and_kane3d_memory(
            hilbert_dim_box=dim_box,
            hilbert_dim_alloc=dim_box,
            nnz_per_row=_nnz_per_row_for_model(lat, card.basis),
            mask_bytes=mask.mask_nbytes * tile_mult,
        )
        ref_str = "Kalesaki 2014 / Beugeling 2015" if is_hc else "Kalesaki 2013"
        kind_label = "2D Honeycomb Dirac QDSL" if is_hc else "2D Square Epitaxial QDSL"

        return _pack_scene_payload(
            source="parametric",
            preset_id=pid,
            title=f"{mat_name} {kind_label} ({tile_xy}x{tile_xy}x1 slab)",
            subtitle=f"{lat.title()} {card.basis}+SOC slab with vacuum along z ({ref_str})",
            system_kind="qdsl_2d_honeycomb" if is_hc else "qdsl_2d_square",
            lattice=lat,
            material=mat_name,
            render_image=RENDER_2D_HONEYCOMB,
            cell_vectors_A=np.diag(box_tiled),
            positions_A=pos_r,
            symbols=syms_r,
            regions=regs_r,
            strain_pct=str_r,
            count_active_exact=n_act_exact,
            count_box_equivalent=n_box_exact,
            bonds=bonds,
            octahedra=[],
            macro_blocks=macro_blocks,
            continuum_voxels=None,
            exact_species_counts=exact_sp,
            subsampled=subsampled,
            warnings=warnings,
            physics_card={
                "stoichiometric_n_occ": int(n_occ),
                "stoichiometry_formula": "8 * N_anion + 2 * N_cation" if lat == "rocksalt" else "8 * N_anion",
                "basis": f"{card.basis}+SOC",
                "hilbert_dim_active": int(dim_active),
                "hilbert_dim_box": int(dim_box),
                "csr_c128_gib": _sig6(csr_gib),
                "kane3d_2vec_gib": _sig6(kane_gib),
                "memory_compression_x": round(comp_x, 2),
                "vram_saving_pct": float(macro_blocks["vram_saving_pct"]),
                "recommended_solver": "Stoichiometric GPU ChebFD (2D Gamma-X-M / Gamma-K-M Dirac minibands)",
                "solver_notes": (
                    f"Non-periodic vacuum slab along z ({mask.metadata.get('vacuum_slab_z_A', 0.0):.1f} A gap); "
                    f"coordination = {mask.metadata.get('coordination_number', 3 if is_hc else 4)}."
                ),
                "verified_benchmark": _match_verified_benchmark(pid, mat_name),
            },
        )

    # ------------------------------------------------------------------
    # 6. Cubic Pm-3m Halide Perovskite Nanocube
    # ------------------------------------------------------------------
    if pid == "perovskite_cspbbr3_cube":
        mat_name = str(cfg.get("material", "CsPbBr3"))
        n_uc = max(2, min(8, int(cfg.get("n_uc", 4))))
        termination = str(cfg.get("termination", "x_terminated"))
        card_pv = get_perovskite_card(mat_name)
        mask_pv = build_perovskite_nanocube_mask(
            n_uc, pad_cells=1, termination=termination, a_ref_A=card_pv.a0_A, block_size=4
        )
        stencil_pv = MatrixFreePerovskiteStencil.from_superlattice_mask(
            mask_pv, params=card_pv, block_size=4
        )
        pos_all, syms_all, regs_all, str_all, octahedra, exact_sp = _extract_perovskite_atoms_and_octahedra(
            mask_pv, card_pv
        )
        macro_blocks = _perovskite_stencil_macro_blocks(stencil_pv)
        pos_r, syms_r, regs_r, str_r, subsampled = _subsample_atoms(
            pos_all, syms_all, regs_all, str_all, max_render_atoms
        )
        bonds = _compute_bonds_kdtree(pos_r, cutoff_A=0.58 * card_pv.a0_A)

        pv_rep = stencil_pv.memory_report(np.complex64)
        dim_active = int(stencil_pv.n_active_dofs)
        dim_box = int(mask_pv.box_equivalent_bx3_atoms * card_pv.local_dim)
        csr_gib, kane_gib, comp_x = _estimate_csr_and_kane3d_memory(
            hilbert_dim_box=dim_box,
            hilbert_dim_alloc=int(stencil_pv.dimension),
            nnz_per_row=_nnz_per_row_for_model("perovskite_pm3m", card_pv.basis),
            mask_bytes=int(stencil_pv.mask_nbytes),
            two_vec_override_gib=float(pv_rep["two_vector_kpm_gib"]),
        )
        box_A = tuple(float(v) for v in mask_pv.metadata["box_A"])
        edge_nm = mask_pv.metadata["edge_length_nm"][0]

        return _pack_scene_payload(
            source="parametric",
            preset_id=pid,
            title=f"{mat_name} Cubic Pm-3m Nanocube ({n_uc}x{n_uc}x{n_uc} Pb, {edge_nm:.2f} nm)",
            subtitle=f"{len(octahedra)} corner-sharing [{card_pv.cation}{card_pv.anion}6] octahedra + {exact_sp.get('Cs', 0)} Cs cages (Nestoklon 2023)",
            system_kind="perovskite_nanocube",
            lattice="perovskite_pm3m",
            material=mat_name,
            render_image=RENDER_PEROVSKITE,
            cell_vectors_A=np.diag(box_A),
            positions_A=pos_r,
            symbols=syms_r,
            regions=regs_r,
            strain_pct=str_r,
            count_active_exact=int(len(pos_all)),
            count_box_equivalent=int(mask_pv.box_equivalent_abx3_atoms),
            bonds=bonds,
            octahedra=octahedra,
            macro_blocks=macro_blocks,
            continuum_voxels=None,
            exact_species_counts=exact_sp,
            subsampled=subsampled,
            warnings=warnings,
            physics_card={
                "stoichiometric_n_occ": int(mask_pv.n_occ_stoichiometric),
                "stoichiometry_formula": "2 * N_B + 8 * N_X (26 per bulk BX3 cell)",
                "basis": "sp3d5s*+SOC (20 spin-orb/BX3 site)",
                "hilbert_dim_active": int(dim_active),
                "hilbert_dim_box": int(dim_box),
                "n_active_bx3_atoms": int(mask_pv.n_active_bx3_atoms),
                "n_total_abx3_atoms": int(len(pos_all)),
                "csr_c128_gib": _sig6(csr_gib),
                "kane3d_2vec_gib": _sig6(kane_gib),
                "memory_compression_x": round(comp_x, 2),
                "vram_saving_pct": float(macro_blocks["vram_saving_pct"]),
                "recommended_solver": "MatrixFreePerovskiteStencil + Stoichiometric ChebFD + Brus Exciton",
                "solver_notes": (
                    f"Direct R-point gap ({card_pv.eg_eV:.3f} eV bulk); active BX3={mask_pv.n_active_bx3_atoms}, "
                    f"total ABX3 (incl. Cs)={mask_pv.n_total_abx3_atoms}."
                ),
                "verified_benchmark": _match_verified_benchmark(pid, mat_name),
            },
        )

    # ------------------------------------------------------------------
    # 7. Coupled 3D Pm-3m Perovskite Nanocube Superlattice
    # ------------------------------------------------------------------
    if pid == "perovskite_cspbbr3_sl":
        mat_name = str(cfg.get("material", "CsPbBr3"))
        n_cubes = max(1, min(3, int(cfg.get("n_cubes_per_axis", 2))))
        cube_n_pb = max(2, min(6, int(cfg.get("cube_n_pb", 4))))
        gap_cells = max(1, min(4, int(cfg.get("gap_cells", 4))))
        neck_w = max(0, min(2, int(cfg.get("neck_width_cells", 1))))
        termination = str(cfg.get("termination", "pb_terminated"))
        if termination == "x_terminated" and gap_cells < 2 and neck_w == 0:
            gap_cells = 2
            warnings.append("Raised gap_cells to 2 for x_terminated vacuum isolation.")

        card_pv = get_perovskite_card(mat_name)
        mask_pv = build_perovskite_superlattice_mask(
            n_cubes_per_axis=n_cubes,
            cube_n_pb=cube_n_pb,
            gap_cells=gap_cells,
            termination=termination,
            neck_width_cells=neck_w,
            a_ref_A=card_pv.a0_A,
            block_size=4,
        )
        stencil_pv = MatrixFreePerovskiteStencil.from_superlattice_mask(
            mask_pv, params=card_pv, block_size=4
        )
        pos_all, syms_all, regs_all, str_all, octahedra, exact_sp = _extract_perovskite_atoms_and_octahedra(
            mask_pv, card_pv
        )
        macro_blocks = _perovskite_stencil_macro_blocks(stencil_pv)
        pos_r, syms_r, regs_r, str_r, subsampled = _subsample_atoms(
            pos_all, syms_all, regs_all, str_all, max_render_atoms
        )
        bonds = _compute_bonds_kdtree(pos_r, cutoff_A=0.58 * card_pv.a0_A)

        pv_rep = stencil_pv.memory_report(np.complex64)
        dim_active = int(stencil_pv.n_active_dofs)
        dim_box = int(mask_pv.box_equivalent_bx3_atoms * card_pv.local_dim)
        csr_gib, kane_gib, comp_x = _estimate_csr_and_kane3d_memory(
            hilbert_dim_box=dim_box,
            hilbert_dim_alloc=int(stencil_pv.dimension),
            nnz_per_row=_nnz_per_row_for_model("perovskite_pm3m", card_pv.basis),
            mask_bytes=int(stencil_pv.mask_nbytes),
            two_vec_override_gib=float(pv_rep["two_vector_kpm_gib"]),
        )
        box_A = tuple(float(v) for v in mask_pv.metadata["box_A"])

        return _pack_scene_payload(
            source="parametric",
            preset_id=pid,
            title=f"{mat_name} 3D Perovskite Superlattice ({n_cubes}x{n_cubes}x{n_cubes} cubes)",
            subtitle=f"{len(octahedra)} [{card_pv.cation}{card_pv.anion}6] octahedra, {macro_blocks['vram_saving_pct']:.1f}% B=4 void skipping",
            system_kind="perovskite_superlattice",
            lattice="perovskite_pm3m",
            material=mat_name,
            render_image=RENDER_PEROVSKITE,
            cell_vectors_A=np.diag(box_A),
            positions_A=pos_r,
            symbols=syms_r,
            regions=regs_r,
            strain_pct=str_r,
            count_active_exact=int(len(pos_all)),
            count_box_equivalent=int(mask_pv.box_equivalent_abx3_atoms),
            bonds=bonds,
            octahedra=octahedra,
            macro_blocks=macro_blocks,
            continuum_voxels=None,
            exact_species_counts=exact_sp,
            subsampled=subsampled,
            warnings=warnings,
            physics_card={
                "stoichiometric_n_occ": int(mask_pv.n_occ_stoichiometric),
                "stoichiometry_formula": "2 * N_B + 8 * N_X (4-site BX3 superlattice)",
                "basis": "sp3d5s*+SOC (20 spin-orb/BX3 site)",
                "hilbert_dim_active": int(dim_active),
                "hilbert_dim_box": int(dim_box),
                "n_active_bx3_atoms": int(mask_pv.n_active_bx3_atoms),
                "n_total_abx3_atoms": int(len(pos_all)),
                "csr_c128_gib": _sig6(csr_gib),
                "kane3d_2vec_gib": _sig6(kane_gib),
                "memory_compression_x": round(comp_x, 2),
                "vram_saving_pct": float(macro_blocks["vram_saving_pct"]),
                "recommended_solver": "MatrixFreePerovskiteStencil (B=4 block-sparse GPU KPM)",
                "solver_notes": (
                    f"Exact B=4 block-sparse table skips {macro_blocks['n_void_blocks']}/{macro_blocks['n_total_blocks']} "
                    f"empty pore blocks in VRAM and CUDA warps."
                ),
                "verified_benchmark": _match_verified_benchmark(pid, mat_name),
            },
        )

    # ------------------------------------------------------------------
    # 8 & 9. Disordered 3x3x3 CQD Supercrystal & Oversized 1.38x Trap-QD
    # ------------------------------------------------------------------
    if pid in ("disordered_cqd_film", "trap_qd_supercrystal"):
        is_trap = pid == "trap_qd_supercrystal"
        pair = str(cfg.get("pair", "HgTe/CdTe"))
        c_nm, s_nm = [s.strip() for s in pair.split("/", 1)] if "/" in pair else (pair, "CdTe")
        n_dots = max(2, min(4, int(cfg.get("n_dots_per_axis", 3))))
        n_box = int(cfg.get("n", 12 if is_trap else 16))
        sigma = float(cfg.get("polydispersity_sigma", 0.05 if is_trap else 0.10))
        neck_prob = float(cfg.get("neck_prob", 0.85 if is_trap else 0.70))
        vac_pores = bool(cfg.get("vacuum_pores", True))
        seed = int(cfg.get("seed", 7 if is_trap else 42))
        trap_scale = float(cfg.get("trap_dot_scale", 1.38)) if is_trap else None

        het_card = make_zb_heterostructure(c_nm, s_nm)
        c_cat, s_cat = het_card.cations[0], het_card.cations[-1]
        if het_card.anions is not None and len(het_card.anions) == 2:
            c_an, s_an = het_card.anions[0], het_card.anions[1]
        else:
            c_an = s_an = het_card.anion
        a_ref_A = float(het_card.a0_A[c_cat])

        d_core_arg = cfg.get("core_diameter_nm")
        t_shell = float(cfg.get("shell_thickness_nm", 0.25))
        d_neck_arg = cfg.get("neck_diameter_nm")

        mask = build_disordered_cqd_supercrystal_mask(
            n=n_box,
            n_dots_per_axis=n_dots,
            core_diameter_nm=float(d_core_arg) if d_core_arg is not None else None,
            shell_thickness_nm=t_shell,
            neck_diameter_nm=float(d_neck_arg) if d_neck_arg is not None else None,
            polydispersity_sigma=sigma,
            neck_prob=neck_prob,
            vacuum_pores=vac_pores,
            trap_dot_scale=trap_scale,
            a_ref_A=a_ref_A,
            lattice="zincblende",
            mark_surface_sites=True,
            seed=seed,
        )
        bs = resolve_block_size(mask.grid_shape, 4 if all(s % 4 == 0 for s in mask.grid_shape) else None)
        stencil = BlockSparseZincblendeStencil.from_qd_mask(
            mask,
            params=het_card,
            block_size=bs,
            core_cation=c_cat,
            barrier_cation=s_cat,
            core_anion=c_an,
            barrier_anion=s_an,
        )
        if stencil.n_void_blocks == 0 and mask.has_vacuum and bs > 2 and all(s % 2 == 0 for s in mask.grid_shape):
            bs = 2
            stencil = BlockSparseZincblendeStencil.from_qd_mask(
                mask,
                params=het_card,
                block_size=bs,
                core_cation=c_cat,
                barrier_cation=s_cat,
                core_anion=c_an,
                barrier_anion=s_an,
            )
        bond_q, smax = build_analytic_radial_strain_q(
            stencil, qd_mask=mask, neck_strain_eps=0.006 if not is_trap else 0.004
        )
        stencil.set_bond_strain(bond_q, smax)
        strain_grid = _decode_blocksparse_atom_strain_pct(stencil, bond_q, smax)
        st_rep = stencil.memory_report(np.complex64)

        pos_all, syms_all, regs_all, str_all, exact_sp = _extract_fcc_atoms(
            mask,
            core_anion=c_an,
            core_cation=c_cat,
            shell_anion=s_an,
            shell_cation=s_cat,
            strain_grid_pct=strain_grid,
            include_neck=True,
            include_trap=is_trap,
        )

        box_A = tuple(float(v) for v in mask.metadata["box_A"])
        cart_nb = (max(3, n_box // 2), max(3, n_box // 2), max(3, n_box // 2))
        macro_blocks = _compute_cartesian_macro_blocks(
            pos_all, box_A, cart_nb, stencil_report=st_rep, block_size_label=bs
        )
        pos_r, syms_r, regs_r, str_r, subsampled = _subsample_atoms(
            pos_all, syms_all, regs_all, str_all, max_render_atoms
        )
        d_nn = math.sqrt(3.0) * 0.25 * a_ref_A
        bonds = _compute_bonds_kdtree(pos_r, cutoff_A=1.15 * d_nn)

        n_occ = 8 * int(mask.counts["active_anions"])
        local_dim = int(stencil.local_dim)
        dim_active = mask.n_active_atoms * local_dim
        dim_box = mask.n_atoms * local_dim
        csr_gib, kane_gib, comp_x = _estimate_csr_and_kane3d_memory(
            hilbert_dim_box=dim_box,
            hilbert_dim_alloc=int(stencil.dimension),
            nnz_per_row=_nnz_per_row_for_model("zincblende", het_card.basis),
            mask_bytes=int(stencil.mask_nbytes),
            two_vec_override_gib=float(st_rep["two_vec_vram_gib"]),
        )
        n_trap_atoms = int(len(mask.trap_atom_indices)) if mask.trap_atom_indices is not None else 0

        if is_trap:
            title = f"Trap-QD Supercrystal ({trap_scale:.2f}x trap in {n_dots}x{n_dots}x{n_dots} {pair})"
            subtitle = (
                f"{n_trap_atoms:,} trap-core atoms inside {mask.n_active_atoms:,} active film atoms; "
                f"central trap with scale factor {trap_scale:.2f}"
            )
            rec_solver = "GPU-resident c128 Rayleigh-Ritz ChebFD"
            notes = (
                f"Trap QD center at {[round(v, 1) for v in (mask.trap_center_A or (0, 0, 0))]} A; "
                "The v2.1.0 archive reports 93.7% hole and 74.3% electron trap-core localization."
            )
        else:
            title = f"Disordered {n_dots}x{n_dots}x{n_dots} {pair} CQD Film (sigma={100*sigma:.0f}%, p={neck_prob:.2f})"
            subtitle = (
                f"{mask.n_active_atoms:,} active / {mask.n_atoms:,} box atoms; "
                f"B={bs} void skipping + int8 analytic Eshelby strain"
            )
            rec_solver = "BlockSparseZincblendeStencil + SRAM KPM + 4-Vector Kubo"
            notes = (
                f"Open necks: {mask.metadata['n_necks_open']}/{mask.metadata['n_necks_total']} "
                f"({100*mask.metadata['percolation_fraction']:.1f}%); "
                f"estimated block-sparse state-vector memory saving = {st_rep['vram_saving_pct']:.1f}%."
            )

        return _pack_scene_payload(
            source="parametric",
            preset_id=pid,
            title=title,
            subtitle=subtitle,
            system_kind="trap_qd_supercrystal" if is_trap else "disordered_cqd_film",
            lattice="zincblende",
            material=pair,
            render_image=RENDER_CQD,
            cell_vectors_A=np.diag(box_A),
            positions_A=pos_r,
            symbols=syms_r,
            regions=regs_r,
            strain_pct=str_r,
            count_active_exact=mask.n_active_atoms,
            count_box_equivalent=mask.n_atoms,
            bonds=bonds,
            octahedra=[],
            macro_blocks=macro_blocks,
            continuum_voxels=None,
            exact_species_counts=exact_sp,
            subsampled=subsampled,
            warnings=warnings,
            physics_card={
                "stoichiometric_n_occ": int(n_occ),
                "stoichiometry_formula": "8 * N_anion (zincblende CQD film)",
                "basis": f"{het_card.basis}+SOC",
                "hilbert_dim_active": int(dim_active),
                "hilbert_dim_box": int(dim_box),
                "csr_c128_gib": _sig6(csr_gib),
                "kane3d_2vec_gib": _sig6(kane_gib),
                "memory_compression_x": round(comp_x, 2),
                "vram_saving_pct": float(macro_blocks["vram_saving_pct"]),
                "recommended_solver": rec_solver,
                "solver_notes": notes,
                "verified_benchmark": _match_verified_benchmark(pid, pair),
                "trap_atoms_count": n_trap_atoms,
            },
        )

    # ------------------------------------------------------------------
    # 10. Continuum 3D 8-Band Kane Morphology
    # ------------------------------------------------------------------
    if pid == "continuum_kane8_cage":
        mat_preset = str(cfg.get("material_preset", "hgte_cdte_novik_2005"))
        morph = str(cfg.get("morphology", "200_cage"))
        a_nm = float(cfg.get("a_nm", 14.0))
        xbar = float(cfg.get("xbar", 0.25))
        w_inter_nm = float(cfg.get("w_inter_nm", 0.6))
        grid_n = max(8, min(28, int(cfg.get("grid_n", 20))))
        pw_M = max(2, min(10, int(cfg.get("pw_cutoff_M", 4))))

        geom_spec = GeometrySpec(
            morphology=morph,
            a_nm=a_nm,
            xbar=xbar,
            w_inter_nm=w_inter_nm,
            lam=1.0,
            grid_n=grid_n,
        )
        return _build_continuum_scene(
            source="parametric",
            preset_id=pid,
            title=f"Continuum 8-Band Kane {morph} ({a_nm:.1f} nm, x_bar={xbar:.2f})",
            subtitle=f"Burt-Foreman PW (M={pw_M}) + 3D Khachaturyan-Eshelby strain ({mat_preset})",
            geom_spec=geom_spec,
            material_preset=mat_preset,
            pw_cutoff_M=pw_M,
            warnings=warnings,
        )

    raise ValueError(f"Unhandled preset_id: {preset_id!r}.")


# ---------------------------------------------------------------------------
# Multi-Format Upload Parser (.xyz/.extxyz, POSCAR/.vasp, .cif, .yaml/.json)
# ---------------------------------------------------------------------------

def _clean_element_symbol(raw: str) -> str:
    tok = re.sub(r"[^A-Za-z]", "", str(raw).strip())
    if not tok:
        raise ValueError(f"Invalid chemical element symbol: {raw!r}.")
    if len(tok) == 1:
        return tok.upper()
    return tok[0].upper() + tok[1:].lower()


def _parse_cif_float(raw: str) -> float:
    cleaned = re.sub(r"\([^)]*\)", "", str(raw).strip())
    return float(cleaned)


def _cell_matrix_from_parameters(
    a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float
) -> np.ndarray:
    """Exact crystallographic metric conversion ``(a,b,c,alpha,beta,gamma) -> 3x3 row vectors`` in A."""
    if min(a, b, c) <= 0.0:
        raise ValueError(f"CIF cell lengths must be positive, got ({a}, {b}, {c}).")
    al = math.radians(alpha_deg)
    be = math.radians(beta_deg)
    ga = math.radians(gamma_deg)
    sin_g = math.sin(ga)
    cos_g = math.cos(ga)
    cos_a = math.cos(al)
    cos_b = math.cos(be)
    if abs(sin_g) < 1e-10:
        raise ValueError(f"Degenerate CIF gamma angle: {gamma_deg}.")

    va = np.array([a, 0.0, 0.0], dtype=np.float64)
    vb = np.array([b * cos_g, b * sin_g, 0.0], dtype=np.float64)
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz_sq = c * c - cx * cx - cy * cy
    if cz_sq < -1e-6:
        raise ValueError("Invalid CIF cell angles: non-positive cell volume.")
    cz = math.sqrt(max(0.0, cz_sq))
    vc = np.array([cx, cy, cz], dtype=np.float64)
    return np.vstack([va, vb, vc])


def _tokenize_cif_line(line: str) -> List[str]:
    """Tokenize a single CIF data line respecting single/double quotes and ``#`` comments."""
    tokens: List[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "#":
            break
        if ch in ("'", '"'):
            quote = ch
            j = i + 1
            while j < n and not (line[j] == quote and (j + 1 == n or line[j + 1].isspace())):
                j += 1
            tokens.append(line[i + 1 : j])
            i = j + 1
        else:
            j = i
            while j < n and not line[j].isspace():
                j += 1
            tokens.append(line[i:j])
            i = j
    return tokens


def _eval_cif_symop_expr(expr: str, x: float, y: float, z: float) -> float:
    """Safely evaluate one affine CIF symmetry coordinate expression like ``1/2-x+y``."""
    s = expr.replace(" ", "").lower()
    if not s:
        raise ValueError("Empty CIF symmetry expression.")
    # Split signed terms
    terms = re.findall(r"[+-]?[^+-]+", s)
    total = 0.0
    for term in terms:
        sign = -1.0 if term.startswith("-") else 1.0
        body = term.lstrip("+-")
        if body == "x":
            total += sign * x
        elif body == "y":
            total += sign * y
        elif body == "z":
            total += sign * z
        elif "/" in body:
            num, den = body.split("/", 1)
            total += sign * (float(num) / float(den))
        else:
            total += sign * float(body)
    return total


def _parse_xyz(raw_text: str) -> Tuple[np.ndarray, List[str], List[str], np.ndarray, Optional[np.ndarray], str]:
    lines = [ln.rstrip("\r\n") for ln in raw_text.splitlines()]
    # Skip leading blank lines
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx >= len(lines):
        raise ValueError("Empty XYZ file.")

    try:
        n_atoms = int(lines[idx].strip().split()[0])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"XYZ line 1 must be an integer atom count, got {lines[idx]!r}.") from exc
    if n_atoms <= 0:
        raise ValueError(f"XYZ atom count must be > 0, got {n_atoms}.")
    if idx + 1 >= len(lines):
        raise ValueError("XYZ file missing comment line and coordinates.")

    comment = lines[idx + 1].strip()
    cell_vecs: Optional[np.ndarray] = None
    lat_match = re.search(r'Lattice\s*=\s*"([^"]+)"', comment, flags=re.IGNORECASE)
    if lat_match:
        vals = [float(v) for v in lat_match.group(1).split()]
        if len(vals) != 9:
            raise ValueError(f"Extended XYZ Lattice must have 9 floats, got {len(vals)}.")
        cell_vecs = np.asarray(vals, dtype=np.float64).reshape(3, 3)

    # Parse optional Properties=... column map
    region_col: Optional[int] = None
    strain_col: Optional[int] = None
    prop_match = re.search(r"Properties\s*=\s*([^\s\"']+)", comment, flags=re.IGNORECASE)
    if prop_match:
        parts = prop_match.group(1).split(":")
        col_cursor = 0
        for p_i in range(0, len(parts) - 2, 3):
            pname = parts[p_i].strip().lower()
            pcount = int(parts[p_i + 2])
            if pname in ("region", "region_id", "tag", "layer"):
                region_col = col_cursor
            elif pname in ("strain", "strain_pct", "hydro_strain"):
                strain_col = col_cursor
            col_cursor += pcount

    coord_lines = [ln.strip() for ln in lines[idx + 2 :] if ln.strip()]
    if len(coord_lines) < n_atoms:
        raise ValueError(
            f"XYZ declares {n_atoms} atoms but only {len(coord_lines)} coordinate lines were found."
        )

    positions = np.empty((n_atoms, 3), dtype=np.float64)
    symbols: List[str] = []
    regions: List[str] = []
    strains = np.zeros(n_atoms, dtype=np.float64)
    _int_region_map = {"0": "core", "1": "shell", "2": "surface", "3": "neck", "4": "trap"}

    for i in range(n_atoms):
        toks = coord_lines[i].split()
        if len(toks) < 4:
            raise ValueError(f"XYZ atom line {i + 1} has fewer than 4 fields: {coord_lines[i]!r}.")
        symbols.append(_clean_element_symbol(toks[0]))
        try:
            positions[i, 0] = float(toks[1])
            positions[i, 1] = float(toks[2])
            positions[i, 2] = float(toks[3])
        except ValueError as exc:
            raise ValueError(f"XYZ non-numeric coordinate at atom {i + 1}: {coord_lines[i]!r}.") from exc

        reg_val = "bulk"
        if region_col is not None and region_col < len(toks):
            raw_r = toks[region_col].strip().lower()
            reg_val = _int_region_map.get(raw_r, raw_r)
        elif len(toks) >= 5 and strain_col != 4:
            # Infer extra column: string -> region, float -> strain_pct
            try:
                strains[i] = float(toks[4])
            except ValueError:
                reg_val = toks[4].strip().lower()

        if strain_col is not None and strain_col < len(toks):
            try:
                strains[i] = float(toks[strain_col])
            except ValueError:
                pass
        elif len(toks) >= 6 and region_col is None:
            try:
                strains[i] = float(toks[5])
            except ValueError:
                pass
        regions.append(reg_val)

    return positions, symbols, regions, strains, cell_vecs, comment


def _parse_poscar(raw_text: str) -> Tuple[np.ndarray, List[str], List[str], np.ndarray, np.ndarray, str]:
    lines = [ln.rstrip("\r\n") for ln in raw_text.splitlines()]
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) < 8:
        raise ValueError("POSCAR/VASP file is too short (expected >= 8 lines).")

    comment = lines[0].strip() or "VASP Structure"
    try:
        scale_raw = float(lines[1].strip().split()[0])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"POSCAR line 2 scaling factor is invalid: {lines[1]!r}.") from exc
    if scale_raw == 0.0:
        raise ValueError("POSCAR scaling factor must be non-zero.")

    lat_rows: List[List[float]] = []
    for k in range(2, 5):
        toks = lines[k].split()
        if len(toks) < 3:
            raise ValueError(f"POSCAR lattice vector line {k + 1} has fewer than 3 floats.")
        lat_rows.append([float(toks[0]), float(toks[1]), float(toks[2])])
    lat = np.asarray(lat_rows, dtype=np.float64)
    det_v = abs(float(np.linalg.det(lat)))
    if det_v < 1e-12:
        raise ValueError("POSCAR lattice vectors are linearly dependent (zero cell volume).")

    if scale_raw < 0.0:
        scale = ((-scale_raw) / det_v) ** (1.0 / 3.0)
    else:
        scale = scale_raw
    cell_vecs = lat * scale

    cursor = 5
    toks5 = lines[cursor].split()
    if not toks5:
        raise ValueError("POSCAR missing species/counts line.")
    # VASP 5+ has element symbols on line 6; VASP 4 has integer counts directly
    is_vasp5 = all(re.match(r"^[A-Za-z]", t) for t in toks5)
    if is_vasp5:
        sp_names = [_clean_element_symbol(t) for t in toks5]
        cursor += 1
        if cursor >= len(lines):
            raise ValueError("POSCAR missing atom counts line.")
        counts_toks = lines[cursor].split()
        if len(counts_toks) != len(sp_names):
            raise ValueError(
                f"POSCAR species count ({len(sp_names)}) != counts entries ({len(counts_toks)})."
            )
        counts = [int(t) for t in counts_toks]
    else:
        counts = [int(t) for t in toks5]
        sp_names = [f"X{i + 1}" for i in range(len(counts))]

    if any(c < 0 for c in counts) or sum(counts) <= 0:
        raise ValueError(f"POSCAR invalid atom counts: {counts}.")

    cursor += 1
    if cursor >= len(lines):
        raise ValueError("POSCAR missing coordinate mode line.")
    mode_line = lines[cursor].strip()
    if mode_line.lower().startswith("s"):  # Selective dynamics
        cursor += 1
        if cursor >= len(lines):
            raise ValueError("POSCAR missing Direct/Cartesian line after Selective dynamics.")
        mode_line = lines[cursor].strip()

    m_char = mode_line[:1].lower()
    if m_char == "d":
        is_direct = True
    elif m_char in ("c", "k"):
        is_direct = False
    else:
        raise ValueError(
            f"POSCAR coordinate mode must start with 'Direct' or 'Cartesian', got {mode_line!r}."
        )
    cursor += 1

    total_atoms = sum(counts)
    symbols: List[str] = []
    for sp, cnt in zip(sp_names, counts):
        symbols.extend([sp] * cnt)

    coord_rows = [ln.strip() for ln in lines[cursor:] if ln.strip()]
    if len(coord_rows) < total_atoms:
        raise ValueError(
            f"POSCAR declares {total_atoms} atoms but only {len(coord_rows)} coordinate lines follow."
        )

    raw_coords = np.empty((total_atoms, 3), dtype=np.float64)
    for i in range(total_atoms):
        toks = coord_rows[i].split()
        if len(toks) < 3:
            raise ValueError(f"POSCAR atom line {i + 1} has fewer than 3 coordinates.")
        raw_coords[i, 0] = float(toks[0])
        raw_coords[i, 1] = float(toks[1])
        raw_coords[i, 2] = float(toks[2])

    positions = (raw_coords @ cell_vecs) if is_direct else (raw_coords * scale)
    regions = ["bulk"] * total_atoms
    strains = np.zeros(total_atoms, dtype=np.float64)
    return positions, symbols, regions, strains, cell_vecs, comment


def _parse_cif(raw_text: str) -> Tuple[np.ndarray, List[str], List[str], np.ndarray, np.ndarray, str]:
    lines = [ln.rstrip("\r\n") for ln in raw_text.splitlines()]
    scalars: Dict[str, str] = {}
    atom_headers: List[str] = []
    atom_rows: List[List[str]] = []
    symop_rows: List[str] = []
    block_title = "CIF Crystal Structure"

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i].strip()
        if not raw or raw.startswith("#"):
            i += 1
            continue
        if raw.lower().startswith("data_"):
            block_title = raw[5:].strip() or block_title
            i += 1
            continue
        if raw.lower() == "loop_":
            i += 1
            headers: List[str] = []
            while i < n:
                h_line = lines[i].strip()
                if not h_line or h_line.startswith("#"):
                    i += 1
                    continue
                if h_line.startswith("_"):
                    headers.append(h_line.split()[0].lower())
                    i += 1
                else:
                    break
            # Read loop data tokens until next tag, loop_, data_, or EOF
            data_tokens: List[str] = []
            while i < n:
                d_line = lines[i].strip()
                if not d_line or d_line.startswith("#"):
                    i += 1
                    continue
                low = d_line.lower()
                if low == "loop_" or low.startswith("data_") or d_line.startswith("_"):
                    break
                data_tokens.extend(_tokenize_cif_line(d_line))
                i += 1

            n_cols = len(headers)
            if n_cols > 0:
                if any(h.startswith("_atom_site_") for h in headers):
                    atom_headers = headers
                    for r0 in range(0, len(data_tokens) - n_cols + 1, n_cols):
                        atom_rows.append(data_tokens[r0 : r0 + n_cols])
                elif any(
                    h in ("_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz")
                    for h in headers
                ):
                    sym_col = next(
                        idx_h
                        for idx_h, h in enumerate(headers)
                        if h in ("_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz")
                    )
                    for r0 in range(0, len(data_tokens) - n_cols + 1, n_cols):
                        symop_rows.append(data_tokens[r0 + sym_col])
            continue

        if raw.startswith("_"):
            toks = _tokenize_cif_line(raw)
            if len(toks) >= 2:
                scalars[toks[0].lower()] = toks[1]
            i += 1
            continue
        i += 1

    required_len = ("_cell_length_a", "_cell_length_b", "_cell_length_c")
    if not all(k in scalars for k in required_len):
        raise ValueError("CIF is missing _cell_length_a, _cell_length_b, or _cell_length_c.")

    a = _parse_cif_float(scalars["_cell_length_a"])
    b = _parse_cif_float(scalars["_cell_length_b"])
    c = _parse_cif_float(scalars["_cell_length_c"])
    alpha = _parse_cif_float(scalars.get("_cell_angle_alpha", "90.0"))
    beta = _parse_cif_float(scalars.get("_cell_angle_beta", "90.0"))
    gamma = _parse_cif_float(scalars.get("_cell_angle_gamma", "90.0"))
    cell_vecs = _cell_matrix_from_parameters(a, b, c, alpha, beta, gamma)

    if not atom_rows:
        raise ValueError("CIF contains no _atom_site_ coordinate loop.")

    h_idx = {h: idx_h for idx_h, h in enumerate(atom_headers)}
    sym_col = h_idx.get("_atom_site_type_symbol", h_idx.get("_atom_site_label"))
    if sym_col is None:
        raise ValueError("CIF _atom_site_ loop lacks _atom_site_type_symbol and _atom_site_label.")

    has_fract = all(k in h_idx for k in ("_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"))
    has_cartn = all(k in h_idx for k in ("_atom_site_cartn_x", "_atom_site_cartn_y", "_atom_site_cartn_z"))
    if not (has_fract or has_cartn):
        raise ValueError("CIF _atom_site_ loop lacks fractional (_atom_site_fract_*) and Cartesian coordinates.")

    base_syms: List[str] = []
    base_coords: List[Tuple[float, float, float]] = []
    for row in atom_rows:
        sym = _clean_element_symbol(row[sym_col])
        if has_fract:
            fx = _parse_cif_float(row[h_idx["_atom_site_fract_x"]])
            fy = _parse_cif_float(row[h_idx["_atom_site_fract_y"]])
            fz = _parse_cif_float(row[h_idx["_atom_site_fract_z"]])
            base_coords.append((fx, fy, fz))
        else:
            cx = _parse_cif_float(row[h_idx["_atom_site_cartn_x"]])
            cy = _parse_cif_float(row[h_idx["_atom_site_cartn_y"]])
            cz = _parse_cif_float(row[h_idx["_atom_site_cartn_z"]])
            base_coords.append((cx, cy, cz))
        base_syms.append(sym)

    if has_fract:
        # Expand explicit CIF symmetry operations if present (with periodic deduplication)
        if len(symop_rows) > 1:
            exp_frac: List[np.ndarray] = []
            exp_syms: List[str] = []
            for sym, (fx, fy, fz) in zip(base_syms, base_coords):
                for op in symop_rows:
                    parts = [p.strip() for p in op.split(",")]
                    if len(parts) != 3:
                        continue
                    nf = np.array(
                        [
                            _eval_cif_symop_expr(parts[0], fx, fy, fz) % 1.0,
                            _eval_cif_symop_expr(parts[1], fx, fy, fz) % 1.0,
                            _eval_cif_symop_expr(parts[2], fx, fy, fz) % 1.0,
                        ],
                        dtype=np.float64,
                    )
                    # Wrap values very close to 1.0 back to 0.0
                    nf = np.where(np.isclose(nf, 1.0, atol=1e-4), 0.0, nf)
                    dup = False
                    for prev_f in exp_frac:
                        df = nf - prev_f
                        df -= np.round(df)
                        if float(np.linalg.norm(df)) < 1e-3:
                            dup = True
                            break
                    if not dup:
                        exp_frac.append(nf)
                        exp_syms.append(sym)
            frac_arr = np.asarray(exp_frac, dtype=np.float64)
            symbols = exp_syms
        else:
            frac_arr = np.asarray(base_coords, dtype=np.float64)
            symbols = base_syms
        positions = frac_arr @ cell_vecs
    else:
        positions = np.asarray(base_coords, dtype=np.float64)
        symbols = base_syms

    regions = ["bulk"] * len(symbols)
    strains = np.zeros(len(symbols), dtype=np.float64)
    return positions, symbols, regions, strains, cell_vecs, block_title


def _infer_crystal_family_and_octahedra(
    positions_A: np.ndarray,
    symbols: Sequence[str],
    species_counts: Mapping[str, int],
    *,
    cell_vectors_A: Optional[np.ndarray] = None,
) -> Tuple[str, str, List[Dict[str, Any]], float]:
    """Auto-infer crystal family, matched material label, optional [BX6] octahedra, and NN bond cutoff."""
    el_set = set(species_counts.keys())
    octahedra: List[Dict[str, Any]] = []

    # 1. Detect perovskite BX6 octahedral coordination (Pb/Sn + Br/I/Cl/F)
    b_present = [el for el in ("Pb", "Sn") if el in el_set]
    x_present = [el for el in ("Br", "I", "Cl", "F") if el in el_set]
    if b_present and x_present and len(positions_A) >= 4:
        b_sym = b_present[0]
        x_sym = x_present[0]
        b_idx = np.array([i for i, s in enumerate(symbols) if s == b_sym], dtype=np.int64)
        x_idx = np.array([i for i, s in enumerate(symbols) if s == x_sym], dtype=np.int64)
        if len(b_idx) > 0 and len(x_idx) > 0:
            x_coords = positions_A[x_idx]
            # For small periodic unit cells (e.g. 5-atom primitive CsPbBr3 CIF), include periodic images
            # so octahedral halogen coordination across unit-cell faces is resolved completely.
            if cell_vectors_A is not None and len(positions_A) <= 64 and len(x_coords) < 6 * len(b_idx):
                shifts = np.array(
                    [
                        ix * cell_vectors_A[0] + iy * cell_vectors_A[1] + iz * cell_vectors_A[2]
                        for ix in (-1, 0, 1)
                        for iy in (-1, 0, 1)
                        for iz in (-1, 0, 1)
                    ],
                    dtype=np.float64,
                )
                x_pool = (x_coords[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
            else:
                x_pool = x_coords
            if len(x_pool) >= 6:
                x_tree = cKDTree(x_pool)
                dists, nbrs = x_tree.query(positions_A[b_idx], k=6)
                if dists.ndim == 1:
                    dists = dists[:, None]
                    nbrs = nbrs[:, None]
                oct_col = _OCTAHEDRA_COLORS.get(x_sym, "#22d3ee")
                for row_i, bi in enumerate(b_idx):
                    if float(np.max(dists[row_i])) <= 3.6 and float(np.min(dists[row_i])) >= 1.5:
                        verts = x_pool[nbrs[row_i]]
                        octahedra.append(
                            {
                                "center_A": [round(float(v), 4) for v in positions_A[bi]],
                                "vertices_A": _round_vec3(verts, 4),
                                "color": oct_col,
                                "b_symbol": b_sym,
                                "x_symbol": x_sym,
                            }
                        )
        a_sym = next((a for a in ("Cs", "Rb", "K") if a in el_set), "Cs")
        mat_label = f"{a_sym}{b_sym}{x_sym}3"
        return "perovskite_pm3m", mat_label, octahedra, 3.5

    # 2. Rocksalt IV-VI (Pb/Sn + S/Se/Te)
    if (el_set & _RS_CATIONS) and (el_set & {"S", "Se", "Te"}):
        c_el = next(el for el in ("Pb", "Sn") if el in el_set)
        a_el = next(el for el in ("S", "Se", "Te") if el in el_set)
        return "rocksalt", f"{c_el}{a_el}", [], 3.55

    # 3. Zincblende II-VI / III-V
    if (el_set & _ZB_CATIONS) and (el_set & _ZB_ANIONS):
        cats = [el for el in ("Hg", "Cd", "Zn", "In", "Ga", "Al") if el in el_set]
        ans = [el for el in ("Te", "Se", "S", "As", "P", "Sb") if el in el_set]
        if len(cats) >= 2 and len(ans) >= 2:
            mat_label = f"{cats[0]}{ans[0]}/{cats[1]}{ans[1]}"
        elif len(cats) >= 2:
            mat_label = f"{cats[0]}{ans[0]}/{cats[1]}{ans[0]}"
        else:
            mat_label = f"{cats[0]}{ans[0]}"
        return "zincblende", mat_label, [], 3.25

    # 4. General crystal/molecule: estimate NN cutoff from covalent radii
    radii = [_element_meta(s)[1] for s in el_set]
    cutoff = min(3.6, max(1.8, 2.0 * max(radii) * 1.18)) if radii else 3.0
    formula = "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in sorted(species_counts.items()))
    return "general", formula or "Custom", [], cutoff


def _detect_upload_format(filename: str, raw_text: str) -> str:
    fname = Path(filename).name
    low_name = fname.lower()
    suffix = Path(fname).suffix.lower()

    if suffix in (".xyz", ".extxyz"):
        return "xyz"
    if suffix == ".vasp" or low_name in ("poscar", "contcar") or low_name.startswith(("poscar", "contcar")):
        return "poscar"
    if suffix == ".cif":
        return "cif"
    if suffix in (".json", ".yaml", ".yml"):
        return "yaml_json"

    # Content sniffing fallback
    stripped = raw_text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        return "yaml_json"
    if re.search(r"^\s*(data_|_cell_length_a|_atom_site_)", raw_text, flags=re.MULTILINE | re.IGNORECASE):
        return "cif"
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if lines:
        if re.match(r"^\d+$", lines[0]) and len(lines) >= 3:
            # Check if line 2 looks like XYZ coordinates (Element x y z)
            toks = lines[2].split()
            if len(toks) >= 4 and re.match(r"^[A-Za-z]{1,2}\d*$", toks[0]):
                return "xyz"
        if len(lines) >= 8:
            try:
                float(lines[1].split()[0])
                if all(len(lines[k].split()) >= 3 for k in (2, 3, 4)):
                    return "poscar"
            except (ValueError, IndexError):
                pass
        if ":" in lines[0]:
            return "yaml_json"

    raise ValueError(
        f"Unrecognized structure file format for {filename!r}. "
        "Supported formats: .xyz/.extxyz, POSCAR/CONTCAR/.vasp, .cif, .yaml/.yml/.json."
    )


def parse_uploaded_structure(
    filename: str,
    raw_text: str,
    max_render_atoms: int = DEFAULT_MAX_RENDER_ATOMS,
) -> Dict[str, Any]:
    """Parse an uploaded structure or kane3d config into a ``kane3d.studio_scene.v1`` payload."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("filename must be a non-empty string.")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Uploaded structure text is empty.")

    fmt = _detect_upload_format(filename, raw_text)
    stem = Path(filename).stem or Path(filename).name
    warnings: List[str] = []

    # ------------------------------------------------------------------
    # YAML / JSON: SimulationSpec, Preset config, Custom atoms, or Bundle
    # ------------------------------------------------------------------
    if fmt == "yaml_json":
        try:
            data = json.loads(raw_text) if raw_text.lstrip().startswith(("{", "[")) else yaml.safe_load(raw_text)
        except Exception as exc:
            raise ValueError(f"Malformed YAML/JSON upload {filename!r}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("YAML/JSON upload must decode to a JSON object / mapping.")

        # Case A: preset descriptor {"preset": ..., "params": ...}
        if "preset_id" in data or "preset" in data:
            pid = str(data.get("preset_id") or data.get("preset"))
            scene = build_parametric_scene(
                pid,
                params=data.get("params") if isinstance(data.get("params"), dict) else None,
                max_render_atoms=max_render_atoms,
            )
            scene["source"] = "upload"
            scene["title"] = f"{filename} ({scene['title']})"
            return scene

        # Case B: kane3d.bundle.v1 / v2 manifest
        schema_v = str(data.get("schema_version", ""))
        if schema_v.startswith("kane3d.bundle."):
            if "spec" in data and isinstance(data["spec"], dict) and "geometry" in data["spec"]:
                spec = SimulationSpec.from_dict(data["spec"])
                g = spec.geometry
                if g.grid_n > 24:
                    warnings.append(f"Downsampled visualization grid_n from {g.grid_n} to 24 for interactive 3D rendering.")
                    g = GeometrySpec(
                        morphology=g.morphology,
                        a_nm=g.a_nm,
                        xbar=g.xbar,
                        w_inter_nm=g.w_inter_nm,
                        lam=g.lam,
                        eta=g.eta,
                        grid_n=24,
                        qw_well_nm=g.qw_well_nm,
                        qd_radius_nm=g.qd_radius_nm,
                    )
                scene = _build_continuum_scene(
                    source="upload",
                    preset_id=None,
                    title=f"Bundle: {spec.name} ({filename})",
                    subtitle=f"{schema_v} manifest ({g.morphology}, a={g.a_nm:.1f} nm)",
                    geom_spec=g,
                    material_preset=spec.material_preset,
                    pw_cutoff_M=spec.solver.pw_cutoff_M,
                    warnings=warnings,
                )
                return scene

            # v2 multiscale transport bundle (dots / grid_shape / n_dots)
            dot_positions = data.get("dot_positions_A") or data.get("positions_A")
            if dot_positions is None and isinstance(data.get("grid_shape"), (list, tuple)) and len(data["grid_shape"]) == 3:
                gx, gy, gz = (int(v) for v in data["grid_shape"])
                pitch_A = float(data.get("pitch_nm", 6.0)) * 10.0
                pts = [
                    [(ix + 0.5) * pitch_A, (iy + 0.5) * pitch_A, (iz + 0.5) * pitch_A]
                    for ix in range(gx)
                    for iy in range(gy)
                    for iz in range(gz)
                ]
                dot_positions = pts
            if dot_positions is not None:
                pos_arr = np.asarray(dot_positions, dtype=np.float64)
                n_dots = len(pos_arr)
                span = np.ptp(pos_arr, axis=0) + 12.0 if n_dots > 0 else np.array([20.0, 20.0, 20.0])
                bonds = _compute_bonds_kdtree(pos_arr, cutoff_A=float(data.get("pitch_nm", 6.0)) * 11.5)
                macro_blocks = _compute_cartesian_macro_blocks(pos_arr, tuple(span), (2, 2, 2), block_size_label=2)
                return _pack_scene_payload(
                    source="upload",
                    preset_id=None,
                    title=f"Multiscale Bundle: {filename}",
                    subtitle=f"{schema_v} ({n_dots} downfolded QD sites)",
                    system_kind="multiscale_bundle",
                    lattice="general",
                    material=str(data.get("material", "HgTe/CdTe")),
                    render_image=RENDER_METHODOLOGY,
                    cell_vectors_A=np.diag(span),
                    positions_A=pos_arr,
                    symbols=["QD"] * n_dots,
                    regions=["core"] * n_dots,
                    strain_pct=np.zeros(n_dots, dtype=np.float64),
                    count_active_exact=n_dots,
                    count_box_equivalent=n_dots,
                    bonds=bonds,
                    octahedra=[],
                    macro_blocks=macro_blocks,
                    continuum_voxels=None,
                    warnings=warnings,
                    physics_card={
                        "stoichiometric_n_occ": int(2 * n_dots),
                        "stoichiometry_formula": "2 * N_dots (downfolded Kramers subspace)",
                        "basis": "Wannier-patch / q-LoRA effective TB",
                        "hilbert_dim_active": int(4 * n_dots),
                        "hilbert_dim_box": int(4 * n_dots),
                        "csr_c128_gib": _sig6((4 * n_dots * 24 * 20) / _GIB),
                        "kane3d_2vec_gib": _sig6((2 * 4 * n_dots * 8) / _GIB),
                        "memory_compression_x": 30.0,
                        "vram_saving_pct": float(macro_blocks["vram_saving_pct"]),
                        "recommended_solver": "Track B Multiscale Poisson-Schrodinger / Transport",
                        "solver_notes": f"Parsed {schema_v} manifest.",
                        "verified_benchmark": None,
                    },
                )

        # Case C: SimulationSpec YAML/JSON
        if "geometry" in data or "morphology" in data:
            if "geometry" in data and isinstance(data["geometry"], dict):
                spec = SimulationSpec.from_dict(data)
                g = spec.geometry
                mat_p = spec.material_preset
                pw_m = spec.solver.pw_cutoff_M
                name_lbl = spec.name
            else:
                g = GeometrySpec(
                    morphology=str(data.get("morphology", "200_cage")),
                    a_nm=float(data.get("a_nm", 14.0)),
                    xbar=float(data.get("xbar", 0.25)),
                    w_inter_nm=float(data.get("w_inter_nm", 0.6)),
                    grid_n=min(24, int(data.get("grid_n", 20))),
                )
                mat_p = str(data.get("material_preset", "hgte_cdte_novik_2005"))
                pw_m = int(data.get("pw_cutoff_M", 4))
                name_lbl = str(data.get("name", stem))
            if g.grid_n > 24:
                warnings.append(f"Capped grid_n from {g.grid_n} to 24 for interactive 3D preview.")
                g = GeometrySpec(
                    morphology=g.morphology,
                    a_nm=g.a_nm,
                    xbar=g.xbar,
                    w_inter_nm=g.w_inter_nm,
                    lam=g.lam,
                    eta=g.eta,
                    grid_n=24,
                    qw_well_nm=g.qw_well_nm,
                    qd_radius_nm=g.qd_radius_nm,
                )
            return _build_continuum_scene(
                source="upload",
                preset_id=None,
                title=f"{name_lbl} ({filename})",
                subtitle=f"Uploaded kane3d SimulationSpec ({g.morphology}, a={g.a_nm:.1f} nm)",
                geom_spec=g,
                material_preset=mat_p,
                pw_cutoff_M=pw_m,
                warnings=warnings,
            )

        # Case D: Custom atom list JSON/YAML {"atoms": [{"symbol": "Hg", "pos": [x,y,z]}, ...]}
        if "atoms" in data and isinstance(data["atoms"], list) and len(data["atoms"]) > 0:
            pos_rows: List[List[float]] = []
            symbols: List[str] = []
            regions: List[str] = []
            strains: List[float] = []
            for idx_a, item in enumerate(data["atoms"]):
                if not isinstance(item, dict):
                    raise ValueError(f"Atom entry {idx_a} must be an object.")
                sym = _clean_element_symbol(item.get("symbol") or item.get("species") or item.get("element") or "")
                if "pos" in item or "position" in item or "xyz" in item:
                    p = item.get("pos") or item.get("position") or item.get("xyz")
                    if not isinstance(p, (list, tuple)) or len(p) != 3:
                        raise ValueError(f"Atom entry {idx_a} position must be a 3-element list.")
                    pos_rows.append([float(p[0]), float(p[1]), float(p[2])])
                elif all(k in item for k in ("x", "y", "z")):
                    pos_rows.append([float(item["x"]), float(item["y"]), float(item["z"])])
                else:
                    raise ValueError(f"Atom entry {idx_a} missing coordinates ('pos' or 'x','y','z').")
                symbols.append(sym)
                regions.append(str(item.get("region", "bulk")).strip().lower())
                strains.append(float(item.get("strain_pct", item.get("strain", 0.0))))

            positions = np.asarray(pos_rows, dtype=np.float64)
            strain_arr = np.asarray(strains, dtype=np.float64)
            cell_raw = data.get("cell_vectors_A") or data.get("cell")
            cell_vecs = np.asarray(cell_raw, dtype=np.float64).reshape(3, 3) if cell_raw is not None else None
            comment = str(data.get("title") or data.get("name") or stem)
        else:
            raise ValueError(
                f"YAML/JSON file {filename!r} does not match SimulationSpec, preset config, "
                "kane3d bundle manifest, or custom atoms list."
            )
    elif fmt == "xyz":
        positions, symbols, regions, strain_arr, cell_vecs, comment = _parse_xyz(raw_text)
    elif fmt == "poscar":
        positions, symbols, regions, strain_arr, cell_vecs, comment = _parse_poscar(raw_text)
    elif fmt == "cif":
        positions, symbols, regions, strain_arr, cell_vecs, comment = _parse_cif(raw_text)
    else:
        raise ValueError(f"Unsupported upload format: {fmt!r}.")

    n_exact = int(len(positions))
    if n_exact == 0:
        raise ValueError(f"No atoms parsed from {filename!r}.")

    # Synthesize bounding box if no explicit cell vectors were supplied
    p_min = np.min(positions, axis=0)
    p_max = np.max(positions, axis=0)
    if cell_vecs is None:
        span = np.maximum(p_max - p_min + 6.0, 10.0)
        cell_vecs = np.diag(span)
        origin_A = tuple(float(v) for v in (p_min - 3.0))
        box_extents = tuple(float(v) for v in span)
    else:
        origin_A = (0.0, 0.0, 0.0)
        box_extents = tuple(max(float(np.linalg.norm(cell_vecs[k])), 10.0) for k in range(3))

    exact_sp: Dict[str, int] = {}
    for s in symbols:
        exact_sp[s] = exact_sp.get(s, 0) + 1

    lattice, mat_label, octahedra, bond_cutoff = _infer_crystal_family_and_octahedra(
        positions,
        symbols,
        exact_sp,
        cell_vectors_A=cell_vecs if fmt in ("cif", "poscar", "xyz") else None,
    )

    # Estimate box-equivalent atoms and B=4 macro-blocks over bounding box
    macro_blocks = _compute_cartesian_macro_blocks(
        positions, box_extents, (4, 4, 4), block_size_label=4, origin_A=origin_A
    )
    occ_frac = max(0.05, 1.0 - float(macro_blocks["void_fraction"]))
    box_equiv = max(n_exact, int(round(n_exact / occ_frac)))

    pos_r, syms_r, regs_r, str_r, subsampled = _subsample_atoms(
        positions, symbols, regions, strain_arr, max_render_atoms
    )
    if subsampled:
        warnings.append(
            f"Subsampled rendered atoms from {n_exact:,} to {len(pos_r):,} (exact telemetry preserved)."
        )

    sp_ids_r, _, _ = _build_species_palette(syms_r, exact_counts=exact_sp)
    bonds = _compute_bonds_kdtree(
        pos_r,
        cutoff_A=bond_cutoff,
        species_ids=sp_ids_r,
        heteropolar_only=(lattice in ("zincblende", "rocksalt", "perovskite_pm3m") and len(exact_sp) >= 2),
    )

    # Stoichiometry & Hilbert dimension estimate using real kane3d rules
    if lattice == "perovskite_pm3m":
        n_b = sum(exact_sp.get(el, 0) for el in ("Pb", "Sn"))
        n_x = sum(exact_sp.get(el, 0) for el in _HALOGENS)
        n_bx3 = max(1, n_b + n_x)
        n_occ = 2 * n_b + 8 * n_x
        stoich_formula = "2 * N_B + 8 * N_X (Pm-3m BX3)"
        basis = "sp3d5s*+SOC"
        local_dim = 20
        dim_active = n_bx3 * local_dim
        dim_box = max(dim_active, int(round(dim_active / occ_frac)))
        render_img = RENDER_PEROVSKITE
        rec_solver = "MatrixFreePerovskiteStencil + Stoichiometric ChebFD / B=4 KPM"
    elif lattice == "rocksalt":
        n_cat = sum(exact_sp.get(el, 0) for el in _RS_CATIONS)
        n_an = sum(exact_sp.get(el, 0) for el in {"S", "Se", "Te"})
        n_occ = 8 * n_an + 2 * n_cat
        stoich_formula = "8 * N_anion + 2 * N_cation (rocksalt IV-VI)"
        basis = "sp3d5s*+SOC" if "Te" not in exact_sp else "sp3+SOC"
        local_dim = 20 if basis.startswith("sp3d5") else 8
        dim_active = n_exact * local_dim
        dim_box = box_equiv * local_dim
        render_img = RENDER_2D_HONEYCOMB if (box_extents[2] < 0.6 * min(box_extents[0], box_extents[1])) else RENDER_CQD
        rec_solver = "MatrixFreeRocksaltStencil + Stoichiometric ChebFD / KPM"
    elif lattice == "zincblende":
        n_an = sum(exact_sp.get(el, 0) for el in _ZB_ANIONS)
        n_occ = 8 * n_an
        stoich_formula = "8 * N_anion (zincblende sp3 passivated)"
        basis = "sp3s*+SOC"
        local_dim = 10
        dim_active = n_exact * local_dim
        dim_box = box_equiv * local_dim
        render_img = RENDER_CQD
        rec_solver = "BlockSparseZincblendeStencil (B=4 void-skipping) + ChebFD / KPM"
    else:
        n_occ = 4 * n_exact
        stoich_formula = "4 * N_atoms (generic sp3s* valence estimate)"
        basis = "sp3s*+SOC"
        local_dim = 10
        dim_active = n_exact * local_dim
        dim_box = box_equiv * local_dim
        render_img = RENDER_METHODOLOGY
        rec_solver = "AtomisticSKModel / General Sparse TB"

    csr_gib, kane_gib, comp_x = _estimate_csr_and_kane3d_memory(
        hilbert_dim_box=dim_box,
        hilbert_dim_alloc=dim_active,
        nnz_per_row=_nnz_per_row_for_model(lattice, basis),
        mask_bytes=max(1, n_exact // 4),
    )

    return _pack_scene_payload(
        source="upload",
        preset_id=None,
        title=f"{Path(filename).name}",
        subtitle=f"Uploaded {fmt.upper()} ({mat_label}, {n_exact:,} atoms; {comment[:72]})",
        system_kind=f"uploaded_{lattice}",
        lattice=lattice,
        material=mat_label,
        render_image=render_img,
        cell_vectors_A=cell_vecs,
        positions_A=pos_r,
        symbols=syms_r,
        regions=regs_r,
        strain_pct=str_r,
        count_active_exact=n_exact,
        count_box_equivalent=box_equiv,
        bonds=bonds,
        octahedra=octahedra,
        macro_blocks=macro_blocks,
        continuum_voxels=None,
        exact_species_counts=exact_sp,
        subsampled=subsampled,
        warnings=warnings,
        physics_card={
            "stoichiometric_n_occ": int(n_occ),
            "stoichiometry_formula": stoich_formula,
            "basis": basis,
            "hilbert_dim_active": int(dim_active),
            "hilbert_dim_box": int(dim_box),
            "csr_c128_gib": _sig6(csr_gib),
            "kane3d_2vec_gib": _sig6(kane_gib),
            "memory_compression_x": round(comp_x, 2),
            "vram_saving_pct": float(macro_blocks["vram_saving_pct"]),
            "recommended_solver": rec_solver,
            "solver_notes": (
                f"Auto-detected format={fmt.upper()}, lattice={lattice}, "
                f"octahedra={len(octahedra)}, bonds={bonds['count']}."
            ),
            "verified_benchmark": _match_verified_benchmark(None, mat_label),
        },
    )


# ---------------------------------------------------------------------------
# Fast Live Physics Preview (< 2 s, strictly real kane3d checks)
# ---------------------------------------------------------------------------

def _resolve_cards_for_material(material: str) -> List[str]:
    mat = str(material).strip()
    if not mat:
        return []
    if "/" in mat:
        parts = [p.strip() for p in mat.split("/", 1)]
        out = []
        for p in parts:
            out.extend(_resolve_cards_for_material(p))
        return out
    if mat in ALL_MATERIAL_CARDS:
        return [mat]
    low = mat.lower()
    for k in ALL_MATERIAL_CARDS:
        if k.lower() == low:
            return [k]
    for k in ALL_MATERIAL_CARDS:
        if low.startswith(k.lower()):
            return [k]
    return []


def _base_compound_for_brus(material: str) -> Optional[str]:
    first = str(material).split("/", 1)[0].strip()
    for candidate in (first, first.split("_", 1)[0]):
        for key in MATERIAL_EPS_INF:
            if key.lower() == candidate.lower():
                return key
    return None


def run_fast_preview_simulation(scene_or_params: Mapping[str, Any]) -> Dict[str, Any]:
    """Run real fast (<2 s) ``kane3d`` physics checks for a scene or preset parameter payload."""
    t0 = time.perf_counter()
    if not isinstance(scene_or_params, Mapping):
        raise ValueError("Payload for run_fast_preview_simulation must be a JSON object / dict.")

    if "scene" in scene_or_params and isinstance(scene_or_params["scene"], Mapping):
        scene = dict(scene_or_params["scene"])
        params = dict(scene_or_params.get("params") or {})
    elif scene_or_params.get("schema_version") == SCENE_SCHEMA_VERSION:
        scene = dict(scene_or_params)
        params = dict(scene_or_params.get("params") or {})
    elif (scene_or_params.get("preset_id") or scene_or_params.get("preset")) in _PRESET_BY_ID:
        pid = str(scene_or_params.get("preset_id") or scene_or_params.get("preset"))
        params = dict(scene_or_params.get("params") or {})
        scene = build_parametric_scene(pid, params=params)
    elif scene_or_params.get("material"):
        # Lightweight audit for uploaded or custom structures identified by material + diameter_nm
        mat_in = str(scene_or_params["material"])
        d_in = scene_or_params.get("diameter_nm") or (scene_or_params.get("params") or {}).get("core_diameter_nm")
        params = dict(scene_or_params.get("params") or {})
        if d_in is not None:
            params["core_diameter_nm"] = float(d_in)
        matched_cards = _resolve_cards_for_material(mat_in)
        inferred_lat = "general"
        if matched_cards:
            inferred_lat = _card_lattice_and_a0(get_material_card(matched_cards[0]))[0]
        scene = {
            "preset_id": scene_or_params.get("preset_id"),
            "material": mat_in,
            "lattice": str(scene_or_params.get("lattice") or inferred_lat),
            "bounding_radius_A": 5.0 * float(d_in) if d_in is not None else 18.0,
            "atoms": {"count_active_exact": 0, "count_box_equivalent": 0, "strain_pct": []},
            "physics_card": {},
            "macro_blocks": {},
        }
    else:
        raise ValueError(
            "Provide a kane3d.studio_scene.v1 scene payload, a known preset_id, or a material descriptor."
        )

    material = str(scene.get("material", ""))
    lattice = str(scene.get("lattice", "general"))
    preset_id = scene.get("preset_id")
    physics_card = scene.get("physics_card") or {}

    # 1. Exact bulk band-structure verification via verify_bulk_bands
    bulk_verifications: List[Dict[str, Any]] = []
    for card_name in _resolve_cards_for_material(material):
        vb = verify_bulk_bands(card_name)
        bulk_verifications.append(
            {
                "card": card_name,
                "compound": vb["compound"],
                "lattice_type": vb["lattice_type"],
                "basis": vb["basis"],
                "doi": vb["doi"],
                "eg_eV": round(float(vb["eg_eV"]), 5),
                "delta_so_eV": round(float(vb["delta_so_eV"]), 5)
                if math.isfinite(float(vb["delta_so_eV"]))
                else None,
                "band_edge_location": vb["band_edge_location"],
                "inverted": bool(vb["inverted"]),
                "valence_conduction_ordering": vb["valence_conduction_ordering"],
                "hermitian_err_eV": float(vb["hermitian_err_eV"]),
                "kramers_err_eV": float(vb["kramers_err_eV"]),
                "passed": bool(vb["passed"]),
            }
        )

    # 2. Brus exciton Coulomb & dielectric polarization correction
    brus_report: Optional[Dict[str, Any]] = None
    brus_mat = _base_compound_for_brus(material)
    d_nm_est = params.get("core_diameter_nm")
    if d_nm_est is None:
        rad_A = float(scene.get("bounding_radius_A", 0.0))
        if rad_A > 0.0:
            d_nm_est = 2.0 * rad_A / 10.0
    if brus_mat is not None and d_nm_est is not None and float(d_nm_est) > 0.0:
        br = compute_brus_exciton_correction(
            float(d_nm_est), brus_mat, eps_env=2.0, include_dielectric_polarization=True
        )
        brus_report = {
            "material": brus_mat,
            "diameter_nm": round(float(br["diameter_nm"]), 3),
            "eps_inf": float(br["eps_inf"]),
            "eps_env": float(br["eps_env"]),
            "coulomb_binding_meV": round(1000.0 * float(br["coulomb_binding_eV"]), 2),
            "polarization_self_energy_meV": round(1000.0 * float(br["polarization_self_energy_eV"]), 2),
            "net_shift_meV": round(1000.0 * float(br["net_shift_eV"]), 2),
        }

    # 3. Continuum ellipticity check (k.p continuum scenes only; atomistic TB has no k.p symbol)
    ellipticity_report: Optional[Dict[str, Any]] = None
    if lattice == "continuum_3d":
        kane_preset = material if material in list_kane8_presets() else "hgte_cdte_novik_2005"
        core_m, wall_m = get_material_pair(kane_preset)
        c_ell = check_ellipticity(core_m, ordering="burt_foreman")
        w_ell = check_ellipticity(wall_m, ordering="burt_foreman")
        ellipticity_report = {
            "preset": kane_preset,
            "ordering": "burt_foreman",
            "core": {
                "name": core_m.name,
                "is_elliptic": bool(c_ell.is_elliptic),
                "min_principal_symbol_eig": round(float(c_ell.min_principal_symbol_eig), 4),
                "conduction_curvature": round(float(c_ell.conduction_curvature), 4),
                "warnings": list(c_ell.warnings),
            },
            "wall": {
                "name": wall_m.name,
                "is_elliptic": bool(w_ell.is_elliptic),
                "min_principal_symbol_eig": round(float(w_ell.min_principal_symbol_eig), 4),
                "conduction_curvature": round(float(w_ell.conduction_curvature), 4),
                "warnings": list(w_ell.warnings),
            },
        }

    # 4. Strain summary from rendered atoms & continuum voxels
    atoms_block = scene.get("atoms") or {}
    strain_vals = np.asarray(atoms_block.get("strain_pct") or [], dtype=np.float64)
    strain_stats = _strain_summary(strain_vals)
    strain_stats["n_strained_atoms"] = int(np.count_nonzero(np.abs(strain_vals) > 1e-4))
    cont_vox = scene.get("continuum_voxels")
    if isinstance(cont_vox, dict) and "eshelby_equilibrium_residual" in cont_vox:
        strain_stats["eshelby_equilibrium_residual"] = float(cont_vox["eshelby_equilibrium_residual"])

    # 5. CSR c128 vs. kane3d zero-matrix memory scaling table
    basis_str = str(physics_card.get("basis", "sp3s*+SOC"))
    nnz_row = _nnz_per_row_for_model(lattice, basis_str)
    local_dim = 20 if "d5" in basis_str.lower() else (8 if "sp3+soc" in basis_str.lower() else 10)
    void_frac = float((scene.get("macro_blocks") or {}).get("stencil_void_fraction", 0.0))
    occ_factor = max(0.2, 1.0 - void_frac)

    memory_table: List[Dict[str, Any]] = [
        {
            "label": "Current Scene",
            "box_atoms": int(atoms_block.get("count_box_equivalent", 0)),
            "active_atoms": int(atoms_block.get("count_active_exact", 0)),
            "hilbert_dim_box": int(physics_card.get("hilbert_dim_box", 0)),
            "csr_c128_gib": float(physics_card.get("csr_c128_gib", 0.0)),
            "kane3d_2vec_gib": float(physics_card.get("kane3d_2vec_gib", 0.0)),
            "compression_x": float(physics_card.get("memory_compression_x", 1.0)),
        }
    ]
    for n_sc in (64, 128, 256, 320):
        box_at = (5 * n_sc ** 3) if lattice == "perovskite_pm3m" else (8 * n_sc ** 3)
        bx3_or_at = (4 * n_sc ** 3) if lattice == "perovskite_pm3m" else box_at
        d_box = bx3_or_at * local_dim
        d_alloc = int(round(d_box * occ_factor))
        c_gib, k_gib, cx = _estimate_csr_and_kane3d_memory(
            hilbert_dim_box=d_box,
            hilbert_dim_alloc=d_alloc,
            nnz_per_row=nnz_row,
            mask_bytes=max(1, bx3_or_at // 4),
        )
        memory_table.append(
            {
                "label": f"n={n_sc} ({box_at / 1e6:.1f}M box atoms)",
                "box_atoms": int(box_at),
                "active_atoms": int(round(box_at * occ_factor)),
                "hilbert_dim_box": int(d_box),
                "csr_c128_gib": round(c_gib, 3),
                "kane3d_2vec_gib": round(k_gib, 3),
                "compression_x": round(cx, 1),
            }
        )

    # 6. Matched archived v2.1.0 benchmark points
    benches = _load_archived_benchmarks()
    a3 = benches.get("track_a3") or {}
    a1 = benches.get("track_a1") or {}
    matched_points: List[Dict[str, Any]] = []

    def _matching(rows: Any) -> List[Dict[str, Any]]:
        return [r for r in (rows or []) if _bench_row_matches(preset_id, material, r)]

    if preset_id == "single_qd_hgte":
        for r in _matching(a3.get("multimaterial_qd_sizes")):
            matched_points.append(
                {
                    "diameter_nm": r.get("diameter_nm"),
                    "qd_active_atoms": r.get("qd_active_atoms"),
                    "gap_eV": r.get("gap_eV"),
                    "optical_gap_brus_eV": r.get("optical_gap_brus_eV"),
                    "kramers_eV": r.get("kramers_eV"),
                    "solve_s": r.get("solve_s"),
                }
            )
    elif preset_id == "core_shell_cdse_zns":
        for r in _matching(a3.get("core_shell_curves")):
            matched_points.append(
                {
                    "pair": r.get("pair"),
                    "core_diameter_nm": r.get("core_diameter_nm"),
                    "shell_nm": r.get("shell_nm"),
                    "gap_eV": r.get("gap_eV"),
                    "kramers_eV": r.get("kramers_eV"),
                }
            )
    elif preset_id == "perovskite_cspbbr3_cube":
        for r in _matching(a3.get("perovskite_nanocubes")):
            matched_points.append(
                {
                    "n_uc_cube": r.get("n_uc_cube"),
                    "edge_length_nm": r.get("edge_length_nm"),
                    "gap_eV": r.get("gap_eV"),
                    "optical_gap_brus_eV": r.get("optical_gap_brus_eV"),
                }
            )
    elif preset_id == "trap_qd_supercrystal":
        for r in _matching(a3.get("trap_qd_multimillion_chebfd")):
            matched_points.append(
                {
                    "n": r.get("n"),
                    "n_dots_total": r.get("n_dots_total"),
                    "n_atoms": r.get("n_atoms"),
                    "max_residual_eV": r.get("max_residual_eV"),
                    "kramers_eV": r.get("kramers_eV"),
                    "trap_core_weight_fraction": r.get("trap_core_weight_fraction"),
                    "solve_s": r.get("solve_s"),
                    "peak_vram_gib": r.get("peak_vram_gib"),
                }
            )
    elif preset_id == "disordered_cqd_film":
        for r in _matching(a1.get("blocksparse_vs_dense_scaling")):
            matched_points.append(
                {
                    "n": r.get("n"),
                    "box_equivalent_atoms": r.get("box_equivalent_atoms"),
                    "active_crystal_atoms": r.get("active_crystal_atoms"),
                    "vram_saving_pct": r.get("vram_saving_pct"),
                    "step_speedup_vs_dense": r.get("step_speedup_vs_dense"),
                    "two_vec_vram_gib": r.get("two_vec_vram_gib"),
                }
            )
    elif preset_id in ("qdsl_2d_square", "qdsl_2d_honeycomb"):
        for r in _matching(a3.get("qdsl_2d_minibands")):
            matched_points.append(
                {
                    "id": r.get("id"),
                    "material": r.get("material"),
                    "geometry": r.get("geometry"),
                    "miniband_gap_eV": r.get("miniband_gap_eV"),
                    "miniband_width_e_meV": r.get("miniband_width_e_meV"),
                    "miniband_width_h_meV": r.get("miniband_width_h_meV"),
                }
            )
    elif preset_id == "qdsl_3d_necked":
        for r in _matching(a3.get("qdsl_minibands")):
            matched_points.append(
                {
                    "material": r.get("material"),
                    "geometry": r.get("geometry"),
                    "neck_diameter_nm": r.get("neck_diameter_nm"),
                    "miniband_gap_eV": r.get("miniband_gap_eV"),
                    "miniband_width_e_meV": r.get("miniband_width_e_meV"),
                    "miniband_width_h_meV": r.get("miniband_width_h_meV"),
                }
            )

    elapsed_ms = round(1000.0 * (time.perf_counter() - t0), 2)
    return {
        "schema_version": "kane3d.studio_preview.v1",
        "preset_id": preset_id,
        "material": material,
        "lattice": lattice,
        "elapsed_ms": elapsed_ms,
        "bulk_verifications": bulk_verifications,
        "brus_exciton": brus_report,
        "ellipticity_audit": ellipticity_report,
        "strain_stats": strain_stats,
        "memory_scaling_table": memory_table,
        "verified_benchmark": physics_card.get("verified_benchmark")
        or _match_verified_benchmark(preset_id, material),
        "archived_benchmark_version": "2.1.0",
        "archived_reference_points": matched_points,
    }


__all__ = [
    "SCENE_SCHEMA_VERSION",
    "DEFAULT_MAX_RENDER_ATOMS",
    "MAX_RENDER_BONDS",
    "PRESET_SYSTEMS",
    "build_parametric_scene",
    "parse_uploaded_structure",
    "run_fast_preview_simulation",
]
