"""Comprehensive unit and live HTTP integration tests for kane3d Studio backend."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Tuple

import pytest

from kane3d.web import (
    MAX_UPLOAD_BYTES,
    PEER_COMPARISON_TOOLS,
    PRESET_SYSTEMS,
    SCENE_SCHEMA_VERSION,
    build_parametric_scene,
    build_studio_catalog,
    create_studio_server,
    parse_uploaded_structure,
    run_fast_preview_simulation,
)

REQUIRED_SCENE_KEYS = {
    "schema_version",
    "source",
    "preset_id",
    "title",
    "subtitle",
    "system_kind",
    "lattice",
    "material",
    "render_image",
    "cell_vectors_A",
    "center_A",
    "bounding_radius_A",
    "atoms",
    "bonds",
    "octahedra",
    "macro_blocks",
    "continuum_voxels",
    "physics_card",
    "warnings",
}

REQUIRED_ATOMS_KEYS = {
    "count_rendered",
    "count_active_exact",
    "count_box_equivalent",
    "subsampled",
    "positions_A",
    "species_ids",
    "species_palette",
    "region_ids",
    "region_labels",
    "strain_pct",
}

REQUIRED_PHYSICS_KEYS = {
    "stoichiometric_n_occ",
    "basis",
    "hilbert_dim_active",
    "hilbert_dim_box",
    "csr_c128_gib",
    "kane3d_2vec_gib",
    "memory_compression_x",
    "vram_saving_pct",
    "recommended_solver",
    "solver_notes",
    "verified_benchmark",
}

ALLOWED_RENDER_IMAGES = {
    "/renders/cqd_render_cqd_superlattice.png",
    "/renders/cqd_render_perovskite_cspbbr3.png",
    "/renders/cqd_render_2d_honeycomb_pbse.png",
    "/renders/cqd_render_methodology_visual.png",
}

import re
EMBARGOED_TOKENS = tuple(map(re.compile, (
    r"20[0-9]{2}[- ](P[0-9]*|NSFC)", r"[0-9]-HTP", r"G[0-9]{2}[A-Z]",
    r"MF-[0-9]{2}", r"[E]MSIS", r"Taylor[ ]+Lab",
)))


def _assert_valid_scene_contract(scene: Dict[str, Any], *, expected_source: str) -> None:
    # Strict JSON round-trip without NaN/Inf
    encoded = json.dumps(scene, allow_nan=False)
    assert len(encoded) > 100

    assert REQUIRED_SCENE_KEYS.issubset(scene.keys())
    assert scene["schema_version"] == SCENE_SCHEMA_VERSION
    assert scene["source"] == expected_source
    assert scene["render_image"] in ALLOWED_RENDER_IMAGES
    assert len(scene["cell_vectors_A"]) == 3
    assert all(len(row) == 3 for row in scene["cell_vectors_A"])
    assert len(scene["center_A"]) == 3
    assert scene["bounding_radius_A"] > 0.0

    atoms = scene["atoms"]
    assert REQUIRED_ATOMS_KEYS.issubset(atoms.keys())
    n_ren = atoms["count_rendered"]
    assert n_ren > 0
    assert atoms["count_active_exact"] >= n_ren
    assert atoms["count_box_equivalent"] >= atoms["count_active_exact"]
    assert len(atoms["positions_A"]) == n_ren
    assert len(atoms["species_ids"]) == n_ren
    assert len(atoms["region_ids"]) == n_ren
    assert len(atoms["strain_pct"]) == n_ren
    assert len(atoms["species_palette"]) >= 1
    assert len(atoms["region_labels"]) >= 1

    bonds = scene["bonds"]
    assert bonds["count"] == len(bonds["pairs"])
    if bonds["count"] > 0:
        i0, j0 = bonds["pairs"][0]
        assert 0 <= i0 < n_ren and 0 <= j0 < n_ren and i0 != j0

    pc = scene["physics_card"]
    assert REQUIRED_PHYSICS_KEYS.issubset(pc.keys())
    assert pc["stoichiometric_n_occ"] > 0
    assert pc["hilbert_dim_active"] > 0
    assert pc["hilbert_dim_box"] >= pc["hilbert_dim_active"]
    assert pc["csr_c128_gib"] > 0.0
    assert pc["kane3d_2vec_gib"] > 0.0
    assert pc["memory_compression_x"] > 0.0


# ---------------------------------------------------------------------------
# 1. All 10 Parametric Preset Systems
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("preset_entry", PRESET_SYSTEMS, ids=[p["id"] for p in PRESET_SYSTEMS])
def test_all_10_parametric_presets_valid_contract(preset_entry: Dict[str, Any]) -> None:
    pid = preset_entry["id"]
    scene = build_parametric_scene(pid)
    _assert_valid_scene_contract(scene, expected_source="parametric")
    assert scene["preset_id"] == pid


def test_single_qd_shapes_and_rocksalt_material() -> None:
    for shape in ("sphere", "cube", "truncated_cube", "truncated_octahedron", "cuboctahedron", "tetrahedron"):
        sc = build_parametric_scene("single_qd_hgte", {"shape": shape, "core_diameter_nm": 2.4, "n": 6})
        _assert_valid_scene_contract(sc, expected_source="parametric")
        assert sc["bonds"]["count"] > 0

    sc_pbs = build_parametric_scene("single_qd_hgte", {"material": "PbS", "shape": "cube", "core_diameter_nm": 2.4, "n": 6})
    _assert_valid_scene_contract(sc_pbs, expected_source="parametric")
    assert sc_pbs["lattice"] == "rocksalt"
    syms = {entry["symbol"] for entry in sc_pbs["atoms"]["species_palette"]}
    assert syms == {"Pb", "S"}


def test_core_shell_two_anion_and_eshelby_strain() -> None:
    sc = build_parametric_scene("core_shell_cdse_zns")
    _assert_valid_scene_contract(sc, expected_source="parametric")
    syms = {entry["symbol"] for entry in sc["atoms"]["species_palette"]}
    assert {"Cd", "Se", "Zn", "S"}.issubset(syms)
    max_abs_strain = max(abs(v) for v in sc["atoms"]["strain_pct"])
    assert max_abs_strain > 0.5  # CdSe/ZnS has ~10.9% lattice mismatch
    assert sc["macro_blocks"]["n_void_blocks"] > 0
    assert sc["macro_blocks"]["vram_saving_pct"] > 0.0


def test_qdsl_3d_tiling_and_necks() -> None:
    sc_1 = build_parametric_scene("qdsl_3d_necked", {"tile_copies": 1, "n": 6})
    sc_2 = build_parametric_scene("qdsl_3d_necked", {"tile_copies": 2, "n": 6})
    assert sc_2["atoms"]["count_active_exact"] == 8 * sc_1["atoms"]["count_active_exact"]
    assert "neck" in sc_2["atoms"]["region_labels"]
    assert sc_2["bonds"]["count"] > 0


def test_qdsl_2d_square_and_honeycomb() -> None:
    sc_sq = build_parametric_scene("qdsl_2d_square")
    sc_hc = build_parametric_scene("qdsl_2d_honeycomb")
    assert sc_sq["render_image"] == "/renders/cqd_render_2d_honeycomb_pbse.png"
    assert sc_hc["render_image"] == "/renders/cqd_render_2d_honeycomb_pbse.png"
    assert sc_sq["bonds"]["count"] > 0
    assert sc_hc["bonds"]["count"] > 0

    sc_hgte_hc = build_parametric_scene("qdsl_2d_honeycomb", {"material": "HgTe", "tile_xy": 1})
    assert sc_hgte_hc["lattice"] == "zincblende"
    assert sc_hgte_hc["atoms"]["count_rendered"] > 0


def test_perovskite_cube_and_superlattice_octahedra_and_b4_voids() -> None:
    sc_cube = build_parametric_scene("perovskite_cspbbr3_cube")
    _assert_valid_scene_contract(sc_cube, expected_source="parametric")
    assert sc_cube["lattice"] == "perovskite_pm3m"
    assert len(sc_cube["octahedra"]) == 4 ** 3  # x_terminated 4x4x4 Pb cube -> 64 complete [PbBr6]
    assert all(len(o["vertices_A"]) == 6 for o in sc_cube["octahedra"])
    syms = {p["symbol"] for p in sc_cube["atoms"]["species_palette"]}
    assert syms == {"Pb", "Br", "Cs"}

    sc_sl = build_parametric_scene("perovskite_cspbbr3_sl")
    _assert_valid_scene_contract(sc_sl, expected_source="parametric")
    assert len(sc_sl["octahedra"]) > 0
    assert sc_sl["macro_blocks"]["block_size"] == 4
    assert sc_sl["macro_blocks"]["n_void_blocks"] > 0
    assert sc_sl["macro_blocks"]["vram_saving_pct"] >= 40.0


def test_disordered_film_and_trap_qd_supercrystal() -> None:
    sc_dis = build_parametric_scene("disordered_cqd_film")
    _assert_valid_scene_contract(sc_dis, expected_source="parametric")
    assert sc_dis["macro_blocks"]["n_void_blocks"] > 0
    assert sc_dis["macro_blocks"]["stencil_n_void_blocks"] > 0
    assert max(abs(v) for v in sc_dis["atoms"]["strain_pct"]) > 0.0

    sc_trap = build_parametric_scene("trap_qd_supercrystal")
    _assert_valid_scene_contract(sc_trap, expected_source="parametric")
    assert "trap" in sc_trap["atoms"]["region_labels"]
    assert sc_trap["physics_card"]["trap_atoms_count"] > 0
    vb = sc_trap["physics_card"]["verified_benchmark"]
    assert vb is not None
    assert vb["hole_localization_pct"] == pytest.approx(93.7)
    assert vb["electron_localization_pct"] == pytest.approx(74.3)


def test_continuum_kane8_voxels_and_eshelby_equilibrium() -> None:
    sc = build_parametric_scene("continuum_kane8_cage", {"morphology": "200_cage", "grid_n": 16})
    _assert_valid_scene_contract(sc, expected_source="parametric")
    vox = sc["continuum_voxels"]
    assert vox is not None
    assert vox["grid_shape"] == [16, 16, 16]
    assert vox["box_nm"] == pytest.approx(14.0)
    assert len(vox["core_centers_A"]) > 0
    assert len(vox["core_centers_A"]) == len(vox["core_strain_pct"])
    assert len(vox["interface_centers_A"]) > 0
    assert vox["voxel_size_A"] == pytest.approx(140.0 / 16.0)
    assert vox["eshelby_equilibrium_residual"] < 1e-10


# ---------------------------------------------------------------------------
# 2. Multi-Format Upload Parsing (.xyz/.extxyz, POSCAR, .cif, .yaml/.json)
# ---------------------------------------------------------------------------

SAMPLE_EXTXYZ = """8
Lattice="6.4615 0.0 0.0 0.0 6.4615 0.0 0.0 0.0 6.4615" Properties=species:S:1:pos:R:3:region:S:1:strain:R:1
Te 0.0000 0.0000 0.0000 core -0.45
Te 0.0000 3.2308 3.2308 core -0.42
Te 3.2308 0.0000 3.2308 core -0.40
Te 3.2308 3.2308 0.0000 surface 0.12
Hg 1.6154 1.6154 1.6154 core -0.44
Hg 1.6154 4.8461 4.8461 core -0.41
Hg 4.8461 1.6154 4.8461 core -0.39
Hg 4.8461 4.8461 1.6154 surface 0.15
"""

SAMPLE_POSCAR_DIRECT = """PbSe Rocksalt Conventional Cell
6.1000
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
Pb Se
4 4
Selective dynamics
Direct
0.0 0.0 0.0 T T T
0.0 0.5 0.5 T T T
0.5 0.0 0.5 T T T
0.5 0.5 0.0 T T T
0.5 0.0 0.0 T T T
0.5 0.5 0.5 T T T
0.0 0.0 0.5 T T T
0.0 0.5 0.0 T T T
"""

SAMPLE_POSCAR_CART = """HgTe Zincblende Cartesian Cell
1.0
6.4615 0.0 0.0
0.0 6.4615 0.0
0.0 0.0 6.4615
Hg Te
2 2
Cartesian
1.6154 1.6154 1.6154
4.8461 4.8461 1.6154
0.0000 0.0000 0.0000
3.2308 3.2308 0.0000
"""

SAMPLE_CIF_PEROVSKITE = """data_CsPbBr3_cubic
_cell_length_a 5.8650(3)
_cell_length_b 5.8650(3)
_cell_length_c 5.8650(3)
_cell_angle_alpha 90.0(0)
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Pb1 Pb2+ 0.5000 0.5000 0.5000
Cs1 Cs1+ 0.0000 0.0000 0.0000
Br1 Br1- 1.0000 0.5000 0.5000
Br2 Br1- 0.0000 0.5000 0.5000
Br3 Br1- 0.5000 1.0000 0.5000
Br4 Br1- 0.5000 0.0000 0.5000
Br5 Br1- 0.5000 0.5000 1.0000
Br6 Br1- 0.5000 0.5000 0.0000
"""

SAMPLE_SPEC_YAML = """name: uploaded_14nm_cage
material_preset: hgte_cdte_novik_2005
geometry:
  morphology: 110_edge
  a_nm: 12.0
  xbar: 0.30
  w_inter_nm: 0.5
  grid_n: 32
solver:
  pw_cutoff_M: 4
"""


def test_upload_extxyz_parses_lattice_regions_and_strain() -> None:
    sc = parse_uploaded_structure("hgte_cell.extxyz", SAMPLE_EXTXYZ)
    _assert_valid_scene_contract(sc, expected_source="upload")
    assert sc["lattice"] == "zincblende"
    assert sc["atoms"]["count_active_exact"] == 8
    assert set(sc["atoms"]["region_labels"]) == {"core", "surface"}
    assert min(sc["atoms"]["strain_pct"]) == pytest.approx(-0.45)
    assert sc["bonds"]["count"] > 0


def test_upload_poscar_direct_and_cartesian() -> None:
    sc_dir = parse_uploaded_structure("POSCAR", SAMPLE_POSCAR_DIRECT)
    _assert_valid_scene_contract(sc_dir, expected_source="upload")
    assert sc_dir["lattice"] == "rocksalt"
    assert sc_dir["material"] == "PbSe"
    assert sc_dir["atoms"]["count_active_exact"] == 8
    assert sc_dir["bonds"]["count"] > 0

    sc_cart = parse_uploaded_structure("hgte.vasp", SAMPLE_POSCAR_CART)
    _assert_valid_scene_contract(sc_cart, expected_source="upload")
    assert sc_cart["lattice"] == "zincblende"
    assert sc_cart["atoms"]["count_active_exact"] == 4


def test_upload_cif_uncertainties_and_octahedra_detection() -> None:
    sc = parse_uploaded_structure("cspbbr3.cif", SAMPLE_CIF_PEROVSKITE)
    _assert_valid_scene_contract(sc, expected_source="upload")
    assert sc["lattice"] == "perovskite_pm3m"
    assert sc["cell_vectors_A"][0][0] == pytest.approx(5.865)
    assert len(sc["octahedra"]) == 1
    assert len(sc["octahedra"][0]["vertices_A"]) == 6
    assert sc["bonds"]["count"] >= 6

    # Primitive 5-atom Pm-3m CsPbBr3 CIF must still resolve complete 6-vertex [PbBr6] via periodic images
    prim_cif = """data_CsPbBr3_prim
_cell_length_a 5.8650
_cell_length_b 5.8650
_cell_length_c 5.8650
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Cs1 Cs 0.0 0.0 0.0
Pb1 Pb 0.5 0.5 0.5
Br1 Br 0.5 0.5 0.0
Br2 Br 0.5 0.0 0.5
Br3 Br 0.0 0.5 0.5
"""
    sc_prim = parse_uploaded_structure("prim_cspbbr3.cif", prim_cif)
    _assert_valid_scene_contract(sc_prim, expected_source="upload")
    assert sc_prim["atoms"]["count_active_exact"] == 5
    assert len(sc_prim["octahedra"]) == 1
    assert len(sc_prim["octahedra"][0]["vertices_A"]) == 6


def test_upload_yaml_spec_json_preset_and_custom_atoms() -> None:
    sc_yaml = parse_uploaded_structure("cage_spec.yaml", SAMPLE_SPEC_YAML)
    _assert_valid_scene_contract(sc_yaml, expected_source="upload")
    assert sc_yaml["lattice"] == "continuum_3d"
    assert sc_yaml["continuum_voxels"] is not None
    assert sc_yaml["continuum_voxels"]["morphology"] == "110_edge"
    assert any("grid_n" in w for w in sc_yaml["warnings"])

    sc_preset_json = parse_uploaded_structure(
        "preset.json", json.dumps({"preset": "perovskite_cspbbr3_cube", "params": {"n_uc": 3}})
    )
    _assert_valid_scene_contract(sc_preset_json, expected_source="upload")
    assert len(sc_preset_json["octahedra"]) == 27

    sc_atoms_json = parse_uploaded_structure(
        "custom.json",
        json.dumps(
            {
                "title": "CdSe dimer",
                "atoms": [
                    {"symbol": "Cd", "pos": [0.0, 0.0, 0.0], "region": "core", "strain_pct": -1.2},
                    {"symbol": "Se", "pos": [2.62, 0.0, 0.0], "region": "surface", "strain_pct": 0.4},
                ],
            }
        ),
    )
    _assert_valid_scene_contract(sc_atoms_json, expected_source="upload")
    assert sc_atoms_json["atoms"]["count_active_exact"] == 2
    assert sc_atoms_json["bonds"]["count"] == 1

    # kane3d.bundle.v1 manifest
    sc_b1 = parse_uploaded_structure(
        "manifest.json",
        json.dumps(
            {
                "schema_version": "kane3d.bundle.v1",
                "spec": {
                    "name": "test_bundle_cage",
                    "material_preset": "hgte_cdte_novik_2005",
                    "geometry": {"morphology": "200_cage", "a_nm": 14.0, "xbar": 0.25, "grid_n": 16},
                    "solver": {"pw_cutoff_M": 4},
                },
            }
        ),
    )
    _assert_valid_scene_contract(sc_b1, expected_source="upload")
    assert sc_b1["continuum_voxels"] is not None

    # kane3d.bundle.v2 multiscale transport manifest
    sc_b2 = parse_uploaded_structure(
        "transport_manifest.json",
        json.dumps(
            {
                "schema_version": "kane3d.bundle.v2",
                "grid_shape": [2, 2, 2],
                "pitch_nm": 5.5,
                "material": "HgTe/CdTe",
            }
        ),
    )
    _assert_valid_scene_contract(sc_b2, expected_source="upload")
    assert sc_b2["atoms"]["count_active_exact"] == 8
    assert sc_b2["bonds"]["count"] == 12


def test_subsampling_cap_preserves_exact_atom_count() -> None:
    sc = build_parametric_scene("disordered_cqd_film", max_render_atoms=500)
    _assert_valid_scene_contract(sc, expected_source="parametric")
    assert sc["atoms"]["subsampled"] is True
    assert sc["atoms"]["count_rendered"] == 500
    assert sc["atoms"]["count_active_exact"] > 500


def test_upload_malformed_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        parse_uploaded_structure("bad.xyz", "not_a_number\ncomment\nHg 0 0 0\n")
    with pytest.raises(ValueError):
        parse_uploaded_structure("bad.cif", "data_empty\n_cell_length_a 5.0\n")
    with pytest.raises(ValueError):
        parse_uploaded_structure("bad.json", "{invalid json")
    with pytest.raises(ValueError):
        parse_uploaded_structure("empty.xyz", "   ")


# ---------------------------------------------------------------------------
# 3. Fast Live Physics Preview (< 2 s)
# ---------------------------------------------------------------------------

def test_fast_preview_simulation_runs_real_checks_under_2s() -> None:
    t0 = time.perf_counter()
    prev_cs = run_fast_preview_simulation({"preset_id": "core_shell_cdse_zns"})
    dt = time.perf_counter() - t0
    assert dt < 2.0
    assert prev_cs["schema_version"] == "kane3d.studio_preview.v1"
    assert len(prev_cs["bulk_verifications"]) == 2  # CdSe and ZnS
    assert all(vb["passed"] for vb in prev_cs["bulk_verifications"])
    assert prev_cs["brus_exciton"] is not None
    assert prev_cs["brus_exciton"]["coulomb_binding_meV"] > 0.0
    assert prev_cs["strain_stats"]["n_strained_atoms"] > 0
    assert len(prev_cs["memory_scaling_table"]) >= 4
    assert len(prev_cs["archived_reference_points"]) > 0

    prev_cont = run_fast_preview_simulation({"preset_id": "continuum_kane8_cage"})
    assert prev_cont["ellipticity_audit"] is not None
    assert prev_cont["ellipticity_audit"]["core"]["is_elliptic"] is True
    assert prev_cont["ellipticity_audit"]["wall"]["is_elliptic"] is True

    # Uploaded-structure audit payload (matches studioClient.js runFastAudit)
    prev_up = run_fast_preview_simulation(
        {"preset_id": "uploaded_structure", "material": "PbSe", "diameter_nm": 3.4, "params": {}}
    )
    assert prev_up["bulk_verifications"][0]["compound"] == "PbSe"
    assert prev_up["bulk_verifications"][0]["passed"] is True
    assert prev_up["brus_exciton"] is not None


# ---------------------------------------------------------------------------
# 4. Live HTTP Server Integration (Port 0, all 5 API Endpoints + Errors)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def live_studio_server():
    server = create_studio_server(host="127.0.0.1", port=0, max_upload_bytes=64 * 1024)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield ("127.0.0.1", port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _http_request(
    host_port: Tuple[str, int],
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: Dict[str, str] | None = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host_port[0], host_port[1], timeout=10.0)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, raw
    finally:
        conn.close()


def test_http_health_and_catalog(live_studio_server: Tuple[str, int]) -> None:
    status, _, raw = _http_request(live_studio_server, "GET", "/api/health")
    assert status == 200
    health = json.loads(raw)
    assert health["status"] == "ok"
    assert health["presets_count"] == 10
    assert health["materials_count"] == 19
    assert health["schema_version"] == SCENE_SCHEMA_VERSION

    status, _, raw = _http_request(live_studio_server, "GET", "/api/catalog")
    assert status == 200
    cat = json.loads(raw)
    assert len(cat["presets"]) == 10
    assert len(cat["materials"]) == 19
    assert all(m["verified"] for m in cat["materials"])
    assert len(cat["peer_comparison"]) == 12
    assert len(PEER_COMPARISON_TOOLS) == 12
    for tool in cat["peer_comparison"]:
        for col in (
            "name",
            "core_methodology",
            "target_hardware",
            "max_verified_scale",
            "benefits",
            "shortcomings",
            "license",
            "doi",
        ):
            assert col in tool and str(tool[col]).strip()
    assert len(cat["methodology_tracks"]) == 5
    assert cat["benchmarks"]["track_a1"] is not None
    assert cat["benchmarks"]["track_a3"] is not None


def test_http_parametric_upload_preview_and_errors(live_studio_server: Tuple[str, int]) -> None:
    # 1. POST /api/scene/parametric
    body = json.dumps({"preset_id": "perovskite_cspbbr3_cube", "params": {"n_uc": 3}}).encode("utf-8")
    status, _, raw = _http_request(
        live_studio_server,
        "POST",
        "/api/scene/parametric",
        body=body,
        headers={"Content-Type": "application/json"},
    )
    assert status == 200
    scene = json.loads(raw)
    _assert_valid_scene_contract(scene, expected_source="parametric")
    assert len(scene["octahedra"]) == 27

    # Bad preset -> HTTP 400 JSON error
    status, _, raw = _http_request(
        live_studio_server,
        "POST",
        "/api/scene/parametric",
        body=json.dumps({"preset_id": "nonexistent_preset"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert status == 400
    assert "error" in json.loads(raw)

    # 2. POST /api/scene/upload (JSON)
    up_body = json.dumps({"filename": "pbse.vasp", "content": SAMPLE_POSCAR_DIRECT}).encode("utf-8")
    status, _, raw = _http_request(
        live_studio_server,
        "POST",
        "/api/scene/upload",
        body=up_body,
        headers={"Content-Type": "application/json"},
    )
    assert status == 200
    up_scene = json.loads(raw)
    _assert_valid_scene_contract(up_scene, expected_source="upload")
    assert up_scene["lattice"] == "rocksalt"

    # 3. POST /api/scene/upload (multipart/form-data)
    boundary = "----Kane3dTestBoundary7788"
    mp_body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="cell.extxyz"\r\n'
        "Content-Type: text/plain\r\n\r\n"
        f"{SAMPLE_EXTXYZ}\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    status, _, raw = _http_request(
        live_studio_server,
        "POST",
        "/api/scene/upload",
        body=mp_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert status == 200
    assert json.loads(raw)["atoms"]["count_active_exact"] == 8

    # Malformed upload -> HTTP 400 JSON error
    bad_up = json.dumps({"filename": "corrupt.xyz", "content": "abc\nxyz\nnot valid\n"}).encode("utf-8")
    status, _, raw = _http_request(
        live_studio_server,
        "POST",
        "/api/scene/upload",
        body=bad_up,
        headers={"Content-Type": "application/json"},
    )
    assert status == 400
    assert "error" in json.loads(raw)

    # Oversized upload -> HTTP 413 JSON error (65 KiB > 64 KiB test limit)
    too_big = b"x" * (65 * 1024)
    status, _, raw = _http_request(
        live_studio_server,
        "POST",
        "/api/scene/upload",
        body=too_big,
        headers={"Content-Type": "application/json"},
    )
    assert status == 413
    assert "error" in json.loads(raw)

    # 4. POST /api/simulate/preview
    status, _, raw = _http_request(
        live_studio_server,
        "POST",
        "/api/simulate/preview",
        body=json.dumps({"scene": scene}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert status == 200
    prev = json.loads(raw)
    assert prev["schema_version"] == "kane3d.studio_preview.v1"
    assert prev["bulk_verifications"][0]["compound"] == "CsPbBr3"

    # 5. Render asset serving fallback + traversal protection
    status, hdrs, raw = _http_request(live_studio_server, "GET", "/renders/cqd_render_cqd_superlattice.png")
    assert status == 200
    assert hdrs.get("content-type", "").startswith("image/png")
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    status, _, _ = _http_request(live_studio_server, "GET", "/../../pyproject.toml")
    assert status in (403, 404)


# ---------------------------------------------------------------------------
# 5. CLI Entry Points & Embargo Hygiene
# ---------------------------------------------------------------------------

def test_cli_studio_and_ui_help() -> None:
    proc_studio = subprocess.run(
        [sys.executable, "-m", "kane3d.cli.main", "studio", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_studio.returncode == 0
    assert "--port" in proc_studio.stdout
    assert "--host" in proc_studio.stdout
    assert "--no-browser" in proc_studio.stdout

    proc_ui = subprocess.run(
        [sys.executable, "-m", "kane3d.cli.main", "ui", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ui.returncode == 0
    assert "--studio" in proc_ui.stdout


def test_uploaded_hgte_extxyz_preview_audit_preserves_basis_and_inverted_gap(
    live_studio_server: Tuple[str, int],
) -> None:
    """Regression test: auditing an uploaded HgTe .extxyz with no preset_id returns real live bulk Eg & basis."""
    st, _, raw = _http_request(
        live_studio_server,
        "POST",
        "/api/scene/upload",
        body=json.dumps({"filename": "sample_hgte_qd.extxyz", "content": SAMPLE_EXTXYZ}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert st == 200
    up = json.loads(raw)
    assert up["preset_id"] is None
    assert up["material"] == "HgTe"

    st_p, _, raw_p = _http_request(
        live_studio_server,
        "POST",
        "/api/simulate/preview",
        body=json.dumps({"material": up["material"], "diameter_nm": 2.24, "params": {}}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert st_p == 200
    prev = json.loads(raw_p)
    assert prev["preset_id"] is None
    assert len(prev["bulk_verifications"]) >= 1
    bulk0 = prev["bulk_verifications"][0]
    assert bulk0["card"] == "HgTe"
    assert bulk0["basis"] and "sp3" in bulk0["basis"]
    assert bulk0["doi"]
    assert bulk0["eg_eV"] < 0.0
    assert bulk0["passed"] is True


def test_embargo_hygiene_across_catalog_scenes_and_sources() -> None:
    assert MAX_UPLOAD_BYTES == 25 * 1024 * 1024

    cat_text = json.dumps(build_studio_catalog())
    for tok in EMBARGOED_TOKENS:
        assert not tok.search(cat_text), f"Forbidden embargo token {tok!r} found in catalog!"

    for entry in PRESET_SYSTEMS:
        sc_text = json.dumps(build_parametric_scene(entry["id"]))
        for tok in EMBARGOED_TOKENS:
            assert not tok.search(sc_text), f"Forbidden embargo token {tok!r} found in preset {entry['id']}!"

    repo_root = Path(__file__).resolve().parents[1]
    for rel_path in (
        "src/kane3d/web/structure_scene.py",
        "src/kane3d/web/studio_server.py",
        "src/kane3d/web/__init__.py",
    ):
        src_text = (repo_root / rel_path).read_text(encoding="utf-8")
        for tok in EMBARGOED_TOKENS:
            assert not tok.search(src_text), f"Forbidden embargo token {tok!r} found in {rel_path}!"


# ---------------------------------------------------------------------------
# v2.2.1: epitaxial QDSL necks and material-matched benchmark cards
# ---------------------------------------------------------------------------

def test_qdsl_3d_hgte_cdte_scene_never_shows_foreign_benchmark() -> None:
    sc = build_parametric_scene("qdsl_3d_necked")
    vb = sc["physics_card"]["verified_benchmark"]
    assert vb is None or vb["material"] == "HgTe"
    prev = run_fast_preview_simulation({"preset_id": "qdsl_3d_necked"})
    assert prev["verified_benchmark"] is None or prev["verified_benchmark"]["material"] == "HgTe"
    assert {p["material"] for p in prev["archived_reference_points"]} <= {"HgTe"}

    sc_pbte = build_parametric_scene("qdsl_3d_necked", {"material": "PbTe", "tile_copies": 1})
    vb_pbte = sc_pbte["physics_card"]["verified_benchmark"]
    assert vb_pbte is None or vb_pbte["material"] == "PbTe"

    sc_cs = build_parametric_scene("core_shell_cdse_zns", {"pair": "InAs/GaAs"})
    assert sc_cs["physics_card"]["verified_benchmark"] is None


def test_qdsl_3d_archived_reference_states_its_own_geometry() -> None:
    vb = build_parametric_scene("qdsl_3d_necked", {"tile_copies": 1})["physics_card"]["verified_benchmark"]
    assert vb is not None
    # The archived HgTe row is a D=5.4 nm, neck=3.5 nm legacy-cylinder run, not the 2.6 nm Studio dot.
    assert vb["core_diameter_nm"] == 5.4
    assert vb["neck_diameter_nm"] == 3.5
    assert vb["neck_mode"] == "legacy_cylinder"
    assert "not this scene's geometry" in vb["geometry_note"]


def test_qdsl_3d_default_is_epitaxial_with_zero_rod() -> None:
    pc = build_parametric_scene("qdsl_3d_necked", {"tile_copies": 1})["physics_card"]
    assert pc["neck_mode"] == "epitaxial_contact"
    assert pc["exposed_rod_length_A"] == [0.0, 0.0, 0.0]
    assert pc["neck_waist_A"] == [pytest.approx(6.0)] * 3

    sc_legacy = build_parametric_scene(
        "qdsl_3d_necked", {"tile_copies": 1, "neck_mode": "legacy_cylinder", "n": 6}
    )
    pc_legacy = sc_legacy["physics_card"]
    assert pc_legacy["neck_mode"] == "legacy_cylinder"
    assert sc_legacy["atoms"]["count_active_exact"] == 416
    assert min(pc_legacy["exposed_rod_length_A"]) > 15.0  # the 1.57 nm rod the epitaxial mode removes

    sc_cage = build_parametric_scene("qdsl_3d_necked", {"tile_copies": 1, "geometry": "200_cage"})
    assert sc_cage["physics_card"]["neck_mode"] == "legacy_cylinder"
    assert any("sc_necked" in w for w in sc_cage["warnings"])


def test_uploaded_hgte_preview_has_no_continuum_ellipticity_audit() -> None:
    prev = run_fast_preview_simulation({"material": "HgTe", "diameter_nm": 2.24, "params": {}})
    assert prev["preset_id"] is None
    assert prev["ellipticity_audit"] is None
    assert prev["verified_benchmark"] is None
