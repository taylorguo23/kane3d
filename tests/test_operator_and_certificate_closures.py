"""Operator Hermiticity, certificate, Poisson charge-neutrality, and release gate closure tests."""
from __future__ import annotations

import copy
from dataclasses import replace
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse as sp
import yaml

import kane3d
from kane3d.electrostatics.poisson_3d import solve_self_consistent_poisson_schrodinger
from kane3d.gpu_tb.kpm_and_chefsi import extract_locked_ldos_onset_gap
from kane3d.schema.crystal_contract import certify_hopping_graph
from kane3d.solvers.contact_slicing import (
    ContactBlockSystem,
    WindowCountCertificate,
    solve_contact_slicing,
)
from kane3d.solvers.energy_diagram_mvp import _load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _diag_cbs(ds: list[float]) -> ContactBlockSystem:
    n = len(ds)
    return ContactBlockSystem(
        dimension=n,
        local_dim=1,
        B_indices=np.empty(0, dtype=np.int64),
        I_indices=np.arange(n, dtype=np.int64),
        D_csr=sp.diags(ds, format="csr", dtype=np.complex128),
        R_csr=sp.csr_matrix((n, 0), dtype=np.complex128),
        R_H_csr=sp.csr_matrix((0, n), dtype=np.complex128),
        assemble_H_BB=lambda _k: np.empty((0, 0), dtype=np.complex128),
    )


def test_v01_requested_vs_effective_window_sliver_proof() -> None:
    res_pos = solve_contact_slicing(
        _diag_cbs([-2.0, -0.3, -0.3, 0.3, 0.3, 2.0]),
        [(0.0, 0.0, 0.0)],
        (-1.0, 1.0),
        sigma_eV=0.13,
        compute_band_edges=False,
    ).k_results[0]
    assert res_pos.certificate.count_match is True
    assert res_pos.certificate.sliver_root_free_certified is True
    assert np.allclose(res_pos.eigenvalues_eV, [-0.3, -0.3, 0.3, 0.3])

    res_neg = solve_contact_slicing(
        _diag_cbs([-2.0, -1.000005, -1.0, -0.3, 0.3, 1.0, 1.000005, 2.0]),
        [(0.0, 0.0, 0.0)],
        (-1.0, 1.0),
        sigma_eV=0.13,
        compute_band_edges=False,
        allow_shift_nudge=True,
    ).k_results[0]
    assert res_neg.certificate.requested_window_eV == (-1.0, 1.0)
    assert res_neg.certificate.effective_window_eV != (-1.0, 1.0)
    assert res_neg.certificate.sliver_root_free_certified is False
    assert res_neg.certificate.count_match is False


def test_v02_certificate_and_empty_window_tol_and_g2() -> None:
    for kw in (
        {"residual_tol_eV": 0.0},
        {"residual_tol_eV": -1.0},
        {"residual_tol_eV": float("nan")},
        {"residual_tol_eV": float("inf")},
        {"orthogonality_tol": 0.0},
        {"orthogonality_tol": float("nan")},
    ):
        with pytest.raises(ValueError):
            solve_contact_slicing(
                _diag_cbs([-2.0, -0.3, 0.3, 2.0]),
                [(0.0, 0.0, 0.0)],
                (-0.1, 0.1),
                sigma_eV=0.0,
                compute_band_edges=False,
                **kw,
            )

    cert0 = solve_contact_slicing(
        _diag_cbs([-2.0, -0.3, 0.3, 2.0]),
        [(0.0, 0.0, 0.0)],
        (-1.0, 1.0),
        sigma_eV=0.13,
        compute_band_edges=False,
    ).k_results[0].certificate
    for field_k, bad_v in (
        ("max_residual_eV", float("nan")),
        ("shift_sigma_eV", float("inf")),
        ("n_below_sigma", -50),
    ):
        with pytest.raises(ValueError):
            WindowCountCertificate.from_dict(replace(cert0, **{field_k: bad_v}).to_dict())

    g = _load_mod("_v100_g2_test", REPO_ROOT / "scripts/verify_release_gates.py")
    base = {
        "executed_solver_path": "sparse_nd_ldlh_cbr",
        "card_sha256": "a" * 64,
        "mask_sha256": "b" * 64,
        "periodic_winding_ranks": [2],
        "expected_periodic_winding_ranks": [2],
        "gauged_bloch_null_residual": 1e-14,
        "rank0_axis_residual": 1e-13,
        "nonzero_perturbation_response": 0.01,
        "unused_config_fields": 0,
    }
    assert g._validate_cert(base)[0] == 0
    for mut in (
        {"periodic_winding_ranks": [9], "expected_periodic_winding_ranks": [9]},
        {"periodic_winding_ranks": [], "expected_periodic_winding_ranks": []},
        {"executed_solver_path": "not-executed"},
        {"card_sha256": "0" * 64},
        {"mask_sha256": "0" * 64},
    ):
        d = copy.deepcopy(base)
        d.update(mut)
        assert g._validate_cert(d)[0] != 0


def test_v03_operator_hermiticity_guards() -> None:
    h_nh = np.diag([-0.25, 0.25, -0.25, 0.25]).astype(np.complex128)
    h_nh[0, 1] = 1j
    with pytest.raises(ValueError):
        solve_self_consistent_poisson_schrodinger(
            h_nh, (1, 1, 2), 1.0, method="exact", fix_ef=True, ef_eV=0.0, max_iter=3, bc="periodic"
        )
    with pytest.raises(ValueError):
        certify_hopping_graph({(0, 0, 0): sp.csr_matrix([[1j]])}, basis_orbitals_per_atom=1)
    with pytest.raises(ValueError):
        cbs_nh = ContactBlockSystem(
            dimension=2,
            local_dim=1,
            B_indices=np.empty(0, dtype=np.int64),
            I_indices=np.arange(2, dtype=np.int64),
            D_csr=sp.csr_matrix([[1j, 0.0], [0.0, 0.5]], dtype=np.complex128),
            R_csr=sp.csr_matrix((2, 0), dtype=np.complex128),
            R_H_csr=sp.csr_matrix((0, 2), dtype=np.complex128),
            assemble_H_BB=lambda _k: np.empty((0, 0), dtype=np.complex128),
        )
        solve_contact_slicing(cbs_nh, [(0.0, 0.0, 0.0)], (-1.0, 1.0), sigma_eV=0.0, compute_band_edges=False)


def test_v04_strict_release_profile_forbids_unknown() -> None:
    g = _load_mod("_v100_g4_agg_test", REPO_ROOT / "scripts/verify_release_gates.py")
    for idx in ("G3", "G5", "G6"):
        def fake(name, *a, **kw):
            return g._result(name, 2 if name == idx else 0, "synthetic")
        with patch.object(g, "run_gate", fake), patch.dict(os.environ, {"P13_REQUIRE_ALL_GATES_ZERO": "0"}):
            rep, rc = g.run_all(
                REPO_ROOT, manuscript_scope="force", require_manuscript=True, require_crossref_cache=True
            )
        assert rc == 2 and rep["rc"] == 2


def test_v05_periodic_poisson_zero_net_charge_guard() -> None:
    h = np.diag([-0.25, 0.25, -0.25, 0.25]).astype(np.float64)
    res_ok = solve_self_consistent_poisson_schrodinger(
        h, (1, 1, 2), 1.0, method="exact", fix_ef=True, ef_eV=0.0, max_iter=5, bc="periodic", doping_cm3=0.0
    )
    assert res_ok.converged is True
    with pytest.raises(ValueError, match="Gauss-law"):
        solve_self_consistent_poisson_schrodinger(
            h, (1, 1, 2), 1.0, method="exact", fix_ef=True, ef_eV=0.0, max_iter=5, bc="periodic", doping_cm3=1e21
        )
    res_jell = solve_self_consistent_poisson_schrodinger(
        h, (1, 1, 2), 1.0, method="exact", fix_ef=True, ef_eV=0.0, max_iter=5,
        bc="periodic", doping_cm3=1e21, compensating_background="uniform_jellium",
    )
    assert res_jell.converged is True
    assert res_jell.diagnostics["compensating_background"] == "uniform_jellium"


def test_v06_v07_v08_h01_h03_and_wo4(tmp_path: Path) -> None:
    # V08 version + literal Sec 6.1 config parsing
    assert kane3d.__version__ == "1.0.0"
    cfg = _load_config(
        {
            "material": "PbSe",
            "lattice": "rocksalt",
            "superlattice_geometry": "square_2d",
            "n": [4, 4, 4],
            "core_diameter_nm": 1.9,
            "neck_diameter_nm": 1.0,
            "dot_shape": "truncated_cube",
            "truncation_q": 0.45,
            "neck_mode": "epitaxial_contact",
            "vacuum_z_nm": 0.8,
            "window_eV": [-0.75, 1.15],
            "shift_sigma_eV": 0.16,
            "model_uncertainty_eV": 0.05,
        }
    )
    assert cfg["material"]["name"] == "PbSe"
    assert cfg["geometry"]["kind"] == "square_2d"
    with pytest.raises(ValueError):
        _load_config({"material": "PbSe", "bogus_unknown_key": 123})

    # H03 KPM pre-clip & 0th moment logging
    e = np.linspace(-1.0, 1.0, 51)
    rho = np.exp(-((e - 0.5) ** 2) / 0.05) + np.exp(-((e + 0.5) ** 2) / 0.05) - 0.01
    out_kpm = extract_locked_ldos_onset_gap(e, rho, fermi_reference_eV=0.0, edge_reference_window_span_eV=0.9, alpha_threshold=0.1)
    assert out_kpm["pre_clip_negative_count"] > 0
    assert math.isfinite(out_kpm["zeroth_moment_integral"])

    # WO-4 explicit 3D grid_shape=(2,2,2) + live executable 3D topology & resonant-trap verification
    wo4_src = (REPO_ROOT / "benchmarks/bench_3d_multiscale_defect.py").read_text(encoding="utf-8")
    assert "grid_shape=" in wo4_src
    assert len(re.findall(r"insts\.append\(\(dots,\s*necks,\s*None\)\)", wo4_src)) == 0
    wo4_mod = _load_mod("_v100_wo4_live", REPO_ROOT / "benchmarks/bench_3d_multiscale_defect.py")
    from kane3d.hamiltonians.atomistic_sk import HALASZ_BALENTS_2012_SP3S_STAR
    sys_wo4 = wo4_mod._FullSpaceMultiscaleHoldoutSystem(
        material_card=HALASZ_BALENTS_2012_SP3S_STAR, n_core_sites=12, n_modes=4
    )
    dots_3d = np.zeros((8, 3))
    necks_3d = np.zeros((12, 4))
    h_clean, patches_3d, sinks_3d, sl_3d = sys_wo4.build_full_superlattice_and_patches(
        dots_3d, necks_3d, grid_shape=(2, 2, 2), resonant_trap_neck_idx=None
    )
    h_trap, _, _, _ = sys_wo4.build_full_superlattice_and_patches(
        dots_3d, necks_3d, grid_shape=(2, 2, 2), resonant_trap_neck_idx=6, resonant_trap_energy_eV=0.05
    )
    assert sl_3d.grid_shape == (2, 2, 2) and int(sl_3d.edge_src.size) == 12
    assert len(patches_3d) == 8 and len(sinks_3d) == 12
    assert float(np.linalg.norm((h_trap - h_clean).toarray(), "fro")) > 1e-3
    assert float(np.max(np.abs((h_trap - h_trap.conj().T).toarray()))) < 1e-13

    # Explicit V06, V07, H01, H02 executable negative controls
    g = _load_mod("_v100_gates_full", REPO_ROOT / "scripts/verify_release_gates.py")
    m = _load_mod("_v100_macros_full", REPO_ROOT / "scripts/build_claims_macros.py")
    claims_doc = yaml.safe_load((REPO_ROOT / "claims.yaml").read_text(encoding="utf-8"))
    bad_claims = copy.deepcopy(claims_doc)
    bad_claims["claims"][0]["value"] = "987654321"
    with pytest.raises(ValueError):
        m.validate_claim_rows(REPO_ROOT, bad_claims["claims"])

    tele_doc = json.loads((REPO_ROOT / "benchmarks/results/core_solvers/g3_telemetry.json").read_text(encoding="utf-8"))
    bad_tele = copy.deepcopy(tele_doc)
    bad_tele["operations"][0]["median_ms"] = 123456789.0
    bad_tele_p = tmp_path / "bad_g3.json"
    bad_tele_p.write_text(json.dumps(bad_tele), encoding="utf-8")
    assert g.run_g3(REPO_ROOT, bad_tele_p)["rc"] == 1

    def _make_tree_writable(root: Path) -> None:
        import stat

        for dirpath, _, filenames in os.walk(root):
            dp = Path(dirpath)
            os.chmod(dp, stat.S_IMODE(dp.stat().st_mode) | stat.S_IWUSR | stat.S_IRUSR | stat.S_IXUSR)
            for fn in filenames:
                fp = dp / fn
                if not fp.is_symlink():
                    os.chmod(fp, stat.S_IMODE(fp.stat().st_mode) | stat.S_IWUSR | stat.S_IRUSR)

    g4_tree = tmp_path / "g4_tree"
    shutil.copytree(REPO_ROOT / "tests/gate0", g4_tree / "tests/gate0")
    _make_tree_writable(g4_tree)
    red_p = g4_tree / "tests/gate0/verification/reduction.json"
    red_rows = json.loads(red_p.read_text(encoding="utf-8"))
    red_rows[0]["residual"] = -999.0
    red_p.write_text(json.dumps(red_rows), encoding="utf-8")
    assert g.run_g4(g4_tree)["rc"] == 1

    # The G6 negative control corrupts a manuscript figure PDF; the public code
    # repo ships the .tex sources but not paper/scipost_codebases/figures/.
    if not (REPO_ROOT / "paper/scipost_codebases/figures").is_dir():
        pytest.skip("Manuscript figures (paper/scipost_codebases/figures) are not bundled in the public code repo")
    g6_tree = tmp_path / "g6_tree"
    shutil.copytree(REPO_ROOT / "paper", g6_tree / "paper")
    shutil.copytree(REPO_ROOT / "scripts", g6_tree / "scripts")
    _make_tree_writable(g6_tree)
    f1 = next((g6_tree / "paper/scipost_codebases/figures").glob("fig1*.pdf"))
    f1.write_bytes(b"% not a PDF")
    assert g.run_g6(
        g6_tree, manuscript_scope="force", require_manuscript=True,
        crossref_cache=g6_tree / "paper/scipost_codebases/crossref_cache.json", require_crossref_cache=True
    )["rc"] == 1
