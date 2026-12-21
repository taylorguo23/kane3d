"""Fast CPU regression tests for region LDOS, certified geometry, and telemetry."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import bench_core_solvers as bench_v24  # noqa: E402
from benchmarks.bench_core_solvers import (  # noqa: E402
    _build_certified_pbse_cell,
    _build_n320_mem_guard_operation,
    _run_interleaved_cold_warm,
    build_kavrik_spatial_probe_masks,
    load_and_verify_preregistration,
    run_kavrik_2022_single_shot_holdout,
    validate_reused_locked_holdout,
)
from kane3d.gpu_tb.chebfd_gpu import solve_chebfd  # noqa: E402
from kane3d.gpu_tb.kpm_and_chefsi import (  # noqa: E402
    CSRMatrixFreeStencilAdapter,
    compute_region_projected_ldos,
    extract_locked_ldos_onset_gap,
    jackson_kernel,
    pos_kb2_kernel,
    reconstruct_exact_eigenpair_region_ldos,
)
from kane3d.gpu_tb.qd_geometries import atom_positions_A  # noqa: E402
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil  # noqa: E402
from kane3d.hamiltonians.layer0_symmetry import build_canonical_hopping_table_from_mask  # noqa: E402
from kane3d.solvers.contact_slicing import ContactBlockSystem, solve_contact_slicing  # noqa: E402
from scripts.verify_release_gates import _operation_valid, run_g3  # noqa: E402

CARD_SHA = "3a1beaa429cb27415da96d5396a376e62fa9dd922be721044b9e588e0558ec67"
MASK_SHA = "613231896566d1945d63a60669d82d81039ecac86fdb6b695d27aa28c8bb75bc"
PREREG = ROOT / "tests/fixtures/kavrik_2022_preregistration.yaml"
LOCK = ROOT / "benchmarks/results/core_solvers/preregistration_lock.json"
ERRATUM = ROOT / "benchmarks/results/core_solvers/preregistration_erratum.json"
HOLDOUT = ROOT / "benchmarks/results/core_solvers/kavrik_2022_holdout.json"
HOLDOUT_SHA = "15c48d0644e52564d1fb0486b0595c3e83ff690e4edf9e1dadfed1fdd67a9737"


def _cell(n, core, neck):
    return _build_certified_pbse_cell(
        n=n,
        core_diameter_nm=core,
        neck_diameter_nm=neck,
        dot_shape="truncated_cube",
        neck_mode="epitaxial_contact",
        vacuum_z_nm=0.8,
        expected_card_sha256=CARD_SHA,
    )


def _stencil(mask, card):
    return MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=mask.repeat,
        anion_codes=mask.anion_codes,
        cation_codes=mask.cation_codes,
        params=card.to_gpu_stencil_params(),
        a_ref_A=mask.a_ref_A,
        k_frac=(0.0, 0.0, 0.0),
        include_nnn=False,
    )


def _regions(mask):
    active = np.asarray(mask.region_mask("active"), dtype=bool).reshape(-1)
    pos = atom_positions_A(mask.repeat, mask.a_ref_A, lattice="rocksalt").reshape(-1, 3) * 0.1
    center = np.asarray(mask.metadata["dot_centers_A"][0], dtype=np.float64) * 0.1
    box = np.asarray(mask.metadata["box_A"], dtype=np.float64) * 0.1
    dist = np.linalg.norm(pos - center[None, :], axis=1)
    dx = np.minimum(pos[:, 0], box[0] - pos[:, 0])
    dy = np.minimum(pos[:, 1], box[1] - pos[:, 1])
    return {
        "dot_center": active & (dist <= 0.55),
        "neck": active & (((dx <= 0.35) | (dy <= 0.35)) & (dist >= 0.75)),
        "full": active,
    }


@pytest.fixture(scope="module")
def small_cell():
    card, mask, spec, cert = _cell((2, 2, 2), 0.8, 0.5)
    table = build_canonical_hopping_table_from_mask(mask, card)[0]
    h = table.assemble_csr((0.0, 0.0, 0.0))
    stencil = _stencil(mask, card)
    active = np.asarray(mask.region_mask("active"), dtype=bool).reshape(-1)
    return card, mask, cert, h, stencil, active


@pytest.fixture(scope="module")
def certified_cell():
    card, mask, spec, cert = _cell((4, 4, 4), 1.9, 1.0)
    table = build_canonical_hopping_table_from_mask(mask, card)[0]
    system = ContactBlockSystem.from_table_and_certificate(table, cert, mask=mask, n_occ=spec.n_occ)
    result = solve_contact_slicing(
        system, [(0.0, 0.0, 0.0)], (-2.0, 2.0), sigma_eV=0.11,
        residual_tol_eV=0.05,
    )
    assert result.all_counts_match
    assert result.max_residual_eV < 0.05
    stencil = _stencil(mask, card)
    regions = _regions(mask)
    e_grid = np.linspace(-0.35, 0.75, 81)
    exact = compute_region_projected_ldos(
        stencil,
        {"dot_center": regions["dot_center"]},
        n_moments=64,
        n_probes=4,
        probe_type="exact",
        e_grid=e_grid,
        bounds_method="lanczos",
        backend="cpu",
        dtype="c64",
        seed=41,
    )
    stochastic = compute_region_projected_ldos(
        stencil,
        regions,
        n_moments=128,
        n_probes=6,
        probe_type="rademacher",
        e_grid=e_grid,
        bounds_method="lanczos",
        backend="cpu",
        dtype="c64",
        seed=41,
    )
    kr = result.k_results[0]
    reference = reconstruct_exact_eigenpair_region_ldos(
        kr.eigenvalues_eV,
        kr.eigenvectors,
        regions,
        e_grid,
        a_scale=exact["dot_center"].a_scale,
        b_shift=exact["dot_center"].b_shift,
        n_moments=64,
        local_dim=20,
        active_atom_mask=regions["full"],
        kernel="pos_kb2",
        kernel_beta=6.0,
    )
    reference_stochastic = reconstruct_exact_eigenpair_region_ldos(
        kr.eigenvalues_eV,
        kr.eigenvectors,
        regions,
        e_grid,
        a_scale=exact["dot_center"].a_scale,
        b_shift=exact["dot_center"].b_shift,
        n_moments=128,
        local_dim=20,
        active_atom_mask=regions["full"],
        kernel="pos_kb2",
        kernel_beta=6.0,
    )
    return {
        "card": card, "mask": mask, "cert": cert, "stencil": stencil,
        "regions": regions, "eigen": kr, "exact": exact,
        "stochastic": stochastic, "reference": reference,
        "reference_stochastic": reference_stochastic, "e_grid": e_grid,
    }


def _bochner_values(g, phi):
    m = np.arange(1, g.size, dtype=np.float64)
    return g[0] + 2.0 * (np.cos(np.outer(phi, m)) @ g[1:])


@pytest.mark.parametrize("n_moments", [1, 2, 17, 512])
def test_pos_kb2_bochner_positivity_and_normalization(n_moments):
    g = pos_kb2_kernel(n_moments, beta=6.0)
    assert g.shape == (n_moments,)
    assert g[0] == 1.0
    assert np.all(np.isfinite(g))
    phi = np.linspace(-np.pi, np.pi, 4097)
    assert float(np.min(_bochner_values(g, phi))) >= -1e-12
    g_large_beta = pos_kb2_kernel(n_moments, beta=1000.0)
    assert np.all(np.isfinite(g_large_beta)) and g_large_beta[0] == 1.0


def test_jackson_kernel_identity_and_positivity():
    g = jackson_kernel(512)
    assert g[0] == 1.0
    phi = np.linspace(-np.pi, np.pi, 4097)
    assert float(np.min(_bochner_values(g, phi))) >= -1e-12


def test_pos_kb2_exponential_sidelobe_suppression():
    n_moments = 512
    # Kaiser windowing moves the first sidelobe into this interval.
    phi = np.linspace(0.05, 0.10, 4097)
    pos_peak = float(np.max(_bochner_values(pos_kb2_kernel(n_moments, beta=6.0), phi)))
    jack_peak = float(np.max(_bochner_values(jackson_kernel(n_moments), phi)))
    assert pos_peak < 0.03 * jack_peak
    assert pos_peak < 3e-3


def test_small_rocksalt_adapter_matvec_parity_and_nonnegative_integral(small_cell, monkeypatch):
    _, _, cert, h, stencil, active = small_cell
    assert cert.active_spin_orbitals == h.shape[0] <= 1000
    adapter = CSRMatrixFreeStencilAdapter(h, local_dim=20)
    rng = np.random.default_rng(90210)
    x = rng.standard_normal(h.shape[0]) + 1j * rng.standard_normal(h.shape[0])
    full = np.zeros(stencil.dimension, dtype=np.complex128)
    dofs = np.repeat(active, stencil.local_dim)
    full[dofs] = x
    expected = stencil.matvec_cpu(full)[dofs]
    assert np.linalg.norm(adapter.matvec_cpu(x) - expected) / np.linalg.norm(expected) < 1e-13

    evals = np.linalg.eigvalsh(h.toarray())
    span = float(evals[-1] - evals[0])
    e_grid = np.linspace(evals[0] - 0.6 * span, evals[-1] + 0.6 * span, 20001)
    chebyshev_step_calls = 0
    original_step = adapter.chebyshev_step_cpu

    def counted_chebyshev_step(*args, **kwargs):
        nonlocal chebyshev_step_calls
        chebyshev_step_calls += 1
        return original_step(*args, **kwargs)

    monkeypatch.setattr(adapter, "chebyshev_step_cpu", counted_chebyshev_step)
    result = compute_region_projected_ldos(
        adapter,
        {"full": np.ones(adapter.n_atoms, dtype=bool)},
        n_moments=16,
        n_probes=8,
        probe_type="rademacher",
        e_grid=e_grid,
        bounds=(float(evals[0] - 0.5), float(evals[-1] + 0.5)),
        backend="cpu",
        dtype="c64",
        seed=7,
    )["full"]
    assert result.active_physical_orbitals == cert.active_spin_orbitals
    assert result.n_moments == 16
    assert result.probe_moments.shape == (8, 16)
    # One initial matvec plus seven recurrence steps per probe: this exercises
    # _call_chebyshev_step -> CSRMatrixFreeStencilAdapter.chebyshev_step_cpu.
    assert chebyshev_step_calls == 8 * (16 // 2 - 1)
    assert result.matvec_count == 8 * (16 // 2)
    assert np.all(result.ldos_per_atom >= 0.0)
    integral = float(np.trapezoid(result.ldos_per_atom, e_grid))
    assert integral == pytest.approx(20.0, abs=0.05)


def test_certified_superlattice_geometry_and_p1_p2_exact_parity(certified_cell):
    data = certified_cell
    cert = data["cert"]
    assert cert.active_atoms == 197
    assert cert.active_spin_orbitals == 3940 <= 10_000
    assert cert.periodic_winding_ranks == (2,)
    assert len(cert.contact_orbital_indices_B) == 720
    assert len(cert.interior_orbital_indices_I) == 3220

    exact = data["exact"]["dot_center"]
    ref = data["reference"]["dot_center"]
    diff = np.abs(exact.ldos_per_atom - ref)
    assert exact.probe_type == "exact"
    assert exact.n_probes == 20 * int(data["regions"]["dot_center"].sum())
    assert np.all(exact.ldos_per_atom >= 0.0)
    assert np.all(exact.ldos_jackknife_se == 0.0)
    assert float(np.sqrt(np.mean(diff ** 2))) < 0.12
    assert float(np.max(diff)) < 0.15
    assert float(np.corrcoef(exact.ldos_per_atom, ref)[0, 1]) > 0.85


def test_p1_p2_stochastic_ldos_and_leave_one_out_jackknife(certified_cell):
    data = certified_cell
    for name in ("dot_center", "neck", "full"):
        result = data["stochastic"][name]
        probes = result.probe_ldos_per_atom
        r = probes.shape[0]
        loo = (r * probes.mean(axis=0)[None, :] - probes) / (r - 1)
        expected_se = np.sqrt(((r - 1) / r) * np.sum((loo - loo.mean(axis=0)) ** 2, axis=0))
        assert result.probe_type == "rademacher"
        assert r == 6
        assert np.all(result.ldos_per_atom >= 0.0)
        assert np.all(result.ldos_jackknife_se >= 0.0)
        np.testing.assert_allclose(result.ldos_jackknife_se, expected_se, rtol=1e-13, atol=1e-13)
        ref = data["reference_stochastic"][name]
        assert float(np.sqrt(np.mean((result.ldos_per_atom - ref) ** 2))) < 0.14
        assert float(np.corrcoef(result.ldos_per_atom, ref)[0, 1]) > 0.80


def test_kavrik_geometry_certificate_probes_and_lock(tmp_path):
    prereg, lock, sha = load_and_verify_preregistration(PREREG, LOCK)
    raw = PREREG.read_bytes()
    assert sha == hashlib.sha256(raw).hexdigest()
    assert lock["preregistration_sha256"] == sha
    assert lock["preregistration_bytes"] == len(raw)
    assert lock["kavrik_mask_sha256"] == MASK_SHA

    card, mask, spec, cert = _build_certified_pbse_cell(
        n=(10, 10, 10), core_diameter_nm=5.7, neck_diameter_nm=3.5,
        dot_shape="truncated_cube", neck_mode="epitaxial_contact", vacuum_z_nm=0.8,
        expected_card_sha256=CARD_SHA, expected_mask_sha256=MASK_SHA,
    )
    assert cert.active_spin_orbitals == 106_660
    assert cert.periodic_winding_ranks == (2,)
    assert cert.min_neck_cross_section_atoms == 121 > 0
    assert cert.mask_sha256 == MASK_SHA
    assert float(mask.metadata["exposed_rod_length_nm"]) == 0.0
    probes, diag = build_kavrik_spatial_probe_masks(
        mask, prereg["kavrik_2022_holdout"]["spatial_probes"]
    )
    assert int(probes["dot_center"].sum()) == 251
    assert int(probes["neck"].sum()) == 726
    assert int(np.count_nonzero(probes["dot_center"] & probes["neck"])) == 0
    assert diag["overlap_dot_and_neck_atoms"] == 0
    assert not np.any(probes["dot_center"] & probes["neck"])

    tampered = dict(lock)
    tampered["preregistration_sha256"] = "0" * 64
    bad_lock = tmp_path / "bad_lock.json"
    bad_lock.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_and_verify_preregistration(PREREG, bad_lock)


@pytest.fixture(scope="module")
def chebfd_results(certified_cell):
    common = dict(
        stencil=certified_cell["stencil"], e_window=(-0.5, 0.9), subspace_dim=16,
        max_outer_iters=6, backend="cpu", filter_dtype="c64",
        ritz_dtype="c128", k_frac=(0.0, 0.0, 0.0), seed=1729,
    )
    return {
        mode: solve_chebfd(
            **common, rayleigh_ritz_mode=mode, tol=1e-5,
            allow_c128_filter_upgrade=False, polish_c128=False,
        )
        for mode in ("mgs2", "ofrr")
    }


def test_chebfd_band_edge_parity_and_g3_fields(certified_cell, chebfd_results):
    from kane3d.hamiltonians.layer0_symmetry import build_canonical_hopping_table_from_mask
    from kane3d.solvers.contact_slicing import ContactBlockSystem, solve_contact_slicing

    table = build_canonical_hopping_table_from_mask(certified_cell["mask"], certified_cell["card"])[0]
    system = ContactBlockSystem.from_table_and_certificate(
        table, certified_cell["cert"], mask=certified_cell["mask"], n_occ=None,
    )
    p1 = solve_contact_slicing(system, [(0.0, 0.0, 0.0)], (-0.5, 0.9), sigma_eV=0.11)
    expected = np.sort(p1.k_results[0].eigenvalues_eV)
    for mode in ("mgs2", "ofrr"):
        result = chebfd_results[mode]
        actual = np.sort(result.energies)
        assert result.rayleigh_ritz_mode == mode
        assert actual.size == expected.size
        assert float(np.max(np.abs(actual - expected)) * 1000.0) <= 1.0
        assert result.filter_dtype == "c64"
        assert result.ritz_dtype == "c128"
        assert result.cpu_baseline is True
        assert result.cpu_fallback is False
        assert result.active_physical_orbitals == 3940
        assert result.peak_ram_mb > 0.0
        assert result.peak_vram_mb == 0.0
        assert result.gpu_kernel_ms == 0.0
        assert result.host_device_transfer_ms == 0.0


def test_chebfd_ofrr_agrees_with_mgs2(chebfd_results):
    mgs2 = np.sort(chebfd_results["mgs2"].energies)
    ofrr = np.sort(chebfd_results["ofrr"].energies)
    assert ofrr.size == mgs2.size
    assert float(np.max(np.abs(ofrr - mgs2))) <= 1e-4


def test_chebfd_tight_tol_reports_c128_filter_upgrade(certified_cell, chebfd_results):
    upgraded = solve_chebfd(
        certified_cell["stencil"], (-0.5, 0.9), subspace_dim=16,
        max_outer_iters=12, tol=1e-7, backend="cpu",
        filter_dtype="c64", ritz_dtype="c128", rayleigh_ritz_mode="ofrr",
        allow_c128_filter_upgrade=True, polish_c128=False,
        k_frac=(0.0, 0.0, 0.0), seed=1729,
    )
    assert upgraded.filter_dtype == "c64->c128"
    assert upgraded.polished_in_c128 is True
    assert upgraded.ritz_dtype == "c128"
    assert upgraded.cpu_baseline is True
    assert upgraded.cpu_fallback is False
    assert upgraded.max_residual_eV <= 1e-7
    # The permitted upgrade must preserve the band-edge solution, not merely
    # change its precision label.
    reference = np.sort(chebfd_results["ofrr"].energies)
    actual = np.sort(upgraded.energies)
    assert actual.size == reference.size
    assert float(np.max(np.abs(actual - reference)) * 1000.0) <= 1.0


def test_kavrik_reuse_missing_locked_holdout_fails_closed(tmp_path, monkeypatch):
    missing = tmp_path / "missing_locked_holdout.json"
    assert not missing.exists()
    prereg = {
        "material_card": {"card_sha256": CARD_SHA},
        "kavrik_2022_holdout": {
            "geometry_builder": {
                "n": [2, 2, 2], "core_diameter_nm": 0.8,
                "neck_diameter_nm": 0.5, "dot_shape": "truncated_cube",
                "neck_mode": "epitaxial_contact", "vacuum_z_nm": 0.8,
            },
            "expected_graph_certificate": {
                "mask_sha256": MASK_SHA, "min_neck_cross_section_atoms": 1,
                "active_spin_orbitals": 2,
            },
            "spatial_probes": {},
            "kpm_ldos_protocol": {
                "e_grid_min_eV": -0.5, "e_grid_max_eV": 0.9,
                "e_grid_points": 2, "dtype": "c64",
            },
            "onset_extraction_rule": {},
            "experimental_comparator": {},
        },
    }
    mask = SimpleNamespace(repeat=(2, 2, 2), anion_codes=None, cation_codes=None, a_ref_A=6.4615)
    card = SimpleNamespace(to_gpu_stencil_params=lambda: None)
    cert = SimpleNamespace(min_neck_cross_section_atoms=1, active_spin_orbitals=2, mask_sha256=MASK_SHA)
    stencil = SimpleNamespace()
    monkeypatch.setattr(bench_v24, "_build_certified_pbse_cell", lambda **kwargs: (card, mask, None, cert))
    monkeypatch.setattr(bench_v24, "build_kavrik_spatial_probe_masks", lambda *args: ({}, {}))
    monkeypatch.setattr(
        bench_v24.MatrixFreeRocksaltStencil, "from_2bit_masks",
        staticmethod(lambda **kwargs: stencil),
    )

    monkeypatch.setattr(
        bench_v24, "_run_interleaved_cold_warm",
        lambda **kwargs: {"wall_ms": 0.0},
    )
    with pytest.raises(FileNotFoundError, match="fail-closed.*missing_locked_holdout"):
        run_kavrik_2022_single_shot_holdout(
            prereg=prereg, prereg_sha256="0" * 64, backend="cpu", cp=None,
            pairs_for_g3=1, reuse_locked_holdout_path=missing,
        )


@pytest.mark.parametrize(
    "field_path",
    [
        ("extracted_onsets_and_gaps", "Delta_E_neck_minus_dot_eV"),
        (
            "experimental_comparison_kavrik_2022",
            "model_minus_exp_Delta_E_contrast_eV",
        ),
    ],
)
def test_kavrik_reuse_enforces_whole_file_sha256(tmp_path, monkeypatch, field_path):
    prereg, _, prereg_sha = load_and_verify_preregistration(PREREG, LOCK)
    genuine = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    assert hashlib.sha256(HOLDOUT.read_bytes()).hexdigest() == HOLDOUT_SHA
    assert genuine["preregistration_sha256"] == prereg_sha
    assert genuine["hopping_graph_certificate"]["mask_sha256"] == MASK_SHA
    erratum = json.loads(ERRATUM.read_text(encoding="utf-8"))
    assert erratum["single_shot_holdout_artifact_sha256"] == HOLDOUT_SHA
    validated, raw, actual_sha = validate_reused_locked_holdout(
        HOLDOUT,
        prereg_sha256=prereg_sha,
        expected_mask_sha256=MASK_SHA,
        erratum_path=ERRATUM,
    )
    assert validated == genuine
    assert raw == HOLDOUT.read_bytes()
    assert actual_sha == HOLDOUT_SHA

    tampered = copy.deepcopy(genuine)
    section, field = field_path
    tampered[section][field] = float(tampered[section][field]) + 0.125
    assert tampered["preregistration_sha256"] == genuine["preregistration_sha256"]
    assert tampered["hopping_graph_certificate"] == genuine["hopping_graph_certificate"]
    tampered_path = tmp_path / "tampered_locked_holdout.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert hashlib.sha256(tampered_path.read_bytes()).hexdigest() != HOLDOUT_SHA

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        validate_reused_locked_holdout(
            tampered_path,
            prereg_sha256=prereg_sha,
            expected_mask_sha256=MASK_SHA,
            erratum_path=ERRATUM,
        )

    # Use a tiny mocked geometry so the runner reaches artifact validation
    # without ever evaluating the full n=(10, 10, 10) holdout on CPU.
    small_prereg = copy.deepcopy(prereg)
    geometry = small_prereg["kavrik_2022_holdout"]["geometry_builder"]
    geometry.update(n=[2, 2, 2], core_diameter_nm=0.8, neck_diameter_nm=0.5)
    expected_cert = small_prereg["kavrik_2022_holdout"]["expected_graph_certificate"]
    expected_cert.update(min_neck_cross_section_atoms=1, active_spin_orbitals=2)
    mask = SimpleNamespace(repeat=(2, 2, 2), anion_codes=None, cation_codes=None, a_ref_A=6.4615)
    card = SimpleNamespace(to_gpu_stencil_params=lambda: None)
    cert = SimpleNamespace(
        min_neck_cross_section_atoms=1, active_spin_orbitals=2, mask_sha256=MASK_SHA,
    )
    monkeypatch.setattr(bench_v24, "_build_certified_pbse_cell", lambda **kwargs: (card, mask, None, cert))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        run_kavrik_2022_single_shot_holdout(
            prereg=small_prereg, prereg_sha256=prereg_sha, backend="cpu", cp=None,
            pairs_for_g3=1, reuse_locked_holdout_path=tampered_path,
            erratum_path=ERRATUM,
        )


def _synthetic_curve(e, ev=-0.7031, ec=0.4067):
    valence = np.clip(0.1 + (ev - e) / 0.2, 0.0, 1.0)
    conduction = np.clip(0.1 + (e - ec) / 0.2, 0.0, 1.0)
    return np.where(e <= 0.0, valence, conduction)


def test_onset_extraction_subgrid_linear_interpolation():
    e = np.linspace(-1.0, 1.0, 4001)
    curve = _synthetic_curve(e)
    out = extract_locked_ldos_onset_gap(
        e, curve, fermi_reference_eV=0.0,
        edge_reference_window_span_eV=1.0, alpha_threshold=0.1,
    )
    assert out["E_v_onset_eV"] == pytest.approx(-0.7031, abs=1e-13)
    assert out["E_c_onset_eV"] == pytest.approx(0.4067, abs=1e-13)
    assert out["E_gap_eV"] == pytest.approx(1.1098, abs=1e-13)
    assert out["E_gap_jackknife_se_eV"] == 0.0
    assert out["loo_E_gap_replicates_eV"] == []

    # Regression check: sub-grid E_F near a grid step must interpolate from exact E_F, not nearest grid point
    e_coarse = np.array([-1.0, -0.5, 0.300, 0.310, 0.800, 1.300], dtype=np.float64)
    c_coarse = np.array([1.0, 0.0, 0.20, 0.0, 1.0, 1.0], dtype=np.float64)
    out_sub = extract_locked_ldos_onset_gap(
        e_coarse, c_coarse, fermi_reference_eV=0.306,
        edge_reference_window_span_eV=0.9, alpha_threshold=0.10,
    )
    assert out_sub["E_gap_eV"] > 0.05


def test_onset_extraction_leave_one_out_jackknife_se():
    e = np.linspace(-1.0, 1.0, 4001)
    shifts = [(-0.70, 0.40), (-0.68, 0.41), (-0.72, 0.39), (-0.69, 0.43), (-0.71, 0.38)]
    probes = np.stack([_synthetic_curve(e, ev, ec) for ev, ec in shifts])
    mean_curve = probes.mean(axis=0)
    out = extract_locked_ldos_onset_gap(
        e, mean_curve, fermi_reference_eV=0.0,
        edge_reference_window_span_eV=1.0, alpha_threshold=0.1,
        probe_ldos_per_atom=probes,
    )
    r = probes.shape[0]
    loo_curves = (r * mean_curve[None, :] - probes) / (r - 1)
    expected = []
    for curve in loo_curves:
        one = extract_locked_ldos_onset_gap(
            e, curve, fermi_reference_eV=0.0,
            edge_reference_window_span_eV=1.0, alpha_threshold=0.1,
        )
        expected.append(one["E_gap_eV"])
    expected = np.asarray(expected)
    expected_se = float(np.sqrt(((r - 1) / r) * np.sum((expected - expected.mean()) ** 2)))
    np.testing.assert_allclose(out["loo_E_gap_replicates_eV"], expected, rtol=1e-13, atol=1e-13)
    assert out["E_gap_jackknife_se_eV"] == pytest.approx(expected_se, rel=1e-13)
    assert out["E_gap_jackknife_se_eV"] > 0.0


def _valid_operations():
    calls = []

    def reset():
        calls.append("reset")

    def run(phase, trial):
        calls.append((phase, trial))
        return {"wall_ms": 1.0 + trial, "peak_ram_mb": 10.0, "peak_vram_mb": 0.0}

    paired = _run_interleaved_cold_warm(
        name="synthetic_cpu", pairs=5, precision="c128", active_physical_orbitals=3940,
        cpu_baseline=True, cold_reset_fn=reset, run_once_fn=run,
    )
    guard = _build_n320_mem_guard_operation(5, total_vram_mb=0.0)
    return [paired, guard], calls


def _write_telemetry(tmp_path, operations):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "telemetry.json"
    manifest = {
        "schema_version": "v1.0.0-g3-telemetry",
        "mode": "cpu-verify",
        "git_head": "0" * 40,
        "preregistration_sha256": "f70c785013b0d39ff2dd688a43ee81b08761c1403afc3a66e95ab95ecec5bd75",
        "environment": {
            "device_name": "Simulated Test Device",
            "gpu_available": True,
        },
        "operations": operations,
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_g3_valid_interleaved_and_memory_guard(tmp_path):
    operations, calls = _valid_operations()
    assert calls.count("reset") == 5
    assert [item[0] for item in calls if isinstance(item, tuple)] == ["cold", "warm"] * 5
    assert operations[1]["gpu_kernel_ms"] == "SKIPPED_MEM_GUARD"
    for op in operations:
        assert _operation_valid(op) == (0, "operation PASS")
    path = _write_telemetry(tmp_path, operations)
    report = run_g3(ROOT, path)
    assert report["rc"] == 0
    assert report["status"] == "PASS"


@pytest.mark.parametrize("defect", ["fallback", "noninterleaved", "too_few"])
def test_g3_rejects_invalid_telemetry(tmp_path, defect):
    operations, _ = _valid_operations()
    bad = copy.deepcopy(operations[0])
    if defect == "fallback":
        bad.update(cpu_baseline=False, declared_cpu_baseline=False, execution_mode="gpu", cpu_fallback=True)
    elif defect == "noninterleaved":
        bad["interleaved"] = False
        bad["warm_cold_interleaved"] = False
        bad["paired_timings_ms"] = [
            {"trial": i // 2, "phase": "cold" if i < 10 else "warm", "wall_ms": 1.0}
            for i in range(20)
        ]
    else:
        bad["repeats"] = 4
    path = _write_telemetry(tmp_path, [bad, operations[1]])
    report = run_g3(ROOT, path)
    assert report["rc"] == 1
    assert report["status"] == "BLOCK"


def _run_gate_cli(path):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify_release_gates.py"), "--worktree", str(ROOT),
         "--gate", "G3", "--telemetry-json", str(path)],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=30,
    )


def test_g3_cli_exit_codes_for_valid_and_invalid(tmp_path):
    operations, _ = _valid_operations()
    valid_path = _write_telemetry(tmp_path / "valid", operations)
    proc = _run_gate_cli(valid_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["status"] == "PASS"

    for defect in ("fallback", "noninterleaved", "too_few"):
        invalid, _ = _valid_operations()
        if defect == "fallback":
            invalid[0].update(cpu_baseline=False, declared_cpu_baseline=False,
                              execution_mode="gpu", cpu_fallback=True)
        elif defect == "noninterleaved":
            invalid[0]["interleaved"] = False
            invalid[0]["warm_cold_interleaved"] = False
            invalid[0]["paired_timings_ms"] = [
                {"trial": i // 2, "phase": "cold" if i < 10 else "warm", "wall_ms": 1.0}
                for i in range(20)
            ]
        else:
            invalid[0]["repeats"] = 4
        path = _write_telemetry(tmp_path / defect, invalid)
        proc = _run_gate_cli(path)
        assert proc.returncode == 1, proc.stdout + proc.stderr
        assert json.loads(proc.stdout)["status"] == "BLOCK"
