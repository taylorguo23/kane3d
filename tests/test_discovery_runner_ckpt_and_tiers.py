"""Unit and preemption-recovery tests for the 5-tier roofline router, atomic `.ckpt.npz` `--resume`,
`<= 15.0 CU` watchdog, fail-closed `verify_colab_provenance.py`, Colab notebook, and overlay packager.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if os.environ.get("KANE3D_TEST_INSTALLED") != "1" and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from kane3d.discovery.runner import (  # noqa: E402
    LEDGER_FILENAME,
    MANIFEST_FILENAME,
    PRODUCTION_LOCK_TIERS,
    PROJECT_CU_CEILING,
    SMOKE_PROVENANCE_WATERMARK,
    STAGE1_HARD_CU_CAP,
    TIER_SPECS,
    AtomicGenerationCheckpoint,
    CUBudgetExceededError,
    CUWatchdog,
    RooflinePrecisionViolationError,
    RuntimeHardwareProfile,
    TierHardwareMismatchError,
    auto_detect_tier,
    canonical_json_sha256,
    coordinate_rng,
    enforce_dtype_policy,
    resolve_execution_context,
    resolve_tier_spec,
    run_resumable_generations,
    verify_sha256_manifest,
    write_sha256_manifest,
)
from kane3d.discovery.schemas import (  # noqa: E402
    VALID_TIERS,
    BarePrimitiveMDLLaw,
    ColumnDisorderConfig,
    OracleComparisonResult,
)


def _load_script_module(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


verify_mod = _load_script_module("verify_colab_provenance", "verify_colab_provenance.py")
run_mod = _load_script_module("run_neoai_campaign", "run_neoai_campaign.py")
pkg_mod = _load_script_module("package_overlay", "package_overlay.py")


def _fake_device(
    name: str,
    cc: str,
    *,
    backend: str = "gpu",
    nvrtc_ok: bool = True,
    vram_gib: float = 16.0,
) -> RuntimeHardwareProfile:
    return RuntimeHardwareProfile(
        backend=backend,
        device_id="cuda:0" if backend == "gpu" else "cpu",
        device_index=0 if backend == "gpu" else -1,
        gpu_name=name,
        gpu_uuid="GPU-TEST-0000-1111",
        driver_version="580.196.07",
        compute_capability=cc,
        total_vram_gib=vram_gib,
        free_vram_gib=vram_gib * 0.85,
        cupy_available=(backend == "gpu"),
        cupy_nvrtc_operational=nvrtc_ok,
        cupy_version="14.2.0" if backend == "gpu" else "none",
        cuda_runtime_version=12090 if backend == "gpu" else 0,
        diagnostic_note="OK",
    )


def _deterministic_mock_oracle(
    config: ColumnDisorderConfig,
    tier: str = "cpu-ci",
    dtype: str = "complex64",
    **_kwargs,
) -> OracleComparisonResult:
    """Deterministic synthetic comparator obeying `< 1e-10` physics residuals and c64/c128 parity."""
    digest = hashlib.sha256(f"{config.card_sha256}:{config.material}:{config.lz}".encode("utf-8")).digest()
    u = int.from_bytes(digest[:4], "little") / float(2**32)
    # Tiny floating-point rounding difference between c64 and c128 (~1e-7 relative)
    eps = 0.0 if dtype == "complex128" else 1e-7
    q_cond = (1.2e-2 + 4.5e-2 * u) * (1.0 + eps)
    c_cond = 7.5e-4 + 1.5e-3 * u
    ratio = q_cond / c_cond
    q_fano = 0.28 + 0.15 * u
    c_fano = 1.0
    j_score = float(ratio * (1.0 + abs(c_fano - q_fano)))

    return OracleComparisonResult(
        config=config,
        tier=tier,
        precision_policy=dtype,
        quantum_conductance_G0=q_cond,
        quantum_j_dark_A_cm2=q_cond * 1e-3,
        quantum_fano_factor=q_fano,
        quantum_absorption_int=0.85 * (1.0 + eps),
        classical_conductance_G0=c_cond,
        classical_j_dark_A_cm2=c_cond * 1e-3,
        classical_fano_factor=c_fano,
        classical_absorption_int=0.42,
        conductance_ratio_q_over_c=ratio,
        fano_divergence=abs(q_fano - c_fano),
        j_anomaly_score=j_score,
        stiff_pi={"Pi_dis": 0.42, "Pi_perc": 0.18, "Pi_coop": 1.35},
        unitarity_residual=1.2e-14,
        hermiticity_residual=3.4e-15,
        kirchhoff_current_residual=2.1e-14,
        monomer_limit_residual=5.0e-15,
        # A synthetic sweep still needs a matched orbital convention and dtype.
        extra_observables={"orbital_field": "axial_z", "grid_storage_dtype": dtype},
    )


def test_five_tier_router_and_roofline_precision_bans(monkeypatch: pytest.MonkeyPatch) -> None:
    assert tuple(TIER_SPECS.keys()) == VALID_TIERS
    assert PRODUCTION_LOCK_TIERS == frozenset({"colab-l4", "colab-a100"})

    # Watermark rules
    assert resolve_tier_spec("cpu-ci").provenance_tier == SMOKE_PROVENANCE_WATERMARK
    assert resolve_tier_spec("local-rtx4060-smoke").provenance_tier == SMOKE_PROVENANCE_WATERMARK
    assert resolve_tier_spec("colab-t4").provenance_tier == "colab-t4"
    assert resolve_tier_spec("colab-l4").provenance_tier == "colab-l4"
    assert resolve_tier_spec("colab-a100").provenance_tier == "colab-a100"

    # Both Ada SM 8.9 (RTX 4060) and Pascal SM 6.1 (local Linux GTX 1070) accepted on local-rtx4060-smoke
    smoke_spec = resolve_tier_spec("local-rtx4060-smoke")
    assert "8.9" in smoke_spec.expected_sm_capabilities
    assert "6.1" in smoke_spec.expected_sm_capabilities

    # Full-grid complex128 strictly banned on Ada / Turing / Pascal tiers and hardware
    for banned_tier in ("cpu-ci", "local-rtx4060-smoke", "colab-t4", "colab-l4"):
        assert enforce_dtype_policy(banned_tier, "c64", is_full_grid=True) == "complex64"
        with pytest.raises(RooflinePrecisionViolationError):
            enforce_dtype_policy(banned_tier, "complex128", is_full_grid=True)

    # GPU complex128 anchors permitted ONLY on colab-a100 (Ampere SM 8.0), banned on L4/T4/4060/1070 GPUs
    a100_dev = _fake_device("NVIDIA A100-SXM4-40GB", "8.0", vram_gib=39.5)
    l4_dev = _fake_device("NVIDIA L4", "8.9", vram_gib=22.0)
    gtx1070_dev = _fake_device("NVIDIA GeForce GTX 1070", "6.1", vram_gib=8.0)

    assert enforce_dtype_policy("colab-a100", "c128", is_full_grid=True, device_profile=a100_dev) == "complex128"
    assert (
        enforce_dtype_policy("colab-a100", "complex128", is_full_grid=False, device_profile=a100_dev)
        == "complex128"
    )
    assert resolve_tier_spec("colab-a100").top_k_c128_anchors == 10

    with pytest.raises(RooflinePrecisionViolationError):
        enforce_dtype_policy("colab-a100", "complex128", is_full_grid=True, device_profile=l4_dev)
    with pytest.raises(RooflinePrecisionViolationError):
        enforce_dtype_policy("colab-l4", "complex128", is_full_grid=False, is_anchor_on_host_cpu=False)
    assert (
        enforce_dtype_policy("colab-l4", "complex128", is_full_grid=False, is_anchor_on_host_cpu=True)
        == "complex128"
    )

    # Auto-detection mapping (including Colab H100 SM 9.0 -> colab-a100 and Colab G4 RTX PRO 6000 Blackwell SM 12.0 -> colab-l4)
    h100_dev = _fake_device("NVIDIA H100 80GB HBM3", "9.0", vram_gib=79.5)
    g4_dev = _fake_device("NVIDIA RTX PRO 6000 Blackwell Server Edition", "12.0", vram_gib=95.0)
    assert auto_detect_tier(a100_dev) == "colab-a100"
    assert auto_detect_tier(h100_dev) == "colab-a100"
    assert auto_detect_tier(l4_dev) == "colab-l4"
    assert auto_detect_tier(g4_dev) == "colab-l4"
    assert enforce_dtype_policy("colab-a100", "complex128", is_full_grid=False, device_profile=h100_dev) == "complex128"
    with pytest.raises(RooflinePrecisionViolationError):
        enforce_dtype_policy("colab-l4", "complex128", is_full_grid=True, device_profile=g4_dev)
    assert auto_detect_tier(_fake_device("Tesla T4", "7.5", vram_gib=14.5)) == "colab-t4"
    assert auto_detect_tier(_fake_device("NVIDIA GeForce RTX 4060 Laptop GPU", "8.9", vram_gib=8.0)) == "local-rtx4060-smoke"
    assert auto_detect_tier(gtx1070_dev) == "local-rtx4060-smoke"
    assert auto_detect_tier(_fake_device("CPU", "cpu", backend="cpu", nvrtc_ok=False)) == "cpu-ci"

    # Execution context fail-closed checks: local GTX 1070 passes local-rtx4060-smoke cleanly
    monkeypatch.setattr("kane3d.discovery.runner.tier_router.probe_hardware_device", lambda preferred_index=0: gtx1070_dev)
    _, prof, prov = resolve_execution_context("local-rtx4060-smoke")
    assert prof.compute_capability == "6.1"
    assert prov == SMOKE_PROVENANCE_WATERMARK

    # Trying to claim colab-a100 on GTX 1070 fails closed without override, and watermarks SMOKE_PREVIEW with override
    with pytest.raises(TierHardwareMismatchError):
        resolve_execution_context("colab-a100", allow_device_override=False)
    _, _, override_prov = resolve_execution_context("colab-a100", allow_device_override=True)
    assert override_prov == SMOKE_PROVENANCE_WATERMARK


def test_atomic_ckpt_npz_corruption_guards_and_bit_identical_resume(tmp_path: Path) -> None:
    # 1. Coordinate-hashed RNG order invariance
    draw_direct = coordinate_rng(20261222, "A1", 4, 7).normal(size=12)
    _ = coordinate_rng(20261222, "A1", 0, 0).normal(size=100)
    draw_reordered = coordinate_rng(20261222, "A1", 4, 7).normal(size=12)
    assert np.array_equal(draw_direct, draw_reordered)

    # 2. Single-file .ckpt.npz integrity & spec mismatch detection
    spec_sha = canonical_json_sha256({"tier": "cpu-ci", "seed": 42})
    sync_dir = tmp_path / "drive_sync"
    ckpt_path = tmp_path / "local" / "sweep.ckpt.npz"
    ckpt = AtomicGenerationCheckpoint(ckpt_path, spec_sha256=spec_sha, sync_dir=sync_dir)
    ckpt.save(
        {"completed_generations": 2, "tag": "unit"},
        {"pop": np.arange(10, dtype=np.float64), "cov": np.eye(3, dtype=np.float64)},
    )
    assert (sync_dir / "sweep.ckpt.npz").exists()

    wrong_spec_ckpt = AtomicGenerationCheckpoint(ckpt_path, spec_sha256="0" * 64)
    with pytest.raises(ValueError, match="spec_sha256 mismatch"):
        wrong_spec_ckpt.load()

    # Simulate local VM preemption wipe: delete local ckpt and verify load recovers from sync_dir
    ckpt_path.unlink()
    restored_meta, restored_arrays = ckpt.load()  # type: ignore[misc]
    assert restored_meta["completed_generations"] == 2
    assert np.array_equal(restored_arrays["pop"], np.arange(10, dtype=np.float64))

    # 3. End-to-end interrupted vs uninterrupted bit-identical --resume proof on run_campaign
    uninterrupted_dir = tmp_path / "uninterrupted"
    rep_full = run_mod.run_campaign(
        tier="cpu-ci",
        out_dir=uninterrupted_dir,
        resume=False,
        generations=5,
        population_size=4,
        zones=("A1", "A2"),
        master_seed=98765,
        oracle_fn=_deterministic_mock_oracle,
    )

    resumed_local = tmp_path / "resumed_local"
    resumed_drive = tmp_path / "resumed_drive"
    eval_counter = {"calls": 0}

    def _counting_oracle(cfg: ColumnDisorderConfig, **kw) -> OracleComparisonResult:
        eval_counter["calls"] += 1
        return _deterministic_mock_oracle(cfg, **kw)

    with pytest.raises(run_mod.SimulatedPreemptionInterrupt):
        run_mod.run_campaign(
            tier="cpu-ci",
            out_dir=resumed_local,
            colab_sync_dir=resumed_drive,
            resume=True,
            generations=5,
            population_size=4,
            zones=("A1", "A2"),
            master_seed=98765,
            oracle_fn=_counting_oracle,
            interrupt_after_generation=3,
        )
    # 3 generations * 4 candidates = 12 oracle evaluations before preemption in Zone A1
    assert eval_counter["calls"] == 12

    # Wipe local checkpoints directory to simulate a brand-new preempted Colab VM pulling from Google Drive
    for f in (resumed_local / "checkpoints").glob("*.ckpt.npz"):
        f.unlink()

    rep_resumed = run_mod.run_campaign(
        tier="cpu-ci",
        out_dir=resumed_local,
        colab_sync_dir=resumed_drive,
        resume=True,
        generations=5,
        population_size=4,
        zones=("A1", "A2"),
        master_seed=98765,
        oracle_fn=_counting_oracle,
    )
    # Total sweep calls across both zones = 2 zones * 5 gens * 4 pop = 40 + 3 c128 anchors = 43 (zero wasted re-evals!)
    assert eval_counter["calls"] == 43

    assert rep_full["path_a"] == rep_resumed["path_a"]
    assert rep_full["c128_anchor_certification"] == rep_resumed["c128_anchor_certification"]
    assert rep_full["physics_gates"] == rep_resumed["physics_gates"]

    for z in ("A1", "A2"):
        with np.load(uninterrupted_dir / "checkpoints" / f"zone_{z}.ckpt.npz", allow_pickle=False) as a_full, np.load(
            resumed_local / "checkpoints" / f"zone_{z}.ckpt.npz", allow_pickle=False
        ) as a_res:
            user_keys_full = sorted(k for k in a_full.files if not k.startswith("__meta_"))
            user_keys_res = sorted(k for k in a_res.files if not k.startswith("__meta_"))
            assert len(user_keys_full) >= 1
            assert user_keys_full == user_keys_res
            for arr_key in user_keys_full:
                assert np.array_equal(a_full[arr_key], a_res[arr_key]), f"Mismatch on {arr_key} in zone {z}"


def test_cu_watchdog_ceiling_and_finally_runtime_unassign(tmp_path: Path) -> None:
    a100_spec = resolve_tier_spec("colab-a100")
    a100_dev = _fake_device("NVIDIA A100-SXM4-40GB", "8.0", vram_gib=39.5)

    assert PROJECT_CU_CEILING == 3000.0
    assert STAGE1_HARD_CU_CAP == 15.0
    with pytest.raises(ValueError, match="15.0"):
        CUWatchdog(
            tier_spec=a100_spec,
            hardware_profile=a100_dev,
            provenance_tier="colab-a100",
            out_dir=tmp_path / "invalid_cap",
            max_cu_cap=15.1,
        )

    fake_clock = {"t": 1000.0}
    unassign_calls = {"count": 0}

    def _hook() -> None:
        unassign_calls["count"] += 1

    out_dir = tmp_path / "watchdog_run"
    sync_dir = tmp_path / "watchdog_drive"
    with pytest.raises(CUBudgetExceededError):
        with CUWatchdog(
            tier_spec=a100_spec,
            hardware_profile=a100_dev,
            provenance_tier="colab-a100",
            out_dir=out_dir,
            colab_sync_dir=sync_dir,
            max_cu_cap=15.0,
            auto_unassign_on_exit=True,
            unassign_hook=_hook,
            clock_fn=lambda: fake_clock["t"],
        ) as wd:
            fake_clock["t"] += 1800.0  # 0.5 hr * 13.08 CU/hr = 6.54 CU <= 15.0 CU
            snap = wd.check_budget()
            assert snap.within_budget
            assert abs(snap.estimated_cu_burned - 6.54) < 1e-6

            # Projecting another 3000 s (~10.9 CU) exceeds 15.0 CU -> halts cleanly & triggers finally: unassign!
            wd.check_budget(projected_next_step_seconds=3000.0)

    assert unassign_calls["count"] == 1
    ledger = json.loads((sync_dir / LEDGER_FILENAME).read_text(encoding="utf-8"))
    assert ledger["active_sessions_remaining"] == 0
    assert ledger["teardown_invoked"] is True
    assert ledger["status"] == "halted_cu_cap"
    assert ledger["estimated_cu_burned"] <= 15.0


def _simulated_receipt(directory: Path) -> None:
    (directory / "runtime_release_receipt.json").write_text(json.dumps({
        "ledger_sha256": verify_mod.sha256_file(directory / LEDGER_FILENAME),
        "session": "mock-test-session", "sessions_before": ["unrelated"],
        "sessions_after": ["unrelated"], "released": True, "usage_delta_cu": 0.1,
    }), encoding="utf-8")


def _complete_mock_evidence(directory: Path) -> None:
    """Add internally consistent synthetic holdout and teardown fixtures."""
    report_file = directory / "neoai_campaign_report.json"
    report = json.loads(report_file.read_text(encoding="utf8"))
    report["precision_audit"]["transport_backend"] = "numpy-scipy-cpu"
    for anchor in report["c128_anchor_certification"]["anchors"]:
        anchor["transport_backend"] = "numpy-scipy-cpu"
    report.update(
        zone_a0_bulk_control={"ohmic_r2": .9999, "j_anomaly_300K": 1.0, "conductance_ratio_300K": 1.0},
        lit_audit={"available": True, "overall_status": "PASS"},
        v02_predevice_verification={
            "null_calibration_gate": {"passed_zero_sigma_gate": True},
            "blind_5wafer_benchmark": {"all_passed": True},
        },
    )
    report_file.write_text(json.dumps(report), encoding="utf8")
    ledger_file = directory / LEDGER_FILENAME
    ledger = json.loads(ledger_file.read_text(encoding="utf8"))
    ledger["artifact_sha256_digests"][report_file.name] = verify_mod.sha256_file(report_file)
    ledger_file.write_text(json.dumps(ledger), encoding="utf8")
    _, _, original = verify_sha256_manifest(directory)
    write_sha256_manifest(directory, list(original["files"]))
    _simulated_receipt(directory)


def test_fail_closed_verify_colab_provenance_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Generate a real SMOKE_PREVIEW output bundle
    smoke_dir = tmp_path / "smoke_out"
    run_mod.run_campaign(
        tier="cpu-ci",
        out_dir=smoke_dir,
        resume=False,
        generations=2,
        population_size=3,
        zones=("A1",),
        master_seed=1234,
        oracle_fn=_deterministic_mock_oracle,
    )

    # Without --allow-smoke-preview -> MUST reject with exit code 2
    assert verify_mod.main(["--outputs-dir", str(smoke_dir)]) == 2
    # With --allow-smoke-preview -> passes with exit code 0
    assert verify_mod.main(["--outputs-dir", str(smoke_dir), "--allow-smoke-preview"]) == 0

    smoke_report = json.loads((smoke_dir / "neoai_campaign_report.json").read_text(encoding="utf8"))
    assert smoke_report["checkpoint_state"]["population_size"] == 4
    assert smoke_report["campaign_spec"]["requested_population_size"] == 3
    # 2. Reject a hardware label alone. Verify all fields on a synthetic, completed bundle.
    a100_dev = _fake_device("NVIDIA A100-SXM4-40GB", "8.0", vram_gib=39.5)
    monkeypatch.setattr("kane3d.discovery.runner.tier_router.probe_hardware_device", lambda preferred_index=0: a100_dev)
    prod_dir = tmp_path / "colab_a100_prod"
    run_mod.run_campaign(
        tier="colab-a100",
        out_dir=prod_dir,
        resume=False,
        generations=3,
        population_size=4,
        zones=("A1",),
        master_seed=2026,
        oracle_fn=_deterministic_mock_oracle,
    )
    assert verify_mod.main(["--outputs-dir", str(prod_dir)]) == 2
    _complete_mock_evidence(prod_dir)
    assert verify_mod.main(["--outputs-dir", str(prod_dir)]) == 0

    # 3. Verify colab-t4 is rejected for final Stage-1 production lock (requires colab-l4 or colab-a100)
    t4_dev = _fake_device("Tesla T4", "7.5", vram_gib=14.5)
    monkeypatch.setattr("kane3d.discovery.runner.tier_router.probe_hardware_device", lambda preferred_index=0: t4_dev)
    t4_dir = tmp_path / "colab_t4_fallback"
    run_mod.run_campaign(
        tier="colab-t4",
        out_dir=t4_dir,
        resume=False,
        generations=2,
        population_size=3,
        zones=("A1",),
        master_seed=2026,
        oracle_fn=_deterministic_mock_oracle,
    )
    assert verify_mod.main(["--outputs-dir", str(t4_dir)]) == 2

    # 4. Tamper tests on prod_dir: physics residual >= 1e-10, banned MDL macro, and SHA-256 mismatch
    rep_path = prod_dir / "neoai_campaign_report.json"
    orig_bytes = rep_path.read_bytes()

    # 4a. Un-manifested byte edit -> SHA-256 mismatch -> exit code 2
    tampered = json.loads(orig_bytes.decode("utf-8"))
    tampered["path_a"]["top_anomalies"][0]["unitarity_residual"] = 5e-12
    rep_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    assert verify_mod.main(["--outputs-dir", str(prod_dir)]) == 2

    # 4b. Re-seal manifest, but set physics residual >= 1e-10 -> exit code 2
    tampered["path_a"]["top_anomalies"][0]["unitarity_residual"] = 2e-9
    rep_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    ok_m, _, mdata = verify_sha256_manifest(prod_dir)
    write_sha256_manifest(prod_dir, list(mdata["files"].keys()))
    # Update ledger digest too so only the physics gate triggers
    ledger_p = prod_dir / LEDGER_FILENAME
    ldata = json.loads(ledger_p.read_text(encoding="utf-8"))
    ldata["artifact_sha256_digests"]["neoai_campaign_report.json"] = verify_mod.sha256_file(rep_path)
    ledger_p.write_text(json.dumps(ldata, indent=2) + "\n", encoding="utf-8")
    write_sha256_manifest(prod_dir, list(mdata["files"].keys()))
    _simulated_receipt(prod_dir)
    _, problems, _ = verify_mod.verify_campaign_outputs(prod_dir)
    assert any("unitarity_residual" in s for s in problems)
    assert verify_mod.main(["--outputs-dir", str(prod_dir)]) == 2

    # 4c. Restore physics gate, inject banned textbook macro into MDL law -> exit code 2
    tampered = json.loads(orig_bytes.decode("utf-8"))
    bad_law = BarePrimitiveMDLLaw(
        law_id="bad_macro_law",
        zone="A1",
        target_observable="conductance_ratio_q_over_c",
        expression_str="weibull_series_shift(Pi_dis, Pi_perc)",
        ast_primitives_used=["add", "mul"],
        primitive_count=4,
        output_dimension="[1]",
        ast_bits=12.0,
        error_bits=8.0,
        total_mdl_bits=20.0,
        train_r2_log=0.95,
        ood_holdout_r2_log=0.92,
        ood_median_rel_err=0.05,
        multiscale_closure_residual=1e-4,
        macro_free_verified=True,
    )
    tampered["path_a"]["mdl_laws"] = [bad_law.to_dict()]
    rep_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    ldata["artifact_sha256_digests"]["neoai_campaign_report.json"] = verify_mod.sha256_file(rep_path)
    ledger_p.write_text(json.dumps(ldata, indent=2) + "\n", encoding="utf-8")
    write_sha256_manifest(prod_dir, list(mdata["files"].keys()))
    _simulated_receipt(prod_dir)
    _, problems, _ = verify_mod.verify_campaign_outputs(prod_dir)
    assert any("Banned textbook macro" in s for s in problems)
    assert verify_mod.main(["--outputs-dir", str(prod_dir)]) == 2


def test_colab_notebook_contract_and_overlay_packaging(tmp_path: Path) -> None:
    nb_path = _REPO_ROOT / "notebooks" / "kane3d_neoai_anomaly_colab_campaign.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])

    # The installed-wheel example is safe on a local kernel and a user's
    # existing Colab session. A separate scoped guard owns CLI allocations.
    for required_snippet in (
        "kane3d-2.6.1rc2-py3-none-any.whl", "expected_sha256", "installed_wheel(",
        "sha256(wheel.read_bytes())", "run_screen(", "stop_after=2",
        "continued[\"reused\"] == 2", "write_example(", "matched_inputs_sha256",
        "Kane3D-paired-results.zip",
    ):
        assert required_snippet in full_src, f"Notebook missing required contract snippet: {required_snippet}"
    for obsolete in ("kane3d-1.0.0", "neoai_pathAB_overlay.zip",
                     "/content/drive", "runtime.unassign()", "drive.mount("):
        assert obsolete not in full_src
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), nb_path.name, "exec")

    out_zip = tmp_path / "neoai_pathAB_overlay.zip"
    pkg_info = pkg_mod.build_overlay_zip(project_root=_REPO_ROOT, out_zip=out_zip)
    assert out_zip.exists()
    assert pkg_info["file_count"] >= 8
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "OVERLAY_MANIFEST_SHA256.json" in names
        assert "src/kane3d/discovery/runner/tier_router.py" in names
        assert "src/kane3d/discovery/runner/checkpoint.py" in names
        assert "src/kane3d/discovery/runner/cu_watchdog.py" in names
        assert "scripts/verify_colab_provenance.py" in names
        assert "notebooks/kane3d_neoai_anomaly_colab_campaign.ipynb" in names


def test_live_gpu_probe_and_lit_auditor_provenance_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kane3d.discovery.runner import probe_hardware_device

    prof = probe_hardware_device()
    if prof.cupy_nvrtc_operational:
        spec, live_prof, prov = resolve_execution_context("local-rtx4060-smoke")
        assert spec.tier == "local-rtx4060-smoke"
        assert live_prof.backend == "gpu"
        assert prov == SMOKE_PROVENANCE_WATERMARK

    # Verify colab_campaign_ledger.json passes @lit-auditor's audit_colab_provenance_payload directly
    a100_dev = _fake_device("NVIDIA A100-SXM4-40GB", "8.0", vram_gib=39.5)
    monkeypatch.setattr("kane3d.discovery.runner.tier_router.probe_hardware_device", lambda preferred_index=0: a100_dev)
    prod_dir = tmp_path / "lit_audit_prod"
    run_mod.run_campaign(
        tier="colab-a100",
        out_dir=prod_dir,
        resume=False,
        generations=2,
        population_size=3,
        zones=("A1",),
        master_seed=777,
        oracle_fn=_deterministic_mock_oracle,
    )
    ledger_payload = json.loads((prod_dir / LEDGER_FILENAME).read_text(encoding="utf-8"))
    try:
        from kane3d.discovery.audit.ast_and_param_veto import audit_colab_provenance_payload
    except Exception:
        return
    verdict = audit_colab_provenance_payload(ledger_payload, allow_smoke_preview=False)
    assert ledger_payload["active_sessions_remaining"] == 1
    assert ledger_payload["session_observation"] == "pending_external_confirmation"
    assert not verdict.passed
    # A controller observation, kept separate in the production receipt,
    # is needed before a zero-session claim can pass this ledger-only check.
    verified = dict(ledger_payload, active_sessions_remaining=0, session_observation="external")
    assert audit_colab_provenance_payload(verified, allow_smoke_preview=False).passed

