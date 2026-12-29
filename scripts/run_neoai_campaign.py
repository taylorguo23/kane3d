#!/usr/bin/env python3
"""End-to-end NeoAI Stage-1 Path A + Path B campaign runner across all 5 roofline tiers.

Wires together:
  - `kane3d.discovery.runner`  (5-tier router, single-file atomic `.ckpt.npz` `--resume`, `<= 15.0 CU` watchdog)
  - `kane3d.discovery.oracle`  (`@quantum-oracle`: matched Quantum Oracle Q vs Classical Baseline Oracle C)
  - `kane3d.discovery.hunter`  (`@anomaly-hunter`: coordinate-hashed surprise explorer + bare-primitive MDL distiller)
  - `kane3d.discovery.minimax` (`@minimax-critic`: adversarial Duhem-Quine dirt separator `Delta_sep > 3*sigma_meas`)
  - `kane3d.discovery.audit`   (`@lit-auditor`: zero-fit literature bounds & AST/roofline anti-cheat veto auditor)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass, replace
import hashlib
import inspect
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if os.environ.get("KANE3D_TEST_INSTALLED") != "1" and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from kane3d.discovery.runner.checkpoint import (  # noqa: E402
    AtomicGenerationCheckpoint,
    atomic_write_json,
    canonical_json_sha256,
    coordinate_rng,
    run_resumable_generations,
    write_sha256_manifest,
)
from kane3d.discovery.runner.cu_watchdog import (  # noqa: E402
    LEDGER_FILENAME,
    STAGE1_HARD_CU_CAP,
    CUWatchdog,
)
from kane3d.discovery.runner.tier_router import (  # noqa: E402
    TierSpec,
    auto_detect_tier,
    enforce_dtype_policy,
    resolve_execution_context,
)
from kane3d.discovery.schemas import (  # noqa: E402
    VALID_TIERS,
    BarePrimitiveMDLLaw,
    ColumnDisorderConfig,
    MinimaxProtocolCertificate,
    OracleComparisonResult,
)

REPORT_FILENAME = "neoai_campaign_report.json"
PATH_A_EXPORT_FILENAME = "campaign_anomalies_and_mdl_laws.json"
PATH_B_EXPORT_FILENAME = "campaign_minimax_certificates.json"
REPORT_SCHEMA_VERSION = "kane3d.neoai.campaign_report.v2"


class SimulatedPreemptionInterrupt(RuntimeError):
    """Raised intentionally when `--interrupt-after-generation` tests preemption recovery."""


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return dict(obj.to_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeError(f"Cannot convert {type(obj).__name__} to dict")


def _call_compatible(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Bind only keyword arguments accepted by `fn` unless `**kwargs` is present."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


def resolve_oracle_evaluator() -> Callable[..., OracleComparisonResult]:
    """Resolve `@quantum-oracle`'s comparator callable from `kane3d.discovery.oracle`."""
    import kane3d.discovery.oracle as oracle_pkg  # type: ignore

    for fn_name in (
        "evaluate_oracle_comparison",
        "compare_quantum_classical",
        "evaluate_column_comparison",
        "run_oracle_comparison",
    ):
        fn = getattr(oracle_pkg, fn_name, None)
        if callable(fn):
            return fn

    comp_cls = getattr(oracle_pkg, "OracleComparator", None)
    if comp_cls is not None:
        inst = comp_cls()
        for mname in ("evaluate", "compare", "__call__"):
            meth = getattr(inst, mname, None)
            if callable(meth):
                return meth

    # Also check comparator submodule directly
    from kane3d.discovery.oracle import comparator as comp_mod  # type: ignore

    for fn_name in ("evaluate_oracle_comparison", "compare_quantum_classical"):
        fn = getattr(comp_mod, fn_name, None)
        if callable(fn):
            return fn

    raise RuntimeError("Could not locate an oracle evaluation entrypoint in kane3d.discovery.oracle.")


def _sample_zone_candidate(
    rng: np.random.Generator,
    zone: str,
    tier_spec: TierSpec,
    gen_idx: int,
    cand_idx: int,
) -> ColumnDisorderConfig:
    """Generate a literature-bounded candidate `ColumnDisorderConfig` from coordinate RNG."""
    max_nx, max_ny, max_lz = tier_spec.max_column_shape
    nx = int(rng.choice([1, min(2, max_nx)])) if max_nx >= 2 else 1
    ny = nx if max_ny >= nx else 1
    lz_low = min(6, max_lz)
    lz = int(rng.integers(lz_low, max_lz + 1))

    if zone == "A1":
        material = "HgTe"
        diam = float(rng.uniform(4.2, 8.5))
        neck = float(rng.uniform(0.34, 0.68))
        sigma_e = float(rng.uniform(0.008, 0.045))
        p_intact = float(rng.uniform(0.55, 0.98))
        trap_frac = float(rng.uniform(0.04, 0.25))
        trap_e = float(rng.uniform(-0.04, 0.04))
        unpass = float(rng.uniform(0.02, 0.22))
        parity = 0
        polaron = float(rng.uniform(0.002, 0.015))
        rank_m = 0
    elif zone == "A2":
        material = str(rng.choice(["PbSe", "PbS"]))
        diam = float(rng.uniform(3.8, 7.2))
        neck = float(rng.uniform(0.36, 0.66))
        sigma_e = float(rng.uniform(0.006, 0.035))
        p_intact = float(rng.uniform(0.65, 1.0))
        trap_frac = float(rng.uniform(0.0, 0.10))
        trap_e = float(rng.uniform(-0.03, 0.03))
        unpass = float(rng.uniform(0.0, 0.08))
        parity = 1
        polaron = float(rng.uniform(0.008, 0.030))
        rank_m = 0
    elif zone == "A3":
        material = "HgTe"
        diam = float(rng.uniform(4.5, 9.0))
        neck = float(rng.uniform(0.42, 0.70))
        sigma_e = float(rng.uniform(0.005, 0.025))
        p_intact = float(rng.uniform(0.80, 1.0))
        trap_frac = float(rng.uniform(0.0, 0.06))
        trap_e = 0.0
        unpass = float(rng.uniform(0.0, 0.05))
        parity = 0
        polaron = float(rng.uniform(0.002, 0.012))
        rank_m = 0
    else:  # Zone A4 collective superabsorption
        material = "CsPbBr3"
        diam = float(rng.uniform(6.0, 11.0))
        neck = float(rng.uniform(0.32, 0.60))
        sigma_e = float(rng.uniform(0.010, 0.045))
        p_intact = float(rng.uniform(0.60, 0.96))
        trap_frac = float(rng.uniform(0.0, 0.08))
        trap_e = 0.0
        unpass = float(rng.uniform(0.0, 0.06))
        parity = 0
        polaron = float(rng.uniform(0.015, 0.055))
        rank_m = int(rng.integers(1, 5))

    temp_k = float(rng.choice([77.0, 120.0, 150.0, 200.0]))
    ef_ev = float(rng.uniform(-0.08, 0.08))
    bias_v = float(rng.uniform(0.02, 0.15))
    fluence = float(rng.uniform(0.5, 25.0))
    cand_seed = int(rng.integers(1, 2**31 - 1))
    card_payload = f"{material}:{nx}x{ny}x{lz}:{diam:.4f}:{neck:.4f}:{gen_idx}:{cand_idx}:{cand_seed}"
    card_sha = hashlib.sha256(card_payload.encode("utf-8")).hexdigest()

    return ColumnDisorderConfig(
        material=material,
        nx=nx,
        ny=ny,
        lz=lz,
        dot_diameter_nm=round(diam, 5),
        neck_ratio=round(neck, 5),
        sigma_e_eV=round(sigma_e, 6),
        p_intact=round(p_intact, 5),
        throat_trap_fraction=round(trap_frac, 5),
        throat_trap_energy_eV=round(trap_e, 6),
        unpassivated_surface_fraction=round(unpass, 5),
        biplane_step_parity=parity,
        temperature_K=temp_k,
        fermi_energy_eV=round(ef_ev, 6),
        bias_V=round(bias_v, 5),
        magnetic_field_T=0.0,
        fluence_uJ_cm2=round(fluence, 4),
        polaron_reorg_eV=round(polaron, 6),
        collective_boson_rank_m=rank_m,
        seed=cand_seed,
        card_sha256=card_sha,
    )


def _dict_to_oracle_result(rec: dict[str, Any] | OracleComparisonResult) -> OracleComparisonResult:
    if isinstance(rec, OracleComparisonResult):
        return rec
    cfg_raw = rec["config"]
    cfg = cfg_raw if isinstance(cfg_raw, ColumnDisorderConfig) else ColumnDisorderConfig(**cfg_raw)
    extra = dict(rec.get("extra_observables") or {})
    if "zone" in rec and "zone" not in extra:
        extra["zone"] = rec["zone"]
    return OracleComparisonResult(
        config=cfg,
        tier=str(rec["tier"]),
        precision_policy=str(rec["precision_policy"]),
        quantum_conductance_G0=float(rec["quantum_conductance_G0"]),
        quantum_j_dark_A_cm2=float(rec["quantum_j_dark_A_cm2"]),
        quantum_fano_factor=float(rec["quantum_fano_factor"]),
        quantum_absorption_int=float(rec["quantum_absorption_int"]),
        classical_conductance_G0=float(rec["classical_conductance_G0"]),
        classical_j_dark_A_cm2=float(rec["classical_j_dark_A_cm2"]),
        classical_fano_factor=float(rec["classical_fano_factor"]),
        classical_absorption_int=float(rec["classical_absorption_int"]),
        conductance_ratio_q_over_c=float(rec["conductance_ratio_q_over_c"]),
        fano_divergence=float(rec["fano_divergence"]),
        j_anomaly_score=float(rec["j_anomaly_score"]),
        stiff_pi={str(k): float(v) for k, v in (rec.get("stiff_pi") or {}).items()},
        unitarity_residual=float(rec.get("unitarity_residual", 0.0)),
        hermiticity_residual=float(rec.get("hermiticity_residual", 0.0)),
        kirchhoff_current_residual=float(rec.get("kirchhoff_current_residual", 0.0)),
        monomer_limit_residual=float(rec.get("monomer_limit_residual", 0.0)),
        extra_observables=extra,
    )


def _evaluate_oracle_with_dtype(
    oracle_fn: Callable[..., Any],
    cfg: ColumnDisorderConfig,
    *,
    tier: str,
    dtype_token: str,
) -> dict[str, Any]:
    """Invoke `@quantum-oracle` with tier and precision controls, returning plain dict."""
    is_c128 = dtype_token == "complex128"
    res = _call_compatible(
        oracle_fn,
        cfg,
        tier=tier,
        requested_grid_dtype=dtype_token,
        force_full_grid_c128=is_c128,
        prefer_c64_sweep=(not is_c128),
        precision=dtype_token,
        dtype=dtype_token,
        force_c128=is_c128,
        anchor_c128=is_c128,
    )
    return _to_plain_dict(res)


def _try_hunter_mdl_distillation(
    evaluated_records: list[dict[str, Any]],
    *,
    oracle_fn: Callable[..., Any],
    tier_spec: TierSpec,
    master_seed: int,
) -> list[dict[str, Any]]:
    """Disclose the structured batch separately from the exploration pool.

    Preserve the zero-field follow-up design. A failed batch never triggers
    a different training population or a search for a better-looking split.
    """
    from kane3d.discovery.hunter.explorer import (
        _sample_stiff_manifold_around_peak, compute_zone_search_fitness,
    )
    from kane3d.discovery.hunter.mdl_distiller import distill_mdl_laws
    from kane3d.discovery.hunter.prediction import population_summary

    def probe(config: ColumnDisorderConfig, tier: str = tier_spec.tier) -> Any:
        return _call_compatible(oracle_fn, config, tier=tier, prefer_c64_sweep=True)

    if getattr(oracle_fn, "__name__", "") in {"evaluate_oracle_comparison", "compare_quantum_classical"}:
        setattr(probe, "_neoai_fork_safe", True)
    by_zone: dict[str, list[OracleComparisonResult]] = {}
    for rec in evaluated_records:
        by_zone.setdefault(str(rec["zone"]), []).append(_dict_to_oracle_result(rec))
    sx, sy, sz = tier_spec.max_column_shape
    rows = []
    for zone, observations in sorted(by_zone.items()):
        peak = max(observations, key=lambda r: (compute_zone_search_fitness(zone, r),
                                                float(r.j_anomaly_score)))
        start = replace(peak.config, magnetic_field_T=0.0, bias_V=0.05)
        rejected = []
        cohort = _sample_stiff_manifold_around_peak(
            zone, start, probe, tier=tier_spec.tier,
            max_shape=(max(2, sx), max(2, sy), max(12, sz)),
            base_seed=master_seed, rejected=rejected,
        )
        if len(cohort) < 8:
            raise ValueError(f"Insufficient follow-up cases for {zone}")
        laws = distill_mdl_laws(cohort, seed=master_seed)
        if len(laws) != 1 or laws[0].zone != zone:
            raise ValueError(f"Missing distinct law for {zone}")
        law = laws[0]
        law.sampling_audit.update(
            exploration=population_summary(observations),
            peak=peak.config.to_dict(), followup_start=start.to_dict(),
            fit_population="stiff_manifold_probe",
            rejected_followup=rejected,
            followup=[r.config.to_dict() for r in cohort],
        )
        rows.append(law.to_dict())
    return rows


def _try_hunter_zone_explorer(
    *,
    zone: str,
    oracle_fn: Callable[..., Any],
    tier_spec: TierSpec,
    n_generations: int,
    population_size: int,
    master_seed: int,
    ckpt: AtomicGenerationCheckpoint,
    resume: bool,
    manifest_dir: Path,
    watchdog: CUWatchdog,
    interrupt_after_generation: int | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    """Use `@anomaly-hunter`'s `AnomalyExplorer` directly if it implements the #6 checkpoint protocol."""
    try:
        from kane3d.discovery.hunter import explorer as exp_mod  # type: ignore
    except Exception:
        return None

    exp_cls = getattr(exp_mod, "AnomalyExplorer", None)
    if exp_cls is None or not hasattr(exp_cls, "step_generation") or not hasattr(exp_cls, "to_checkpoint_arrays"):
        return None

    is_fork_safe = getattr(oracle_fn, "__name__", "") in {
        "evaluate_oracle_comparison",
        "compare_quantum_classical",
    } or bool(getattr(oracle_fn, "_neoai_fork_safe", False))

    def _hunter_oracle_wrap(c: ColumnDisorderConfig, tier: str = tier_spec.tier) -> Any:
        return _call_compatible(oracle_fn, c, tier=tier, prefer_c64_sweep=True)

    if is_fork_safe:
        setattr(_hunter_oracle_wrap, "_neoai_fork_safe", True)

    try:
        explorer = _call_compatible(
            exp_cls,
            zone=zone,
            tier=tier_spec.tier,
            oracle_fn=_hunter_oracle_wrap,
            population_size=population_size,
            base_seed=master_seed,
            seed=master_seed,
        )
    except Exception:
        return None

    loaded = ckpt.load() if resume else None
    start_gen = 0
    history_records: list[dict[str, Any]] = []
    if loaded is not None:
        meta, arrays = loaded
        start_gen = int(meta.get("completed_generations", 0))
        history_records = list(meta.get("evaluated_records", []))
        if hasattr(exp_cls, "from_checkpoint_arrays"):
            try:
                restored = _call_compatible(
                    exp_cls.from_checkpoint_arrays,
                    arrays,
                    zone=zone,
                    tier=tier_spec.tier,
                    oracle_fn=_hunter_oracle_wrap,
                    population_size=population_size,
                    base_seed=master_seed,
                    seed=master_seed,
                    meta=meta,
                )
                if restored is not None:
                    explorer = restored
            except Exception as exc:
                raise RuntimeError(f"Cannot resume {zone} with its recorded sampler") from exc
        elif hasattr(explorer, "load_checkpoint_arrays"):
            explorer.load_checkpoint_arrays(arrays)

    meta_out: dict[str, Any] = {
        "zone": zone,
        "completed_generations": start_gen,
        "total_generations": n_generations,
        "complete": start_gen >= n_generations,
        "evaluated_records": history_records,
    }
    arrays_out: dict[str, np.ndarray] = dict(explorer.to_checkpoint_arrays())

    for gen_idx in range(start_gen, n_generations):
        watchdog.check_budget()
        step_out = explorer.step_generation()
        if isinstance(step_out, list):
            for item in step_out:
                d = _to_plain_dict(item)
                d["zone"] = zone
                history_records.append(d)
        elif hasattr(explorer, "history") and isinstance(explorer.history, list):
            history_records = []
            for item in explorer.history:
                d = _to_plain_dict(item)
                d.setdefault("zone", zone)
                history_records.append(d)
        if len(history_records) != (gen_idx + 1) * population_size:
            raise RuntimeError(f"Incomplete {zone} generation {gen_idx}")
        arrays_out = {k: np.ascontiguousarray(np.asarray(v)) for k, v in explorer.to_checkpoint_arrays().items()}
        meta_out = {
            "zone": zone,
            "completed_generations": gen_idx + 1,
            "total_generations": n_generations,
            "complete": (gen_idx + 1) >= n_generations,
            "evaluated_records": history_records,
        }
        ckpt_sha = ckpt.save(meta_out, arrays_out)
        rel_ckpt = os.path.relpath(ckpt.path, manifest_dir)
        write_sha256_manifest(manifest_dir, [rel_ckpt], sync_dir=ckpt.sync_dir)
        watchdog.record_generation(gen_idx, zone, ckpt_sha)

        if interrupt_after_generation is not None and (gen_idx + 1) == int(interrupt_after_generation):
            raise SimulatedPreemptionInterrupt(
                f"Simulated preemption triggered cleanly after zone={zone} generation={gen_idx + 1}"
            )

    return meta_out, arrays_out


def _run_zone_sweep_resumable(
    *,
    zone: str,
    oracle_fn: Callable[..., Any],
    tier_spec: TierSpec,
    n_generations: int,
    population_size: int,
    master_seed: int,
    out_dir: Path,
    colab_sync_dir: Path | None,
    spec_sha256: str,
    resume: bool,
    watchdog: CUWatchdog,
    interrupt_after_generation: int | None,
) -> list[dict[str, Any]]:
    """Run one Priority Search Zone with single-file atomic `.ckpt.npz` `--resume` support."""
    ckpt_dir = out_dir / "checkpoints"
    ckpt = AtomicGenerationCheckpoint(
        ckpt_dir / f"zone_{zone}.ckpt.npz",
        spec_sha256=f"{spec_sha256}:{zone}",
        sync_dir=(colab_sync_dir / "checkpoints") if colab_sync_dir is not None else None,
    )

    hunter_res = _try_hunter_zone_explorer(
        zone=zone,
        oracle_fn=oracle_fn,
        tier_spec=tier_spec,
        n_generations=n_generations,
        population_size=population_size,
        master_seed=master_seed,
        ckpt=ckpt,
        resume=resume,
        manifest_dir=out_dir,
        watchdog=watchdog,
        interrupt_after_generation=interrupt_after_generation,
    )
    if hunter_res is not None:
        meta_h, _ = hunter_res
        recs = list(meta_h.get("evaluated_records", []))
        if recs:
            return recs

    # Built-in coordinate-hashed evolutionary runner over `@quantum-oracle`
    def _init_state() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        return (
            {"zone": zone, "evaluated_records": [], "best_score": 0.0},
            {"best_scores_per_gen": np.zeros(0, dtype=np.float64)},
        )

    def _step_gen(
        gen_idx: int,
        _gen_rng: np.random.Generator,
        meta: dict[str, Any],
        arrays: dict[str, np.ndarray],
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        watchdog.check_budget()
        records = list(meta.get("evaluated_records", []))
        gen_best = float(meta.get("best_score", 0.0))
        sweep_dtype = enforce_dtype_policy(tier_spec, tier_spec.sweep_dtype, is_full_grid=True)

        for cand_idx in range(population_size):
            cand_rng = coordinate_rng(master_seed, zone, gen_idx, cand_idx)
            cfg = _sample_zone_candidate(cand_rng, zone, tier_spec, gen_idx, cand_idx)
            res_dict = _evaluate_oracle_with_dtype(
                oracle_fn,
                cfg,
                tier=tier_spec.tier,
                dtype_token=sweep_dtype,
            )
            res_dict["zone"] = zone
            res_dict["generation"] = int(gen_idx)
            res_dict["candidate_index"] = int(cand_idx)
            records.append(res_dict)
            gen_best = max(gen_best, float(res_dict.get("j_anomaly_score", 0.0)))

        prev_curve = arrays.get("best_scores_per_gen", np.zeros(0, dtype=np.float64))
        next_curve = np.concatenate([prev_curve, np.array([gen_best], dtype=np.float64)])
        return (
            {"zone": zone, "evaluated_records": records, "best_score": gen_best},
            {"best_scores_per_gen": next_curve},
        )

    def _on_saved(gen_idx: int, _meta: dict[str, Any], ckpt_sha: str) -> None:
        watchdog.record_generation(gen_idx, zone, ckpt_sha)
        if interrupt_after_generation is not None and (gen_idx + 1) == int(interrupt_after_generation):
            raise SimulatedPreemptionInterrupt(
                f"Simulated preemption triggered cleanly after zone={zone} generation={gen_idx + 1}"
            )

    final_meta, _ = run_resumable_generations(
        ckpt=ckpt,
        n_generations=n_generations,
        master_seed=master_seed,
        zone_tag=zone,
        step_fn=_step_gen,
        initial_state_fn=_init_state,
        resume=resume,
        manifest_dir=out_dir,
        on_generation_saved=_on_saved,
    )
    return list(final_meta.get("evaluated_records", []))


def _certify_top_c128_anchors(
    top_anomalies: list[dict[str, Any]],
    *,
    oracle_fn: Callable[..., Any],
    tier_spec: TierSpec,
    device_profile: Any,
) -> dict[str, Any]:
    """Compare a measured complex64 sweep with fresh host complex128 anchors.

    The full comparator uses NumPy and SciPy on the host, including in a
    notebook running on an accelerator-equipped machine.
    """
    from kane3d.discovery.oracle.anchors import compare_anchor_records

    k = min(int(tier_spec.top_k_c128_anchors), len(top_anomalies))
    if k <= 0:
        return {"passed": False, "anchor_execution_mode": "none", "anchors": []}
    anchor_dtype = enforce_dtype_policy(
        tier_spec, "complex128", is_full_grid=False,
        is_anchor_on_host_cpu=True, device_profile=device_profile,
    )
    anchors = []
    for index, rec in enumerate(top_anomalies[:k]):
        cfg = ColumnDisorderConfig(**rec["config"])
        c128_rec = _evaluate_oracle_with_dtype(
            oracle_fn, cfg, tier="cpu-ci", dtype_token=anchor_dtype,
        )
        checked = compare_anchor_records(rec, c128_rec)
        anchors.append({
            "rank": index + 1, "card_sha256": cfg.card_sha256,
            "material": cfg.material, "execution_mode": "host_cpu_fp64_c128_anchor",
            **checked,
        })
    return {
        "passed": all(a["passed"] for a in anchors),
        "anchor_execution_mode": "host_cpu_fp64_c128_anchor",
        "max_energy_drift_meV": max(a["energy_drift_meV"] for a in anchors),
        "max_raw_observable_rel_drift": max(a["max_raw_observable_rel_drift"] for a in anchors),
        "max_rel_j_anomaly_drift": max(a["rel_j_anomaly_drift"] for a in anchors),
        "anchors": anchors,
    }


def _try_minimax_protocols(
    all_records: list[dict[str, Any]],
    mdl_laws: list[dict[str, Any]],
    tier: str,
    master_seed: int,
) -> dict[str, Any]:
    """Invoke `@minimax-critic`'s Path B protocol certifier on top zone anomalies."""
    try:
        from kane3d.discovery.minimax import protocols as mm_protocols  # type: ignore
    except Exception as exc:
        return {"available": False, "note": f"kane3d.discovery.minimax not yet loaded: {exc}", "certificates": []}

    # Pick top anomaly per zone so Path B challenges each discovered physical regime cleanly
    best_by_zone: dict[str, dict[str, Any]] = {}
    for rec in all_records:
        z = str(rec.get("zone") or (rec.get("extra_observables") or {}).get("zone") or "A1")
        if z not in best_by_zone or float(rec.get("j_anomaly_score", 0.0)) > float(
            best_by_zone[z].get("j_anomaly_score", 0.0)
        ):
            best_by_zone[z] = rec

    oracle_targets = [_dict_to_oracle_result(best_by_zone[z]) for z in sorted(best_by_zone)]
    law_objs = [BarePrimitiveMDLLaw(**ld) for ld in mdl_laws]
    law_by_zone = {law.zone: law for law in law_objs}

    certs: list[dict[str, Any]] = []
    naive_failures: list[dict[str, Any]] = []

    is_smoke = tier in {"cpu-ci", "local-rtx4060-smoke"}
    build_hyp_fn = getattr(mm_protocols, "build_hypotheses_from_oracle_result", None)
    comp_sep_fn = getattr(mm_protocols, "compute_minimax_separability", None)
    naive_cls = getattr(mm_protocols, "NaiveSingleMesaDCProtocol", None)
    sel_proto_fn = getattr(mm_protocols, "select_recommended_protocol", None)
    budget_cls = getattr(mm_protocols, "MinimaxOptimizationBudget", None)

    if (
        is_smoke
        and oracle_targets
        and callable(build_hyp_fn)
        and callable(comp_sep_fn)
        and naive_cls is not None
        and callable(sel_proto_fn)
        and budget_cls is not None
    ):
        smoke_budget = budget_cls(
            de_popsize_total=12,
            de_maxiter=6,
            n_local_restarts=1,
            powell_maxiter=2,
            powell_maxfev=120,
            lbfgsb_maxiter=8,
            lbfgsb_maxfun=120,
        )
        for idx, orc in enumerate(oracle_targets):
            z = str(orc.extra_observables.get("zone") or "A1")
            try:
                l1, l2 = build_hyp_fn(orc, mdl_law=law_by_zone.get(z))
                anom_id = f"stage1_{z}_{orc.config.material}"
                naive_cert = comp_sep_fn(
                    protocol=naive_cls(),
                    hypothesis_l1=l1,
                    hypothesis_l2=l2,
                    target_anomaly_id=anom_id,
                    tier=tier,
                    seed=master_seed + idx,
                    budget=smoke_budget,
                )
                rec_cert = comp_sep_fn(
                    protocol=sel_proto_fn(z),
                    hypothesis_l1=l1,
                    hypothesis_l2=l2,
                    target_anomaly_id=anom_id,
                    tier=tier,
                    seed=master_seed + idx,
                    budget=smoke_budget,
                )
                naive_failures.append(naive_cert.to_dict())
                certs.append(rec_cert.to_dict())
            except Exception:
                continue

    challenge_fn = getattr(mm_protocols, "challenge_oracle_anomaly", None)
    if not certs and callable(challenge_fn) and oracle_targets:
        for idx, orc in enumerate(oracle_targets):
            z = str(orc.extra_observables.get("zone") or "A1")
            try:
                adv_rep = challenge_fn(
                    oracle_result=orc,
                    mdl_law=law_by_zone.get(z),
                    target_anomaly_id=f"stage1_{z}_{orc.config.material}",
                    tier=tier,
                    seed=master_seed + idx,
                )
                certs.append(adv_rep.recommended_certificate.to_dict())
                naive_failures.append(adv_rep.naive_dc_certificate.to_dict())
            except Exception:
                continue

    if not certs:
        run_b_fn = getattr(mm_protocols, "run_path_b_minimax_campaign", None)
        if callable(run_b_fn):
            try:
                raw_certs = run_b_fn(
                    oracle_results=oracle_targets or None,
                    mdl_laws=law_objs or None,
                    tier=tier,
                    seed=master_seed,
                )
                certs.extend(_to_plain_dict(c) for c in raw_certs)
            except Exception as exc:
                return {"available": True, "error": str(exc), "certificates": []}

    return {
        "available": True,
        "naive_single_mesa_dc_failures": naive_failures,
        "naive_dc_all_failed_below_3sigma": bool(
            all(not bool(c.get("passed_3sigma_gate", True)) for c in naive_failures)
        )
        if naive_failures
        else False,
        "certificates": certs,
        "any_passed_3sigma": any(bool(c.get("passed_3sigma_gate", False)) for c in certs),
    }


def _try_lit_auditor_veto(report_payload: dict[str, Any], *, allow_smoke_preview: bool) -> dict[str, Any]:
    """Run `@lit-auditor`'s programmatic anti-cheat, bounds, and AST purity auditors."""
    try:
        from kane3d.discovery.audit import ast_and_param_veto as veto_mod  # type: ignore
    except Exception as exc:
        return {"available": False, "note": f"kane3d.discovery.audit not yet loaded: {exc}"}

    oracle_verdicts = []
    for rec in report_payload.get("path_a", {}).get("top_anomalies", []):
        v = veto_mod.audit_oracle_comparison_result(
            _dict_to_oracle_result(rec),
            production_claim=(not allow_smoke_preview),
        )
        oracle_verdicts.append(v.to_dict())

    mdl_verdicts = []
    for ld in report_payload.get("path_a", {}).get("mdl_laws", []):
        v = veto_mod.audit_mdl_law(
            BarePrimitiveMDLLaw(**ld),
            require_ood_predictive=True,
        )
        mdl_verdicts.append(v.to_dict())

    mm_verdicts = []
    for cd in report_payload.get("path_b", {}).get("certificates", []):
        v = veto_mod.audit_minimax_certificate(
            MinimaxProtocolCertificate(
                protocol_id=cd["protocol_id"],
                target_anomaly_id=cd["target_anomaly_id"],
                competing_hypothesis_l1=cd["competing_hypothesis_l1"],
                competing_hypothesis_l2=cd["competing_hypothesis_l2"],
                admissible_dirt_bounds={
                    str(k): (float(val[0]), float(val[1]))
                    for k, val in cd["admissible_dirt_bounds"].items()
                },
                worst_case_dirt_a1={str(k): float(v) for k, v in cd["worst_case_dirt_a1"].items()},
                worst_case_dirt_a2={str(k): float(v) for k, v in cd["worst_case_dirt_a2"].items()},
                delta_sep=float(cd["delta_sep"]),
                sigma_meas=float(cd["sigma_meas"]),
                sep_over_sigma=float(cd["sep_over_sigma"]),
                passed_3sigma_gate=bool(cd["passed_3sigma_gate"]),
                zero_posthoc_fit_verified=bool(cd["zero_posthoc_fit_verified"]),
                falsification_notes=str(cd.get("falsification_notes", "")),
            ),
            require_3sigma_pass=False,
        )
        mm_verdicts.append(v.to_dict())

    all_passed = all(
        v["passed"] for group in (oracle_verdicts, mdl_verdicts, mm_verdicts) for v in group
    )
    campaign_verdict = None
    audit_report_fn = getattr(veto_mod, "audit_campaign_report", None)
    if callable(audit_report_fn):
        campaign_verdict = audit_report_fn(
            report_payload,
            production_claim=(not allow_smoke_preview),
        )
        all_passed = all_passed and bool(campaign_verdict.get("passed", False))

    return {
        "available": True,
        "overall_status": "PASS" if all_passed else "VETO",
        "campaign_verdict": campaign_verdict,
        "oracle_verdicts": oracle_verdicts,
        "mdl_verdicts": mdl_verdicts,
        "minimax_verdicts": mm_verdicts,
    }


def _json_safe(obj: Any) -> Any:
    """Recursively convert dataclasses and numpy arrays/scalars into clean JSON-serializable primitives."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _json_safe(obj.to_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(asdict(obj))
    if isinstance(obj, np.ndarray):
        if obj.ndim >= 2 and obj.size > 64:
            return {"shape": list(obj.shape), "dtype": str(obj.dtype)}
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _run_v02_zone_a0_and_rare_tail_suite(tier_spec: TierSpec, master_seed: int) -> dict[str, Any]:
    """Execute v0.2 Zone A0 bulk control, batched 50k+ column tail screen, AMS splitting, and 5-wafer blind test."""
    from kane3d.discovery.minimax import challenge_oracle_anomaly, run_blind_5wafer_benchmark
    from kane3d.discovery.oracle import (
        batched_column_tail_screen,
        evaluate_zone_a0_bulk_pbs_control,
        run_ams_rare_event_splitting,
    )

    tier = tier_spec.tier
    a0_raw = evaluate_zone_a0_bulk_pbs_control(tier=tier, seed=master_seed)
    res_300 = a0_raw["result_300K"]

    # Exact zero-null calibration check (Oracle Q == Oracle C identical numbers -> 0.00 sigma)
    null_dummy = replace(
        res_300,
        quantum_conductance_G0=res_300.classical_conductance_G0,
        quantum_j_dark_A_cm2=res_300.classical_j_dark_A_cm2,
        quantum_fano_factor=res_300.classical_fano_factor,
        quantum_absorption_int=res_300.classical_absorption_int,
        conductance_ratio_q_over_c=1.0,
        fano_divergence=0.0,
        j_anomaly_score=0.0,
        extra_observables={
            **res_300.extra_observables,
            "arrhenius_activation_q_eV": res_300.extra_observables.get("arrhenius_activation_c_eV", 0.0),
            "peak_intensity_q": res_300.extra_observables.get("peak_intensity_c", 1.0),
            "fluence_cooperative_slope_q": res_300.extra_observables.get("fluence_cooperative_slope_c", 1.0),
            "auger_phase_space_quantum": res_300.extra_observables.get("auger_phase_space_classical", 1.0),
            "auger_suppression_ratio_c_over_q": 1.0,
            "delta_auger_fold": 0.0,
            "n_coh": 1.0,
            "eta_superradiant": 1.0,
        },
    )
    null_rep = challenge_oracle_anomaly(
        oracle_result=null_dummy,
        mdl_law=None,
        target_anomaly_id="null_dummy_Q_eq_C",
        tier="cpu-ci",
        seed=master_seed,
    )
    null_max_sigma = max(
        float(null_rep.recommended_certificate.sep_over_sigma),
        float(null_rep.naive_dc_certificate.sep_over_sigma),
    )

    blind_5wafer = run_blind_5wafer_benchmark(seed=master_seed, n_pads_per_area=32)

    if tier in ("colab-t4", "colab-l4", "colab-a100"):
        seeds_per_regime = 8192  # 8 x 8,192 = 65,536 disordered columns (>50k!)
        ams_particles, ams_levels = 256, 8
    elif tier == "local-rtx4060-smoke":
        seeds_per_regime = 2048  # 8 x 2,048 = 16,384 disordered columns on local GPU
        ams_particles, ams_levels = 128, 7
    else:
        seeds_per_regime = 256   # fast CPU-CI smoke
        ams_particles, ams_levels = 32, 5

    max_lz = min(20, tier_spec.max_column_shape[2])
    nx_use = min(2, tier_spec.max_column_shape[0])
    ny_use = min(2, tier_spec.max_column_shape[1])
    camp_g_floor = 1.0e-10

    regimes: list[tuple[str, ColumnDisorderConfig, bool]] = [
        (
            "HgTe_55K_cryogenic_throat_bridge",
            ColumnDisorderConfig(
                material="HgTe", nx=nx_use, ny=ny_use, lz=max_lz, dot_diameter_nm=6.5, neck_ratio=0.52,
                sigma_e_eV=0.026, p_intact=0.88, throat_trap_fraction=0.16, throat_trap_energy_eV=0.06,
                unpassivated_surface_fraction=0.08, temperature_K=55.0, fermi_energy_eV=0.10, bias_V=0.05,
                seed=master_seed + 101,
            ),
            True,
        ),
        (
            "HgTe_77K_LN2_throat_bridge",
            ColumnDisorderConfig(
                material="HgTe", nx=nx_use, ny=ny_use, lz=max_lz, dot_diameter_nm=6.5, neck_ratio=0.50,
                sigma_e_eV=0.028, p_intact=0.86, throat_trap_fraction=0.14, throat_trap_energy_eV=0.06,
                unpassivated_surface_fraction=0.06, temperature_K=77.0, fermi_energy_eV=0.10, bias_V=0.05,
                seed=master_seed + 102,
            ),
            True,
        ),
        (
            "HgTe_110K_crossover",
            ColumnDisorderConfig(
                material="HgTe", nx=nx_use, ny=ny_use, lz=max_lz, dot_diameter_nm=6.5, neck_ratio=0.50,
                sigma_e_eV=0.028, p_intact=0.86, throat_trap_fraction=0.14, throat_trap_energy_eV=0.06,
                unpassivated_surface_fraction=0.06, temperature_K=110.0, fermi_energy_eV=0.10, bias_V=0.05,
                seed=master_seed + 103,
            ),
            False,
        ),
        (
            "HgTe_300K_room_temp_control",
            ColumnDisorderConfig(
                material="HgTe", nx=nx_use, ny=ny_use, lz=max_lz, dot_diameter_nm=6.5, neck_ratio=0.50,
                sigma_e_eV=0.028, p_intact=0.86, throat_trap_fraction=0.14, throat_trap_energy_eV=0.06,
                unpassivated_surface_fraction=0.06, temperature_K=300.0, fermi_energy_eV=0.10, bias_V=0.05,
                seed=master_seed + 104,
            ),
            False,
        ),
        (
            "PbSe_77K_odd_biplane_step",
            ColumnDisorderConfig(
                material="PbSe", nx=nx_use, ny=ny_use, lz=max_lz, dot_diameter_nm=6.2, neck_ratio=0.48,
                sigma_e_eV=0.022, p_intact=0.90, throat_trap_fraction=0.10, throat_trap_energy_eV=0.0,
                biplane_step_parity=1, temperature_K=77.0, fermi_energy_eV=0.28, bias_V=0.06,
                seed=master_seed + 105,
            ),
            True,
        ),
        (
            "PbSe_300K_room_temp_control",
            ColumnDisorderConfig(
                material="PbSe", nx=nx_use, ny=ny_use, lz=max_lz, dot_diameter_nm=6.2, neck_ratio=0.48,
                sigma_e_eV=0.022, p_intact=0.90, throat_trap_fraction=0.10, throat_trap_energy_eV=0.0,
                biplane_step_parity=1, temperature_K=300.0, fermi_energy_eV=0.28, bias_V=0.06,
                seed=master_seed + 106,
            ),
            False,
        ),
        (
            "PbS_77K_disordered_neck",
            ColumnDisorderConfig(
                material="PbS", nx=nx_use, ny=ny_use, lz=max_lz, dot_diameter_nm=5.2, neck_ratio=0.46,
                sigma_e_eV=0.030, p_intact=0.85, throat_trap_fraction=0.12, throat_trap_energy_eV=0.0,
                temperature_K=77.0, fermi_energy_eV=0.35, bias_V=0.08,
                seed=master_seed + 107,
            ),
            False,
        ),
        (
            "PbS_300K_fused_bulk_control",
            ColumnDisorderConfig(
                material="PbS", nx=nx_use, ny=ny_use, lz=max_lz, dot_diameter_nm=4.85, neck_ratio=0.65,
                sigma_e_eV=0.010, p_intact=1.0, temperature_K=300.0, fermi_energy_eV=0.45, bias_V=0.05,
                seed=master_seed + 108,
            ),
            False,
        ),
    ]
    if tier == "cpu-ci":
        regimes = regimes[:4]

    screen_reports: list[dict[str, Any]] = []
    ams_reports: list[dict[str, Any]] = []
    total_columns_screened = 0
    max_tail_gate_res = 0.0

    for idx, (label, cfg_r, do_ams) in enumerate(regimes):
        bt = batched_column_tail_screen(
            cfg_r,
            n_seeds=seeds_per_regime,
            tier=tier,
            seed_offset=idx * 100000,
            g_floor_G0=camp_g_floor,
        )
        total_columns_screened += int(bt["n_seeds"])
        max_tail_gate_res = max(max_tail_gate_res, float(bt["max_conservation_residual"]))
        bt_clean = {k: v for k, v in bt.items() if k != "top_certified_result"}
        bt_clean["regime_id"] = label
        bt_clean["material"] = cfg_r.material
        bt_clean["temperature_K"] = cfg_r.temperature_K
        bt_clean["column_shape"] = [cfg_r.nx, cfg_r.ny, cfg_r.lz]
        screen_reports.append(_json_safe(bt_clean))

        if do_ams:
            ams = run_ams_rare_event_splitting(
                cfg_r,
                n_particles=ams_particles,
                max_levels=ams_levels,
                target_ratio=10.0,
                tier=tier,
                seed=master_seed + 500 + idx,
                g_floor_G0=camp_g_floor,
                baseline_mean_gq_G0=float(bt["mean_gq_G0"]),
                baseline_mean_gc_G0=float(bt["mean_gc_G0"]),
                baseline_tail_mean_gq_G0=float(bt.get("tail_mean_gq_G0", 0.0)),
                baseline_tail_mean_gc_G0=float(bt.get("tail_mean_gc_G0", 0.0)),
            )
            max_tail_gate_res = max(max_tail_gate_res, float(ams["max_conservation_residual"]))
            ams_clean = {
                k: v
                for k, v in ams.items()
                if k not in ("harvested_z_vectors", "harvested_ratios", "certified_top_results")
            }
            ams_clean["regime_id"] = label
            ams_clean["top_5_harvested_ratios"] = [float(x) for x in list(ams.get("harvested_ratios", []))[:5]]
            ams_reports.append(_json_safe(ams_clean))

    return {
        "zone_a0_bulk_control": _json_safe({
            k: v for k, v in a0_raw.items() if k not in ("result_150K", "result_300K")
        }),
        "null_calibration_gate": {
            "null_max_sigma": float(null_max_sigma),
            "passed_zero_sigma_gate": bool(null_max_sigma < 1.0e-9),
        },
        "blind_5wafer_benchmark": _json_safe(blind_5wafer.to_dict()),
        "rare_event_tail_campaign": {
            "total_columns_screened": int(total_columns_screened),
            "seeds_per_regime": int(seeds_per_regime),
            "max_conservation_residual": float(max_tail_gate_res),
            "batched_regime_screens": screen_reports,
            "ams_splitting_harvests": ams_reports,
        },
    }


def run_campaign(
    *,
    tier: str,
    out_dir: Path | str,
    colab_sync_dir: Path | str | None = None,
    resume: bool = True,
    generations: int | None = None,
    population_size: int | None = None,
    zones: tuple[str, ...] = ("A1", "A2", "A3", "A4"),
    master_seed: int = 20261222,
    max_cu: float = STAGE1_HARD_CU_CAP,
    allow_extended_cu_cap: bool = False,
    auto_unassign: bool = False,
    allow_device_override: bool = False,
    oracle_fn: Callable[..., Any] | None = None,
    interrupt_after_generation: int | None = None,
) -> dict[str, Any]:
    """Execute end-to-end Path A + Path B NeoAI campaign with atomic checkpointing and CU watchdog."""
    chosen_tier = auto_detect_tier() if str(tier).strip().lower() == "auto" else str(tier).strip().lower()
    tier_spec, hw_profile, effective_provenance = resolve_execution_context(
        chosen_tier,
        allow_device_override=allow_device_override,
    )
    n_gen = int(generations) if generations is not None else int(tier_spec.default_generations)
    requested_population = int(population_size) if population_size is not None else int(tier_spec.population_size)
    if n_gen < 1 or requested_population < 1:
        raise ValueError("Population size and generation count must be positive")
    # AnomalyExplorer enforces four as its minimum. Record both values.
    pop_sz = max(4, requested_population)
    out_root = Path(out_dir)
    sync_root = Path(colab_sync_dir) if colab_sync_dir is not None else None
    out_root.mkdir(parents=True, exist_ok=True)

    campaign_spec = {
        "tier": tier_spec.tier,
        "provenance_tier": effective_provenance,
        "n_generations": n_gen,
        "population_size": pop_sz,
        "requested_population_size": requested_population,
        "zones": list(zones),
        "master_seed": int(master_seed),
        "sweep_storage": tier_spec.sweep_dtype,
        "sampler_version": 2,
        "orbital_field": "axial_z",
        "probe_solver": "two_boundary_positive_recheck_v1",
        "report_schema": REPORT_SCHEMA_VERSION,
    }
    spec_sha256 = canonical_json_sha256(campaign_spec)
    resolved_oracle = oracle_fn if oracle_fn is not None else resolve_oracle_evaluator()

    with CUWatchdog(
        tier_spec=tier_spec,
        hardware_profile=hw_profile,
        provenance_tier=effective_provenance,
        out_dir=out_root,
        colab_sync_dir=sync_root,
        max_cu_cap=max_cu,
        allow_extended_cu_cap=allow_extended_cu_cap,
        auto_unassign_on_exit=auto_unassign,
    ) as watchdog:
        all_records: list[dict[str, Any]] = []
        for zone in zones:
            zone_recs = _run_zone_sweep_resumable(
                zone=zone,
                oracle_fn=resolved_oracle,
                tier_spec=tier_spec,
                n_generations=n_gen,
                population_size=pop_sz,
                master_seed=master_seed,
                out_dir=out_root,
                colab_sync_dir=sync_root,
                spec_sha256=spec_sha256,
                resume=resume,
                watchdog=watchdog,
                interrupt_after_generation=interrupt_after_generation,
            )
            all_records.extend(zone_recs)

        from kane3d.discovery.hunter.explorer import select_stratified_top_anomalies
        top_anomalies = select_stratified_top_anomalies(
            all_records, top_k=max(10, tier_spec.top_k_c128_anchors),
        )
        residual_names = ("unitarity_residual", "hermiticity_residual",
                          "kirchhoff_current_residual", "monomer_limit_residual")
        residuals = np.asarray([[float(r[key]) for key in residual_names] for r in all_records])
        if not residuals.size or not np.isfinite(residuals).all() or np.any(residuals < 0):
            raise ValueError("Missing or invalid conservation evidence")
        max_unit, max_herm, max_kirch, max_mono = map(float, residuals.max(axis=0))
        gates_passed = bool(np.all(residuals < 1.e-10))
        actual_dtypes = sorted({r.get("extra_observables", {}).get("grid_storage_dtype",
                                r["precision_policy"]) for r in all_records})
        if actual_dtypes != [tier_spec.sweep_dtype]:
            raise ValueError(f"Incompatible recorded sweep precision {actual_dtypes}")
        c128_cert = _certify_top_c128_anchors(
            top_anomalies,
            oracle_fn=resolved_oracle,
            tier_spec=tier_spec,
            device_profile=hw_profile,
        )
        mdl_laws = (
            _try_hunter_mdl_distillation(
                all_records,
                oracle_fn=resolved_oracle,
                tier_spec=tier_spec,
                master_seed=master_seed,
            )
            if oracle_fn is None
            else []
        )
        path_b = (
            _try_minimax_protocols(all_records, mdl_laws, tier=tier_spec.tier, master_seed=master_seed)
            if oracle_fn is None
            else {"available": False, "note": "custom_oracle_injection_mode", "certificates": []}
        )
        is_smoke_run = bool(tier_spec.is_smoke_tier or effective_provenance == "SMOKE_PREVIEW")
        v02_suite = (
            _run_v02_zone_a0_and_rare_tail_suite(tier_spec, master_seed=master_seed)
            if oracle_fn is None
            else {}
        )
        v02_tail_res = float(
            v02_suite.get("rare_event_tail_campaign", {}).get("max_conservation_residual", 0.0)
        )
        worst_conservation_res = max(max_unit, max_herm, max_kirch, max_mono, v02_tail_res)

        report_payload: dict[str, Any] = {
            "schema": REPORT_SCHEMA_VERSION,
            "campaign_spec_sha256": spec_sha256,
            "campaign_spec": campaign_spec,
            "tier": tier_spec.tier,
            "is_smoke_tier": is_smoke_run,
            "provenance_tier": effective_provenance,
            "tier_spec": tier_spec.to_dict(),
            "hardware_profile": hw_profile.to_dict(),
            "precision_audit": {
                "sweep_dtype": tier_spec.sweep_dtype,
                "observed_storage": actual_dtypes,
                "transport_backend": "numpy-scipy-cpu" if oracle_fn is None else "custom",
                "accum_dtype": tier_spec.accum_dtype,
                "precision_policy": tier_spec.precision_policy,
                "allow_full_grid_c128": tier_spec.allow_full_grid_c128,
                "full_grid_c128_used_on_low_fp64_gpu": False,
            },
            "checkpoint_state": {
                "complete": True,
                "zones_completed": list(zones),
                "generations_per_zone": n_gen,
                "population_size": pop_sz,
                "total_oracle_evaluations": len(all_records),
            },
            "physics_gates": {
                "all_passed": gates_passed,
                "max_unitarity_residual": max_unit,
                "max_hermiticity_residual": max_herm,
                "max_kirchhoff_residual": max_kirch,
                "max_monomer_residual": max_mono,
            },
            "c128_anchor_certification": c128_cert,
            "zone_a0_bulk_control": v02_suite.get("zone_a0_bulk_control"),
            "v02_predevice_verification": {
                "null_calibration_gate": v02_suite.get("null_calibration_gate"),
                "blind_5wafer_benchmark": v02_suite.get("blind_5wafer_benchmark"),
            },
            "rare_event_tail_campaign": v02_suite.get("rare_event_tail_campaign"),
            "path_a": {
                "max_j_anomaly_score": max((float(r.get("j_anomaly_score", 0.0)) for r in top_anomalies), default=0.0),
                "n_anomalies_above_10x": sum(1 for r in all_records if float(r.get("j_anomaly_score", 0.0)) > 10.0),
                "top_anomalies": top_anomalies,
                "mdl_laws": mdl_laws,
            },
            "path_b": path_b,
        }
        report_payload["lit_audit"] = (
            _try_lit_auditor_veto(report_payload, allow_smoke_preview=is_smoke_run)
            if oracle_fn is None
            else {"available": False, "note": "custom_oracle_injection_mode"}
        )

        atomic_write_json(out_root / REPORT_FILENAME, report_payload)
        atomic_write_json(out_root / PATH_A_EXPORT_FILENAME, report_payload["path_a"])
        atomic_write_json(out_root / PATH_B_EXPORT_FILENAME, report_payload["path_b"])

        ckpt_rel_files = [
            f"checkpoints/zone_{z}.ckpt.npz"
            for z in zones
            if (out_root / "checkpoints" / f"zone_{z}.ckpt.npz").exists()
        ]
        tracked_artifacts = [
            REPORT_FILENAME,
            PATH_A_EXPORT_FILENAME,
            PATH_B_EXPORT_FILENAME,
            *ckpt_rel_files,
        ]
        watchdog.register_artifacts(tracked_artifacts)
        watchdog.flush_ledger(
            status="completed",
            teardown_invoked=False,
            teardown_method="pending_context_exit" if auto_unassign else "local_no_remote_session",
            active_sessions_remaining=int(tier_spec.tier.startswith("colab-") or auto_unassign),
            max_conservation_residual=worst_conservation_res,
            c128_anchor_parity_verified=bool(c128_cert.get("passed", False)),
        )
        write_sha256_manifest(
            out_root,
            [*tracked_artifacts, LEDGER_FILENAME],
            extra_meta={
                "tier": tier_spec.tier,
                "provenance_tier": effective_provenance,
                "complete": True,
            },
            sync_dir=sync_root,
        )

    # Re-seal SHA-256 manifest after watchdog __exit__ writes its final teardown stamp into LEDGER_FILENAME
    ckpt_rel_files = [
        f"checkpoints/zone_{z}.ckpt.npz"
        for z in zones
        if (out_root / "checkpoints" / f"zone_{z}.ckpt.npz").exists()
    ]
    write_sha256_manifest(
        out_root,
        [REPORT_FILENAME, PATH_A_EXPORT_FILENAME, PATH_B_EXPORT_FILENAME, LEDGER_FILENAME, *ckpt_rel_files],
        extra_meta={
            "tier": tier_spec.tier,
            "provenance_tier": effective_provenance,
            "complete": True,
        },
        sync_dir=sync_root,
    )
    return report_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run NeoAI Stage-1 Quantum Anomaly & Minimax Falsification Campaign."
    )
    parser.add_argument(
        "--tier",
        choices=[*VALID_TIERS, "auto"],
        default="cpu-ci",
        help="Hardware roofline tier (or 'auto' to detect attached GPU).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Local output directory (default: artifacts/campaigns/<tier>).",
    )
    parser.add_argument(
        "--colab-sync-dir",
        default=None,
        help="Optional mounted Google Drive path for per-generation atomic .ckpt.npz & output mirroring.",
    )
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--population-size", type=int, default=None)
    parser.add_argument("--zones", default="A1,A2,A3,A4", help="Comma-separated search zones.")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--max-cu", type=float, default=STAGE1_HARD_CU_CAP)
    parser.add_argument(
        "--allow-extended-cu-cap",
        action="store_true",
        default=False,
        help="Allow > 15.0 CU cap (up to 1,500.0 CU) for Stage-2+ multi-hour A100 heavy discovery campaigns.",
    )
    parser.add_argument(
        "--auto-unassign",
        action="store_true",
        default=False,
        help="Call google.colab.runtime.unassign() in finally: after flushing ledger & SHA-256 manifest.",
    )
    parser.add_argument(
        "--allow-device-override",
        action="store_true",
        default=False,
        help="Allow running a GPU tier on non-matching hardware for dry-run testing (watermarks SMOKE_PREVIEW).",
    )
    parser.add_argument(
        "--interrupt-after-generation",
        type=int,
        default=None,
        help="Testing hook: raise SimulatedPreemptionInterrupt after saving generation N.",
    )
    args = parser.parse_args(argv)

    zones = tuple(z.strip() for z in str(args.zones).split(",") if z.strip())
    eff_tier = auto_detect_tier() if args.tier == "auto" else args.tier
    out_dir = Path(args.out_dir) if args.out_dir else (_REPO_ROOT / "artifacts" / "campaigns" / eff_tier)

    report = run_campaign(
        tier=eff_tier,
        out_dir=out_dir,
        colab_sync_dir=args.colab_sync_dir,
        resume=args.resume,
        generations=args.generations,
        population_size=args.population_size,
        zones=zones,
        master_seed=args.seed,
        max_cu=args.max_cu,
        allow_extended_cu_cap=args.allow_extended_cu_cap,
        auto_unassign=args.auto_unassign,
        allow_device_override=args.allow_device_override,
        interrupt_after_generation=args.interrupt_after_generation,
    )
    print(
        json.dumps(
            {
                "tier": report["tier"],
                "provenance_tier": report["provenance_tier"],
                "total_evaluations": report["checkpoint_state"]["total_oracle_evaluations"],
                "physics_gates_passed": report["physics_gates"]["all_passed"],
                "c128_anchors_passed": report["c128_anchor_certification"]["passed"],
                "lit_audit_status": report.get("lit_audit", {}).get("overall_status", "SKIPPED"),
                "max_j_anomaly_score": report["path_a"]["max_j_anomaly_score"],
                "n_mdl_laws": len(report["path_a"]["mdl_laws"]),
                "out_dir": str(out_dir),
            },
            indent=2,
        )
    )
    return 0 if report["physics_gates"]["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
