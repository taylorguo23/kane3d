#!/usr/bin/env python3
"""Fail-closed provenance, SHA-256 manifest, roofline, and physics-gate verifier.

Exit codes:
  0 : All provenance, SHA-256, `< 1e-10` physics residuals, `c128` anchor parity,
      and `<= 15.0 CU` zero-leak ledger gates passed.
  2 : Fail-closed rejection (e.g., `SMOKE_PREVIEW` without `--allow-smoke-preview`,
      non-`{colab-l4, colab-a100}` tier for production lock, SHA-256 mismatch,
      physics residual `>= 1e-10`, missing/drifted `c128` certification anchors,
      leaked active session, or `> 15.0 CU` spend).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import os
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if os.environ.get("KANE3D_TEST_INSTALLED") != "1" and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from kane3d.discovery.runner.checkpoint import (  # noqa: E402
    MANIFEST_FILENAME,
    sha256_file,
    verify_sha256_manifest,
)
from kane3d.discovery.runner.cu_watchdog import (  # noqa: E402
    LEDGER_FILENAME,
    STAGE1_HARD_CU_CAP,
)
from kane3d.discovery.runner.tier_router import (  # noqa: E402
    PRODUCTION_LOCK_TIERS,
    SMOKE_PROVENANCE_WATERMARK,
)
from kane3d.discovery.schemas import ALLOWED_BARE_PRIMITIVES, BANNED_AST_MACROS  # noqa: E402

REPORT_FILENAME = "neoai_campaign_report.json"
REPORT_SCHEMA_VERSION = "kane3d.neoai.campaign_report.v2"
PHYSICS_RESIDUAL_MAX = 1e-10
RESIDUAL_KEYS: tuple[str, ...] = (
    "unitarity_residual",
    "hermiticity_residual",
    "kirchhoff_current_residual",
    "monomer_limit_residual",
)


def _check_finite_below(val: Any, ceiling: float) -> bool:
    if isinstance(val, bool) or not isinstance(val, (float, int)):
        return False
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(fval) and 0.0 <= fval < ceiling


def verify_campaign_outputs(outputs_dir: Path | str, **options: Any) -> tuple[bool, list[str], dict[str, Any]]:
    """Reject missing and malformed evidence without a misleading success code."""
    try:
        return _verify_campaign_outputs(outputs_dir, **options)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
        return False, [f"Malformed campaign evidence ({type(exc).__name__}): {exc}"], {}


def _verify_campaign_outputs(
    outputs_dir: Path | str,
    *,
    allow_smoke_preview: bool = False,
    max_c128_energy_drift_mev: float = 0.05,
    max_c128_rel_anomaly_drift: float = 1e-3,
    require_stage1_victory: bool = False,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Audit campaign artifacts fail-closed, returning `(passed, errors, summary)`."""
    root = Path(outputs_dir)
    errors: list[str] = []
    summary: dict[str, Any] = {
        "outputs_dir": str(root),
        "mode": "SMOKE_PREVIEW_ALLOWED" if allow_smoke_preview else "PRODUCTION_LOCK",
    }

    if not root.exists():
        return False, [f"Outputs directory does not exist: {root}"], summary

    ok_manifest, manifest_errs, manifest_data = verify_sha256_manifest(
        root,
        required_files=[REPORT_FILENAME, LEDGER_FILENAME],
    )
    if not ok_manifest:
        errors.extend(manifest_errs)

    report_path = root / REPORT_FILENAME
    ledger_path = root / LEDGER_FILENAME
    if not report_path.exists():
        errors.append(f"Missing required campaign report: {report_path}")
        return False, errors, summary
    if not ledger_path.exists():
        errors.append(f"Missing required CU campaign ledger: {ledger_path}")
        return False, errors, summary

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, [*errors, f"Malformed JSON in {REPORT_FILENAME}: {exc}"], summary

    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, [*errors, f"Malformed JSON in {LEDGER_FILENAME}: {exc}"], summary

    if report.get("schema") != REPORT_SCHEMA_VERSION:
        errors.append(f"Unexpected report schema {report.get('schema')!r}; expected {REPORT_SCHEMA_VERSION!r}")

    if not report.get("checkpoint_state", {}).get("complete", False):
        errors.append("Campaign checkpoint_state.complete is not True (incomplete or preempted sweep).")

    tier = str(report.get("tier", ""))
    prov_tier = str(report.get("provenance_tier", SMOKE_PROVENANCE_WATERMARK))
    is_smoke = bool(report.get("is_smoke_tier", True))
    summary["tier"] = tier
    summary["provenance_tier"] = prov_tier

    # Cross-check ledger vs report provenance consistency
    if str(ledger.get("tier", "")) != tier:
        errors.append(f"Tier mismatch between report ({tier!r}) and ledger ({ledger.get('tier')!r}).")
    if str(ledger.get("provenance_tier", "")) != prov_tier:
        errors.append(
            f"Provenance tier mismatch between report ({prov_tier!r}) and ledger ({ledger.get('provenance_tier')!r})."
        )

    if prec := report.get("precision_audit"):
        if prec.get("sweep_dtype") != "complex64" or prec.get("observed_storage") != ["complex64"]:
            errors.append("Expected complex64 sweep storage")
    else:
        errors.append("Missing precision audit")
    if not allow_smoke_preview:
        if report["precision_audit"].get("transport_backend") != "numpy-scipy-cpu":
            errors.append("Production evidence requires the full host comparator")
        for name in ("zone_a0_bulk_control", "lit_audit", "v02_predevice_verification"):
            if not report.get(name):
                errors.append(f"Missing production evidence {name}")
        for zone in report["checkpoint_state"]["zones_completed"]:
            if f"checkpoints/zone_{zone}.ckpt.npz" not in manifest_data["files"]:
                errors.append(f"Missing checkpoint manifest entry for {zone}")
        if not report["checkpoint_state"]["zones_completed"]:
            errors.append("Missing completed zones")

    # 1. Fail-closed Smoke vs Production Provenance Gate
    if not allow_smoke_preview:
        if prov_tier == SMOKE_PROVENANCE_WATERMARK or is_smoke:
            errors.append(
                f"Rejected SMOKE_PREVIEW artifact (tier={tier!r}, provenance_tier={prov_tier!r}); "
                f"production Stage-1 lock requires provenance_tier in {sorted(PRODUCTION_LOCK_TIERS)}."
            )
        elif prov_tier not in PRODUCTION_LOCK_TIERS or tier not in PRODUCTION_LOCK_TIERS:
            errors.append(
                f"Rejected non-lock tier (tier={tier!r}, provenance_tier={prov_tier!r}); "
                f"production Stage-1 lock requires provenance_tier in {sorted(PRODUCTION_LOCK_TIERS)}."
            )

    # 2. Roofline Precision Policy Gate
    prec_audit = report.get("precision_audit", {})
    if prec_audit.get("full_grid_c128_used_on_low_fp64_gpu", False):
        errors.append("Roofline violation: full-grid complex128 was executed on a low-FP64 GPU.")
    if tier in {"local-rtx4060-smoke", "colab-t4", "colab-l4"} and prec_audit.get("allow_full_grid_c128", False):
        errors.append(f"Roofline violation: allow_full_grid_c128 enabled on {tier!r}.")

    # 3. Physics Conservation & Unitarity Gate (< 1e-10 across all evaluated anomalies)
    anomalies = report.get("path_a", {}).get("top_anomalies", [])
    if not isinstance(anomalies, list) or len(anomalies) == 0:
        errors.append("Report contains zero evaluated Path A anomaly records.")
    else:
        max_seen_residual = 0.0
        for idx, rec in enumerate(anomalies):
            for rkey in RESIDUAL_KEYS:
                val = rec.get(rkey)
                if not _check_finite_below(val, PHYSICS_RESIDUAL_MAX):
                    errors.append(
                        f"Physics gate failure on top_anomalies[{idx}].{rkey}={val!r} "
                        f"(must be finite and < {PHYSICS_RESIDUAL_MAX:.1e})."
                    )
                else:
                    max_seen_residual = max(max_seen_residual, float(val))
        summary["max_physics_residual"] = max_seen_residual

    gates = report.get("physics_gates", {})
    if not gates.get("all_passed", False):
        errors.append(f"physics_gates.all_passed is False: {gates}")
    for rkey in ("max_unitarity_residual", "max_hermiticity_residual", "max_kirchhoff_residual", "max_monomer_residual"):
        if not _check_finite_below(gates[rkey], PHYSICS_RESIDUAL_MAX):
            errors.append(f"Aggregate physics gate {rkey}={gates[rkey]!r} >= {PHYSICS_RESIDUAL_MAX:.1e}")

    # 4. complex128 Certification Anchor Parity Gate
    anchors_block = report.get("c128_anchor_certification", {})
    anchor_records = anchors_block.get("anchors", [])
    if not anchor_records:
        errors.append("Missing precision anchors")
    if not allow_smoke_preview or bool(anchor_records):
        if not anchors_block.get("passed", False):
            errors.append("c128_anchor_certification.passed is not True.")
        if not isinstance(anchor_records, list) or len(anchor_records) == 0:
            errors.append("Missing complex128 certification anchors for top discovered anomalies.")
        else:
            expected_min_anchors = min(10, len(anomalies)) if not allow_smoke_preview else 1
            if len(anchor_records) < expected_min_anchors:
                errors.append(
                    f"Insufficient complex128 certification anchors: got {len(anchor_records)}, "
                    f"required >= {expected_min_anchors}."
                )
            if len(anchor_records) > len(anomalies):
                errors.append("More certification anchors than source records")
            raw_fields = [f"raw_{name}_rel_drift" for name in (
                "quantum_g", "classical_g", "quantum_j_dark", "quantum_abs",
                "classical_j_dark", "classical_abs")]
            for idx, anc in enumerate(anchor_records):
                if idx >= len(anomalies):
                    break
                source = anomalies[idx]
                actual = source.get("extra_observables", {}).get("grid_storage_dtype", source.get("precision_policy"))
                if actual != "complex64" or anc.get("sweep_dtype") != "complex64" or anc.get("anchor_dtype") != "complex128":
                    errors.append(f"Anchor {idx} lacks a distinct complex64/complex128 comparison")
                if (anc.get("rank") != idx + 1 or anc.get("material") != source["config"]["material"]
                        or anc.get("card_sha256") != source["config"]["card_sha256"]):
                    errors.append(f"Anchor {idx} does not identify its source")
                if anc.get("passed") is not True:
                    errors.append(f"Anchor {idx} did not pass")
                if not allow_smoke_preview and anc.get("transport_backend") != "numpy-scipy-cpu":
                    errors.append(f"Anchor {idx} has no supported host transport provenance")
                if (anc.get("energy_definition") != "max_sorted_closed_column_eigenvalue_shift"
                        or not 0 <= anc["energy_worst_index"] < anc["energy_levels_compared"]):
                    errors.append(f"Anchor {idx} is missing physical energy evidence")
                limits = {"energy_drift_meV": max_c128_energy_drift_mev,
                          "rel_j_anomaly_drift": max_c128_rel_anomaly_drift,
                          "max_raw_observable_rel_drift": .002, **dict.fromkeys(raw_fields, .002)}
                for key, upper in limits.items():
                    if not _check_finite_below(anc.get(key), math.nextafter(upper, math.inf)):
                        errors.append(f"Anchor {idx} invalid or missing {key} (limit {upper})")
                measured = abs(anc["energy_c64_eV"] - anc["energy_c128_eV"]) * 1000
                score = abs(anc["j_anomaly_c64"] - anc["j_anomaly_c128"]) / max(abs(anc["j_anomaly_c128"]), 1.e-300)
                if (not math.isclose(measured, anc["energy_drift_meV"], rel_tol=1.e-10, abs_tol=1.e-15)
                        or not math.isclose(score, anc["rel_j_anomaly_drift"], rel_tol=1.e-10)
                        or not math.isclose(source["j_anomaly_score"], anc["j_anomaly_c64"])
                        or max(anc[k] for k in raw_fields) != anc["max_raw_observable_rel_drift"]):
                    errors.append(f"Inconsistent anchor drift summary at rank {idx+1}")
                for key in RESIDUAL_KEYS:
                    for item in (anc, anc["sweep_residuals"]):
                        if not _check_finite_below(item.get(key), PHYSICS_RESIDUAL_MAX):
                            errors.append(f"Anchor {idx} missing or invalid {key}")
            for key, per_item in [("max_energy_drift_meV", "energy_drift_meV"),
                                  ("max_rel_j_anomaly_drift", "rel_j_anomaly_drift"),
                                  ("max_raw_observable_rel_drift", "max_raw_observable_rel_drift")]:
                if anchors_block[key] != max(row[per_item] for row in anchor_records):
                    errors.append(f"Inconsistent anchor aggregate {key}")
    summary["n_c128_anchors_verified"] = len(anchor_records) if isinstance(anchor_records, list) else 0

    # 5. CU Watchdog & Zero-Leak Session Ledger Gate
    cu_burned = ledger.get("estimated_cu_burned")
    try:
        cu_val = float(cu_burned)
    except (TypeError, ValueError):
        cu_val = float("inf")
    if not math.isfinite(cu_val) or cu_val < 0.0 or cu_val > STAGE1_HARD_CU_CAP:
        errors.append(f"CU watchdog violation: estimated_cu_burned={cu_burned!r} > {STAGE1_HARD_CU_CAP} CU.")
    if ledger["status"] != "completed" or ledger["c128_anchor_parity_verified"] is not True:
        errors.append("Incomplete campaign or unverified precision ledger")
    if tier.startswith("colab-"):
        # A stopped VM cannot observe that it has stopped. A controller
        # records this receipt only after checking the account externally.
        receipt = json.loads((root/"runtime_release_receipt.json").read_text(encoding="utf8"))
        if (receipt["ledger_sha256"] != sha256_file(ledger_path)
                or not receipt["session"] or receipt["session"] in receipt["sessions_before"]
                or receipt["session"] in receipt["sessions_after"]
                or receipt["released"] is not True
                or not _check_finite_below(receipt["usage_delta_cu"], STAGE1_HARD_CU_CAP + 1.e-12)):
            errors.append("Release receipt did not confirm an isolated, budgeted Colab session")
    elif ledger.get("active_sessions_remaining") != 0:
        errors.append("Unconfirmed runtime shutdown")
    if not ledger["artifact_sha256_digests"].get(REPORT_FILENAME):
        errors.append("Ledger does not identify campaign report")
    for tracked_fn, recorded_sha in sorted(ledger.get("artifact_sha256_digests", {}).items()):
        if tracked_fn == LEDGER_FILENAME:
            continue
        p = root / tracked_fn
        if not p.resolve().is_relative_to(root.resolve()) or not p.is_file():
            errors.append(f"Ledger-referenced artifact missing or outside campaign: {tracked_fn}")
        elif sha256_file(p) != recorded_sha:
            errors.append(f"Ledger SHA-256 mismatch on {tracked_fn}")
    summary["estimated_cu_burned"] = cu_val

    # 6. Anti-Cheat Bare-Primitive MDL Audit (whenever MDL laws are included)
    mdl_laws = report.get("path_a", {}).get("mdl_laws", [])
    for idx, law in enumerate(mdl_laws):
        pcount = int(law.get("primitive_count", 999))
        if pcount > 15:
            errors.append(f"MDL law[{idx}] ({law.get('law_id')}) primitive_count={pcount} > 15 ceiling.")
        if not law.get("macro_free_verified", False):
            errors.append(f"MDL law[{idx}] ({law.get('law_id')}) macro_free_verified is False.")
        expr_lower = str(law.get("expression_str", "")).lower()
        for banned in BANNED_AST_MACROS:
            if banned.lower() in expr_lower:
                errors.append(f"Banned textbook macro {banned!r} detected in MDL law[{idx}] expression.")
        for prim in law.get("ast_primitives_used", []):
            if str(prim) not in ALLOWED_BARE_PRIMITIVES:
                errors.append(f"Non-bare primitive {prim!r} detected in MDL law[{idx}].")

    # 7. v0.2 Zone A0 Bulk Control & Pre-Device Null/Blind-Wafer Verification (when present)
    a0_blk = report.get("zone_a0_bulk_control")
    if isinstance(a0_blk, dict) and a0_blk:
        ohmic_r2 = float(a0_blk.get("ohmic_r2", 0.0))
        j_300 = float(a0_blk.get("j_anomaly_300K", 999.0))
        if not 0.9995 <= ohmic_r2 <= 1.0:
            errors.append(f"Zone A0 clean PbS bulk control Ohmic R^2={ohmic_r2:.6f} < 0.9995.")
        if not (0.0 <= j_300 < 4.0):
            errors.append(f"Zone A0 clean PbS bulk control room-temp J_anomaly(300 K)={j_300:.4f} >= 4.0.")
        if "conductance_ratio_300K" not in a0_blk:
            errors.append("Missing A0 conductance_ratio_300K")
        else:
            cr_300 = float(a0_blk["conductance_ratio_300K"])
            if not (0.70 <= cr_300 <= 1.40):
                errors.append(
                    f"Zone A0 clean PbS 300 K conductance_ratio_300K={cr_300:.4f} outside [0.70, 1.40] parity envelope."
                )

    lit_blk = report.get("lit_audit")
    if isinstance(lit_blk, dict) and bool(lit_blk.get("available", False)):
        if str(lit_blk.get("overall_status", "")).upper() != "PASS":
            camp_v = lit_blk.get("campaign_verdict", {}) or {}
            v_list = camp_v.get("violations", []) if isinstance(camp_v, dict) else []
            errors.append(
                f"@lit-auditor fail-closed VETO triggered: {v_list[:5] if v_list else lit_blk.get('overall_status')}"
            )

    predev = report.get("v02_predevice_verification")
    if isinstance(predev, dict) and predev:
        null_g = predev.get("null_calibration_gate")
        if isinstance(null_g, dict) and not bool(null_g.get("passed_zero_sigma_gate", False)):
            errors.append(f"Path B zero-null calibration failed: {null_g}")
        bw_g = predev.get("blind_5wafer_benchmark")
        if isinstance(bw_g, dict) and not bool(bw_g.get("all_passed", False)):
            errors.append(f"Blind 5-wafer pre-device benchmark failed: accuracy={bw_g.get('accuracy')}")

    if not allow_smoke_preview or require_stage1_victory:
        if not a0_blk or not lit_blk or lit_blk.get("available") is not True:
            errors.append("Missing clean control or prediction audit")
        if (not predev or predev["null_calibration_gate"]["passed_zero_sigma_gate"] is not True
                or predev["blind_5wafer_benchmark"]["all_passed"] is not True):
            errors.append("Missing or failed pre-device controls")

    # 8. Optional Conjunctive Stage-1 Victory Threshold Check
    if require_stage1_victory:
        max_j = float(report.get("path_a", {}).get("max_j_anomaly_score", 0.0))
        if not (math.isfinite(max_j) and max_j > 10.0):
            errors.append(f"Stage-1 Victory Gate failed: max_j_anomaly_score={max_j:.4f} <= 10.0.")
        if not mdl_laws:
            errors.append("Stage-1 Victory Gate failed: zero distilled BarePrimitiveMDLLaw records.")
        from kane3d.discovery.hunter.prediction import prediction_metrics
        for law in mdl_laws:
            stats = law["predictive_audit"]
            diag = prediction_metrics(stats["holdout_observed"], stats["holdout_predicted"])
            split = law["sampling_audit"]
            if (not diag["passed"] or diag["n"] < 2 or split["shared_disorder_streams"]
                    or split["holdout"]["n"] != diag["n"]
                    or set(split["train"]["case_sha256"]) & set(split["holdout"]["case_sha256"])
                    or not math.isclose(diag["r2"], law["ood_holdout_r2_log"])
                    or not math.isclose(diag["median_relative_error"], law["ood_median_rel_err"])):
                errors.append(f"Invalid or failed held-out prediction for {law['zone']}")
        certs = report.get("path_b", {}).get("certificates", [])
        if not any(bool(c.get("passed_3sigma_gate", False)) and float(c.get("sep_over_sigma", 0.0)) > 3.0 for c in certs):
            errors.append("Stage-1 Victory Gate failed: no MinimaxProtocolCertificate passed > 3*sigma_meas.")

    summary["manifest_tracked_files"] = len(manifest_data.get("files", {}))
    return len(errors) == 0, errors, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed provenance, SHA-256, <1e-10 physics gate, and c128 anchor verifier."
    )
    parser.add_argument(
        "--outputs-dir",
        required=True,
        help="Directory containing neoai_campaign_report.json, colab_campaign_ledger.json, and neoai_manifest_sha256.json.",
    )
    parser.add_argument(
        "--allow-smoke-preview",
        action="store_true",
        default=False,
        help="Explicitly allow SMOKE_PREVIEW tiers (local dry-run/CI only; NEVER use for production Stage-1 lock).",
    )
    parser.add_argument(
        "--max-c128-drift-mev",
        type=float,
        default=0.05,
        help="Maximum allowed c64 vs c128 anchor drift in meV (default: 0.05 meV).",
    )
    parser.add_argument(
        "--require-stage1-victory",
        action="store_true",
        default=False,
        help="Also enforce J_anomaly > 10x, <=15-primitive MDL law, and >3-sigma minimax certificate.",
    )
    parser.add_argument("--json", action="store_true", default=False, help="Emit structured JSON audit summary.")
    args = parser.parse_args(argv)

    ok, errors, summary = verify_campaign_outputs(
        args.outputs_dir,
        allow_smoke_preview=args.allow_smoke_preview,
        max_c128_energy_drift_mev=args.max_c128_drift_mev,
        require_stage1_victory=args.require_stage1_victory,
    )
    payload = {"passed": ok, "errors": errors, "summary": summary}
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        if not ok:
            for err in errors:
                print(f"[FAIL-CLOSED] {err}", file=sys.stderr)
            print(
                f"[REJECTED] {len(errors)} provenance/gate error(s) in {args.outputs_dir} (exit code 2).",
                file=sys.stderr,
            )
        else:
            print(
                f"[PASS] Verified {MANIFEST_FILENAME}, <1e-10 physics gates, c128 anchors, "
                f"and <=15.0 CU zero-leak ledger ({summary['mode']}: tier={summary['tier']}, "
                f"provenance={summary['provenance_tier']})."
            )
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
