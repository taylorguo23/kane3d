"""Reproducible, SHA-256-verified run bundles and Loop-2 audit verification.

Each bundle directory contains:
- ``arrays.npz``: compressed NumPy archive of eigenvalues, eigenvectors, fields,
  band characters, optical spectra, and topological invariants.
- ``manifest.json``: canonical JSON manifest containing the full
  ``SimulationSpec`` snapshot, DOI material provenance & ellipticity audit,
  execution timing, scalar results, Loop-2 gate report, and SHA-256 checksums
  covering both ``arrays.npz`` and the manifest payload itself.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
from typing import Any, Dict, List, Optional, Union

import numpy as np
import scipy

import kane3d
from kane3d.materials.database import check_ellipticity, get_material_pair, list_presets
from kane3d.schema.spec import SimulationSpec

BUNDLE_SCHEMA_VERSION = "kane3d.bundle.v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_canonical_json(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy/Path/complex values into JSON-safe Python types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else str(val)
    if isinstance(obj, (complex, np.complexfloating)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_jsonable(obj.to_dict())
    return str(obj)


def _extract_material_provenance(spec_dict: Dict[str, Any]) -> Dict[str, Any]:
    preset = spec_dict.get("material_preset")
    ordering = spec_dict.get("solver", {}).get("ordering", "burt_foreman")
    if isinstance(preset, str) and preset in list_presets():
        core, wall = get_material_pair(preset)
        core_ell = check_ellipticity(core, ordering=ordering)
        wall_ell = check_ellipticity(wall, ordering=ordering)
        return {
            "preset": preset,
            "ordering": ordering,
            "core": {
                "name": core.name,
                "source": core.source,
                "doi": core.doi,
                "temperature_K": core.temperature_K,
                "is_elliptic": core_ell.is_elliptic,
                "min_principal_symbol_eig": core_ell.min_principal_symbol_eig,
                "warnings": list(core_ell.warnings),
            },
            "wall": {
                "name": wall.name,
                "source": wall.source,
                "doi": wall.doi,
                "temperature_K": wall.temperature_K,
                "is_elliptic": wall_ell.is_elliptic,
                "min_principal_symbol_eig": wall_ell.min_principal_symbol_eig,
                "warnings": list(wall_ell.warnings),
            },
        }
    return {"preset": preset or "custom", "ordering": ordering, "core": None, "wall": None}


def _synthesize_gate_report(
    spec_dict: Dict[str, Any],
    result_dict: Dict[str, Any],
    gate_report: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build or normalize the Loop-2 gate report dictionary."""
    solver_cfg = spec_dict.get("solver", {})
    spurious_limit = float(solver_cfg.get("max_spurious_weight_gate", 0.02))
    base_res = 1e-5 if solver_cfg.get("precision") == "c64_ritz128" else 1e-6
    residual_limit = float(max(base_res, 100.0 * float(solver_cfg.get("tol", 1e-8))))
    kramers_limit = 1e-5

    report: Dict[str, Any] = dict(_to_jsonable(gate_report)) if gate_report is not None else {}

    # Fill missing Loop-2 metrics from result_dict when available
    for key in (
        "max_residual",
        "max_kramers_splitting_eV",
        "max_spurious_weight",
        "max_outer_weight",
        "max_fd_cutoff_weight",
        "hermiticity_error",
    ):
        if key not in report and key in result_dict and result_dict[key] is not None:
            report[key] = float(result_dict[key])

    if "max_spurious_weight" not in report:
        candidates = [
            float(report[k])
            for k in ("max_outer_weight", "max_fd_cutoff_weight")
            if k in report and report[k] is not None
        ]
        if candidates:
            report["max_spurious_weight"] = max(candidates)

    report.setdefault("thresholds", {})
    report["thresholds"].setdefault("max_residual", residual_limit)
    report["thresholds"].setdefault("max_kramers_splitting_eV", kramers_limit)
    report["thresholds"].setdefault("max_spurious_weight", spurious_limit)

    if "passed" not in report:
        ok = True
        if report.get("max_residual") is not None:
            ok = ok and (float(report["max_residual"]) <= float(report["thresholds"]["max_residual"]))
        if report.get("max_kramers_splitting_eV") is not None:
            ok = ok and (
                float(report["max_kramers_splitting_eV"])
                <= float(report["thresholds"]["max_kramers_splitting_eV"])
            )
        if report.get("max_spurious_weight") is not None:
            ok = ok and (
                float(report["max_spurious_weight"])
                < float(report["thresholds"]["max_spurious_weight"])
            )
        report["passed"] = bool(ok)

    return report


def save_run_bundle(
    output_dir: Union[str, Path],
    spec: Union[SimulationSpec, Dict[str, Any]],
    result_dict: Dict[str, Any],
    arrays_dict: Optional[Dict[str, Any]] = None,
    gate_report: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a reproducible, SHA-256-checksummed run bundle to ``output_dir``.

    Writes:
    - ``<output_dir>/arrays.npz``
    - ``<output_dir>/manifest.json``

    Parameters
    ----------
    output_dir : str or Path
        Destination directory (created automatically if needed).
    spec : SimulationSpec or dict
        Declarative simulation specification snapshot.
    result_dict : dict
        Scalar/structured simulation summary (timing, gaps, invariants, etc.).
        Any ``np.ndarray`` entries not already present in ``arrays_dict`` are
        stored cleanly in ``arrays.npz`` to keep ``manifest.json`` compact.
    arrays_dict : dict[str, np.ndarray], optional
        Explicit mapping of array names to NumPy arrays written to ``arrays.npz``.
    gate_report : dict, optional
        Loop-2 verification metrics and pass/fail flags.

    Returns
    -------
    Path
        Path to the saved bundle directory.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    spec_dict = spec.to_dict() if isinstance(spec, SimulationSpec) else dict(_to_jsonable(spec))

    # Separate any ndarray entries inside result_dict into arrays.npz
    npz_payload: Dict[str, np.ndarray] = {}
    if arrays_dict is not None:
        for k, v in arrays_dict.items():
            npz_payload[str(k)] = np.asarray(v)

    clean_result: Dict[str, Any] = {}
    for k, v in result_dict.items():
        if isinstance(v, np.ndarray):
            if str(k) not in npz_payload:
                npz_payload[str(k)] = v
            clean_result[str(k)] = {
                "__array_ref__": str(k),
                "shape": list(v.shape),
                "dtype": str(v.dtype),
            }
        else:
            clean_result[str(k)] = _to_jsonable(v)

    arrays_path = out_path / "arrays.npz"
    np.savez_compressed(arrays_path, **npz_payload)
    arrays_sha256 = _sha256_file(arrays_path)

    timing: Dict[str, Any] = {}
    if "timing" in clean_result and isinstance(clean_result["timing"], dict):
        timing = dict(clean_result["timing"])
    for tkey in ("elapsed_s", "wall_time_s", "assembly_s", "solve_s"):
        if tkey in clean_result and tkey not in timing:
            timing[tkey] = clean_result[tkey]

    normalized_gate = _synthesize_gate_report(spec_dict, result_dict, gate_report)

    manifest_body: Dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "software": {
            "kane3d": getattr(kane3d, "__version__", "1.0.0"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "spec": _to_jsonable(spec_dict),
        "material_provenance": _extract_material_provenance(spec_dict),
        "timing": _to_jsonable(timing),
        "result": clean_result,
        "arrays_index": {
            k: {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            for k, arr in sorted(npz_payload.items())
        },
        "gate_report": _to_jsonable(normalized_gate),
        "checksums": {
            "arrays.npz": arrays_sha256,
        },
    }

    manifest_content_sha256 = _sha256_canonical_json(manifest_body)
    manifest = dict(manifest_body)
    manifest["checksums"] = {
        "arrays.npz": arrays_sha256,
        "manifest_content_sha256": manifest_content_sha256,
    }

    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_run_bundle(bundle_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load a run bundle's manifest, spec, results, arrays, and gate report."""
    bdir = Path(bundle_dir)
    manifest_path = bdir / "manifest.json"
    arrays_path = bdir / "arrays.npz"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Bundle manifest not found: {manifest_path}")
    if not arrays_path.is_file():
        raise FileNotFoundError(f"Bundle arrays archive not found: {arrays_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(arrays_path, allow_pickle=False) as npz:
        arrays = {key: npz[key] for key in npz.files}

    spec_raw = manifest.get("spec", {})
    try:
        spec_obj: Any = SimulationSpec.from_dict(spec_raw)
    except Exception:
        spec_obj = spec_raw

    return {
        "bundle_dir": str(bdir),
        "manifest": manifest,
        "spec": spec_obj,
        "result": manifest.get("result", {}),
        "arrays": arrays,
        "gate_report": manifest.get("gate_report", {}),
    }


def audit_run_bundle(
    bundle_dir: Union[str, Path],
    *,
    max_residual_gate: Optional[float] = None,
    max_kramers_gate_eV: float = 1e-5,
    max_spurious_gate: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify SHA-256 integrity and Loop-2 numerical quality gates for a run bundle.

    Checks:
    1. File presence (``manifest.json`` and ``arrays.npz``).
    2. SHA-256 digest of ``arrays.npz`` against ``manifest["checksums"]["arrays.npz"]``.
    3. SHA-256 digest of canonical manifest content against
       ``manifest["checksums"]["manifest_content_sha256"]``.
    4. Loop-2 solver residual gate (``<= max_residual_gate``).
    5. Loop-2 Kramers degeneracy splitting gate (``<= max_kramers_gate_eV``).
    6. Loop-2 hard high-k spurious-weight gate (``< 0.02`` by default).

    Returns
    -------
    dict[str, Any]
        Structured audit summary with boolean ``"passed"``, ``"integrity_ok"``,
        ``"arrays_sha256_ok"``, ``"manifest_sha256_ok"``, ``"loop2_gates_ok"``,
        detailed ``"checks"``, and list of ``"failures"``.
    """
    bdir = Path(bundle_dir)
    manifest_path = bdir / "manifest.json"
    arrays_path = bdir / "arrays.npz"

    failures: List[str] = []
    checks: Dict[str, Any] = {}

    if not manifest_path.is_file():
        failures.append(f"Missing manifest.json at {manifest_path}")
    if not arrays_path.is_file():
        failures.append(f"Missing arrays.npz at {arrays_path}")
    if failures:
        return {
            "bundle_dir": str(bdir),
            "passed": False,
            "integrity_ok": False,
            "arrays_sha256_ok": False,
            "manifest_sha256_ok": False,
            "loop2_gates_ok": False,
            "checks": checks,
            "failures": failures,
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checksums = manifest.get("checksums", {})

    # 1. Verify arrays.npz SHA-256
    expected_arrays_sha = checksums.get("arrays.npz")
    actual_arrays_sha = _sha256_file(arrays_path)
    arrays_sha_ok = bool(expected_arrays_sha) and (actual_arrays_sha == expected_arrays_sha)
    checks["arrays_sha256"] = {
        "passed": arrays_sha_ok,
        "expected": expected_arrays_sha,
        "actual": actual_arrays_sha,
    }
    if not arrays_sha_ok:
        failures.append(
            f"arrays.npz SHA-256 mismatch: expected {expected_arrays_sha}, got {actual_arrays_sha}"
        )

    # 2. Verify manifest payload SHA-256
    expected_manifest_sha = checksums.get("manifest_content_sha256")
    manifest_without_self = dict(manifest)
    manifest_without_self["checksums"] = {
        k: v for k, v in checksums.items() if k != "manifest_content_sha256"
    }
    actual_manifest_sha = _sha256_canonical_json(manifest_without_self)
    manifest_sha_ok = bool(expected_manifest_sha) and (
        actual_manifest_sha == expected_manifest_sha
    )
    checks["manifest_sha256"] = {
        "passed": manifest_sha_ok,
        "expected": expected_manifest_sha,
        "actual": actual_manifest_sha,
    }
    if not manifest_sha_ok:
        failures.append(
            f"manifest.json content SHA-256 mismatch: expected {expected_manifest_sha}, "
            f"got {actual_manifest_sha}"
        )

    integrity_ok = arrays_sha_ok and manifest_sha_ok

    # 3. Verify Loop-2 gates
    spec_solver = manifest.get("spec", {}).get("solver", {})
    gate_report = manifest.get("gate_report", {})
    result = manifest.get("result", {})
    thresholds = gate_report.get("thresholds", {})

    base_res = 1e-5 if spec_solver.get("precision") == "c64_ritz128" else 1e-6
    res_limit = (
        float(max_residual_gate)
        if max_residual_gate is not None
        else float(thresholds.get("max_residual", max(base_res, 100.0 * float(spec_solver.get("tol", 1e-8)))))
    )
    spurious_limit = (
        float(max_spurious_gate)
        if max_spurious_gate is not None
        else float(spec_solver.get("max_spurious_weight_gate", thresholds.get("max_spurious_weight", 0.02)))
    )

    loop2_ok = True

    # 3a. Residual gate
    res_val = gate_report.get("max_residual", result.get("max_residual"))
    if res_val is not None:
        res_f = float(res_val)
        res_pass = math.isfinite(res_f) and (res_f <= res_limit)
        checks["residual"] = {"passed": res_pass, "value": res_f, "limit": res_limit}
        if not res_pass:
            loop2_ok = False
            failures.append(f"Loop-2 residual gate failed: {res_f:.3e} > {res_limit:.3e}")
    else:
        checks["residual"] = {"passed": True, "value": None, "limit": res_limit, "status": "not_reported"}

    # 3b. Kramers splitting gate
    kramers_val = gate_report.get(
        "max_kramers_splitting_eV", result.get("max_kramers_splitting_eV")
    )
    if kramers_val is not None:
        kr_f = float(kramers_val)
        kr_pass = math.isfinite(kr_f) and (kr_f <= float(max_kramers_gate_eV))
        checks["kramers"] = {
            "passed": kr_pass,
            "value_eV": kr_f,
            "limit_eV": float(max_kramers_gate_eV),
        }
        if not kr_pass:
            loop2_ok = False
            failures.append(
                f"Loop-2 Kramers splitting gate failed: {kr_f:.3e} eV > {max_kramers_gate_eV:.3e} eV"
            )
    else:
        checks["kramers"] = {
            "passed": True,
            "value_eV": None,
            "limit_eV": float(max_kramers_gate_eV),
            "status": "not_reported",
        }

    # 3c. Spurious high-k weight gate (<2% hard threshold)
    spurious_candidates = []
    for key in ("max_spurious_weight", "max_outer_weight", "max_fd_cutoff_weight"):
        val = gate_report.get(key, result.get(key))
        if val is not None:
            spurious_candidates.append(float(val))
    if spurious_candidates:
        sp_val = max(spurious_candidates)
        sp_pass = math.isfinite(sp_val) and (sp_val < spurious_limit)
        checks["spurious_weight"] = {
            "passed": sp_pass,
            "value": sp_val,
            "limit": spurious_limit,
        }
        if not sp_pass:
            loop2_ok = False
            failures.append(
                f"Loop-2 high-k spurious weight gate failed: {100.0 * sp_val:.3f}% >= {100.0 * spurious_limit:.2f}%"
            )
    else:
        checks["spurious_weight"] = {
            "passed": True,
            "value": None,
            "limit": spurious_limit,
            "status": "not_reported",
        }

    # 3d. Respect explicit failure flag recorded in gate_report
    if gate_report.get("passed") is False:
        loop2_ok = False
        failures.append("Recorded gate_report['passed'] is False.")

    return {
        "bundle_dir": str(bdir),
        "passed": bool(integrity_ok and loop2_ok),
        "integrity_ok": bool(integrity_ok),
        "arrays_sha256_ok": bool(arrays_sha_ok),
        "manifest_sha256_ok": bool(manifest_sha_ok),
        "loop2_gates_ok": bool(loop2_ok),
        "checks": checks,
        "failures": failures,
    }
