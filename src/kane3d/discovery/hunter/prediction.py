"""Predictive diagnostics are distinct from structural and physical checks."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

import numpy as np


def stream_identity(result: Any) -> tuple[Any, ...]:
    """Group a common disorder stream, including both parities.

    The optional explicit vector takes precedence over configuration seeds.
    Otherwise use the same fields as deterministic_realization_rng.
    """
    r = result.config
    vector_hash = (result.extra_observables or {}).get("disorder_vector_sha256")
    if vector_hash:
        return ("vector", str(vector_hash))
    from ..oracle import canonicalize_oracle_material
    return (canonicalize_oracle_material(r.material), r.nx, r.ny, r.lz, r.seed, r.card_sha256)


def row_key(result: Any) -> str:
    encoded = json.dumps(
        {"config": result.config.to_dict(), "stream": stream_identity(result)},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def population_summary(items: Sequence[Any]) -> dict[str, Any]:
    return {
        "n": len(items),
        "streams": len({stream_identity(r) for r in items}),
        "materials": sorted({r.config.material for r in items}),
        "temperatures_K": sorted({float(r.config.temperature_K) for r in items}),
        "lengths": sorted({int(r.config.lz) for r in items}),
        "source": sorted({(r.extra_observables or {}).get("sampling_phase", "direct")
                          for r in items}),
        "case_sha256": [row_key(r) for r in items],
    }


def prediction_metrics(observed: Any, predicted: Any, *, use_log: bool = True) -> dict[str, Any]:
    """Unweighted predictive R², relative error and the Stage 1 joint test.

    A constant or single observation gives no R². Undefined quantities are
    represented as JSON null. Nonpositive log-domain values never pass.
    """
    x, y = (np.asarray(v, dtype=float) for v in (observed, predicted))
    if x.ndim != 1 or not x.size or x.shape != y.shape:
        raise ValueError("Need nonempty, equal-length vectors")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("All targets and predictions must be finite")
    score, med, reason = None, None, None
    if np.all(x != 0):
        med = float(np.median(np.abs((y - x) / x)))
    if use_log and (np.any(x <= 0) or np.any(y <= 0)):
        reason = "outside_log_domain"
    else:
        a, b = (np.log(x), np.log(y)) if use_log else (x, y)
        if np.ptp(a) == 0.0:
            reason = "constant_target"
        else:
            score = float(1 - np.sum((a - b)**2) / np.sum((a - a.mean())**2))
    if (score is not None and not np.isfinite(score)) or (med is not None and not np.isfinite(med)):
        raise ArithmeticError("Predictive diagnostic overflow")
    return {
        "n": len(x), "scale": "log" if use_log else "linear", "r2": score,
        "median_relative_error": med, "undefined_reason": reason,
        "passed": score is not None and med is not None and score >= .50 and med <= .50,
    }
