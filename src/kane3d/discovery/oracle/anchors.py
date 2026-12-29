"""Precision checks on actual column spectra and the original, unfloored outputs."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.linalg import eig_banded

from .precision_gates import resolve_oracle_precision_policy
from ..schemas import ColumnDisorderConfig


def closed_spectrum_eV(realization: Mapping[str, Any]) -> np.ndarray:
    """All eigenvalues of the finite isolated Hamiltonian, no contact or probes.

    The lower two block diagonals are packed for LAPACK in double precision.
    Comparing two storage precisions with the *same* eigensolver isolates
    rounding of the stored Hamiltonian from solver arithmetic.
    """
    h = realization["h_slices"]
    v = realization["v_backward"]
    d = h[0].shape[0]
    n = d * len(h)
    ab = np.zeros((min(2 * d, n), n), dtype=np.complex128)
    i, j = np.tril_indices(d)
    a, b = np.indices((d, d))
    for z, block in enumerate(h):
        ab[i - j, z*d + j] = block[i, j]
        if z < len(v):
            ab[d + a - b, z*d + b] = v[z]
    return eig_banded(ab, lower=True, eigvals_only=True, overwrite_a_band=True)


def storage_spectrum_drift(config: ColumnDisorderConfig, **parameters: Any) -> dict[str, Any]:
    """Maximum paired shift in *meV*, sorted over every closed-column level."""
    from .comparator import _assemble_matched_column_realization
    energies = []
    for dtype in ("complex64", "complex128"):
        policy = resolve_oracle_precision_policy("cpu-ci", requested_grid_dtype=dtype)
        r = _assemble_matched_column_realization(config, policy, **parameters)
        if any(str(m.dtype) != dtype for m in (*r["h_slices"], *r["v_forward"])):
            raise ValueError(f"Unexpected storage for {dtype} anchor")
        energies.append(closed_spectrum_eV(r))
    diff = np.abs(energies[0] - energies[1])
    peak = int(np.argmax(diff))
    return {
        "energy_definition": "max_sorted_closed_column_eigenvalue_shift",
        "energy_levels_compared": len(diff), "energy_worst_index": peak,
        "energy_c64_eV": float(energies[0][peak]), "energy_c128_eV": float(energies[1][peak]),
        "energy_drift_meV": float(diff[peak] * 1.e3),
    }


def compare_anchor_records(
    sweep: Mapping[str, Any], anchor: Mapping[str, Any], *, parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare like configurations, checking the precision of both operands."""
    if sweep["config"] != anchor["config"]:
        raise ValueError("Mismatched precision anchor configurations")
    cfg = ColumnDisorderConfig(**sweep["config"])
    for row, dtype in [(sweep, "complex64"), (anchor, "complex128")]:
        actual = row.get("extra_observables", {}).get("grid_storage_dtype", row["precision_policy"])
        if actual != dtype:
            raise ValueError(f"Expected {dtype} grid storage, got {actual!r}")
    residuals = ("unitarity_residual", "hermiticity_residual", "kirchhoff_current_residual",
                 "monomer_limit_residual")
    contexts = [r.get("extra_observables", {}) for r in (sweep, anchor)]
    fields = [r.get("orbital_field") for r in contexts]
    if fields[0] != fields[1] or (cfg.magnetic_field_T and not fields[0]):
        raise ValueError("Missing or mismatched orbital field convention")
    settings = dict(parameters or {})
    if fields[0] is not None:
        if settings.setdefault("orbital_field", fields[0]) != fields[0]:
            raise ValueError("Anchor parameters change the field convention")
    if contexts[0].get("valley_controls") != contexts[1].get("valley_controls"):
        raise ValueError("Mismatched valley controls")
    if contexts[0].get("valley_controls") is not None:
        from .valleys import ValleyControls
        ctrl = ValleyControls(**contexts[0]["valley_controls"])
        if settings.setdefault("valley_controls", ctrl) != ctrl:
            raise ValueError("Anchor parameters change the valley controls")
    vectors = [r.get("disorder_vector_sha256") for r in contexts]
    if vectors[0] != vectors[1]:
        raise ValueError("Mismatched disorder vectors")
    if vectors[0]:
        from .comparator import array_digest
        z = np.asarray(settings.get("z_disorder_vector", ()), dtype=np.float64).ravel()
        if array_digest(z) != vectors[0]:
            raise ValueError("Supply the original disorder to certify its spectrum")
    elif settings.get("z_disorder_vector") is not None:
        raise ValueError("Unexpected explicit disorder for seed-generated anchors")
    gaps = [tuple(r.get("broken_slice_gaps") or ()) for r in contexts]
    if gaps[0] != gaps[1] or tuple(settings.setdefault("broken_slice_gaps", gaps[0]) or ()) != gaps[0]:
        raise ValueError("Mismatched broken slice gaps")
    output = storage_spectrum_drift(cfg, **settings)
    output["orbital_field"] = fields[0]
    quantities = {
        "quantum_g": "quantum_conductance_G0", "classical_g": "classical_conductance_G0",
        "quantum_j_dark": "quantum_j_dark_A_cm2", "quantum_abs": "quantum_absorption_int",
        "classical_j_dark": "classical_j_dark_A_cm2", "classical_abs": "classical_absorption_int",
    }
    def number(row: Mapping[str, Any], key: str) -> float:
        val = float(row[key])
        if not np.isfinite(val):
            raise ValueError(f"Non-finite anchor field {key}")
        return val
    def relative(key: str) -> float:
        x, y = number(sweep, key), number(anchor, key)
        # Only avoid division at machine zero. Never scale by a reporting floor.
        return abs(x - y) / max(abs(y), 1.e-300)

    output.update({f"raw_{name}_rel_drift": relative(key) for name, key in quantities.items()})
    output.update({
        "sweep_dtype": "complex64", "anchor_dtype": "complex128",
        "transport_backend": anchor.get("extra_observables", {}).get("transport_backend", "custom"),
        "max_raw_observable_rel_drift": max(relative(key) for key in quantities.values()),
        "j_anomaly_c64": number(sweep, "j_anomaly_score"),
        "j_anomaly_c128": number(anchor, "j_anomaly_score"),
        "rel_j_anomaly_drift": relative("j_anomaly_score"),
        "sweep_residuals": {key: number(sweep, key) for key in residuals},
        **{key: number(anchor, key) for key in residuals},
    })
    output["current_probe_models"] = [r.get("current_probe_model") for r in contexts]
    output["voltage_probe_fallbacks"] = [r.get("voltage_probe_fallback") for r in contexts]
    output["probe_models_match"] = (
        output["current_probe_models"][0] == output["current_probe_models"][1]
        and contexts[0].get("conductance_definition") == contexts[1].get("conductance_definition")
    )
    output["passed"] = bool(
        output["probe_models_match"] and not any(output["voltage_probe_fallbacks"])
        and
        output["energy_drift_meV"] <= 0.05
        and output["max_raw_observable_rel_drift"] <= 2.e-3
        and output["rel_j_anomaly_drift"] <= 1.e-3
        and all(0 <= number(row, key) < 1.e-10 for row in (sweep, anchor) for key in residuals)
    )
    return output
