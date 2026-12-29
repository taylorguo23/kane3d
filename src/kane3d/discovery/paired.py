"""Reproducible parity comparison of matched, intact rock-salt columns.

This API explicitly integrates elastic dephasing probes. It also returns the
historical screening result, so a change of observable is never implicit.
A single pair cannot validate the predictive accuracy of an expression.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from kane3d import __version__
from .dynamics import evaluate_champion_mdl_law, get_canonical_discovery_configs
from .oracle import comparator as c
from .oracle.coherent import audit_coherent
from .oracle.thermal import ThermalResult, ThermalSettings, integrate_reciprocal
from .oracle.valleys import DEFAULT_VALLEY_CONTROLS, ValleyControls
from .schemas import ColumnDisorderConfig

PANEL_RULES = (
    ThermalSettings(near_panel_kT=.143, far_panel_kT=2.7, rtol=5.e-5, max_evaluations=96000),
    ThermalSettings(near_panel_kT=.095, far_panel_kT=1.7, rtol=1.e-5, max_evaluations=180000),
    ThermalSettings(near_panel_kT=.051, far_panel_kT=1.3, rtol=2.e-6, max_evaluations=300000),
)
GRID_RTOL = .001
GRID_ATOL_G0 = 1.e-22
G_FLOOR = c.PHYSICAL_G_FLOOR_G0


@dataclass(frozen=True)
class ColumnAudit:
    """One full-model calculation plus a machine-readable numerical audit."""

    summary: dict[str, Any]
    spectrum: ThermalResult
    disorder: np.ndarray

    def save_spectrum(self, path: Path | str) -> str:
        """Save raw integration nodes, weights, transmissions and contributions."""
        q = self.spectrum
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f:
            np.savez_compressed(f, energy_eV=q.energy_eV, weights_eV=q.weights_eV,
                                transmission=q.transmission, direct=q.direct,
                                contributions_G0=q.contributions_G0, disorder=self.disorder)
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def save_probe_paths(self, path: Path | str) -> dict[str, Any]:
        """Rebuild the transmission on these nodes and save the path weights.

        A conditional fraction is undefined for a zero total. A failed column
        audit remains a failure even if the path sum matches its spectrum.
        """
        from .oracle.probe_paths import column_probe_paths, FAMILIES, PATH_CLASSES
        from .oracle.reciprocal import ReciprocalColumn

        cfg = ColumnDisorderConfig(**self.summary["config"])
        controls = ValleyControls(**self.summary["controls"])
        if array_digest(self.disorder) != self.summary["disorder_vector_sha256"]:
            raise ValueError("Disorder differs from the original audit")
        q = self.spectrum
        with c._threadpool_limits(limits=1):
            real = c._assemble_matched_column_realization(
                cfg, c.resolve_oracle_precision_policy("cpu-ci"),
                z_disorder_vector=self.disorder, valley_controls=controls)
            if array_digest(real["h_slices"], real["v_forward"]) != self.summary["hamiltonian_sha256"]:
                raise ValueError("Unable to recover the audited Hamiltonian")
            parts = column_probe_paths(ReciprocalColumn(cfg, real), q.energy_eV)
        if (not np.allclose(parts.transmission, q.transmission, rtol=1.e-8, atol=1.e-20)
                or not np.allclose(parts.weights[:, 0], q.direct, rtol=1.e-10, atol=1.e-24)):
            raise ArithmeticError("Reservoir paths disagree with the raw spectrum")
        kt = cfg.temperature_K*c.KB_EV_PER_K
        ef, v = cfg.fermi_energy_eV, cfg.bias_V
        df = c._fermi_derivative_weight(q.energy_eV, ef, kt)
        window = (df if abs(v) < 1.e-12*kt else
                  c._fermi_window_diff(q.energy_eV, ef+.5*v, ef-.5*v, kt)/v)

        def split(kernel, reference):
            scale = q.weights_eV * kernel * real["channel_spin_weight"]
            terms = scale @ parts.weights
            visits = scale @ parts.visits
            total = float(terms.sum())
            if not math.isclose(total, reference, rel_tol=1.e-9, abs_tol=1.e-22):
                raise ArithmeticError("Integrated path sum disagrees with the column")
            return dict(total_G0=total, parts_G0=terms.tolist(),
                        fractions=(terms/total).tolist() if total else None,
                        mean_visits=(visits/total).tolist() if total else None)

        data = dict(classes=list(PATH_CLASSES), families=list(FAMILIES),
                    thermal=split(df, q.conductance_G0), secant=split(window, q.secant_G0),
                    column_accepted=self.summary["accepted"], max_balance=parts.balance,
                    max_sum_error=parts.sum_rule, max_reversal_error=parts.reversal,
                    max_reciprocity_error=parts.reciprocity,
                    scattering_retries=[asdict(x) for x in parts.scattering_retries],
                    positive_solves=parts.positive_solves, excluded_islands=parts.excluded_islands)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f:
            np.savez_compressed(f, energy_eV=q.energy_eV, weights=parts.weights, visits=parts.visits)
        data.update(archive=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        return data


array_digest = c.array_digest


def standard_disorder(config: ColumnDisorderConfig) -> np.ndarray:
    """A stored normal vector, independent of material-card or parity labels."""
    dim = c.disorder_vector_dimension(config.nx, config.ny, config.lz)
    return np.random.Generator(np.random.PCG64(config.seed)).standard_normal(dim)


def discovery_disorder(config: ColumnDisorderConfig) -> np.ndarray:
    """Reproduce the structural random stream of an intact discovery column.

    Keep the exact normal draws. Encode the interleaved uniforms as normal
    quantiles so the stored vector works with the usual audit and path tools.
    Uniform draws only enter masks for these presets. Limit this conversion
    to intact, trap-free columns and check the resulting Hamiltonian separately.
    """
    from scipy.special import ndtri

    if (config.material not in ("PbSe", "PbS") or config.p_intact != 1.
            or config.throat_trap_fraction or config.unpassivated_surface_fraction):
        raise ValueError("Discovery stream requires an intact, trap-free PbSe or PbS column")
    rng = c.deterministic_realization_rng(config)
    n = config.nx * config.ny * config.lz
    vertical = config.nx * config.ny * (config.lz - 1)

    def uniforms(size):
        u = rng.random(size)
        # Map an exact zero to a finite quantile. The 0 or 1 mask
        # thresholds here cannot change classification under the conversion.
        return ndtri(np.maximum(u, np.finfo(float).tiny))

    return np.concatenate((
        rng.standard_normal(n), rng.standard_normal(4*n), rng.standard_normal(3*n),
        uniforms(n), uniforms(n), uniforms(2*n), rng.standard_normal(2*n),
        uniforms(vertical), rng.standard_normal(vertical),
    ))


def _check_discovery_sample(cfg, controls, summary):
    with c._threadpool_limits(limits=1):
        real = c._assemble_matched_column_realization(
            cfg, c.resolve_oracle_precision_policy("cpu-ci"), valley_controls=controls)
    if (summary["hamiltonian_sha256"] != array_digest(real["h_slices"], real["v_forward"])
            or summary["gamma_lead_eV"] != real["gamma_lead_eV"]):
        raise ArithmeticError("Paired column does not reproduce the native discovery sample")


def _summary(q: ThermalResult, settings: ThermalSettings) -> dict[str, Any]:
    return {
        "settings": asdict(settings), "G_Q_G0": q.conductance_G0,
        "secant_G0": q.secant_G0, "indicator_G0": q.indicator_G0,
        "tail_bound_G0": q.tail_bound_G0, "converged": q.converged,
        "evaluations": q.evaluations, "refinements": q.refinements,
        "positive_eliminations": q.positive_eliminations,
        "scattering_retries": [asdict(x) for x in q.scattering_retries],
        "excluded_island_rows": q.excluded_island_rows,
        "nodes": q.energy_eV.size, "unitarity": q.unitarity,
        "probe_balance": q.probe_balance, "occupation_violation": q.occupation_violation,
        "intraslice_reciprocity": q.reciprocity,
    }


def _agreement(first: dict[str, Any], second: dict[str, Any]) -> tuple[bool, float]:
    diffs = []
    valid = first["converged"] and second["converged"]
    for key in ("G_Q_G0", "secant_G0"):
        diff = abs(first[key] - second[key])
        valid &= diff <= GRID_ATOL_G0 + GRID_RTOL * abs(second[key])
        diffs.append(diff / max(abs(second[key]), GRID_ATOL_G0))
    return bool(valid), max(diffs)


def _point_check(cfg, real, q):
    # Compare both prominent thermal peaks and equally ranked grid points.
    indices = np.unique(np.r_[np.argsort(-q.contributions_G0[:, 0], kind="stable")[:24],
                              np.linspace(0, len(q.energy_eV)-1, 24, dtype=int)])
    reference = c._solve_oracle_q_cbr_transport(cfg, real, q.energy_eV[indices])
    baseline = reference["transmission_curve"]
    diff = np.abs(q.transmission[indices] - baseline)
    return {
        "nodes": indices.tolist(), "reference_transmission": baseline.tolist(),
        "max_abs_error": float(diff.max()),
        "max_scaled_error": float(np.max(diff / np.maximum(1.e-12, np.abs(baseline)))),
        "passed": bool(np.all(diff <= 1.e-11 + 1.e-7 * np.abs(baseline))),
    }


def audit_column(
    config: ColumnDisorderConfig, *, disorder: np.ndarray | None = None,
    controls: ValleyControls = DEFAULT_VALLEY_CONTROLS,
    rules: Sequence[ThermalSettings] = PANEL_RULES,
) -> ColumnAudit:
    """Integrate the same model twice and retain both quadrature diagnostics.

    Input is an intact PbSe or PbS column at zero field. The candidate
    comparison is confined to subgap presets for which the historical
    comparator also uses energy-resolved dephasing. The third rule is used
    only if the first two disagree. In a coherent two-terminal problem an
    independent pole sum can veto either grid verdict. The raw sampled
    spectrum is retained on failure.
    """
    if len(rules) < 2 or len({(r.near_panel_kT, r.far_panel_kT) for r in rules}) != len(rules):
        raise ValueError("Supply at least two distinct sets of panel widths")
    cfg = config
    if (cfg.material not in ("PbSe", "PbS") or cfg.p_intact != 1. or cfg.magnetic_field_T
            or cfg.throat_trap_fraction or cfg.unpassivated_surface_fraction
            or cfg.biplane_step_parity not in (0, 1) or min(cfg.nx, cfg.ny) < 1 or cfg.lz < 2):
        raise ValueError("Expected an intact, zero-field PbSe or PbS column with parity 0 or 1")
    z = standard_disorder(cfg) if disorder is None else np.asarray(disorder, dtype=np.float64).copy()
    if z.shape != (c.disorder_vector_dimension(cfg.nx, cfg.ny, cfg.lz),) or not np.isfinite(z).all():
        raise ValueError("Invalid disorder vector")
    policy = c.resolve_oracle_precision_policy("cpu-ci")
    params = dict(z_disorder_vector=z, valley_controls=controls)
    records = []
    passed = False
    drift = math.inf
    with c._threadpool_limits(limits=1):
        real = c._assemble_matched_column_realization(cfg, policy, **params)
        screen = c.compare_quantum_classical(cfg, tier="cpu-ci", **params)
        extra = screen.extra_observables
        if extra["conductance_definition"] != "thermal_derivative_at_fixed_profile" or extra["voltage_probe_fallback"]:
            raise ValueError("Preset uses voltage probes. The paired audit requires dephasing or coherent transport.")
        for rule in rules:
            q = integrate_reciprocal(cfg, real, settings=rule)
            records.append(_summary(q, rule))
            if len(records) >= 2:
                passed, drift = _agreement(records[-2], records[-1])
                if passed:
                    break
        check = _point_check(cfg, real, q)
        # Mesh agreement alone cannot certify extremely narrow resonances
        # in the wide-band, two-terminal limit. Do not change or overwrite
        # the raw spectrum when the independent reference disagrees.
        reference = None
        if cfg.lz == 2 or controls.probe_scale * real["scattering"]["gamma_ph_eV"] == 0.:
            reference = audit_coherent(cfg, real, q, atol=GRID_ATOL_G0, rtol=GRID_RTOL)

    aq = screen.quantum_absorption_int
    ac = screen.classical_absorption_int
    gq, gc = q.conductance_G0, screen.classical_conductance_G0
    residuals = {
        "hermiticity": screen.hermiticity_residual,
        "unitarity": max([screen.unitarity_residual, *(x["unitarity"] for x in records)]),
        "kirchhoff": screen.kirchhoff_current_residual,
        "monomer": screen.monomer_limit_residual,
        "probe": max([extra["buttiker_probe_current_residual"], *(x["probe_balance"] for x in records)]),
        "occupation": max(x["occupation_violation"] for x in records),
        "intraslice_reciprocity": max(x["intraslice_reciprocity"] for x in records),
    }
    physical = all(0. <= x < c.GATE_TOLERANCE for x in residuals.values())
    prediction = evaluate_champion_mdl_law(screen, "A2")
    # Check the onsite energies, every bond modulus and the voltage profile.
    arrays = (np.asarray(real["h_slices"]), np.asarray(real["v_forward"]))
    end = cfg.fermi_energy_eV + .5 * abs(cfg.bias_V) + 8*c.KB_EV_PER_K*cfg.temperature_K + .03
    contributions = q.contributions_G0[:, 0]
    result = {
        "schema": "kane3d.column-audit.v1", "version": __version__,
        "config": cfg.to_dict(), "controls": asdict(controls), "micro": real["micro"],
        "scattering": real["scattering"], "gamma_lead_eV": real["gamma_lead_eV"],
        "intervalley_fraction": controls.fraction(cfg.temperature_K),
        "disorder_vector_sha256": array_digest(z),
        "hamiltonian_sha256": array_digest(*arrays),
        "matched_inputs_sha256": array_digest(np.diagonal(arrays[0], axis1=1, axis2=2),
                                              np.abs(arrays[0]), np.abs(arrays[1]),
                                              real["phi_dots_hamiltonian_V"]),
        "backend": "numpy-scipy-cpu", "precision": "complex128",
        "model": "full_reciprocal_rocksalt", "current_probe_model": extra["current_probe_model"],
        "conductance_definition": extra["conductance_definition"],
        "classical_definition": "incoherent_dimer_network",
        "trap_channel_model": extra["trap_channel_model"],
        "G_Q_G0": gq, "G_C_G0": gc, "secant_G0": q.secant_G0,
        "current_A": q.current_A, "signed_J_Q_A_cm2": q.current_density_A_cm2,
        "J_C_magnitude_A_cm2": screen.classical_j_dark_A_cm2,
        "absorption_Q": aq, "absorption_C": ac,
        "optical_model": "separate_dipole_resolvent",
        "reporting_floor_G0": G_FLOOR, "below_or_at_floor": gq <= G_FLOOR,
        "suppression": (gc + G_FLOOR)/(gq + G_FLOOR),
        "screen_G_Q_G0": screen.quantum_conductance_G0,
        "screen_points": extra["energy_grid_points"],
        "screen_dephasing_balance": extra["dephasing_balance"],
        "screen_J_Q_magnitude_A_cm2": screen.quantum_j_dark_A_cm2,
        "screen_anomaly": screen.j_anomaly_score,
        "prediction_archived": prediction["prediction_unrounded"],
        "prediction_audit": "not_assessed_single_case",
        "stiff_pi": screen.stiff_pi,
        "thermal_peak_eV": float(q.energy_eV[contributions.argmax()]) if gq else None,
        # The screen also contains sparse band-edge samples outside this
        # dense central window. Its upper edge is not the grid maximum.
        "dense_bias_window_upper_eV": float(end),
        "thermal_fraction_above_screen_window": float(contributions[q.energy_eV > end].sum()/gq) if gq else None,
        "direct_G0_at_frozen_probe_couplings": float(
            real["channel_spin_weight"] * np.sum(q.direct * q.weights_eV *
                c._fermi_derivative_weight(q.energy_eV, cfg.fermi_energy_eV, c.KB_EV_PER_K*cfg.temperature_K))),
        "mesh_records": records, "grid_agreement": passed,
        "max_final_relative_grid_drift": drift,
        "cross_solver": check, "residuals": residuals, "conservation_passed": physical,
        "coherent_reference": reference,
        "accepted": bool(passed and check["passed"] and physical
                         and (reference is None or reference["passed"])),
    }
    return ColumnAudit(result, q, z)


def compare_pair(even: dict[str, Any], odd: dict[str, Any]) -> dict[str, Any]:
    """Contrast two audited rows only after checking their common inputs."""
    if (even["config"]["biplane_step_parity"] != 0 or odd["config"]["biplane_step_parity"] != 1
            or {**even["config"], "biplane_step_parity": 1} != odd["config"]):
        raise ValueError("Expected the same configuration at even and odd parity")
    for name in ("controls", "version", "disorder_vector_sha256", "matched_inputs_sha256",
                 "reporting_floor_G0", "conductance_definition"):
        if even[name] != odd[name]:
            raise ValueError(f"Unmatched pair field {name}")
    delta_c = abs(even["G_C_G0"] - odd["G_C_G0"])
    classical_ok = delta_c <= 1.e-12 * max(even["G_C_G0"], odd["G_C_G0"], 1.e-30)
    return {
        "accepted": bool(even["accepted"] and odd["accepted"] and classical_ok),
        "classical_passed": bool(classical_ok), "classical_difference_G0": delta_c,
        "log_suppression_ratio": math.log(odd["suppression"]) - math.log(even["suppression"]),
        "odd_quantum_lower": bool(odd["G_Q_G0"] < even["G_Q_G0"]),
    }


def write_example(
    directory: Path | str, *, material: str = "PbSe", lz: int = 6, seed: int = 101,
    nx: int = 2, ny: int = 2, controls: ValleyControls = DEFAULT_VALLEY_CONTROLS,
    paths: bool = False, stream: str = "paired", refined: bool = False,
) -> dict[str, Any]:
    """Write a matched pair in a new or empty directory and return its record."""
    if (material not in ("PbSe", "PbS") or min(nx, ny) < 1 or lz < 2 or seed < 0):
        raise ValueError("Require PbSe or PbS, positive widths, length >= 2 and a nonnegative seed")
    if stream not in ("paired", "discover"):
        raise ValueError("Choose the paired or discover disorder stream")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f"Use a new or empty directory for the example: {target}")
    cfg = replace(get_canonical_discovery_configs(lz=lz, seed=seed)["A2"],
                  material=material, nx=nx, ny=ny)
    z = standard_disorder(cfg) if stream == "paired" else discovery_disorder(cfg)
    report = {"schema": "kane3d.paired.v1", "version": __version__,
              "generator": "PCG64", "disorder_stream": stream}
    for parity, name in enumerate(("even", "odd")):
        sample = replace(cfg, biplane_step_parity=parity)
        column = audit_column(sample, disorder=z, controls=controls)
        summary = column.summary.copy()
        if refined:
            check = c.compare_quantum_classical(
                sample, refined=True, z_disorder_vector=z, valley_controls=controls,
            )
            summary["refined_G_Q_G0"] = check.quantum_conductance_G0
            summary["refinement"] = check.extra_observables["refinement"]
        if stream == "discover":
            _check_discovery_sample(sample, controls, summary)
        summary["disorder_stream"] = stream
        summary["spectrum_sha256"] = column.save_spectrum(target / f"{name}.npz")
        if paths:
            summary["probe_paths"] = column.save_probe_paths(target / f"{name}_paths.npz")
        report[name] = summary
    report["pair"] = compare_pair(report["even"], report["odd"])
    (target/"pair.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return report
