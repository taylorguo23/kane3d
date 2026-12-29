"""Path A Evolutionary (CMA-ES) + Bayesian Surprise (GP-UCB) Quantum-Anomaly Explorer.

Maximizes quantum-vs.-classical divergence:
    J_anomaly(x) = ||O_quantum(x) - O_classical(x)|| / (sigma_num(x) + eps_0)
across all four Priority Physical Search Zones (Spec Section 4.1):
  - Zone A1: Inverted-gap HgTe vs. PbSe/PbS vertical column dark-current cliffs,
             Kramers/resonant throat-trap bridges, and non-Poissonian Fano noise anomalies.
  - Zone A2: Rock-salt PbSe/PbS biplane step-parity & multi-valley destructive Fano
             antiresonances blocking J_dark while preserving optical dipole absorption.
  - Zone A3: Dynamic Q1 HgTe superlattice miniband Auger phase-space blockade windows
             vs. neck ratio and dot period.
  - Zone A4: Collective superabsorption (CsPbBr3 polaronic rank-M dipole phase-locking
             Pi_coop > 1 surviving electronic Anderson localization Pi_dis > 1).

Preemption-proof determinism:
  Every stochastic draw at `(base_seed, zone, generation, candidate_idx)` derives from an
  independent SHA-256 coordinate-hashed RNG stream, and all CMA-ES + GP state serializes into
  pure numeric NumPy arrays (`allow_pickle=False`) for bit-identical `.ckpt.npz` `--resume`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from kane3d.discovery.hunter.mdl_distiller import (
    BarePrimitiveMDLDistiller,
    coerce_oracle_result,
    distill_mdl_laws,
    partition_train_and_ood_holdout,
)
from kane3d.discovery.schemas import (
    VALID_TIERS,
    BarePrimitiveMDLLaw,
    ColumnDisorderConfig,
    OracleComparisonResult,
)

PHYSICS_GATE_TOL: float = 1.0e-10
SURPRISE_EPS0: float = 1.0e-3
LATENT_DIM: int = 17

# Verbatim canonical SHA-256 digests of kane3d primary published material cards
_FALLBACK_MATERIAL_CARD_SHA256: dict[str, str] = {
    "HgTe": "dad88888f8bf815f2f3604856c739db00ba2d67b031a3280700015a3b64b7af2",
    "HgTe_sp3d5s_star": "426c1f58788d35b1e76fd4d0eae8af41a745b770227e686860452687631a8b76",
    "PbSe": "3a1beaa429cb27415da96d5396a376e62fa9dd922be721044b9e588e0558ec67",
    "PbS": "0c86e31d7503af80d1bc75dbd5538bb1ab60696f06e1957e1d69aee82d657de2",
    "CsPbBr3": "cd6d8b31bc98f47b326c2526895e859ad82b57b0ef012e676151d3d6cee5051e",
}


def canonical_material_card_sha256(material: str) -> str:
    """Resolve canonical 64-hex SHA-256 digest of a kane3d material card."""
    try:
        from kane3d.schema.crystal_contract import compute_material_card_sha256  # type: ignore

        return str(compute_material_card_sha256(material))
    except Exception:
        if material in _FALLBACK_MATERIAL_CARD_SHA256:
            return _FALLBACK_MATERIAL_CARD_SHA256[material]
        return hashlib.sha256(f"kane3d_card:{material}".encode("utf-8")).hexdigest()


def coordinate_hashed_rng(base_seed: int, *coords: int | str) -> np.random.Generator:
    """Derive a preemption-invariant PCG64 Generator purely from `(base_seed, *coords)` via SHA-256."""
    try:
        from kane3d.discovery.runner.checkpoint import coordinate_rng  # type: ignore

        return coordinate_rng(int(base_seed), *coords)
    except Exception:
        token = ":".join([str(int(base_seed)), *[str(c) for c in coords]]).encode("utf-8")
        digest = hashlib.sha256(token).digest()
        entropy_u32 = np.frombuffer(digest, dtype="<u4").tolist()
        return np.random.default_rng(np.random.SeedSequence(entropy_u32))


def _call_with_compatible_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **accepted)


def resolve_oracle_callable() -> Callable[[ColumnDisorderConfig, str], OracleComparisonResult]:
    """Dynamically resolve `@quantum-oracle`'s comparator entrypoint from `kane3d.discovery.oracle`."""
    import kane3d.discovery.oracle as oracle_pkg  # type: ignore

    candidate_names = (
        "evaluate_oracle_comparison",
        "compare_quantum_classical",
        "evaluate_column_comparison",
        "run_oracle_comparison",
        "compare_oracles",
    )
    for name in candidate_names:
        fn = getattr(oracle_pkg, name, None)
        if callable(fn):
            return lambda cfg, tier="cpu-ci", _f=fn: _call_with_compatible_kwargs(_f, cfg, tier=tier)

    for cls_name in ("OracleComparator", "QuantumClassicalComparator"):
        cls = getattr(oracle_pkg, cls_name, None)
        if cls is not None:
            inst = cls()
            for mname in ("evaluate", "compare", "__call__"):
                meth = getattr(inst, mname, None)
                if callable(meth):
                    return lambda cfg, tier="cpu-ci", _m=meth: _call_with_compatible_kwargs(_m, cfg, tier=tier)

    from kane3d.discovery.oracle import comparator as comp_mod  # type: ignore

    for name in candidate_names:
        fn = getattr(comp_mod, name, None)
        if callable(fn):
            return lambda cfg, tier="cpu-ci", _f=fn: _call_with_compatible_kwargs(_f, cfg, tier=tier)

    for cls_name in ("OracleComparator", "QuantumClassicalComparator"):
        cls = getattr(comp_mod, cls_name, None)
        if cls is not None:
            inst = cls()
            for mname in ("evaluate", "compare", "__call__"):
                meth = getattr(inst, mname, None)
                if callable(meth):
                    return lambda cfg, tier="cpu-ci", _m=meth: _call_with_compatible_kwargs(_m, cfg, tier=tier)

    raise RuntimeError("No quantum-vs-classical comparator callable found in kane3d.discovery.oracle.")


def resolve_auger_callable() -> Callable[[ColumnDisorderConfig, str], Mapping[str, Any]] | None:
    """Resolve `@quantum-oracle`'s Zone A3 miniband Auger phase-space hook if exposed."""
    try:
        import kane3d.discovery.oracle as oracle_pkg  # type: ignore
    except Exception:
        return None

    modules = [oracle_pkg]
    try:
        from kane3d.discovery.oracle import comparator as comp_mod  # type: ignore

        modules.append(comp_mod)
    except Exception:
        pass

    for mod in modules:
        fn = getattr(mod, "compute_auger_phase_space_index", None)
        if callable(fn):
            def _wrapped(cfg: ColumnDisorderConfig, tier: str = "cpu-ci", _f: Callable[..., Any] = fn) -> Mapping[str, Any]:
                out = _call_with_compatible_kwargs(
                    _f,
                    cfg,
                    tier=tier,
                    material=cfg.material,
                    dot_diameter_nm=cfg.dot_diameter_nm,
                    neck_ratio=cfg.neck_ratio,
                    temperature_K=cfg.temperature_K,
                )
                if isinstance(out, Mapping):
                    return out
                if hasattr(out, "to_dict") and callable(out.to_dict):
                    return out.to_dict()
                if isinstance(out, (int, float, np.floating)):
                    return {"auger_phase_space_index": float(out)}
                return {}

            return _wrapped
    return None


def _resolve_tier_max_shape(tier: str) -> tuple[int, int, int]:
    """Query `kane3d.discovery.runner.tier_router` for hardware-safe max column shape."""
    try:
        from kane3d.discovery.runner.tier_router import resolve_tier_spec  # type: ignore

        return tuple(int(x) for x in resolve_tier_spec(tier).max_column_shape)  # type: ignore[return-value]
    except Exception:
        defaults = {
            "cpu-ci": (1, 1, 8),
            "local-rtx4060-smoke": (2, 2, 12),
            "colab-t4": (2, 2, 16),
            "colab-l4": (2, 2, 20),
            "colab-a100": (2, 2, 20),
        }
        return defaults.get(tier, (2, 2, 20))


# ---------------------------------------------------------------------------
# Zero-Fit Physical Search Envelopes Across Priority Zones A1..A4
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ZoneParameterEnvelope:
    """Zero-fit physical search bounds for one Priority Physical Search Zone."""

    zone: str
    materials: tuple[str, ...]
    dot_diameter_nm: tuple[float, float]
    neck_ratio: tuple[float, float]
    sigma_e_eV: tuple[float, float]
    p_intact: tuple[float, float]
    throat_trap_fraction: tuple[float, float]
    throat_trap_energy_eV: tuple[float, float]
    unpassivated_surface_fraction: tuple[float, float]
    biplane_step_parities: tuple[int, ...]
    temperature_K: tuple[float, float]
    fermi_energy_eV: tuple[float, float]
    bias_V: tuple[float, float]
    magnetic_field_T: tuple[float, float]
    fluence_uJ_cm2: tuple[float, float]
    polaron_reorg_eV: tuple[float, float]
    collective_boson_ranks: tuple[int, ...]
    lz_range: tuple[int, int] = (6, 20)


DEFAULT_ZONE_ENVELOPES: dict[str, ZoneParameterEnvelope] = {
    # Zone A1: Inverted-gap HgTe vs PbSe/PbS vertical column dark-current cliffs & Kramers/resonant bridges
    "A1": ZoneParameterEnvelope(
        zone="A1",
        materials=("HgTe", "PbSe", "PbS"),
        dot_diameter_nm=(4.5, 9.0),
        neck_ratio=(0.34, 0.70),
        sigma_e_eV=(0.008, 0.042),
        p_intact=(0.65, 1.00),
        throat_trap_fraction=(0.00, 0.28),
        throat_trap_energy_eV=(-0.10, 0.10),
        unpassivated_surface_fraction=(0.00, 0.26),
        biplane_step_parities=(0,),
        temperature_K=(65.0, 220.0),
        fermi_energy_eV=(-0.12, 0.30),
        bias_V=(0.015, 0.140),
        magnetic_field_T=(0.0, 2.0),
        fluence_uJ_cm2=(0.5, 15.0),
        polaron_reorg_eV=(0.008, 0.022),
        collective_boson_ranks=(0,),
        lz_range=(6, 20),
    ),
    # Zone A2: Rock-salt PbSe/PbS biplane step-parity & multi-valley destructive Fano antiresonances
    "A2": ZoneParameterEnvelope(
        zone="A2",
        materials=("PbSe", "PbS"),
        dot_diameter_nm=(4.0, 7.6),
        neck_ratio=(0.36, 0.68),
        sigma_e_eV=(0.008, 0.032),
        p_intact=(0.75, 1.00),
        throat_trap_fraction=(0.00, 0.10),
        throat_trap_energy_eV=(-0.06, 0.06),
        unpassivated_surface_fraction=(0.00, 0.08),
        biplane_step_parities=(1, 1, 1, 0),  # 75% odd step parity + 25% even parity baseline
        temperature_K=(60.0, 210.0),
        fermi_energy_eV=(0.18, 0.42),
        bias_V=(0.015, 0.120),
        magnetic_field_T=(0.0, 1.0),
        fluence_uJ_cm2=(1.0, 15.0),
        polaron_reorg_eV=(0.008, 0.028),
        collective_boson_ranks=(0,),
        lz_range=(6, 20),
    ),
    # Zone A3: Dynamic Q1 HgTe superlattice miniband Auger phase-space blockade windows
    "A3": ZoneParameterEnvelope(
        zone="A3",
        materials=("HgTe",),
        dot_diameter_nm=(4.4, 9.6),
        neck_ratio=(0.34, 0.70),
        sigma_e_eV=(0.006, 0.028),
        p_intact=(0.82, 1.00),
        throat_trap_fraction=(0.00, 0.06),
        throat_trap_energy_eV=(-0.04, 0.04),
        unpassivated_surface_fraction=(0.00, 0.05),
        biplane_step_parities=(0,),
        temperature_K=(65.0, 220.0),
        fermi_energy_eV=(-0.06, 0.24),
        bias_V=(0.015, 0.100),
        magnetic_field_T=(0.0, 0.0),
        fluence_uJ_cm2=(1.0, 20.0),
        polaron_reorg_eV=(0.002, 0.014),
        collective_boson_ranks=(0,),
        lz_range=(6, 20),
    ),
    # Zone A4: Collective superabsorption (CsPbBr3 polaronic rank-M phase-locking surviving Pi_dis > 1)
    "A4": ZoneParameterEnvelope(
        zone="A4",
        materials=("CsPbBr3",),
        dot_diameter_nm=(8.0, 13.0),
        neck_ratio=(0.305, 0.46),
        sigma_e_eV=(0.012, 0.038),
        p_intact=(0.75, 0.98),
        throat_trap_fraction=(0.00, 0.04),
        throat_trap_energy_eV=(-0.03, 0.03),
        unpassivated_surface_fraction=(0.00, 0.03),
        biplane_step_parities=(0,),
        temperature_K=(35.0, 120.0),
        fermi_energy_eV=(1.10, 1.28),
        bias_V=(0.020, 0.080),
        magnetic_field_T=(0.0, 0.0),
        fluence_uJ_cm2=(25.0, 180.0),
        polaron_reorg_eV=(0.035, 0.080),
        collective_boson_ranks=(2, 3, 4, 6),
        lz_range=(8, 20),
    ),
}


def _intersect_interval(base: tuple[float, float], audit_bounds: Any) -> tuple[float, float]:
    if isinstance(audit_bounds, (tuple, list)) and len(audit_bounds) == 2:
        lo_a, hi_a = float(audit_bounds[0]), float(audit_bounds[1])
        lo = max(base[0], lo_a)
        hi = min(base[1], hi_a)
        if lo <= hi:
            return (lo, hi)
        mid = 0.5 * (lo_a + hi_a)
        return (mid, mid)
    return base


def resolve_zone_envelope(zone: str) -> ZoneParameterEnvelope:
    """Return zero-fit parameter envelope for `zone`, clamped strictly inside `@lit-auditor` bounds."""
    if zone not in DEFAULT_ZONE_ENVELOPES:
        raise ValueError(f"Unknown Priority Search Zone {zone!r}; expected one of ('A1', 'A2', 'A3', 'A4').")
    env = DEFAULT_ZONE_ENVELOPES[zone]

    try:
        from kane3d.discovery.audit import lit_envelopes as lit_mod  # type: ignore
    except Exception:
        return env

    # Dynamically intersect with any material/global bounds published by @lit-auditor
    mat_map: Mapping[str, Any] | None = None
    for attr_name in ("MATERIAL_PARAMETER_ENVELOPES", "MATERIAL_ENVELOPES", "ZERO_FIT_MATERIAL_BOUNDS"):
        cand = getattr(lit_mod, attr_name, None)
        if isinstance(cand, Mapping):
            mat_map = cand
            break

    if mat_map is not None and env.materials[0] in mat_map:
        m_info = mat_map[env.materials[0]]
        if hasattr(m_info, "to_dict") and callable(m_info.to_dict):
            m_info = m_info.to_dict()
        if isinstance(m_info, Mapping):
            env = replace(
                env,
                dot_diameter_nm=_intersect_interval(
                    env.dot_diameter_nm,
                    m_info.get("dot_diameter_nm_bounds", m_info.get("dot_diameter_nm")),
                ),
                neck_ratio=_intersect_interval(
                    env.neck_ratio,
                    m_info.get("neck_ratio_bounds", m_info.get("neck_ratio")),
                ),
                sigma_e_eV=_intersect_interval(
                    env.sigma_e_eV,
                    m_info.get("sigma_e_eV_bounds", m_info.get("sigma_e_eV")),
                ),
                p_intact=_intersect_interval(
                    env.p_intact,
                    m_info.get("p_intact_bounds", m_info.get("p_intact")),
                ),
                temperature_K=_intersect_interval(
                    env.temperature_K,
                    m_info.get("temperature_K_bounds", m_info.get("temperature_K")),
                ),
                polaron_reorg_eV=_intersect_interval(
                    env.polaron_reorg_eV,
                    m_info.get("polaron_reorg_eV_bounds", m_info.get("polaron_reorg_eV")),
                ),
            )
    return env


def _clamp_to_material_lit_envelope(material: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Clamp decoded candidate parameters strictly inside `@lit-auditor`'s per-material bounds."""
    try:
        from kane3d.discovery.audit.lit_envelopes import get_material_envelope  # type: ignore

        menv = get_material_envelope(material)
    except Exception:
        return kwargs

    def _c(val: float, bounds: tuple[float, float]) -> float:
        return float(min(max(float(val), float(bounds[0])), float(bounds[1])))

    out = dict(kwargs)
    out["dot_diameter_nm"] = round(_c(out["dot_diameter_nm"], menv.dot_diameter_nm_bounds), 5)
    out["neck_ratio"] = round(_c(out["neck_ratio"], menv.neck_ratio_bounds), 5)
    out["sigma_e_eV"] = round(_c(out["sigma_e_eV"], menv.sigma_e_eV_bounds), 6)
    out["p_intact"] = round(_c(out["p_intact"], menv.p_intact_bounds), 5)
    if float(out["polaron_reorg_eV"]) != 0.0:
        out["polaron_reorg_eV"] = round(_c(out["polaron_reorg_eV"], menv.polaron_reorg_eV_bounds), 6)
    out["throat_trap_fraction"] = round(_c(out["throat_trap_fraction"], menv.throat_trap_fraction_bounds), 5)
    out["throat_trap_energy_eV"] = round(_c(out["throat_trap_energy_eV"], menv.throat_trap_energy_eV_bounds), 6)
    out["unpassivated_surface_fraction"] = round(
        _c(out["unpassivated_surface_fraction"], menv.unpassivated_surface_fraction_bounds), 5
    )
    out["temperature_K"] = round(_c(out["temperature_K"], menv.temperature_K_bounds), 3)
    out["bias_V"] = round(_c(out["bias_V"], menv.bias_V_bounds), 5)
    out["magnetic_field_T"] = round(_c(out["magnetic_field_T"], menv.magnetic_field_T_bounds), 4)
    out["fluence_uJ_cm2"] = round(_c(out["fluence_uJ_cm2"], menv.fluence_uJ_cm2_bounds), 4)
    out["lz"] = int(min(max(int(out["lz"]), int(menv.lz_bounds[0])), int(menv.lz_bounds[1])))
    out["nx"] = int(min(max(int(out["nx"]), int(menv.lateral_n_bounds[0])), int(menv.lateral_n_bounds[1])))
    out["ny"] = int(min(max(int(out["ny"]), int(menv.lateral_n_bounds[0])), int(menv.lateral_n_bounds[1])))
    return out


def decode_latent_to_config(
    u: np.ndarray,
    envelope: ZoneParameterEnvelope,
    *,
    max_column_shape: tuple[int, int, int],
    disorder_seed: int,
) -> ColumnDisorderConfig:
    """ deterministically map a `[0, 1]^17` latent vector into a valid `ColumnDisorderConfig`."""
    vec = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    if vec.shape != (LATENT_DIM,):
        raise ValueError(f"Expected latent vector of shape ({LATENT_DIM},), got {vec.shape}.")

    def _lerp(idx: int, bounds: tuple[float, float]) -> float:
        return float(bounds[0] + vec[idx] * (bounds[1] - bounds[0]))

    mats = envelope.materials
    mat_idx = min(len(mats) - 1, int(math.floor(vec[13] * len(mats))))
    material = mats[mat_idx]

    max_nx, max_ny, max_lz = max_column_shape
    if max_nx >= 2 and max_ny >= 2 and vec[14] >= 0.45:
        nx, ny = 2, 2
    elif max_nx >= 2 and vec[14] >= 0.75:
        nx, ny = 2, 1
    else:
        nx, ny = 1, 1

    lz_lo = min(envelope.lz_range[0], max_lz)
    lz_hi = min(20, envelope.lz_range[1], max_lz)
    lz = int(round(lz_lo + vec[15] * max(0, lz_hi - lz_lo)))
    lz = max(2, min(20, max_lz, lz))

    parities = envelope.biplane_step_parities
    p_idx = min(len(parities) - 1, int(math.floor(vec[16] * len(parities))))
    parity = int(parities[p_idx])

    ranks = envelope.collective_boson_ranks
    r_idx = min(len(ranks) - 1, int(math.floor(vec[10] * len(ranks))))
    rank_m = int(ranks[r_idx])
    mag_t = 0.0 if rank_m > 0 else _lerp(10, envelope.magnetic_field_T)

    # Ensure material-specific dot size stays inside physical synthesis window when multiple materials share A1
    diam = _lerp(0, envelope.dot_diameter_nm)
    if material == "PbS":
        diam = min(diam, 8.0)
    elif material == "PbSe":
        diam = min(diam, 8.5)

    raw_kwargs: dict[str, Any] = {
        "material": material,
        "nx": nx,
        "ny": ny,
        "lz": lz,
        "dot_diameter_nm": round(diam, 5),
        "neck_ratio": round(_lerp(1, envelope.neck_ratio), 5),
        "sigma_e_eV": round(_lerp(2, envelope.sigma_e_eV), 6),
        "p_intact": round(_lerp(3, envelope.p_intact), 5),
        "throat_trap_fraction": round(_lerp(4, envelope.throat_trap_fraction), 5),
        "throat_trap_energy_eV": round(_lerp(5, envelope.throat_trap_energy_eV), 6),
        "unpassivated_surface_fraction": round(_lerp(6, envelope.unpassivated_surface_fraction), 5),
        "biplane_step_parity": parity,
        "temperature_K": round(_lerp(7, envelope.temperature_K), 3),
        "fermi_energy_eV": round(_lerp(8, envelope.fermi_energy_eV), 6),
        "bias_V": round(_lerp(9, envelope.bias_V), 5),
        "magnetic_field_T": round(mag_t, 4),
        "fluence_uJ_cm2": round(_lerp(11, envelope.fluence_uJ_cm2), 4),
        "polaron_reorg_eV": round(_lerp(12, envelope.polaron_reorg_eV), 6),
        "collective_boson_rank_m": rank_m,
        "seed": int(disorder_seed),
        "card_sha256": canonical_material_card_sha256(material),
    }
    return ColumnDisorderConfig(**_clamp_to_material_lit_envelope(material, raw_kwargs))


# ---------------------------------------------------------------------------
# Standardized Surprise Objective & Bayesian GP-UCB Acquisition
# ---------------------------------------------------------------------------

def compute_standardized_j_anomaly(
    result: OracleComparisonResult,
    *,
    eps0: float = SURPRISE_EPS0,
) -> float:
    """Compute standardized surprise J_anomaly(x) = ||O_Q(x) - O_C(x)|| / (sigma_num(x) + eps_0)."""
    residuals = (
        result.unitarity_residual,
        result.hermiticity_residual,
        result.kirchhoff_current_residual,
        result.monomer_limit_residual,
    )
    if any((not math.isfinite(float(r))) or float(r) >= PHYSICS_GATE_TOL for r in residuals):
        return 0.0

    sigma_num = float(max(residuals))
    g_q = max(float(result.quantum_conductance_G0), 1.0e-30)
    g_c = max(float(result.classical_conductance_G0), 1.0e-30)
    a_q = max(float(result.quantum_absorption_int), 1.0e-30)
    a_c = max(float(result.classical_absorption_int), 1.0e-30)

    # Dimensionless observable divergence vector across transport, shot noise, and optics
    # Aligned with PHYSICAL_G_FLOOR_G0 = 1.0e-10 to prevent sub-single-precision inflation
    delta_g = abs(g_q - g_c) / max(min(g_q, g_c), 1.0e-10)
    delta_fano = abs(float(result.quantum_fano_factor) - float(result.classical_fano_factor))
    delta_abs = abs(a_q - a_c) / max(min(a_q, a_c), 1.0e-9)

    extra = result.extra_observables or {}
    delta_auger = 0.0
    if "auger_suppression_ratio" in extra:
        delta_auger = abs(float(extra["auger_suppression_ratio"]) - 1.0)
    elif "auger_phase_space_q" in extra and "auger_phase_space_c" in extra:
        aq_ps = max(float(extra["auger_phase_space_q"]), 1.0e-30)
        ac_ps = max(float(extra["auger_phase_space_c"]), 1.0e-30)
        delta_auger = abs(ac_ps - aq_ps) / min(aq_ps, ac_ps)

    norm_diff = math.sqrt(
        min(delta_g, 1.0e6) ** 2
        + (10.0 * delta_fano) ** 2
        + min(delta_abs, 1.0e6) ** 2
        + min(delta_auger, 1.0e6) ** 2
    )
    raw_score = norm_diff / (sigma_num + max(eps0, 1.0e-12))
    oracle_j = float(result.j_anomaly_score) if math.isfinite(float(result.j_anomaly_score)) else 0.0
    return float(oracle_j if oracle_j > 0.0 else raw_score)


def compute_zone_search_fitness(zone: str, result: OracleComparisonResult) -> float:
    """Zone-aware evolutionary fitness enforcing physical regime constraints."""
    residuals = (
        result.unitarity_residual,
        result.hermiticity_residual,
        result.kirchhoff_current_residual,
        result.monomer_limit_residual,
    )
    if any((not math.isfinite(float(r))) or float(r) >= PHYSICS_GATE_TOL for r in residuals):
        return -1.0e9

    base_j = float(result.j_anomaly_score)
    if not math.isfinite(base_j) or base_j < 0.0:
        return -1.0e9

    extra = result.extra_observables or {}
    pi = result.stiff_pi or {}

    if zone == "A1":
        # Inverted-gap dark-current cliff / resonant bridge + non-Poissonian Fano noise
        fano_bonus = 1.0 + 0.5 * abs(float(result.fano_divergence))
        mat_bonus = 1.15 if result.config.material == "HgTe" else 1.0
        return base_j * fano_bonus * mat_bonus

    if zone == "A2":
        # Rock-salt step-parity destructive Fano antiresonance: block J_dark while preserving absorption
        abs_ratio = float(result.quantum_absorption_int) / max(float(result.classical_absorption_int), 1.0e-12)
        suppression = (float(result.classical_conductance_G0) + 1.0e-10) / (
            float(result.quantum_conductance_G0) + 1.0e-10
        )
        optical_preservation = 1.0 if abs_ratio >= 0.65 else max(0.05, abs_ratio)
        return max(base_j, suppression) * optical_preservation

    if zone == "A3":
        # Dynamic Q1 HgTe superlattice miniband Auger phase-space blockade window
        auger_ratio = float(
            extra.get(
                "auger_suppression_ratio_c_over_q",
                extra.get("auger_suppression_ratio", 0.0),
            )
        )
        return max(base_j, auger_ratio) + 0.05 * auger_ratio

    if zone == "A4":
        # Collective superabsorption: polaronic rank-M dipole phase-locking (Pi_coop > 1) surviving Pi_dis > 1
        pi_coop = float(pi.get("Pi_coop", 0.0))
        pi_dis = float(pi.get("Pi_dis", 0.0))
        n_coh = float(extra.get("n_coh", 1.0))
        abs_enh = float(result.quantum_absorption_int) / max(float(result.classical_absorption_int), 1.0e-20)
        # Rank strictly by optical superabsorption divergence (not insulating carrier gap suppression)
        opt_anomaly = abs(float(result.quantum_absorption_int) - float(result.classical_absorption_int)) / max(
            min(float(result.quantum_absorption_int), float(result.classical_absorption_int)),
            1.0e-9,
        )
        coop_boost = 1.0 + 0.25 * math.log1p(max(0.0, n_coh - 1.0))
        if pi_coop > 1.0 and pi_dis > 1.0 and abs_enh > 1.2:
            return max(opt_anomaly, abs_enh) * coop_boost * 1.5
        if pi_dis > 1.0:
            return max(opt_anomaly, abs_enh) * 0.5
        return max(opt_anomaly, abs_enh) * 0.1

    return base_j


def _gp_ucb_scores(
    train_x: np.ndarray,
    train_y: np.ndarray,
    cand_x: np.ndarray,
    *,
    kappa: float = 1.8,
    length_scale: float = 0.35,
    noise_var: float = 1.0e-3,
) -> np.ndarray:
    """Exact Matérn-5/2 Cholesky Gaussian Process Upper Confidence Bound acquisition."""
    if train_x.shape[0] < 3:
        return np.zeros(cand_x.shape[0], dtype=np.float64)

    # Cap GP history to latest/top 256 points for O(N^3) sub-millisecond speed
    if train_x.shape[0] > 256:
        top_idx = np.argsort(train_y)[-256:]
        x_obs = train_x[top_idx]
        y_obs = train_y[top_idx]
    else:
        x_obs = train_x
        y_obs = train_y

    # Transform heavy-tailed surprise scores cleanly via signed log1p
    y_squash = np.sign(y_obs) * np.log1p(np.abs(np.maximum(y_obs, -1.0e3)))
    y_mean = float(np.mean(y_squash))
    y_std = max(float(np.std(y_squash)), 1.0e-6)
    y_norm = (y_squash - y_mean) / y_std

    sqrt5 = math.sqrt(5.0)

    def _matern52(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        diff = (a[:, None, :] - b[None, :, :]) / max(length_scale, 1.0e-3)
        r = np.sqrt(np.sum(diff * diff, axis=-1) + 1.0e-18)
        sr = sqrt5 * r
        return (1.0 + sr + (5.0 / 3.0) * (r * r)) * np.exp(-sr)

    k_xx = _matern52(x_obs, x_obs) + noise_var * np.eye(x_obs.shape[0], dtype=np.float64)
    try:
        c_fac = cho_factor(k_xx, lower=True, check_finite=False)
        alpha = cho_solve(c_fac, y_norm, check_finite=False)
        k_xs = _matern52(x_obs, cand_x)
        mu = k_xs.T @ alpha
        v = cho_solve(c_fac, k_xs, check_finite=False)
        var = np.maximum(0.0, 1.0 - np.sum(k_xs * v, axis=0))
        return mu + float(kappa) * np.sqrt(var)
    except Exception:
        return np.zeros(cand_x.shape[0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Preemption-Proof Hybrid CMA-ES + Bayesian Surprise Explorer
# ---------------------------------------------------------------------------

_FORK_ORACLE_CTX: tuple[Callable[..., Any], str] | None = None


def _fork_eval_candidate(c_item: ColumnDisorderConfig) -> Any:
    assert _FORK_ORACLE_CTX is not None
    oracle_ref, tier_ref = _FORK_ORACLE_CTX
    return _call_with_compatible_kwargs(oracle_ref, c_item, tier=tier_ref)


def _is_fork_safe_oracle(fn: Callable[..., Any] | None) -> bool:
    """Return True when `fn` is pure-CPU fork-safe across Linux worker processes."""
    if fn is None:
        return False
    if bool(getattr(fn, "_neoai_fork_safe", False)):
        return True
    target = getattr(fn, "func", fn)
    if bool(getattr(target, "_neoai_fork_safe", False)):
        return True
    fn_name = getattr(target, "__name__", "")
    return fn_name in {"evaluate_oracle_comparison", "compare_quantum_classical"}


def _eval_oracle_batch_linux(
    oracle_fn: Callable[..., Any],
    cfgs: Sequence[ColumnDisorderConfig],
    tier: str,
) -> list[Any]:
    """Evaluate a batch of `ColumnDisorderConfig`s deterministically using Linux fork workers when safe."""
    if not cfgs:
        return []
    worker_env = os.environ.get("NEOAI_HUNTER_WORKERS", "auto").strip().lower()
    cpu_cnt = os.cpu_count() or 1
    if worker_env == "auto":
        n_workers = min(12, cpu_cnt) if (sys.platform == "linux" and len(cfgs) >= 8) else 1
    else:
        try:
            n_workers = max(1, int(worker_env))
        except ValueError:
            n_workers = 1

    if n_workers > 1 and sys.platform == "linux" and _is_fork_safe_oracle(oracle_fn):
        import concurrent.futures
        import multiprocessing as _mp

        global _FORK_ORACLE_CTX
        _FORK_ORACLE_CTX = (oracle_fn, tier)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(n_workers, len(cfgs)),
            mp_context=_mp.get_context("fork"),
        ) as pool:
            return list(pool.map(_fork_eval_candidate, cfgs))
    return [_call_with_compatible_kwargs(oracle_fn, c_item, tier=tier) for c_item in cfgs]


@dataclass
class AnomalyExplorer:
    """Coordinate-hashed CMA-ES + GP-UCB quantum-anomaly explorer for one search zone."""

    zone: str
    tier: str = "cpu-ci"
    oracle_fn: Callable[..., OracleComparisonResult] | None = None
    auger_fn: Callable[[ColumnDisorderConfig, str], Mapping[str, Any]] | None = None
    population_size: int = 12
    base_seed: int = 20261222
    respect_tier_shape: bool = True
    max_column_shape_override: tuple[int, int, int] | None = None

    # Mutable state (100% serialized via `to_checkpoint_arrays` + JSON `history`)
    generation_idx: int = field(default=0, init=False)
    cma_mean: np.ndarray = field(init=False)
    cma_sigma: float = field(default=0.26, init=False)
    cma_cov: np.ndarray = field(init=False)
    _cma_sampler_version: int = field(init=False, default=2, repr=False)
    cma_p_sigma: np.ndarray = field(init=False)
    cma_p_c: np.ndarray = field(init=False)
    gp_X: np.ndarray = field(init=False)
    gp_y: np.ndarray = field(init=False)
    best_j_per_gen: np.ndarray = field(init=False)
    history: list[OracleComparisonResult] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.tier not in VALID_TIERS:
            raise ValueError(f"Invalid tier {self.tier!r}; expected one of {VALID_TIERS}.")
        self.population_size = max(4, int(self.population_size))
        self.envelope = resolve_zone_envelope(self.zone)
        if self.oracle_fn is None:
            self.oracle_fn = resolve_oracle_callable()
        if self.auger_fn is None and self.zone == "A3":
            self.auger_fn = resolve_auger_callable()

        self.cma_mean = self._physics_informed_initial_mean()
        self.cma_sigma = 0.26
        self.cma_cov = np.eye(LATENT_DIM, dtype=np.float64)
        self.cma_p_sigma = np.zeros(LATENT_DIM, dtype=np.float64)
        self.cma_p_c = np.zeros(LATENT_DIM, dtype=np.float64)
        self.gp_X = np.zeros((0, LATENT_DIM), dtype=np.float64)
        self.gp_y = np.zeros(0, dtype=np.float64)
        self.best_j_per_gen = np.zeros(0, dtype=np.float64)

    def _physics_informed_initial_mean(self) -> np.ndarray:
        """Center initial CMA-ES distribution inside physically active region of each zone."""
        m = np.full(LATENT_DIM, 0.5, dtype=np.float64)
        if self.zone == "A1":
            # Favor HgTe (material idx 0), resonant throat-trap coupling, cryostat 77-120 K, intact backbone
            m[13] = 0.15  # HgTe primary
            m[3] = 0.78   # high intact neck fraction
            m[4] = 0.45   # moderate throat-trap bridge density
            m[7] = 0.25   # ~77-90 K IR detector operating point
        elif self.zone == "A2":
            # Favor odd step parity (vec[16] < 0.75), clean fused necks, low thermal dephasing
            m[1] = 0.60   # strong inter-dot neck coupling
            m[2] = 0.25   # clean dot monodispersity
            m[3] = 0.85   # connected neck backbone
            m[16] = 0.25  # odd biplane step parity
        elif self.zone == "A3":
            # Favor high p_intact periodic HgTe superlattice miniband regime
            m[1] = 0.55
            m[2] = 0.20
            m[3] = 0.92
        elif self.zone == "A4":
            # Favor rank_m >= 2 (vec[10] high), strong site disorder Pi_dis > 1 (narrow neck, elevated sigma_E), low T
            m[1] = 0.22   # narrower neck -> smaller W -> Pi_dis = sigma_E / W > 1
            m[2] = 0.72   # elevated Anderson disorder sigma_E
            m[7] = 0.20   # low T -> suppressed homogeneous dephasing -> Pi_coop > 1
            m[10] = 0.80  # higher collective bosonic rank M
            m[11] = 0.70  # higher optical fluence
        return m

    @property
    def effective_max_column_shape(self) -> tuple[int, int, int]:
        if self.max_column_shape_override is not None:
            return self.max_column_shape_override
        if self.respect_tier_shape:
            return _resolve_tier_max_shape(self.tier)
        return (2, 2, 20)

    def _propose_generation_latents(self, gen_idx: int) -> np.ndarray:
        """Deterministically propose `population_size` latent points in `[0, 1]^17`."""
        lam = self.population_size
        if gen_idx == 0:
            # Stratified Latin-hypercube + CMA-prior jitter using coordinate-hashed RNG per slot
            proposals = np.empty((lam, LATENT_DIM), dtype=np.float64)
            # Build deterministic permutation per dimension for gen 0
            perm_rng = coordinate_hashed_rng(self.base_seed, "hunter_lhs", self.zone, 0)
            perms = np.column_stack([perm_rng.permutation(lam) for _ in range(LATENT_DIM)])
            for k in range(lam):
                slot_rng = coordinate_hashed_rng(self.base_seed, "hunter_init", self.zone, 0, k)
                lhs_pt = (perms[k] + slot_rng.random(LATENT_DIM)) / float(lam)
                if k == 0:
                    proposals[k] = self.cma_mean.copy()
                elif k < lam // 2:
                    proposals[k] = np.clip(0.55 * self.cma_mean + 0.45 * lhs_pt, 0.0, 1.0)
                else:
                    proposals[k] = np.clip(lhs_pt, 0.0, 1.0)
            return proposals

        # Eigendecompose symmetric PSD covariance matrix C = B D^2 B^T
        sym_cov = 0.5 * (self.cma_cov + self.cma_cov.T)
        eigvals, eigvecs = np.linalg.eigh(sym_cov)
        eigvals = np.maximum(eigvals, 1.0e-10)
        # B D alone maps a seeded draw differently under eigenvector sign
        # flips or rotations within a repeated eigenspace. The symmetric
        # square root B D B^T has the same covariance without that ambiguity.
        sampling_factor = eigvecs * np.sqrt(eigvals)[None, :]
        if self._cma_sampler_version == 2:
            sampling_factor = sampling_factor @ eigvecs.T

        n_cma_pool = 3 * lam
        n_global_pool = lam
        pool = np.empty((n_cma_pool + n_global_pool, LATENT_DIM), dtype=np.float64)

        for k in range(n_cma_pool):
            c_rng = coordinate_hashed_rng(self.base_seed, "hunter_cma", self.zone, gen_idx, k)
            z = c_rng.standard_normal(LATENT_DIM)
            raw = self.cma_mean + self.cma_sigma * (sampling_factor @ z)
            # Reflect into [0, 1]^d so boundary density does not pile up at hard clips
            reflected = np.abs(raw)
            reflected = np.where(reflected > 1.0, 2.0 - np.minimum(reflected, 2.0), reflected)
            pool[k] = np.clip(reflected, 0.0, 1.0)

        for k in range(n_global_pool):
            g_rng = coordinate_hashed_rng(self.base_seed, "hunter_glob", self.zone, gen_idx, k)
            pool[n_cma_pool + k] = g_rng.random(LATENT_DIM)

        # Keep first ceil(lam/2) pure CMA-ES draws + select remaining via GP-UCB Bayesian surprise
        n_keep_direct = (lam + 1) // 2
        n_select_ucb = lam - n_keep_direct
        direct = pool[:n_keep_direct]
        remainder = pool[n_keep_direct:]
        kappa = max(0.8, 2.2 / math.sqrt(1.0 + 0.25 * gen_idx))
        ucb = _gp_ucb_scores(self.gp_X, self.gp_y, remainder, kappa=kappa)
        best_ucb_idx = np.argsort(ucb)[::-1][:n_select_ucb]
        return np.vstack([direct, remainder[best_ucb_idx]])

    def _update_cma_es(self, evaluated_u: np.ndarray, fitnesses: np.ndarray) -> None:
        """Rank-mu + rank-one CMA-ES covariance and step-size adaptation."""
        lam = evaluated_u.shape[0]
        mu = max(1, lam // 2)
        order = np.argsort(fitnesses)[::-1]
        elites = evaluated_u[order[:mu]]

        raw_w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=np.float64))
        weights = raw_w / np.sum(raw_w)
        mu_eff = float(1.0 / np.sum(weights * weights))

        d = float(LATENT_DIM)
        c_sigma = (mu_eff + 2.0) / (d + mu_eff + 5.0)
        d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (d + 1.0)) - 1.0) + c_sigma
        c_c = (4.0 + mu_eff / d) / (d + 4.0 + 2.0 * mu_eff / d)
        c_1 = 2.0 / (((d + 1.3) ** 2) + mu_eff)
        c_mu = min(
            1.0 - c_1,
            2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / (((d + 2.0) ** 2) + mu_eff),
        )

        old_mean = self.cma_mean.copy()
        new_mean = np.clip(np.sum(elites * weights[:, None], axis=0), 0.0, 1.0)
        step = (new_mean - old_mean) / max(self.cma_sigma, 1.0e-8)

        sym_cov = 0.5 * (self.cma_cov + self.cma_cov.T)
        eigvals, eigvecs = np.linalg.eigh(sym_cov)
        eigvals = np.maximum(eigvals, 1.0e-10)
        inv_sqrt_cov = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T

        self.cma_p_sigma = (1.0 - c_sigma) * self.cma_p_sigma + math.sqrt(
            c_sigma * (2.0 - c_sigma) * mu_eff
        ) * (inv_sqrt_cov @ step)
        chi_n = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))
        norm_ps = float(np.linalg.norm(self.cma_p_sigma))

        h_sig = 1.0 if (norm_ps / math.sqrt(1.0 - (1.0 - c_sigma) ** (2 * (self.generation_idx + 1)))) < (1.4 + 2.0 / (d + 1.0)) * chi_n else 0.0
        self.cma_p_c = (1.0 - c_c) * self.cma_p_c + h_sig * math.sqrt(c_c * (2.0 - c_c) * mu_eff) * step

        diffs = (elites - old_mean[None, :]) / max(self.cma_sigma, 1.0e-8)
        rank_mu_cov = np.einsum("i,ij,ik->jk", weights, diffs, diffs)
        rank_one_cov = np.outer(self.cma_p_c, self.cma_p_c) + (1.0 - h_sig) * c_c * (2.0 - c_c) * sym_cov

        next_cov = (1.0 - c_1 - c_mu) * sym_cov + c_1 * rank_one_cov + c_mu * rank_mu_cov
        next_cov = 0.5 * (next_cov + next_cov.T)
        ev, evec = np.linalg.eigh(next_cov)
        ev = np.clip(ev, 1.0e-6, 16.0)
        self.cma_cov = (evec * ev[None, :]) @ evec.T

        next_sigma = self.cma_sigma * math.exp((c_sigma / d_sigma) * (norm_ps / chi_n - 1.0))
        self.cma_sigma = float(np.clip(next_sigma, 0.03, 0.55))
        self.cma_mean = new_mean

    def step_generation(self) -> list[OracleComparisonResult]:
        """Run exactly one deterministic generation and return newly evaluated results."""
        assert self.oracle_fn is not None
        gen_idx = int(self.generation_idx)
        latents = self._propose_generation_latents(gen_idx)
        max_shape = self.effective_max_column_shape

        gen_results: list[OracleComparisonResult] = []
        gen_fitnesses = np.empty(self.population_size, dtype=np.float64)

        cfgs: list[ColumnDisorderConfig] = []
        for cand_idx in range(self.population_size):
            seed_rng = coordinate_hashed_rng(self.base_seed, "hunter_disorder_seed", self.zone, gen_idx, cand_idx)
            disorder_seed = int(seed_rng.integers(1, 2**31 - 1))
            cfgs.append(
                decode_latent_to_config(
                    latents[cand_idx],
                    self.envelope,
                    max_column_shape=max_shape,
                    disorder_seed=disorder_seed,
                )
            )

        raw_list = _eval_oracle_batch_linux(self.oracle_fn, cfgs, self.tier)

        for cand_idx, (cfg, raw_res) in enumerate(zip(cfgs, raw_list)):
            _, res = coerce_oracle_result(raw_res)

            # Enrich Zone A3 with dedicated Auger phase-space hook if exposed by @quantum-oracle
            extra = dict(res.extra_observables or {})
            extra["zone"] = self.zone
            extra["generation"] = gen_idx
            extra["candidate_index"] = cand_idx
            if self.zone == "A3" and self.auger_fn is not None and "auger_suppression_ratio" not in extra:
                try:
                    auger_metrics = dict(self.auger_fn(cfg, self.tier))
                    extra.update(auger_metrics)
                except Exception:
                    pass
            res.extra_observables = extra

            # Guarantee standardized surprise score J_anomaly is populated cleanly without mutating positive oracle output
            if not math.isfinite(float(res.j_anomaly_score)) or float(res.j_anomaly_score) < 0.0:
                res.j_anomaly_score = compute_standardized_j_anomaly(res)

            gen_results.append(res)
            gen_fitnesses[cand_idx] = compute_zone_search_fitness(self.zone, res)

        self._update_cma_es(latents, gen_fitnesses)
        self.gp_X = np.vstack([self.gp_X, latents])
        self.gp_y = np.concatenate([self.gp_y, gen_fitnesses])
        gen_best_j = max((float(r.j_anomaly_score) for r in gen_results), default=0.0)
        prev_max = float(self.best_j_per_gen[-1]) if self.best_j_per_gen.size > 0 else 0.0
        self.best_j_per_gen = np.concatenate(
            [self.best_j_per_gen, np.array([max(prev_max, gen_best_j)], dtype=np.float64)]
        )
        self.history.extend(gen_results)
        self.generation_idx = gen_idx + 1
        return gen_results

    def to_checkpoint_arrays(self) -> dict[str, np.ndarray]:
        """Export pure numeric (`allow_pickle=False`) NumPy state arrays for atomic `.ckpt.npz`."""
        return {
            "generation_idx": np.array([int(self.generation_idx)], dtype=np.int64),
            "cma_mean": np.ascontiguousarray(self.cma_mean, dtype=np.float64),
            "cma_sigma": np.array([float(self.cma_sigma)], dtype=np.float64),
            "cma_cov": np.ascontiguousarray(self.cma_cov, dtype=np.float64),
            "cma_sampler_version": np.array([self._cma_sampler_version], dtype=np.int64),
            "cma_p_sigma": np.ascontiguousarray(self.cma_p_sigma, dtype=np.float64),
            "cma_p_c": np.ascontiguousarray(self.cma_p_c, dtype=np.float64),
            "gp_X": np.ascontiguousarray(self.gp_X, dtype=np.float64),
            "gp_y": np.ascontiguousarray(self.gp_y, dtype=np.float64),
            "best_j_per_gen": np.ascontiguousarray(self.best_j_per_gen, dtype=np.float64),
        }

    def load_checkpoint_arrays(
        self,
        arrays: Mapping[str, np.ndarray],
        *,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        """Restore exact numeric CMA-ES + GP state and optional evaluated record history."""
        # Campaigns predating the symmetric square root used B D. Preserve
        # that draw convention when continuing their existing trajectories.
        version = int(np.asarray(arrays.get("cma_sampler_version", 1)).item())
        if version not in (1, 2):
            raise ValueError(f"Unknown CMA sampler version {version}")
        self._cma_sampler_version = version
        self.generation_idx = int(np.asarray(arrays["generation_idx"]).reshape(-1)[0])
        self.cma_mean = np.array(arrays["cma_mean"], dtype=np.float64, copy=True)
        self.cma_sigma = float(np.asarray(arrays["cma_sigma"]).reshape(-1)[0])
        self.cma_cov = np.array(arrays["cma_cov"], dtype=np.float64, copy=True)
        self.cma_p_sigma = np.array(arrays["cma_p_sigma"], dtype=np.float64, copy=True)
        self.cma_p_c = np.array(arrays["cma_p_c"], dtype=np.float64, copy=True)
        self.gp_X = np.array(arrays["gp_X"], dtype=np.float64, copy=True)
        self.gp_y = np.array(arrays["gp_y"], dtype=np.float64, copy=True)
        self.best_j_per_gen = np.array(arrays["best_j_per_gen"], dtype=np.float64, copy=True)
        if meta is not None and isinstance(meta.get("evaluated_records"), list):
            self.history = [coerce_oracle_result(rec)[1] for rec in meta["evaluated_records"]]

    @classmethod
    def from_checkpoint_arrays(
        cls,
        arrays: Mapping[str, np.ndarray],
        *,
        zone: str,
        tier: str = "cpu-ci",
        oracle_fn: Callable[..., OracleComparisonResult] | None = None,
        auger_fn: Callable[[ColumnDisorderConfig, str], Mapping[str, Any]] | None = None,
        population_size: int = 12,
        base_seed: int = 20261222,
        respect_tier_shape: bool = True,
        max_column_shape_override: tuple[int, int, int] | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> AnomalyExplorer:
        inst = cls(
            zone=zone,
            tier=tier,
            oracle_fn=oracle_fn,
            auger_fn=auger_fn,
            population_size=population_size,
            base_seed=base_seed,
            respect_tier_shape=respect_tier_shape,
            max_column_shape_override=max_column_shape_override,
        )
        inst.load_checkpoint_arrays(arrays, meta=meta)
        return inst

    def run(
        self,
        n_generations: int,
        *,
        ckpt_path: Path | str | None = None,
        resume: bool = True,
        interrupt_after_generation: int | None = None,
    ) -> list[OracleComparisonResult]:
        """Run up to `n_generations` with optional atomic `.ckpt.npz` persistence and `--resume`."""
        ckpt_obj = None
        if ckpt_path is not None:
            from kane3d.discovery.runner.checkpoint import AtomicGenerationCheckpoint

            spec_hash = hashlib.sha256(
                f"hunter:{self.zone}:{self.tier}:{self.population_size}:{self.base_seed}".encode("utf-8")
            ).hexdigest()
            ckpt_obj = AtomicGenerationCheckpoint(ckpt_path, spec_sha256=spec_hash)
            if resume and ckpt_obj.exists():
                loaded = ckpt_obj.load()
                if loaded is not None:
                    meta, arrs = loaded
                    self.load_checkpoint_arrays(arrs, meta=meta)

        while self.generation_idx < int(n_generations):
            self.step_generation()
            if ckpt_obj is not None:
                meta_payload = {
                    "zone": self.zone,
                    "tier": self.tier,
                    "completed_generations": int(self.generation_idx),
                    "total_generations": int(n_generations),
                    "complete": int(self.generation_idx) >= int(n_generations),
                    "evaluated_records": [r.to_dict() for r in self.history],
                }
                ckpt_obj.save(meta_payload, self.to_checkpoint_arrays())
            if interrupt_after_generation is not None and self.generation_idx == int(interrupt_after_generation):
                break

        return list(self.history)


# ---------------------------------------------------------------------------
# End-to-End Path A Multi-Zone Campaign & JSON Artifact Export
# ---------------------------------------------------------------------------

def select_stratified_top_anomalies(
    results_by_zone: Mapping[str, Sequence[Any]] | Sequence[Any],
    top_k: int = 10,
) -> list[Any]:
    """Select top-K anomalies via deterministic round-robin per-zone stratification.

    Prevents any single high-score zone from monopolizing all top-K discovery slots:
    when 4 zones are active and top_k=10, each zone receives at most ceil(10 / 4) = 3 slots.
    """
    k_cap = max(0, int(top_k))
    if k_cap == 0:
        return []

    grouped_raw: dict[str, list[tuple[Any, OracleComparisonResult]]] = {}
    if isinstance(results_by_zone, Mapping):
        for zone_key, items in results_by_zone.items():
            z_str = str(zone_key)
            bucket: list[tuple[Any, OracleComparisonResult]] = []
            for item in items:
                _, coerced = coerce_oracle_result(item)
                bucket.append((item, coerced))
            if bucket:
                grouped_raw[z_str] = bucket
    else:
        from kane3d.discovery.hunter.mdl_distiller import infer_zone_for_result

        for item in results_by_zone:
            z_tag, coerced = coerce_oracle_result(item)
            z_str = z_tag if z_tag is not None else infer_zone_for_result(coerced)
            grouped_raw.setdefault(z_str, []).append((item, coerced))

    if not grouped_raw:
        return []

    ranked_buckets: dict[str, list[tuple[Any, OracleComparisonResult]]] = {}
    for z_str, pairs in grouped_raw.items():
        ranked_buckets[z_str] = sorted(
            pairs,
            key=lambda pair: (
                float(pair[1].j_anomaly_score),
                compute_zone_search_fitness(z_str, pair[1]),
                -int(pair[1].config.seed),
            ),
            reverse=True,
        )

    # Order zones deterministically by their top candidate's j_anomaly_score descending, then zone key
    zone_order = sorted(
        ranked_buckets.keys(),
        key=lambda z: (-float(ranked_buckets[z][0][1].j_anomaly_score), z),
    )

    selected: list[Any] = []
    round_idx = 0
    while len(selected) < k_cap:
        added_in_round = False
        for z_str in zone_order:
            bucket = ranked_buckets[z_str]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx][0])
                added_in_round = True
                if len(selected) >= k_cap:
                    break
        if not added_in_round:
            break
        round_idx += 1

    return selected


def _passes_conservation_gates(res: OracleComparisonResult) -> bool:
    residuals = (
        res.unitarity_residual,
        res.hermiticity_residual,
        res.kirchhoff_current_residual,
        res.monomer_limit_residual,
    )
    return all(math.isfinite(float(r)) and 0.0 <= float(r) < PHYSICS_GATE_TOL for r in residuals)


def _sample_stiff_manifold_around_peak(
    zone: str,
    peak_cfg: ColumnDisorderConfig,
    oracle_fn: Callable[..., OracleComparisonResult],
    *,
    tier: str,
    max_shape: tuple[int, int, int],
    base_seed: int,
    rejected: list[dict[str, Any]] | None = None,
) -> list[OracleComparisonResult]:
    """Evaluate structured local stiff-manifold + multi-card/multi-L_z OOD sweeps around a discovered anomaly peak."""
    max_nx, max_ny, max_lz = max_shape
    nx = min(max_nx, max(1, peak_cfg.nx))
    ny = min(max_ny, max(1, peak_cfg.ny))
    # Span full allowed L_z up to 16-20 dots when max_lz >= 16 (never chop scout off at 12 dots!)
    cand_lzs = (6, 8, 12, 16, 20) if max_lz >= 16 else (6, 8, 10, 12)
    lz_set = {min(max_lz, l_val) for l_val in cand_lzs if l_val <= max_lz}
    lz_set.add(min(max_lz, max(2, int(peak_cfg.lz))))
    if max_lz >= 6:
        lz_set.add(max_lz)
    lz_grid = sorted(lz_set)

    probe_configs: list[ColumnDisorderConfig] = []
    idx = 0

    if zone == "A1":
        # Sweep neck_ratio & temperature across unpassivated HgTe Dirac-Kane surface-state columns up to
        # full max_lz (floor-free gc ~ 0.2-0.5 G0, zero Bernoulli trap lottery across L_z, top L_z held out for OOD)
        card_sha = canonical_material_card_sha256("HgTe")
        crn_seed_a1 = int((abs(int(base_seed)) % 997) + 7)
        for lz_v in lz_grid:
            for temp_k in (55.0, 90.0, 145.0, 230.0):
                for nr in (0.44, 0.50, 0.56):
                    idx += 1
                    raw = replace(
                        peak_cfg,
                        material="HgTe",
                        nx=max(nx, min(2, max_nx)),
                        ny=max(ny, min(2, max_ny)),
                        lz=lz_v,
                        dot_diameter_nm=6.5,
                        neck_ratio=nr,
                        sigma_e_eV=0.008,
                        p_intact=1.0,
                        throat_trap_fraction=0.0,
                        throat_trap_energy_eV=0.0,
                        unpassivated_surface_fraction=1.0,
                        temperature_K=temp_k,
                        fermi_energy_eV=0.06,
                        bias_V=0.04,
                        polaron_reorg_eV=0.004,
                        seed=crn_seed_a1,
                        card_sha256=card_sha,
                    ).to_dict()
                    probe_configs.append(ColumnDisorderConfig(**_clamp_to_material_lit_envelope("HgTe", raw)))
    elif zone == "A2":
        # Sweep step parity in {0, 1} & L_z up to full max_lz across PbSe (train) + PbS (OOD holdout card_sha256)
        # with matched intraband conduction-miniband Fermi placement across all 3 rock-salt QD sizes
        crn_seed_a2 = int((abs(int(base_seed)) % 997) + 11)
        for mat, d_nm, ef_val in (("PbSe", 5.5, 0.408), ("PbSe", 5.7, 0.396), ("PbS", 4.85, 0.456)):
            card_sha = canonical_material_card_sha256(mat)
            for lz_v in lz_grid:
                for par in (0, 1):
                    for nr in (0.50, 0.58):
                        idx += 1
                        raw = replace(
                            peak_cfg,
                            material=mat,
                            nx=max(nx, min(2, max_nx)),
                            ny=max(ny, min(2, max_ny)),
                            lz=lz_v,
                            dot_diameter_nm=d_nm,
                            neck_ratio=nr,
                            sigma_e_eV=0.008,
                            p_intact=0.99,
                            throat_trap_fraction=0.0,
                            unpassivated_surface_fraction=0.0,
                            biplane_step_parity=par,
                            temperature_K=90.0,
                            fermi_energy_eV=ef_val,
                            bias_V=0.05,
                            polaron_reorg_eV=0.010,
                            seed=crn_seed_a2,
                            card_sha256=card_sha,
                        ).to_dict()
                        probe_configs.append(ColumnDisorderConfig(**_clamp_to_material_lit_envelope(mat, raw)))
    elif zone == "A3":
        # Sweep dot_diameter_nm & neck_ratio across L_z up to full max_lz (top L_z held out for OOD)
        card_sha = canonical_material_card_sha256("HgTe")
        for lz_v in lz_grid:
            for d_nm in (5.6, 6.4, 7.2):
                for nr in (0.40, 0.48, 0.56, 0.64):
                    idx += 1
                    rng = coordinate_hashed_rng(base_seed, "manifold", zone, idx)
                    raw = replace(
                        peak_cfg,
                        material="HgTe",
                        nx=max(nx, min(2, max_nx)),
                        ny=max(ny, min(2, max_ny)),
                        lz=lz_v,
                        dot_diameter_nm=d_nm,
                        neck_ratio=nr,
                        sigma_e_eV=0.010,
                        p_intact=0.98,
                        temperature_K=90.0,
                        seed=int(rng.integers(1, 2**31 - 1)),
                        card_sha256=card_sha,
                    ).to_dict()
                    probe_configs.append(ColumnDisorderConfig(**_clamp_to_material_lit_envelope("HgTe", raw)))
    elif zone == "A4":
        # Sweep collective_boson_rank_m in (0, 1, 2, 4), temperature_K, and polaron_reorg_eV across full L_z
        # up to max_lz using 3 deterministic Common-Random-Number (CRN) disorder realizations so single-seed
        # narrowband monomer clustering does not corrupt unseen-L_z OOD evaluation.
        card_sha = canonical_material_card_sha256("CsPbBr3")
        for lz_v in lz_grid:
            for crn_off in (19, 137, 251):
                crn_seed_a4 = int(((abs(int(base_seed)) + crn_off) % 997) + 19)
                for rank_m in (0, 1, 2, 4):
                    for temp_k, e_pol in ((40.0, 0.035), (70.0, 0.055), (110.0, 0.075)):
                        idx += 1
                        raw = replace(
                            peak_cfg,
                            material="CsPbBr3",
                            nx=max(nx, min(2, max_nx)),
                            ny=max(ny, min(2, max_ny)),
                            lz=lz_v,
                            dot_diameter_nm=10.5,
                            neck_ratio=0.36,
                            sigma_e_eV=0.014,
                            p_intact=0.95,
                            temperature_K=temp_k,
                            fermi_energy_eV=1.18,
                            polaron_reorg_eV=e_pol,
                            fluence_uJ_cm2=60.0,
                            collective_boson_rank_m=rank_m,
                            seed=crn_seed_a4,
                            card_sha256=card_sha,
                        ).to_dict()
                        probe_configs.append(ColumnDisorderConfig(**_clamp_to_material_lit_envelope("CsPbBr3", raw)))

    raw_probe_results = _eval_oracle_batch_linux(oracle_fn, probe_configs, tier)
    out: list[OracleComparisonResult] = []
    for raw_res in raw_probe_results:
        _, res = coerce_oracle_result(raw_res)
        extra = dict(res.extra_observables or {})
        extra["zone"] = zone
        extra["sampling_phase"] = "stiff_manifold_probe"
        res.extra_observables = extra
        if _passes_conservation_gates(res):
            out.append(res)
        elif rejected is not None:
            rejected.append(res.to_dict())
    return out


def run_path_a_campaign(
    *,
    tier: str = "cpu-ci",
    zones: Sequence[str] = ("A1", "A2", "A3", "A4"),
    n_generations: int = 5,
    population_size: int = 12,
    base_seed: int = 20261222,
    oracle_fn: Callable[..., OracleComparisonResult] | None = None,
    respect_tier_shape: bool = True,
    max_column_shape_override: tuple[int, int, int] | None = None,
    ckpt_dir: Path | str | None = None,
    resume: bool = True,
    artifact_out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run Path A evolutionary anomaly exploration + bare-primitive MDL distillation across zones."""
    resolved_oracle = oracle_fn if oracle_fn is not None else resolve_oracle_callable()
    all_valid_results: list[OracleComparisonResult] = []
    valid_by_zone: dict[str, list[OracleComparisonResult]] = {}
    zone_summaries: dict[str, Any] = {}
    laws: list[BarePrimitiveMDLLaw] = []
    distiller = BarePrimitiveMDLDistiller(seed=base_seed)

    for zone in zones:
        ckpt_file = (Path(ckpt_dir) / f"hunter_zone_{zone}.ckpt.npz") if ckpt_dir is not None else None
        explorer = AnomalyExplorer(
            zone=zone,
            tier=tier,
            oracle_fn=resolved_oracle,
            population_size=population_size,
            base_seed=base_seed,
            respect_tier_shape=respect_tier_shape,
            max_column_shape_override=max_column_shape_override,
        )
        raw_zone_results = explorer.run(n_generations, ckpt_path=ckpt_file, resume=resume)
        valid_zone_results = [r for r in raw_zone_results if _passes_conservation_gates(r)]
        if not valid_zone_results:
            valid_zone_results = list(raw_zone_results)

        # Rank by zone-aware physical objective so Zone A4 highlights Pi_coop > 1 & Pi_dis > 1 superabsorption
        ranked_zone = sorted(
            valid_zone_results,
            key=lambda r: (compute_zone_search_fitness(zone, r), float(r.j_anomaly_score)),
            reverse=True,
        )
        top_zone = ranked_zone[0] if ranked_zone else None

        # Sample structured local stiff-manifold + OOD holdout realizations around the discovered anomaly peak
        manifold_results: list[OracleComparisonResult] = []
        if top_zone is not None:
            manifold_results = _sample_stiff_manifold_around_peak(
                zone,
                top_zone.config,
                resolved_oracle,
                tier=tier,
                max_shape=explorer.effective_max_column_shape,
                base_seed=base_seed,
            )

        combined_zone = valid_zone_results + manifold_results
        all_valid_results.extend(combined_zone)
        valid_by_zone[zone] = combined_zone

        ranked_combined = sorted(
            combined_zone,
            key=lambda r: (compute_zone_search_fitness(zone, r), float(r.j_anomaly_score)),
            reverse=True,
        )
        top_zone = ranked_combined[0] if ranked_combined else top_zone
        max_j_zone = max((float(r.j_anomaly_score) for r in combined_zone), default=0.0)
        n_gt10 = sum(1 for r in combined_zone if float(r.j_anomaly_score) > 10.0)

        distill_pool = manifold_results if len(manifold_results) >= 8 else combined_zone
        train_set, holdout_set = partition_train_and_ood_holdout(distill_pool)
        law = distiller.distill_zone_law(
            zone=zone,
            train_results=train_set,
            holdout_results=holdout_set,
        )
        laws.append(law)

        zone_summaries[zone] = {
            "zone": zone,
            "n_evaluations": len(combined_zone),
            "n_explorer_evaluations": len(raw_zone_results),
            "n_manifold_evaluations": len(manifold_results),
            "n_anomalies_above_10x": n_gt10,
            "max_j_anomaly_score": max_j_zone,
            "best_anomaly": top_zone.to_dict() if top_zone is not None else None,
            "top_3_anomalies": [r.to_dict() for r in ranked_combined[:3]],
            "distilled_mdl_law": law.to_dict(),
        }

    ranked_all = sorted(all_valid_results, key=lambda r: float(r.j_anomaly_score), reverse=True)
    max_unit = max((float(r.unitarity_residual) for r in all_valid_results), default=0.0)
    max_herm = max((float(r.hermiticity_residual) for r in all_valid_results), default=0.0)
    max_kirch = max((float(r.kirchhoff_current_residual) for r in all_valid_results), default=0.0)
    max_mono = max((float(r.monomer_limit_residual) for r in all_valid_results), default=0.0)

    payload: dict[str, Any] = {
        "schema": "kane3d.neoai.path_a_anomalies_and_mdl_laws.v1",
        "tier": tier,
        "provenance_tier": "SMOKE_PREVIEW" if tier in ("cpu-ci", "local-rtx4060-smoke") else tier,
        "base_seed": int(base_seed),
        "n_generations_per_zone": int(n_generations),
        "population_size": int(population_size),
        "total_oracle_evaluations": len(all_valid_results),
        "total_anomalies_above_10x": sum(1 for r in all_valid_results if float(r.j_anomaly_score) > 10.0),
        "global_max_j_anomaly_score": float(ranked_all[0].j_anomaly_score) if ranked_all else 0.0,
        "physics_gates": {
            "all_passed": max(max_unit, max_herm, max_kirch, max_mono) < PHYSICS_GATE_TOL,
            "max_unitarity_residual": max_unit,
            "max_hermiticity_residual": max_herm,
            "max_kirchhoff_current_residual": max_kirch,
            "max_monomer_limit_residual": max_mono,
        },
        "zones": zone_summaries,
        "top_anomalies": [
            r.to_dict() for r in select_stratified_top_anomalies(valid_by_zone, top_k=10)
        ],
        "mdl_laws": [law.to_dict() for law in laws],
    }

    if artifact_out_path is not None:
        out_p = Path(artifact_out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload
