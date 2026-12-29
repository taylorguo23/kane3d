"""Write the frozen atom-to-pixel v1 contract without an optics dependency."""
from __future__ import annotations

import hashlib
import json
import os
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from scipy.constants import c, electron_volt, epsilon_0, h

from kane3d import __version__

if TYPE_CHECKING:
    from kane3d.gpu_tb.kubo_optical_gpu import KuboOpticalResult
    from .cqd_superlattice_transport import SuperlatticeTransportReport


ATOM_TO_PIXEL_SCHEMA_VERSION = "kane3d.atom_to_pixel.v1"
ARRAY_KEYS = ("omega_eV", "sigma_re_S_m", "sigma_re_stderr_S_m", "alpha_cm1")
_REQUIRED = {
    "meta": ("material", "target_wavelength_um", "dot_diameter_nm", "gap_match_mode",
             "sigma_d_pct", "f_broken_pct", "temperature_K", "n_box_atoms", "n_active_atoms",
             "block_size_B", "disorder_seed"),
    "optical_kubo": ("kpm_moments_M", "n_random_vectors", "window_at_tmax",
                     "max_negative_ratio", "positivity_gate_passed", "e_g_core_eV",
                     "e_u_urbach_meV", "e_exciton_binding_eV"),
    "transport_miniband": ("eps_eff_optical", "eps_eff_static", "effective_gap_eV",
                           "m_e_eff", "m_h_eff", "electron_mobility_cm2_Vs", "hole_mobility_cm2_Vs"),
    "provenance": ("kane3d_version", "git_commit", "wheel_sha256", "gpu_name"),
}


def _section(name, values):
    if not isinstance(values, Mapping):
        raise ValueError(f"Gate G-HO1: {name} must be an object")
    missing = [k for k in _REQUIRED[name] if k not in values or values[k] is None]
    if missing:
        raise ValueError(f"Gate G-HO1: missing {name} fields: {missing}")
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in values.items()}


def compute_canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "payload_sha256"}
    data = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _spectra(optical, *raw):
    # Validate the measured spectrum independently of any producer-side flag.
    if any(a is None or np.iscomplexobj(a) for a in raw):
        raise ValueError("Gate G-PO1: require all four real spectra including stochastic errors")
    e, sigma, stderr, alpha = arrays = tuple(np.asarray(a, dtype=np.float64) for a in raw)
    if (e.ndim != 1 or e.size < 4 or any(a.shape != e.shape or not np.isfinite(a).all() for a in arrays)
            or np.any(e <= 0) or not np.all(np.diff(e) > 0) or np.any(stderr < 0)):
        raise ValueError("Gate G-PO1: require matching finite 1D spectra (>=4), positive increasing "
                         "energies and nonnegative standard errors")
    if optical["positivity_gate_passed"] is not True or not 0 <= float(optical["window_at_tmax"]) <= 1.e-3:
        raise ValueError("Gate G-PO1: failed positivity flag or window_at_tmax")
    peak = float(sigma.max())
    if (peak <= 0 or not 0 <= float(optical["max_negative_ratio"]) <= .005
            or -float(sigma.min()) / peak > .005):
        raise ValueError("Gate G-PO1: nonpositive peak or negative conductivity ratio exceeds 0.005")
    return dict(zip(ARRAY_KEYS, arrays))


def _validate_fields(payload, spectra):
    """Reject invalid metadata and check the conductivity-to-absorption conversion."""
    m, o = payload["meta"], payload["optical_kubo"]
    t, source = payload["transport_miniband"], payload["provenance"]

    def number(section, key, *, positive=False, integer=False, upper=None):
        value = section[key]
        if (type(value) not in (int, float) or (integer and type(value) is not int)
                or not math.isfinite(value) or value < 0 or (positive and value == 0)
                or (upper is not None and value > upper)):
            raise ValueError(f"Gate G-HO1: invalid {key}")

    for key in ("n_box_atoms", "n_active_atoms", "block_size_B"):
        number(m, key, integer=True, positive=True)
    if m["n_active_atoms"] > m["n_box_atoms"]:
        raise ValueError("Gate G-HO1: inconsistent atom counts")
    number(m, "disorder_seed", integer=True)
    for key in ("target_wavelength_um", "dot_diameter_nm", "temperature_K"):
        number(m, key, positive=True)
    number(m, "f_broken_pct", upper=100)
    number(m, "sigma_d_pct")
    number(o, "n_random_vectors", integer=True)
    # The dense exact trace uses neither random vectors nor KPM moments.
    number(o, "kpm_moments_M", integer=True, positive=o["n_random_vectors"] > 0)
    number(o, "e_g_core_eV", positive=True)
    for key in ("e_u_urbach_meV", "e_exciton_binding_eV", "window_at_tmax", "max_negative_ratio"):
        number(o, key)
    for key in _REQUIRED["transport_miniband"]:
        number(t, key, positive="mobility" not in key)
    for value in (m["material"], m["gap_match_mode"], *[source[k] for k in _REQUIRED["provenance"]]):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Gate G-HO1: missing identity or provenance")
    if (not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", source["git_commit"])
            or not re.fullmatch(r"[0-9a-fA-F]{64}", source["wheel_sha256"])):
        raise ValueError("Gate G-HO1: require a full commit ID and wheel SHA-256")

    sigma = spectra["sigma_re_S_m"]
    if o["n_random_vectors"] == 0 and np.any(spectra["sigma_re_stderr_S_m"]):
        raise ValueError("Gate G-PO1: exact trace cannot have stochastic error")
    measured = max(0.0, -float(sigma.min())) / float(sigma.max())
    if not math.isclose(o["max_negative_ratio"], measured, rel_tol=1e-6, abs_tol=1e-14):
        raise ValueError("Gate G-PO1: peak-relative negative ratio disagrees with samples")
    if np.any(sigma < -2 * spectra["sigma_re_stderr_S_m"]):
        raise ValueError("Gate G-PO1: negative conductivity exceeds two local standard errors")
    o.setdefault("refractive_index", math.sqrt(t["eps_eff_optical"]))
    number(o, "refractive_index", positive=True)
    expected = sigma / (100 * c * epsilon_0 * o["refractive_index"])
    if not np.allclose(spectra["alpha_cm1"], expected, rtol=1e-6, atol=1e-12):
        raise ValueError("Gate G-PO1: absorption and conductivity disagree")


def _vibration(line):
    # Accept both the serialized representation and a loss-line object.
    def get(key):
        return line.get(key) if isinstance(line, Mapping) else getattr(line, key, None)

    name = get("name")
    energy, wavelength = get("center_energy_eV"), get("center_wavelength_um")
    width, strength = get("gamma_eV"), get("delta_eps")
    if not name or width is None or strength is None or (energy is None and wavelength is None):
        raise ValueError("Gate G-HO1: incomplete vibrational line")
    hc = h * c * 1.e6 / electron_volt
    if energy is None and wavelength is not None and float(wavelength) > 0:
        energy = hc / float(wavelength)
    if energy is None or not float(energy) > 0 or not float(width) > 0:
        raise ValueError("Gate G-HO1: invalid vibration center or linewidth")
    if wavelength is None:
        wavelength = hc / float(energy)
    elif not np.isclose(float(wavelength) * float(energy), hc, rtol=1.e-6):
        raise ValueError("Gate G-HO1: inconsistent vibration energy and wavelength")
    return dict(name=str(name), center_energy_eV=float(energy), center_wavelength_um=float(wavelength),
                delta_eps=float(strength), gamma_eV=float(width))


def export_atom_to_pixel_handoff(
    output_dir: str | Path, stem: str = "atom_to_pixel", *,
    meta: Mapping[str, Any], optical_kubo_meta: Mapping[str, Any],
    omega_eV: np.ndarray, sigma_re_S_m: np.ndarray, sigma_re_stderr_S_m: np.ndarray,
    alpha_cm1: np.ndarray, transport_miniband: Mapping[str, Any], provenance: Mapping[str, Any],
    vibrational_lines: Sequence = (),
) -> tuple[Path, Path]:
    """Publish a fresh JSON/NPZ pair, returning their paths in that order.

    The JSON is the commit marker. Never overwrite a previous bundle or
    silently clip negative samples within the allowed stochastic band.
    """
    if not stem or stem in (".", "..") or "/" in stem or "\\" in stem:
        raise ValueError("Expected a filename stem, not a path")
    optical = _section("optical_kubo", optical_kubo_meta)
    spectra = _spectra(optical, omega_eV, sigma_re_S_m, sigma_re_stderr_S_m, alpha_cm1)
    meta = _section("meta", meta)
    payload = dict(schema_version=ATOM_TO_PIXEL_SCHEMA_VERSION, meta=meta,
                   optical_kubo=optical, vibrational=[_vibration(v) for v in vibrational_lines],
                   transport_miniband=_section("transport_miniband", transport_miniband),
                   provenance=_section("provenance", provenance))
    _validate_fields(payload, spectra)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest, archive = directory / f"{stem}.json", directory / f"{stem}.npz"
    with TemporaryDirectory(dir=directory) as staging:
        data = Path(staging) / archive.name
        np.savez_compressed(data, **spectra)
        with data.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        optical.update(arrays_npz_filename=archive.name, arrays_npz_sha256=digest,
                       n_energy_points=len(spectra["omega_eV"]))
        payload["payload_sha256"] = compute_canonical_payload_sha256(payload)
        doc = Path(staging) / manifest.name
        doc.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        # Both paths share a filesystem. Windows rename refuses an existing
        # destination and also works on volumes without hard-link support.
        publish = os.rename if os.name == "nt" else os.link
        publish(data, archive)
        try:
            publish(doc, manifest)
        except OSError:
            archive.unlink()
            raise
    return manifest, archive


def build_handoff_from_kubo_and_superlattice(
    kubo_result: KuboOpticalResult, transport_report: SuperlatticeTransportReport, *,
    output_dir: str | Path, stem: str = "atom_to_pixel", target_wavelength_um: float,
    gap_match_mode: str, n_active_atoms: int, block_size_B: int, kpm_moments_M: int,
    provenance: Mapping[str, Any], n_box_atoms: int | None = None,
    e_u_urbach_meV: float | None = None, vibrational_lines: Sequence = (),
) -> tuple[Path, Path]:
    """Export solver objects; supply run metadata not recorded by the time-domain Kubo solver.

    Only an exact full trace has zero sampling error by construction. A
    missing stochastic error estimate or unavailable Urbach fit is not zero.
    """
    from .cqd_superlattice_transport import get_cqd_material_baseline

    k, r = kubo_result, transport_report
    r.to_photodiode_tcad_handoff()  # Enforce transport domain, neutrality, f-sum and KCL gates.
    spec = r.spec
    # Kubo n_atoms may count padded sites or even basis states.
    if n_box_atoms is None:
        raise ValueError("Supply the physical n_box_atoms from the geometry")
    for key, value in (("material", spec.material), ("disorder_seed", spec.seed),
                       ("dot_diameter_nm", spec.core_diameter_nm)):
        if hasattr(k, key) and getattr(k, key) != value:
            raise ValueError(f"Kubo and transport disagree on {key}")
    if k.temperature_K != spec.temperature_K:
        raise ValueError("Kubo and transport temperatures must match")
    mat = get_cqd_material_baseline(spec.material)
    meta = dict(material=spec.material, target_wavelength_um=target_wavelength_um,
                dot_diameter_nm=spec.core_diameter_nm, gap_match_mode=gap_match_mode,
                sigma_d_pct=100 * spec.size_polydispersity_frac,
                f_broken_pct=100 * spec.broken_neck_fraction, temperature_K=spec.temperature_K,
                n_box_atoms=n_box_atoms,
                n_active_atoms=n_active_atoms, block_size_B=block_size_B, disorder_seed=spec.seed)
    optical = dict(kpm_moments_M=kpm_moments_M, n_random_vectors=k.n_random,
                   window_at_tmax=k.window_at_tmax, max_negative_ratio=k.max_negative_ratio,
                   positivity_gate_passed=k.positivity_gate_passed,
                   e_g_core_eV=r.single_dot_quasiparticle_gap_eV,
                   e_u_urbach_meV=r.urbach_energy_meV if e_u_urbach_meV is None else e_u_urbach_meV,
                   e_exciton_binding_eV=r.single_dot_exciton_binding_eV)
    transport = dict(eps_eff_optical=r.eps_eff_optical, eps_eff_static=r.eps_eff_static,
                     effective_gap_eV=r.effective_gap_eV, m_e_eff=mat.m_e_eff, m_h_eff=mat.m_h_eff,
                     electron_mobility_cm2_Vs=r.electron_mobility_cm2_Vs,
                     hole_mobility_cm2_Vs=r.hole_mobility_cm2_Vs)
    for key in ("refractive_index", "axis", "broadening_eV", "lineshape", "cell_volume_A3", "backend"):
        if getattr(k, key, None) is not None:
            optical[key] = getattr(k, key)
    if not k.exact_full_trace and k.sigma_re_stderr_S_m is None:
        raise ValueError("Gate G-PO1: missing stochastic errors")
    if bool(k.exact_full_trace) != (k.n_random == 0):
        raise ValueError("Inconsistent stochastic and exact Kubo metadata")
    stderr = k.sigma_re_stderr_S_m
    if stderr is None and k.exact_full_trace and k.n_random == 0:
        stderr = np.zeros_like(k.sigma_re_S_m)
    return export_atom_to_pixel_handoff(
        output_dir, stem, meta=meta, optical_kubo_meta=optical, omega_eV=k.omega_eV,
        sigma_re_S_m=k.sigma_re_S_m, sigma_re_stderr_S_m=stderr, alpha_cm1=k.alpha_cm1,
        transport_miniband=transport, provenance={**provenance, "kane3d_version": __version__},
        vibrational_lines=vibrational_lines,
    )
