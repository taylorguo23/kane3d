"""Stateless Studio scene evaluation and discrete total-atom governance."""
from __future__ import annotations

import inspect
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from kane3d.gpu_tb.qd_geometries import build_2d_qdsl_mask, build_qdsl_mask
from kane3d.gpu_tb.qd_geometries_necked import (
    TOPOLOGY_BOND_VECTORS,
    VALID_NECK_MODES,
    EpitaxialNeckDiagnostics,
    evaluate_epitaxial_bond_sdf_nm,
    resolve_epitaxial_qdsl_geometry,
)
from kane3d.hamiltonians.materials_library import (
    get_perovskite_card,
    get_rocksalt_card,
    get_zb_card,
)
from kane3d.observables.auger_and_exciton import (
    MATERIAL_EPS_INF,
    compute_brus_exciton_correction,
)
from kane3d.system.hardware_governor import (
    GPUDeviceInfo,
    VALID_SOLVER_BACKENDS,
    clamp_workbench_params,
    compute_simulation_limits,
    compute_tiled_cell_count,
    probe_compute_device,
)
from kane3d.web.structure_parsers import parse_atomic_structure_text

_FINITE_TOPOLOGIES = frozenset(("single_qd", "finite_qd"))
_PEROVSKITE_TOPOLOGIES = frozenset(("perovskite", "perovskite_cube", "perovskite_pm3m"))
VALID_STUDIO_TOPOLOGIES = frozenset(TOPOLOGY_BOND_VECTORS.keys()) | _FINITE_TOPOLOGIES | _PEROVSKITE_TOPOLOGIES

_FCC_ANION_BASIS = np.array(
    [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
    dtype=np.float64,
)
_ZB_BASIS_8 = np.vstack([_FCC_ANION_BASIS, _FCC_ANION_BASIS + 0.25])
_RS_BASIS_8 = np.vstack([_FCC_ANION_BASIS, np.mod(_FCC_ANION_BASIS + np.array([0.5, 0.0, 0.0]), 1.0)])
_BUILD_2D_HAS_NECK_MODE = "neck_mode" in inspect.signature(build_2d_qdsl_mask).parameters
_BUILD_QDSL_HAS_NECK_MODE = "neck_mode" in inspect.signature(build_qdsl_mask).parameters


def _require_positive_finite(val: Any, label: str, *, allow_zero: bool = False) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{label} must be a finite number, not bool.")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {label}: {val!r}.") from exc
    if not math.isfinite(out) or (out < 0.0 if allow_zero else out <= 0.0):
        op = ">=" if allow_zero else ">"
        raise ValueError(f"{label} must be finite and {op} 0, got {val!r}.")
    return out


def _card_meta(name: str, core: str, shell: Optional[str] = None) -> Dict[str, Any]:
    if core.startswith("CsPb"):
        core_card = get_perovskite_card(core)
    elif core in ("PbS", "PbSe", "PbTe"):
        core_card = get_rocksalt_card(core)
    else:
        core_card = get_zb_card(core)
    a0_values = core_card.a0_A
    raw_a0 = next(iter(a0_values.values())) if isinstance(a0_values, dict) else a0_values
    if raw_a0 is None:
        raise ValueError(f"Material {core!r} has no lattice constant.")
    a0 = float(raw_a0)
    meta: Dict[str, Any] = {
        "name": name,
        "core": core,
        "shell": shell,
        "a0_A": a0,
        "lattice_type": core_card.lattice_type,
        "bulk_gap_eV": float(core_card.reference_eg_eV),
        "eps_inf": float(MATERIAL_EPS_INF[core]),
        "has_soc": bool(getattr(core_card, "has_soc", True)),
        "conf_alpha_eV_nm2": 0.0,
        "conf_d0_nm": 0.0,
    }
    if name == "HgTe/CdTe":
        meta.update(conf_alpha_eV_nm2=11.68, conf_d0_nm=1.35)
    return meta


MATERIAL_CARDS_META: Dict[str, Dict[str, Any]] = {
    "HgTe/CdTe": _card_meta("HgTe/CdTe", "HgTe", "CdTe"),
    "CdSe/ZnS": _card_meta("CdSe/ZnS", "CdSe", "ZnS"),
    "InAs/ZnS": _card_meta("InAs/ZnS", "InAs", "ZnS"),
    "PbS/CdS": _card_meta("PbS/CdS", "PbS", "CdS"),
    "PbSe": _card_meta("PbSe", "PbSe"),
    "PbTe": _card_meta("PbTe", "PbTe"),
    "CsPbBr3": _card_meta("CsPbBr3", "CsPbBr3"),
    "CsPbI3": _card_meta("CsPbI3", "CsPbI3"),
    "CsPbCl3": _card_meta("CsPbCl3", "CsPbCl3"),
}


def _positive_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        result = int(value)
        return result if result > 0 else default
    except (TypeError, ValueError, OverflowError):
        return default


def _resolve_topology(params: Mapping[str, Any]) -> str:
    for key in ("topology", "qdsl_geometry", "geometry"):
        val = params.get(key)
        if val is None:
            continue
        if not isinstance(val, str):
            raise ValueError(f"Studio {key} must be a string, got {val!r}.")
        cleaned = val.strip().lower()
        if not cleaned:
            continue
        if cleaned not in VALID_STUDIO_TOPOLOGIES:
            raise ValueError(f"Unsupported Studio topology: {val!r}.")
        return cleaned
    if (
        params.get("perovskite_n_uc") is not None
        and params.get("n_uc") is None
        and params.get("core_diameter_nm") is None
    ):
        return "perovskite_pm3m"
    return "sc_necked"


def _resolve_qdsl_diagnostics(
    params: Mapping[str, Any], topology: str, material: str, n_uc: int
) -> EpitaxialNeckDiagnostics:
    if topology not in TOPOLOGY_BOND_VECTORS:
        raise ValueError(f"Unsupported QDSL topology: {topology!r}.")
    raw_mode = params.get("neck_mode")
    if raw_mode is not None and not isinstance(raw_mode, str):
        raise ValueError(f"Unsupported neck_mode: {raw_mode!r}.")
    mode = (raw_mode or "epitaxial_contact").strip().lower() or "epitaxial_contact"
    if mode not in VALID_NECK_MODES:
        raise ValueError(f"Unsupported neck_mode: {mode!r}.")
    meta = MATERIAL_CARDS_META[material]
    return resolve_epitaxial_qdsl_geometry(
        topology=topology,
        core_diameter_nm=params.get("core_diameter_nm", 3.4),
        shell_thickness_nm=params.get("shell_thickness_nm", 0.4),
        neck_diameter_nm=params.get("neck_diameter_nm", 1.4),
        a0_A=params.get("a0_A", meta["a0_A"]),
        n_uc=n_uc,
        max_n_uc=n_uc,
        neck_mode=mode,
        max_meniscus_gap_uc=params.get("max_meniscus_gap_uc", 1.0),
    )


def _count_discrete_fcc_sites(
    *,
    n_uc: int,
    a0_nm: float,
    lattice_type: str,
    diag_obj: Optional[EpitaxialNeckDiagnostics] = None,
    sphere_radius_nm: Optional[float] = None,
) -> int:
    """Count exact discrete zincblende/rocksalt sites inside the SDF (dot + shell + necks).

    Because post-mask coordination pruning can only remove dangling 0-coordination sites,
    the unpruned discrete SDF site count is a strict conservative upper bound on the
    final active-atom count while remaining exact for closed shells and necked QDSLs.
    """
    basis = _RS_BASIS_8 if lattice_type == "rocksalt" else _ZB_BASIS_8
    L_nm = float(n_uc) * a0_nm
    grid_1d = np.arange(n_uc, dtype=np.float64)
    gy, gz = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    # Stream across x-planes so memory is O(n_uc^2) even at large GPU n_uc
    py = (gy[..., None] + basis[None, None, :, 1]) * a0_nm - 0.5 * L_nm
    py -= np.round(py / L_nm) * L_nm
    pz = (gz[..., None] + basis[None, None, :, 2]) * a0_nm - 0.5 * L_nm
    pz -= np.round(pz / L_nm) * L_nm

    total_sites = 0
    tol_nm = 1e-7
    for ix in range(n_uc):
        px = (float(ix) + basis[None, None, :, 0]) * a0_nm - 0.5 * L_nm
        px -= np.round(px / L_nm) * L_nm
        dx = np.broadcast_to(px, py.shape)
        if diag_obj is not None:
            sdf = evaluate_epitaxial_bond_sdf_nm(
                dx, py, pz, r_dot_nm=float(diag_obj.r_dot_eff_nm), diag=diag_obj
            )
            total_sites += int(np.count_nonzero(sdf <= tol_nm))
        else:
            assert sphere_radius_nm is not None
            r2 = dx * dx + py * py + pz * pz
            total_sites += int(np.count_nonzero(r2 <= (sphere_radius_nm + tol_nm) ** 2))
    return max(1, min(total_sites, 8 * (n_uc ** 3)))


def _discrete_cell_atoms_and_core_diameter(
    params: Mapping[str, Any],
    diag_obj: Optional[EpitaxialNeckDiagnostics],
    topology: str,
    n_uc: int,
    material: str,
) -> Tuple[int, float]:
    """Return ``(conservative_discrete_atoms_per_cell, resolved_core_diameter_nm)``."""
    meta = MATERIAL_CARDS_META[material]
    a0_A = _require_positive_finite(params.get("a0_A", meta["a0_A"]), "a0_A")
    a0_nm = a0_A * 0.1
    lattice_type = str(meta["lattice_type"])
    raw_core_d = _require_positive_finite(params.get("core_diameter_nm", 3.4), "core_diameter_nm")
    raw_shell_t = _require_positive_finite(
        params.get("shell_thickness_nm", 0.0), "shell_thickness_nm", allow_zero=True
    )

    if topology in TOPOLOGY_BOND_VECTORS:
        assert diag_obj is not None
        n_eff = int(diag_obj.n_uc)
        single_dot_sites = _count_discrete_fcc_sites(
            n_uc=n_eff,
            a0_nm=float(diag_obj.a0_nm),
            lattice_type=lattice_type,
            diag_obj=diag_obj,
        )
        if topology == "honeycomb_2d":
            raw_hc = params.get("honeycomb_cell")
            if raw_hc is None:
                hc_cell = "orthorhombic_4dot"
            elif isinstance(raw_hc, str):
                hc_cell = raw_hc.strip().lower() or "orthorhombic_4dot"
            else:
                raise ValueError(f"Invalid honeycomb_cell: {raw_hc!r}.")
            if hc_cell not in ("orthorhombic_4dot", "rectangular_2dot"):
                raise ValueError(f"Unsupported honeycomb_cell: {raw_hc!r}.")
            dots_per_cell = 4 if hc_cell == "orthorhombic_4dot" else 2
        else:
            hc_cell = "orthorhombic_4dot"
            dots_per_cell = 1
        unit = dots_per_cell * single_dot_sites

        # Center-aware unpruned production-mask upper bound for 2D slabs (both explicit n_eff
        # and auto-repeat slab boxes, covering orthorhombic_4dot / rectangular_2dot / truncated_cube)
        if topology in ("square_2d", "honeycomb_2d") and n_eff <= 24:
            dot_shp = str(params.get("dot_shape") or "truncated_cube").strip().lower()
            trunc_q = float(params.get("truncation_q", 0.45))
            buck_nm = _require_positive_finite(
                params.get("buckling_nm", 0.0), "buckling_nm", allow_zero=True
            )
            d_core_eff_nm = 2.0 * float(diag_obj.r_core_eff_nm)
            t_shell_eff_nm = float(diag_obj.shell_thickness_eff_nm)
            # In legacy build_2d_qdsl_mask, neck_diameter_nm is core-neck waist before adding t_shell
            d_neck_legacy_nm = max(0.0, 2.0 * (float(diag_obj.r_neck_eff_nm) - t_shell_eff_nm))
            d_neck_epi_nm = 2.0 * float(diag_obj.r_neck_eff_nm)
            kw_2d: Dict[str, Any] = {
                "geometry": topology,
                "core_diameter_nm": d_core_eff_nm,
                "shell_thickness_nm": t_shell_eff_nm,
                "dot_shape": dot_shp,
                "truncation_q": trunc_q,
                "buckling_nm": buck_nm,
                "honeycomb_cell": hc_cell,
                "a_ref_A": a0_A,
                "lattice": "rocksalt" if lattice_type == "rocksalt" else "zincblende",
                "mark_surface_sites": False,
                "min_coordination": 0,
            }
            if _BUILD_2D_HAS_NECK_MODE:
                kw_2d["neck_mode"] = diag_obj.neck_mode
                kw_2d["neck_diameter_nm"] = (
                    d_neck_legacy_nm if diag_obj.neck_mode == "legacy_cylinder" else d_neck_epi_nm
                )
            else:
                kw_2d["neck_diameter_nm"] = (
                    d_neck_legacy_nm if diag_obj.neck_bridged else 0.0
                )
            m_fixed = build_2d_qdsl_mask(n=(n_eff, n_eff, n_eff), **kw_2d)
            unit = max(unit, int(m_fixed.n_active_atoms))
            if "n_uc" not in params or params.get("n_uc") is None:
                m_auto = build_2d_qdsl_mask(n=None, **kw_2d)
                unit = max(unit, int(m_auto.n_active_atoms))
        elif topology in ("sc_necked", "110_edge") and diag_obj.neck_mode == "legacy_cylinder" and n_eff <= 24:
            d_core_eff_nm = 2.0 * float(diag_obj.r_core_eff_nm)
            t_shell_eff_nm = float(diag_obj.shell_thickness_eff_nm)
            d_neck_legacy_nm = max(0.0, 2.0 * (float(diag_obj.r_neck_eff_nm) - t_shell_eff_nm))
            kw_3d: Dict[str, Any] = {
                "geometry": topology,
                "n": n_eff,
                "core_diameter_nm": d_core_eff_nm,
                "shell_thickness_nm": t_shell_eff_nm,
                "neck_diameter_nm": d_neck_legacy_nm,
                "a_ref_A": a0_A,
                "lattice": "rocksalt" if lattice_type == "rocksalt" else "zincblende",
                "mark_surface_sites": False,
                "min_coordination": 0,
            }
            if _BUILD_QDSL_HAS_NECK_MODE:
                kw_3d["neck_mode"] = "legacy_cylinder"
            m_3d = build_qdsl_mask(**kw_3d)
            unit = max(unit, int(m_3d.n_active_atoms))

        resolved_core_d = 2.0 * float(diag_obj.r_core_eff_nm)
    elif topology in _PEROVSKITE_TOPOLOGIES:
        unit = 5 * (n_uc ** 3)
        resolved_core_d = float(n_uc) * a0_nm if "core_diameter_nm" not in params else min(raw_core_d, float(n_uc) * a0_nm)
    else:
        perovskite = material.startswith("CsPb")
        basis = 5 if perovskite else 8
        box_atoms = basis * (n_uc ** 3)
        max_r_box = 0.5 * float(n_uc) * a0_nm
        if not perovskite and "core_diameter_nm" in params:
            r_core_req = 0.5 * raw_core_d
            r_out_req = r_core_req + raw_shell_t
            if r_out_req > max_r_box and r_out_req > 0.0:
                scale = max_r_box / r_out_req
                r_core_eff = r_core_req * scale
                r_out_eff = max_r_box
            else:
                r_core_eff = r_core_req
                r_out_eff = r_out_req
            unit = _count_discrete_fcc_sites(
                n_uc=n_uc,
                a0_nm=a0_nm,
                lattice_type=lattice_type,
                sphere_radius_nm=max(r_out_eff, 0.25 * a0_nm),
            )
            resolved_core_d = 2.0 * r_core_eff
        else:
            unit = box_atoms
            resolved_core_d = min(raw_core_d, 2.0 * max_r_box)

    explicit = _positive_int(params.get("active_atoms_per_cell"), 0)
    return max(unit, explicit), resolved_core_d


def evaluate_studio_scene_and_audit(
    params: Mapping[str, Any],
    *,
    mock_gpus: Optional[Sequence[GPUDeviceInfo]] = None,
    override_host_params: Optional[Tuple[int, float, float]] = None,
) -> Dict[str, Any]:
    """Evaluate a scene without mutating parameters or process-global state."""
    if not isinstance(params, Mapping):
        raise ValueError("Studio parameters must be a mapping.")
    requested = params.get("requested_device") or params.get("compute_device") or "auto"
    profile = probe_compute_device(
        str(requested), mock_gpus=mock_gpus, override_host_params=override_host_params
    )
    limits = compute_simulation_limits(profile)
    material = str(params.get("material") or params.get("material_preset") or "HgTe/CdTe")
    if material not in MATERIAL_CARDS_META:
        raise ValueError(f"Unknown Studio material: {material!r}.")
    upload = params.get("upload")
    structure_text = params.get("structure_text")
    filename = params.get("filename")
    if structure_text is None and isinstance(upload, Mapping):
        structure_text = upload.get("content")
        if filename is None:
            filename = upload.get("filename")
    if filename is None:
        filename = "structure.xyz"
    is_upload = str(params.get("active_source") or "").strip().lower() == "upload" or structure_text is not None
    topology = _resolve_topology(params)
    working: Dict[str, Any] = dict(params)
    working["material"] = material
    working["topology"] = topology
    working["active_source"] = "upload" if is_upload else "parametric"
    working["a0_A"] = MATERIAL_CARDS_META[material]["a0_A"]
    parsed = None
    if structure_text is not None:
        if not isinstance(filename, str):
            raise ValueError("Uploaded structure filename must be a string.")
        if not isinstance(structure_text, str):
            raise ValueError("Uploaded structure content must be a string.")
        parsed = parse_atomic_structure_text(filename, structure_text)
        working["uploaded_n_atoms"] = len(parsed.atoms)
        working["active_atoms_per_cell"] = len(parsed.atoms)
    clamped, warnings = clamp_workbench_params(working, limits)
    render_cap = min(
        _positive_int(clamped.get("max_render_primitives"), limits.max_render_primitives),
        limits.max_render_primitives,
    )
    geometry: Dict[str, Any] = {}
    uploaded_n = 0
    blocked = False
    is_perovskite = topology in _PEROVSKITE_TOPOLOGIES
    if is_upload:
        raw_count = clamped.get("uploaded_n_atoms")
        uploaded_n = _positive_int(raw_count, 0)
        blocked = uploaded_n == 0 or uploaded_n > limits.max_active_atoms
        per_cell = uploaded_n
        required_total = uploaded_n
        permitted_total = 0 if blocked else uploaded_n
        tiling = 1
        tiled = 1
        n_uc = 2
        if parsed is not None and parsed.bounding_diameter_nm > 0.0 and "core_diameter_nm" not in clamped:
            d_eff = float(parsed.bounding_diameter_nm)
        else:
            d_eff = float(clamped.get("core_diameter_nm", 3.4))
        if parsed is not None:
            preview = list(parsed.atoms)
            if len(preview) > render_cap:
                preview = preview[:render_cap]
                warnings.append("Uploaded preview decimated to the hardware render-primitive budget.")
            geometry.update(
                filename=parsed.filename,
                format_name=parsed.format_name,
                species_counts=parsed.species_counts,
                bounding_diameter_nm=parsed.bounding_diameter_nm,
                preview_atoms=preview,
                preview_atom_count=len(preview),
            )
        if blocked:
            warnings.append(
                "Uploaded structure exceeds or lacks a verified active-atom budget; solver blocked. "
                "Mount a CUDA GPU or downsample the uploaded structure to fit max_active_atoms."
            )
    else:
        if is_perovskite:
            n_uc = int(clamped.get("perovskite_n_uc", min(4, limits.max_perovskite_n_uc)))
        else:
            n_uc = int(clamped.get("n_uc", min(6, limits.max_n_uc)))
        tiling = 1 if topology in _FINITE_TOPOLOGIES else int(clamped.get("periodic_tiling", 1))
        tiled = compute_tiled_cell_count(topology, tiling)
        diag_obj = (
            _resolve_qdsl_diagnostics(clamped, topology, material, n_uc)
            if topology in TOPOLOGY_BOND_VECTORS
            else None
        )
        if diag_obj is not None:
            n_uc = int(diag_obj.n_uc)
            geometry = diag_obj.to_dict()
        per_cell, d_eff = _discrete_cell_atoms_and_core_diameter(
            clamped, diag_obj, topology, n_uc, material
        )
        required_total = per_cell * tiled
        while required_total > limits.max_active_atoms and (tiling > 1 or n_uc > 2):
            if tiling > 1:
                tiling -= 1
            else:
                n_uc -= 1
            if topology in TOPOLOGY_BOND_VECTORS:
                diag_obj = _resolve_qdsl_diagnostics(clamped, topology, material, n_uc)
                n_uc = int(diag_obj.n_uc)
                geometry = diag_obj.to_dict()
            per_cell, d_eff = _discrete_cell_atoms_and_core_diameter(
                clamped, diag_obj, topology, n_uc, material
            )
            tiled = compute_tiled_cell_count(topology, tiling)
            required_total = per_cell * tiled
        blocked = required_total > limits.max_active_atoms
        if blocked:
            warnings.append(
                "Minimum supercell exceeds the hardware active-atom budget; solver blocked. "
                "Mount a CUDA GPU or reduce active_atoms_per_cell."
            )
            permitted_total = 0
        else:
            permitted_total = required_total
        if is_perovskite:
            clamped["perovskite_n_uc"] = n_uc
        else:
            clamped["n_uc"] = n_uc
        clamped["periodic_tiling"] = tiling
        clamped["effective_core_diameter_nm"] = d_eff

    geometry["effective_core_diameter_nm"] = d_eff
    clamped["topology"] = topology
    clamped["solver_blocked_by_governor"] = blocked
    clamped["active_atoms_per_cell"] = per_cell
    clamped["max_render_primitives"] = render_cap

    meta = MATERIAL_CARDS_META[material]
    gap = float(meta["bulk_gap_eV"])
    alpha = float(meta["conf_alpha_eV_nm2"])
    d0 = float(meta["conf_d0_nm"])
    if alpha > 0.0:
        sp_gap = max(0.0, gap + alpha / ((d_eff + d0) ** 2))
        brus_shift: Optional[float] = float(
            compute_brus_exciton_correction(d_eff, meta["eps_inf"])["net_shift_eV"]
        )
        brus: Optional[float] = max(0.0, sp_gap + brus_shift)
    else:
        brus_shift = None
        brus = None

    audit = {
        "active_source": "upload" if is_upload else "parametric",
        "topology": topology,
        "neck_mode": str(clamped.get("neck_mode") or "epitaxial_contact"),
        "n_uc": n_uc,
        "periodic_tiling": tiling,
        "tiled_cell_count": tiled,
        "active_atoms_per_cell": per_cell,
        "active_atoms_tiled": permitted_total,
        "required_active_atoms_per_cell": per_cell,
        "required_active_atoms_tiled": required_total,
        "effective_core_diameter_nm": d_eff,
        "uploaded_n_atoms": uploaded_n,
        "max_active_atoms": limits.max_active_atoms,
        "max_render_primitives": render_cap,
        "solver_blocked_by_governor": blocked,
        "compute_device": profile.device_id,
        "backend": clamped["backend"],
        "material": material,
        "bulk_gap_eV": gap,
        "bulk_gap_is_semimetal": gap < 0.0,
        "brus_shift_eV": brus_shift,
        "screened_brus_gap_eV": brus,
        "conf_alpha_eV_nm2": alpha,
        "conf_d0_nm": d0,
    }
    if is_perovskite:
        audit["perovskite_n_uc"] = n_uc
    return {
        "ok": True,
        "hardware": profile.to_dict(),
        "limits": limits.to_dict(),
        "params": clamped,
        "geometry": geometry,
        "audit": audit,
        "warnings": warnings,
    }
