"""kane3d Interactive Web Workbench (Streamlit + Plotly, EN / 中文).

Launch via ``kane3d ui [--port 8501]`` or ``streamlit run src/kane3d/web/app.py``.
The backend helper ``run_workbench_simulation(params_dict)`` is decoupled from
Streamlit/Plotly so it runs cleanly in headless environments and unit tests.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from kane3d.geometry.fields import SUPPORTED_MORPHOLOGIES, generate_composition_field
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
from kane3d.materials.database import (
    Kane8Material,
    check_ellipticity,
    get_material_pair,
    hgte_bandgap_T,
)
from kane3d.observables.optics import (
    compute_optical_absorption,
    compute_spatial_localization,
    project_band_character,
)
from kane3d.schema.spec import GeometrySpec, SimulationSpec, SolverSpec
from kane3d.solvers.pw_solvers import interpolate_k_path, solve_k_path
from kane3d.topology.invariants import compute_high_k_spurious_weight, compute_kramers_splitting

HC_EV_UM: float = 1.239841984

PRESET_LABELS: Dict[str, str] = {
    "hgte_cdte_novik_2005": "Novik 2005 (PRB 72, 035321)",
    "hgte_cdte_beugeling_2026": "Beugeling 2026 (kdotpy, Ep=21 eV)",
}

DEFAULT_WORKBENCH_PARAMS: Dict[str, Any] = {
    "material_preset": "hgte_cdte_novik_2005",
    "morphology": "200_cage",
    "a_nm": 14.0,
    "xbar": 0.25,
    "w_inter_nm": 0.6,
    "pw_cutoff_M": 4,
    "ordering": "burt_foreman",
    "include_strain": True,
    "precision": "c64_ritz128",
    "temperature_K": 0.0,
    "num_bands": 16,
    "grid_n": 32,
    "points_per_segment": 4,
    "workers": 0,
    "include_intraband": False,
    "fermi_shift_eV": 0.0,
    "qw_well_nm": None,
    "qd_radius_nm": None,
}

# Bilingual UI strings: key -> (English, 中文)
_I18N: Dict[str, Tuple[str, str]] = {
    "title": ("kane3d — 3D 8-Band Kane k·p Interactive Workbench", "kane3d — 三维八带 Kane k·p 交互式工作台"),
    "subtitle": (
        "Spurious-free Burt–Foreman + 3D Eshelby Pikus–Bir strain engine for HgTe/CdTe nanostructures",
        "无伪态 Burt–Foreman 算符排序 + 三维 Eshelby Pikus–Bir 应变 HgTe/CdTe 纳米结构引擎",
    ),
    "sidebar_header": ("Simulation Parameters", "模拟参数设置"),
    "preset": ("Material Preset", "材料参数集"),
    "morphology": ("3D Morphology", "三维几何形貌"),
    "a_nm": ("Supercell Period a (nm)", "超胞周期 a (nm)"),
    "xbar": ("Mean Barrier Fraction x̄", "平均势垒组分 x̄"),
    "qw_well": ("QW Well Thickness d (nm)", "量子阱厚度 d (nm)"),
    "qd_diam": ("QD Diameter D (nm)", "量子点直径 D (nm)"),
    "w_inter": ("Interface Width w_inter (nm)", "界面过渡宽度 w_inter (nm)"),
    "pw_M": ("Plane-Wave Cutoff M", "平面波截断阶数 M"),
    "ordering": ("Operator Ordering", "哈密顿算符排序"),
    "strain": ("3D Eshelby Pikus–Bir Strain", "启用三维 Eshelby Pikus–Bir 应变"),
    "precision": ("Eigensolver Precision", "本征求解精度"),
    "temp_K": ("Temperature T (K)", "温度 T (K)"),
    "intraband": ("Include Intraband Drude α(ω)", "包含带内 Drude 吸收 α(ω)"),
    "fermi_shift": ("Fermi Shift ΔE_F (eV, doping)", "费米能级偏移 ΔE_F (eV，掺杂)"),
    "tab1": ("1. 3D Structure & Strain", "1. 三维结构与应变场"),
    "tab2": ("2. Band Structure & Character", "2. 能带结构与轨道权重"),
    "tab3": ("3. Optical Absorption & Localization", "3. 光吸收谱与空间局域化"),
    "tab4": ("4. Loop 1–2 Audit & Export", "4. Loop 1–2 审计与导出"),
    "iso_title": ("3D Composition Isosurface χ(r) = 0.5", "三维组分等值面 χ(r) = 0.5"),
    "slice_chi": ("Mid-Plane χ(x, y, 0)", "中平面组分 χ(x, y, 0)"),
    "slice_tr": ("Hydrostatic Tr(ε) (%)", "静水应变 Tr(ε) (%)"),
    "slice_tet": ("Tetragonal ε_zz−½(ε_xx+ε_yy) (%)", "四方畸变应变 (%)"),
    "band_title": ("Band Dispersion (Colored by Γ₆ s-like Weight)", "电子能带色散（颜色映射 Γ₆ s 轨道权重）"),
    "direct_gap": ("Direct Gap (Γ)", "Γ 点直接带隙"),
    "indirect_gap": ("Indirect Gap", "间接带隙"),
    "cutoff_lam": ("Cutoff λ (Γ)", "截止波长 λ (Γ)"),
    "wall_time": ("Solve Time", "求解耗时"),
    "opt_e_title": ("Optical Absorption α(ħω) at Γ", "Γ 点光吸收系数 α(ħω)"),
    "opt_lam_title": ("Optical Absorption α(λ) (SWIR–LWIR)", "短波–长波红外光吸收 α(λ)"),
    "loc_title": ("Real-Space Localization at Γ (Core / Interface / Wall)", "Γ 点态空间局域化（核区 / 界面 / 势垒墙）"),
    "audit_ellip": ("Loop-1 Veprek–Steiger–Witzigmann Continuum Ellipticity Audit", "Loop-1 连续介质椭圆性审计"),
    "audit_gates": ("Loop-2 Numerical Verification Gates", "Loop-2 数值收敛与无伪态硬性门禁"),
    "pass_badge": ("PASS — Spurious-Free Certified", "通过 — 无伪态认证"),
    "fail_badge": ("FAIL — Gate Exceeded", "未通过 — 超出阈值"),
    "dl_yaml": ("Download Reproducible YAML Spec", "一键下载可复现 YAML 配置"),
    "dl_json": ("Download Summary JSON", "下载计算摘要 JSON"),
}


def _tr(lang: str, key: str) -> str:
    return _I18N[key][0 if lang == "en" else 1]


def _apply_temperature(
    core: Kane8Material, wall: Kane8Material, temperature_K: float
) -> Tuple[Kane8Material, Kane8Material]:
    t_k = float(temperature_K)
    if t_k <= 0.0:
        return core, wall
    deg_c = hgte_bandgap_T(t_k, 0.0) - hgte_bandgap_T(0.0, 0.0)
    deg_w = hgte_bandgap_T(t_k, 1.0) - hgte_bandgap_T(0.0, 1.0)
    return (
        replace(core, eg_eV=core.eg_eV + deg_c, temperature_K=t_k),
        replace(wall, eg_eV=wall.eg_eV + deg_w, temperature_K=t_k),
    )


def _identify_gap_edges(
    energies_k0: np.ndarray, gamma6_k0: np.ndarray, sigma_eV: float
) -> Tuple[int, int, float, float, float]:
    e0 = np.asarray(energies_k0, dtype=np.float64)
    if e0.size < 2:
        val = float(e0[0]) if e0.size else 0.0
        return 0, 0, val, val, 0.0
    best_i = min(max(0, int(np.searchsorted(e0, sigma_eV)) - 1), e0.size - 2)
    best_score = -1.0
    lo_m, hi_m = float(np.min(e0)) + 1e-4, float(np.max(e0)) - 1e-4
    for i in range(e0.size - 1):
        gap = float(e0[i + 1] - e0[i])
        mid = 0.5 * (float(e0[i]) + float(e0[i + 1]))
        if gap > 5e-4 and lo_m <= mid <= hi_m and -0.20 <= mid <= 0.55:
            score = gap + (0.04 if (gamma6_k0[i + 1] - gamma6_k0[i]) > 0.25 else 0.0)
            if score > best_score:
                best_score, best_i = score, i
    vbm, cbm = float(e0[best_i]), float(e0[best_i + 1])
    return best_i, best_i + 1, vbm, cbm, max(0.0, cbm - vbm)


def run_workbench_simulation(params_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run a complete kane3d workbench simulation without requiring Streamlit or Plotly."""
    t0 = time.perf_counter()
    cfg = dict(DEFAULT_WORKBENCH_PARAMS)
    if params_dict:
        cfg.update(params_dict)

    preset = str(cfg["material_preset"])
    morph = str(cfg["morphology"])
    if morph not in SUPPORTED_MORPHOLOGIES:
        raise ValueError(f"Unsupported morphology '{morph}'. Supported: {SUPPORTED_MORPHOLOGIES}")

    a_nm = float(cfg["a_nm"])
    xbar = float(cfg["xbar"])
    if morph == "cdte_antidot":
        xbar = min(xbar, 0.50)
    elif morph == "triple_neck":
        xbar = min(xbar, 0.60)

    w_inter_nm = float(cfg["w_inter_nm"])
    pw_M = int(cfg["pw_cutoff_M"])
    ordering = str(cfg["ordering"])
    include_strain = bool(cfg["include_strain"])
    precision = str(cfg["precision"])
    temperature_K = float(cfg.get("temperature_K", 0.0))
    grid_n = int(cfg.get("grid_n", 32))
    num_bands = int(cfg.get("num_bands", 16))
    pps = max(2, int(cfg.get("points_per_segment", 4)))
    workers = int(cfg.get("workers", 0))
    include_intraband = bool(cfg.get("include_intraband", False))
    fermi_shift_eV = float(cfg.get("fermi_shift_eV", 0.0))

    qw_well_nm = cfg.get("qw_well_nm")
    qd_radius_nm = cfg.get("qd_radius_nm")
    if morph == "1d_qw" and qw_well_nm is None:
        qw_well_nm = max(1.0, min(a_nm - 1.0, a_nm * (1.0 - xbar)))
    if morph in ("spherical_qd", "tetrahedral_qd") and qd_radius_nm is not None:
        qd_radius_nm = float(qd_radius_nm)

    strain_mode = ("epitaxial_001" if morph == "1d_qw" else "eshelby_3d") if include_strain else "none"
    if morph == "1d_qw":
        default_lbls, default_pts = ["Γ", "X", "M"], [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.25, 0.25, 0.0]]
        sigma_eV, e_win = 0.0, (-0.40, 0.45)
    elif morph in ("spherical_qd", "tetrahedral_qd"):
        default_lbls, default_pts = ["Γ", "X", "M"], [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]]
        sigma_eV, e_win = 0.10, (-0.45, 1.15)
    else:
        default_lbls = ["Γ", "X", "M", "R", "Γ"]
        default_pts = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0]]
        sigma_eV, e_win = 0.07, (-0.25, 0.40)

    k_labels = list(cfg.get("k_path_labels") or default_lbls)
    k_points = list(cfg.get("k_path_points") or default_pts)

    geom_spec = GeometrySpec(
        morphology=morph, a_nm=a_nm, xbar=xbar, w_inter_nm=w_inter_nm, grid_n=grid_n,
        qw_well_nm=float(qw_well_nm) if qw_well_nm is not None else None,
        qd_radius_nm=float(qd_radius_nm) if qd_radius_nm is not None else None,
    )
    solver_spec = SolverSpec(
        backend="kane8_pw", ordering=ordering, include_strain=include_strain,
        strain_mode=strain_mode, pw_cutoff_M=pw_M, num_bands=num_bands,
        sigma_eV=sigma_eV, e_window_eV=e_win, precision=precision,
        workers=workers, tol=1e-8, max_spurious_weight_gate=0.02,
    )
    sim_spec = SimulationSpec(
        name=f"workbench_{morph}_a{a_nm:.1f}nm_M{pw_M}", material_preset=preset,
        geometry=geom_spec, solver=solver_spec, k_path_labels=k_labels,
        k_path_points=k_points, points_per_segment=pps, compute_optics=True,
    )

    core_base, wall_base = get_material_pair(preset)
    core_mat, wall_mat = _apply_temperature(core_base, wall_base, temperature_K)
    rep_core = check_ellipticity(core_mat, ordering=ordering)
    rep_wall = check_ellipticity(wall_mat, ordering=ordering)

    comp = generate_composition_field(geom_spec)
    model = PlaneWaveKane8(
        comp_field=comp, core_mat=core_mat, wall_mat=wall_mat, M=pw_M,
        ordering=ordering, include_strain=include_strain, strain_mode=strain_mode,
    )

    k_frac, k_dist, k_lbl_full = interpolate_k_path(k_points, labels=k_labels, points_per_segment=pps)
    res = solve_k_path(model, k_frac, solver_spec, k_labels=k_lbl_full, k_dist=k_dist)
    char = project_band_character(res.eigenvectors, model.n_pw, layout=model.layout)

    vbm_i, cbm_i, vbm_g, cbm_g, direct_gap = _identify_gap_edges(res.energies[0], char["gamma6"][0], sigma_eV)
    mid_g = 0.5 * (vbm_g + cbm_g)
    local_vbms, local_cbms = [vbm_g], [cbm_g]
    for ki in range(1, res.energies.shape[0]):
        ek = res.energies[ki][np.isfinite(res.energies[ki])]
        if ek.size >= 2:
            diffs, mids = np.diff(ek), 0.5 * (ek[:-1] + ek[1:])
            cand = np.flatnonzero((mids >= min(vbm_g, mid_g) - 0.15) & (mids <= max(cbm_g, mid_g) + 0.15) & (diffs > 1e-4))
            if cand.size > 0:
                bk = int(cand[np.argmax(diffs[cand])])
                local_vbms.append(float(ek[bk]))
                local_cbms.append(float(ek[bk + 1]))
    indirect_gap = max(0.0, float(min(local_cbms)) - float(max(local_vbms)))
    cutoff_um = (HC_EV_UM / direct_gap) if direct_gap > 1e-4 else float("inf")

    loc0 = compute_spatial_localization(res.eigenvectors[0], model.n_vecs, comp.field_x, layout=model.layout)

    fermi_eV = 0.5 * (vbm_g + cbm_g) + fermi_shift_eV
    vx, vy, vz = model.velocity_matrices(k_frac[0])
    e_span = max(0.55, float(np.max(res.energies[0]) - np.min(res.energies[0])) + 0.10)
    photon_grid = np.linspace(0.03, min(1.8, e_span), 260)
    opt = compute_optical_absorption(
        res.energies[0], res.eigenvectors[0], vx, vy, vz, fermi_eV=fermi_eV,
        photon_eV_grid=photon_grid, broadening_eV=0.015, polarization=(1.0, 0.0, 0.0),
        cell_volume_nm3=model.a_nm**3, include_intraband=include_intraband,
        temperature_K=max(0.0, temperature_K),
    )
    a_ratio = opt["alpha_cm1"] / np.where(opt["sigma_re_S_m"] > 0.0, opt["sigma_re_S_m"], 1.0)
    alpha_inter = np.where(opt["sigma_re_S_m"] > 0.0, opt["sigma_interband_S_m"] * a_ratio, 0.0)
    alpha_intra = np.where(opt["sigma_re_S_m"] > 0.0, opt["sigma_intraband_S_m"] * a_ratio, 0.0)
    wavelength_um = HC_EV_UM / np.maximum(photon_grid, 1e-6)

    outer_w, fd8_w = compute_high_k_spurious_weight(
        res.eigenvectors, model.n_vecs, k_frac, model.a_nm, fd_ref_N=8, layout=model.layout
    )
    max_outer = float(np.nanmax(outer_w)) if outer_w.size else 0.0
    max_fd8 = float(np.nanmax(fd8_w)) if fd8_w.size else 0.0
    max_spurious = max(max_outer, max_fd8)
    max_res = float(np.nanmax(res.residuals)) if res.residuals.size else 0.0
    max_kramers = float(compute_kramers_splitting(res.energies[0]))
    res_limit = 1e-5 if precision == "c64_ritz128" else 1e-6
    spurious_limit = float(solver_spec.max_spurious_weight_gate)
    loop2_passed = (max_res <= res_limit) and (max_kramers <= 1e-5) and (max_spurious < spurious_limit)

    n_g = comp.field_x.shape[0]
    mid = n_g // 2
    coords_nm = (np.arange(n_g, dtype=np.float64) + 0.5) * (a_nm / n_g) - 0.5 * a_nm
    step = max(1, int(np.ceil(n_g / 18.0)))
    chi_3d_coarse = comp.field_x[::step, ::step, ::step]
    coords_coarse_nm = coords_nm[::step]

    if model.strain_field is not None:
        tr_slice = 100.0 * model.strain_field.trace[:, :, mid]
        tet_slice = 100.0 * model.strain_field.biaxial_tetragonal[:, :, mid]
        strain_diag = dict(model.strain_field.diagnostics)
        eq_res = float(strain_diag.get("equilibrium_residual", 0.0))
    else:
        tr_slice = np.zeros_like(comp.field_x[:, :, mid])
        tet_slice = np.zeros_like(comp.field_x[:, :, mid])
        strain_diag, eq_res = {"mode": "none", "equilibrium_residual": 0.0}, 0.0

    spec_dict = sim_spec.to_dict()
    spec_dict["solver"]["e_window_eV"] = list(spec_dict["solver"]["e_window_eV"])
    spec_yaml = yaml.safe_dump(spec_dict, sort_keys=False)

    return {
        "spec": spec_dict,
        "spec_yaml": spec_yaml,
        "temperature_K": temperature_K,
        "structure": {
            "morphology": morph, "a_nm": a_nm, "xbar": comp.xbar,
            "coords_nm": coords_nm, "coords_coarse_nm": coords_coarse_nm,
            "field_x_slice_xy": comp.field_x[:, :, mid], "field_x_3d_coarse": chi_3d_coarse,
            "strain_trace_slice_xy": tr_slice, "strain_tet_slice_xy": tet_slice,
            "strain_diagnostics": strain_diag,
        },
        "bands": {
            "k_frac": k_frac, "k_dist": k_dist, "k_labels": k_lbl_full,
            "energies_eV": res.energies, "gamma6": char["gamma6"],
            "gamma8_hh": char["gamma8_hh"], "gamma8_lh": char["gamma8_lh"],
            "gamma8": char["gamma8"], "gamma7": char["gamma7"],
            "vbm_idx": vbm_i, "cbm_idx": cbm_i, "vbm_gamma_eV": vbm_g, "cbm_gamma_eV": cbm_g,
            "direct_gap_eV": direct_gap, "indirect_gap_eV": indirect_gap, "cutoff_um": cutoff_um,
        },
        "optics": {
            "photon_eV": photon_grid, "wavelength_um": wavelength_um,
            "alpha_total_cm1": opt["alpha_cm1"], "alpha_inter_cm1": alpha_inter,
            "alpha_intra_cm1": alpha_intra, "fermi_eV": fermi_eV,
            "transitions": opt["transitions"][:20],
            "core_weight": loc0["core_weight"], "interface_weight": loc0["interface_weight"],
            "wall_weight": loc0["wall_weight"], "ipr": loc0["ipr"],
        },
        "audit": {
            "ellipticity_core": asdict(rep_core), "ellipticity_wall": asdict(rep_wall),
            "n_pw": model.n_pw, "dim": model.dim,
            "max_residual": max_res, "residual_limit": res_limit, "max_kramers_eV": max_kramers,
            "max_outer_weight": max_outer, "max_fd8_weight": max_fd8,
            "max_spurious_weight": max_spurious, "spurious_gate_limit": spurious_limit,
            "spurious_gate_passed": bool(max_spurious < spurious_limit),
            "loop2_passed": bool(loop2_passed), "equilibrium_residual": eq_res,
            "timing_s": float(time.perf_counter() - t0),
        },
    }


def _summary_json(out: Dict[str, Any]) -> str:
    b, a = out["bands"], out["audit"]
    return json.dumps(
        {
            "spec": out["spec"],
            "temperature_K": out["temperature_K"],
            "direct_gap_eV": b["direct_gap_eV"],
            "indirect_gap_eV": b["indirect_gap_eV"],
            "cutoff_um": b["cutoff_um"] if np.isfinite(b["cutoff_um"]) else None,
            "audit": a,
        },
        indent=2,
    )


def render_app() -> None:
    """Render the interactive bilingual Streamlit + Plotly workbench."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st

    st.set_page_config(page_title="kane3d Workbench", layout="wide")
    lang = "en" if st.sidebar.radio("Language / 语言", ["English", "中文"], horizontal=True) == "English" else "zh"
    T = lambda k: _tr(lang, k)

    st.title(T("title"))
    st.caption(T("subtitle"))

    with st.sidebar:
        st.header(T("sidebar_header"))
        preset = st.selectbox(T("preset"), list(PRESET_LABELS), format_func=lambda k: PRESET_LABELS[k])
        morph = st.selectbox(T("morphology"), list(SUPPORTED_MORPHOLOGIES), index=0)
        a_def = 24.0 if morph == "1d_qw" else (12.0 if "qd" in morph else 14.0)
        a_nm = st.slider(T("a_nm"), 6.0, 30.0, float(a_def), 0.5)

        qw_well_nm: Optional[float] = None
        qd_radius_nm: Optional[float] = None
        if morph == "1d_qw":
            qw_well_nm = st.slider(T("qw_well"), 2.0, min(14.0, a_nm - 2.0), 6.3, 0.1)
            xbar = 1.0 - qw_well_nm / a_nm
        elif morph in ("spherical_qd", "tetrahedral_qd"):
            qd_radius_nm = 0.5 * st.slider(T("qd_diam"), 3.0, min(14.0, 0.85 * a_nm), 6.0, 0.5)
            xbar = 0.5
        else:
            x_max = 0.48 if morph == "cdte_antidot" else (0.58 if morph == "triple_neck" else 0.75)
            xbar = st.slider(T("xbar"), 0.08, x_max, min(0.25, x_max), 0.01)

        w_inter_nm = st.slider(T("w_inter"), 0.1, 1.5, 0.1 if morph == "1d_qw" else 0.6, 0.05)
        m_min, m_max, m_def = (8, 32, 20) if morph == "1d_qw" else (2, 5, 4)
        pw_M = st.slider(T("pw_M"), m_min, m_max, m_def, 1)
        ordering = st.radio(
            T("ordering"), ["burt_foreman", "symmetric"], horizontal=True,
            format_func=lambda x: "Burt–Foreman" if x == "burt_foreman" else "Symmetric",
        )
        include_strain = st.toggle(T("strain"), value=True)
        precision = st.radio(T("precision"), ["c64_ritz128", "c128"], horizontal=True)
        temp_K = st.slider(T("temp_K"), 0.0, 300.0, 0.0, 25.0)
        include_intraband = st.checkbox(T("intraband"), value=False)
        fermi_shift = st.slider(T("fermi_shift"), -0.25, 0.25, 0.0, 0.01)

    @st.cache_data(show_spinner=True)
    def _cached_run(params_json: str) -> Dict[str, Any]:
        return run_workbench_simulation(json.loads(params_json))

    params = {
        "material_preset": preset, "morphology": morph, "a_nm": a_nm, "xbar": xbar,
        "w_inter_nm": w_inter_nm, "pw_cutoff_M": pw_M, "ordering": ordering,
        "include_strain": include_strain, "precision": precision, "temperature_K": temp_K,
        "include_intraband": include_intraband, "fermi_shift_eV": fermi_shift,
        "qw_well_nm": qw_well_nm, "qd_radius_nm": qd_radius_nm,
    }
    out = _cached_run(json.dumps(params, sort_keys=True))
    s_d, b_d, o_d, a_d = out["structure"], out["bands"], out["optics"], out["audit"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(T("direct_gap"), f"{b_d['direct_gap_eV']*1e3:.2f} meV", f"{b_d['direct_gap_eV']:.4f} eV")
    c2.metric(T("indirect_gap"), f"{b_d['indirect_gap_eV']*1e3:.2f} meV")
    c3.metric(T("cutoff_lam"), f"{b_d['cutoff_um']:.2f} µm" if np.isfinite(b_d["cutoff_um"]) else "∞")
    c4.metric(T("wall_time"), f"{a_d['timing_s']:.2f} s", f"dim={a_d['dim']} ({a_d['n_pw']} PW)")

    tab1, tab2, tab3, tab4 = st.tabs([T("tab1"), T("tab2"), T("tab3"), T("tab4")])

    with tab1:
        col_iso, col_sl = st.columns([1.05, 1.35])
        cc = s_d["coords_coarse_nm"]
        gx, gy, gz = np.meshgrid(cc, cc, cc, indexing="ij")
        fig_iso = go.Figure(
            data=go.Isosurface(
                x=gx.ravel(), y=gy.ravel(), z=gz.ravel(), value=s_d["field_x_3d_coarse"].ravel(),
                isomin=0.45, isomax=0.55, surface_count=2, opacity=0.65, colorscale="Tealrose",
                caps=dict(x_show=False, y_show=False, z_show=False),
            )
        )
        fig_iso.update_layout(
            title=T("iso_title"), height=460, margin=dict(l=0, r=0, t=38, b=0),
            scene=dict(xaxis_title="x (nm)", yaxis_title="y (nm)", zaxis_title="z (nm)"),
        )
        col_iso.plotly_chart(fig_iso, use_container_width=True)

        fig_sl = make_subplots(
            rows=1, cols=3, horizontal_spacing=0.09,
            subplot_titles=(T("slice_chi"), T("slice_tr"), T("slice_tet")),
        )
        xy = s_d["coords_nm"]
        fig_sl.add_trace(go.Heatmap(x=xy, y=xy, z=s_d["field_x_slice_xy"].T, colorscale="Viridis", showscale=False), 1, 1)
        fig_sl.add_trace(go.Heatmap(x=xy, y=xy, z=s_d["strain_trace_slice_xy"].T, colorscale="RdBu_r", zmid=0.0, showscale=False), 1, 2)
        fig_sl.add_trace(go.Heatmap(x=xy, y=xy, z=s_d["strain_tet_slice_xy"].T, colorscale="Picnic", zmid=0.0, showscale=True), 1, 3)
        fig_sl.update_layout(height=460, margin=dict(l=10, r=10, t=42, b=10))
        col_sl.plotly_chart(fig_sl, use_container_width=True)

    with tab2:
        kd, kl, E = b_d["k_dist"], b_d["k_labels"], b_d["energies_eV"]
        g6, g8h, g8l, g7 = b_d["gamma6"], b_d["gamma8_hh"], b_d["gamma8_lh"], b_d["gamma7"]
        fig_b = go.Figure()
        for bi in range(E.shape[1]):
            fig_b.add_trace(
                go.Scatter(
                    x=kd, y=E[:, bi], mode="lines+markers", showlegend=False,
                    line=dict(color="rgba(55,65,81,0.45)", width=1.4),
                    marker=dict(
                        size=7, color=g6[:, bi], colorscale="RdBu_r", cmin=0.0, cmax=1.0,
                        showscale=(bi == 0), colorbar=dict(title="Γ₆ s-weight") if bi == 0 else None,
                    ),
                    customdata=np.stack([g6[:, bi], g8h[:, bi], g8l[:, bi], g7[:, bi]], axis=-1),
                    hovertemplate=(
                        f"Band {bi}<br>E = %{{y:.4f}} eV<br>"
                        "Γ₆ = %{customdata[0]:.3f} | Γ₈(HH) = %{customdata[1]:.3f}<br>"
                        "Γ₈(LH) = %{customdata[2]:.3f} | Γ₇ = %{customdata[3]:.3f}<extra></extra>"
                    ),
                )
            )
        t_pos = [kd[i] for i, lbl in enumerate(kl) if lbl]
        t_lbl = [lbl for lbl in kl if lbl]
        for tp in t_pos:
            fig_b.add_vline(x=tp, line_dash="dot", line_color="rgba(148,163,184,0.6)")
        fig_b.update_layout(
            title=T("band_title"), height=510,
            xaxis=dict(tickmode="array", tickvals=t_pos, ticktext=t_lbl, title="k-path"),
            yaxis=dict(title="Energy (eV)"),
        )
        st.plotly_chart(fig_b, use_container_width=True)

    with tab3:
        col_o1, col_o2 = st.columns(2)
        fig_oe = go.Figure()
        fig_oe.add_trace(go.Scatter(x=o_d["photon_eV"], y=o_d["alpha_inter_cm1"], name="Interband α(ω)", line=dict(width=2.3, color="#2563eb")))
        if include_intraband:
            fig_oe.add_trace(go.Scatter(x=o_d["photon_eV"], y=o_d["alpha_intra_cm1"], name="Intraband Drude", line=dict(width=2.0, dash="dash", color="#dc2626")))
        fig_oe.update_layout(title=T("opt_e_title"), xaxis_title="Photon Energy ħω (eV)", yaxis_title="α (cm⁻¹)", height=390)
        col_o1.plotly_chart(fig_oe, use_container_width=True)

        mlam = (o_d["wavelength_um"] >= 0.8) & (o_d["wavelength_um"] <= 15.0)
        fig_ol = go.Figure()
        fig_ol.add_trace(go.Scatter(x=o_d["wavelength_um"][mlam], y=o_d["alpha_total_cm1"][mlam], name="Total α(λ)", line=dict(width=2.3, color="#059669")))
        fig_ol.update_layout(title=T("opt_lam_title"), xaxis_title="Wavelength λ (µm)", yaxis_title="α (cm⁻¹)", height=390)
        col_o2.plotly_chart(fig_ol, use_container_width=True)

        b_idx = [f"B{i} ({b_d['energies_eV'][0, i]:+.3f} eV)" for i in range(len(o_d["core_weight"]))]
        fig_loc = go.Figure([
            go.Bar(name="Core (x<0.2)", x=b_idx, y=100.0 * o_d["core_weight"], marker_color="#1d4ed8"),
            go.Bar(name="Interface (0.2≤x≤0.8)", x=b_idx, y=100.0 * o_d["interface_weight"], marker_color="#f59e0b"),
            go.Bar(name="Wall (x>0.8)", x=b_idx, y=100.0 * o_d["wall_weight"], marker_color="#64748b"),
        ])
        fig_loc.update_layout(title=T("loc_title"), barmode="stack", yaxis_title="Probability Weight (%)", height=350)
        st.plotly_chart(fig_loc, use_container_width=True)

    with tab4:
        st.subheader(T("audit_gates"))
        (st.success if a_d["loop2_passed"] else st.error)(
            f"{'🟢' if a_d['loop2_passed'] else '🔴'} {T('pass_badge' if a_d['loop2_passed'] else 'fail_badge')}"
        )
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("High-k Spurious (<2%)", f"{100.0*a_d['max_spurious_weight']:.3f}%", "PASS" if a_d["spurious_gate_passed"] else "FAIL")
        g2.metric("Max Residual (eV)", f"{a_d['max_residual']:.2e}")
        g3.metric("Kramers Split (eV)", f"{a_d['max_kramers_eV']:.2e}")
        g4.metric("Eshelby ||∇·σ||", f"{a_d['equilibrium_residual']:.2e}")

        st.subheader(T("audit_ellip"))
        st.table([
            {
                "Material": rep["material_name"],
                "1 + 2F": round(rep["conduction_curvature"], 3),
                "γ₁ − 2γ₂": round(rep["axial_hh_margin"], 3),
                "γ₁ − 2γ₃": round(rep["diag_111_margin"], 3),
                "Min Symbol Eig": round(rep["min_principal_symbol_eig"], 3),
                "Elliptic": "PASS" if rep["is_elliptic"] else "FAIL",
            }
            for rep in (a_d["ellipticity_core"], a_d["ellipticity_wall"])
        ])

        d1, d2 = st.columns(2)
        d1.download_button(T("dl_yaml"), data=out["spec_yaml"], file_name=f"{out['spec']['name']}.yaml", mime="text/yaml")
        d2.download_button(T("dl_json"), data=_summary_json(out), file_name=f"{out['spec']['name']}_summary.json", mime="application/json")
        with st.expander("YAML SimulationSpec Preview"):
            st.code(out["spec_yaml"], language="yaml")


if __name__ == "__main__":
    render_app()
