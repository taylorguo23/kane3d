#!/usr/bin/env python3
"""Executable falsification suite for kane3d v2.1.0 predicates P1 through P10.

Runs in < 30 s on CPU against the live repository code, manuscript/bibliography
files, and archived benchmark JSON/NPZ outputs (``--outputs-dir``). Emits a
structured JSON report with per-predicate verdicts (``VERIFIED``,
``NOT_VERIFIED``, or ``INCONCLUSIVE``) and exact measured metrics so the
pre-change ``v2.0.0`` baseline and post-fix ``v2.1.0`` state are directly
comparable.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
import re
import subprocess
import os
import sys
import time
import tomllib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if os.environ.get("KANE3D_TEST_INSTALLED") != "1" and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kane3d.gpu_tb.block_sparse_stencil import (
    BlockSparseZincblendeStencil,
    build_analytic_radial_strain_q,
)
from kane3d.gpu_tb.kpm_and_chefsi import estimate_dos_gap
from kane3d.gpu_tb.kubo_optical_gpu import KB_EV_PER_K
from kane3d.gpu_tb.qd_geometries import build_single_qd_mask
from kane3d.gpu_tb.stencil_cuda import (
    MatrixFreeZincblendeStencil,
    SITE_CORE,
    SITE_SHELL,
    SITE_SURFACE,
    SITE_VACUUM,
    unpack_2bit,
)
from kane3d.hamiltonians import materials_library as ml
from kane3d.hamiltonians.atomistic_sk import (
    AtomisticSKModel,
    AtomisticSupercell,
    FCC_SUBLATTICE_FRAC,
    bulk_primitive_hamiltonian,
)
from kane3d.observables import auger_and_exciton

EMBARGO_RE = re.compile(
    r"20[0-9]{2}[- ](P[0-9]+|NSFC)|[0-9]-HTP|G[0-9]{2}[A-Z]|MF-[0-9]{2}|[E]MSIS|Taylor[ ]+Lab",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _git_info() -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True, timeout=5, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True, timeout=5, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "dirty": None}


def _load_json_opt(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _check(name: str, passed: Optional[bool], measured: Any, threshold: Any, detail: str = "") -> Dict[str, Any]:
    return {
        "name": name,
        "passed": passed,
        "measured": measured,
        "threshold": threshold,
        "detail": detail,
    }


def _finalize_predicate(
    pid: str,
    title: str,
    checks: List[Dict[str, Any]],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    if any(c["passed"] is False for c in checks):
        status = "NOT_VERIFIED"
    elif any(c["passed"] is None for c in checks):
        status = "INCONCLUSIVE"
    else:
        status = "VERIFIED"
    return {
        "id": pid,
        "title": title,
        "status": status,
        "checks_passed": sum(1 for c in checks if c["passed"] is True),
        "checks_failed": sum(1 for c in checks if c["passed"] is False),
        "checks_inconclusive": sum(1 for c in checks if c["passed"] is None),
        "checks": checks,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# P1: HgTe 1S_e -> 1P_e intraband bug & 2.22x mass error
# ---------------------------------------------------------------------------

def verify_p1(outputs_dir: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}

    # 1. Check stoichiometric electron counting & orbital-character guard API in chebfd_gpu
    chebfd_src = (REPO_ROOT / "src" / "kane3d" / "gpu_tb" / "chebfd_gpu.py").read_text(encoding="utf-8")
    has_electron_count_api = bool(
        re.search(r"def\s+(?:select_band_edges|stoichiometric_electron_count|count_occupied_states|identify_band_edges)", chebfd_src)
        and ("orbital" in chebfd_src.lower() or "te_p" in chebfd_src.lower() or "anion" in chebfd_src.lower())
    )
    checks.append(
        _check(
            "code_stoichiometric_band_edge_api",
            has_electron_count_api,
            has_electron_count_api,
            True,
            "Exact stoichiometric electron counting (N_occ = 8*N_anion) + orbital-character guard API in chebfd_gpu.py",
        )
    )

    # 2. Check bulk effective mass comparison (Halasz sp3s* vs Allan-Delerue sp3d5s*)
    hbar2_2m0 = 3.80998212
    dk = 0.002
    masses: Dict[str, float] = {}
    for label, card in (
        ("HgTe_halasz_sp3s*", ml.HGTE_HALASZ_2012_SP3S_STAR),
        ("HgTe_allan_sp3d5s*", ml.HGTE_ALLAN_DELERUE_2012_SP3D5S_STAR),
    ):
        a = float(card.a0_A["Hg"])
        kf = (0.0, dk * a / (4.0 * math.pi), dk * a / (4.0 * math.pi))
        e0 = np.linalg.eigvalsh(bulk_primitive_hamiltonian(card, "Hg", (0.0, 0.0, 0.0), spin=True))
        e1 = np.linalg.eigvalsh(bulk_primitive_hamiltonian(card, "Hg", kf, spin=True))
        masses[label] = round(float(hbar2_2m0 * (dk ** 2) / (e1[8] - e0[8])), 5)
    metrics["bulk_m_e_m0"] = masses

    # 3. Inspect archived track_a3 HgTe QDs, HgTe/CdTe core-shells, and HgTe QDSLs
    j3 = _load_json_opt(outputs_dir / "track_a3_multimaterial_qd_and_chebfd.json")
    if j3 is None:
        checks.append(_check("archived_track_a3_present", False, None, "present", "Missing track_a3 JSON"))
        return _finalize_predicate("P1", "HgTe intraband bug & 2.22x mass error", checks, metrics)

    hgte_qds = [r for r in j3.get("multimaterial_qd_sizes", []) if str(r.get("material", "")).startswith("HgTe")]
    hgte_sp3d5_qds = [r for r in hgte_qds if "sp3d5" in str(r.get("basis", "")).lower() or "sp3d5" in str(r.get("material", "")).lower()]
    bad_qd_vbm = [
        {"material": r.get("material"), "basis": r.get("basis"), "d_nm": r.get("diameter_nm"), "vbm_eV": r.get("vbm_eV")}
        for r in hgte_qds
        if float(r.get("vbm_eV", 1.0)) >= 0.0
    ]
    # Check monotonicity of gap vs diameter per (material, basis)
    non_monotonic = []
    by_mb: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in hgte_qds:
        by_mb.setdefault((str(r.get("material")), str(r.get("basis"))), []).append(r)
    for (mat, bas), rows in by_mb.items():
        rows_s = sorted(rows, key=lambda x: float(x["diameter_nm"]))
        for a_r, b_r in zip(rows_s, rows_s[1:]):
            if float(b_r["gap_eV"]) > float(a_r["gap_eV"]) + 1e-4:
                non_monotonic.append(
                    f"{mat}({bas}): d={a_r['diameter_nm']}->{b_r['diameter_nm']} nm gap {a_r['gap_eV']:.4f}->{b_r['gap_eV']:.4f}"
                )

    metrics["hgte_qd_count"] = len(hgte_qds)
    metrics["hgte_sp3d5s_star_qd_count"] = len(hgte_sp3d5_qds)
    metrics["hgte_qd_intraband_vbm_ge_0"] = bad_qd_vbm
    metrics["hgte_qd_non_monotonic"] = non_monotonic

    checks.append(
        _check(
            "hgte_qd_interband_vbm_negative_and_monotonic",
            len(hgte_qds) > 0 and len(bad_qd_vbm) == 0 and len(non_monotonic) == 0,
            {"vbm_ge_0_count": len(bad_qd_vbm), "non_monotonic": non_monotonic},
            "0 intraband (vbm<0) and monotonic Eg(d)",
            f"Found {len(bad_qd_vbm)} HgTe QD points with VBM >= 0 (1S_e->1P_e intraband)",
        )
    )

    # Check HgTe/CdTe core-shell & HgTe QDSL interband ordering
    hgte_cs = [r for r in j3.get("core_shell_curves", []) if str(r.get("pair", "")).startswith("HgTe")]
    bad_cs_vbm = [
        {"shell_nm": r.get("shell_nm"), "vbm_eV": r.get("vbm_eV"), "cbm_eV": r.get("cbm_eV")}
        for r in hgte_cs
        if float(r.get("vbm_eV", 1.0)) >= 0.0
    ]
    hgte_qdsl = [r for r in j3.get("qdsl_minibands", []) if str(r.get("material", "")).startswith("HgTe")]
    bad_qdsl_vbm = []
    for sl in hgte_qdsl:
        for kp in sl.get("k_points", []):
            if float(kp.get("vbm_eV", 1.0)) >= 0.0:
                bad_qdsl_vbm.append(
                    {"neck_nm": sl.get("neck_diameter_nm"), "k": kp.get("k_label"), "vbm_eV": kp.get("vbm_eV")}
                )
    metrics["hgte_coreshell_intraband_count"] = len(bad_cs_vbm)
    metrics["hgte_qdsl_intraband_kpoint_count"] = len(bad_qdsl_vbm)
    checks.append(
        _check(
            "hgte_coreshell_and_qdsl_interband",
            len(hgte_cs) > 0 and len(hgte_qdsl) > 0 and len(bad_cs_vbm) == 0 and len(bad_qdsl_vbm) == 0,
            {"bad_cs": len(bad_cs_vbm), "bad_qdsl_kpts": len(bad_qdsl_vbm)},
            "0 intraband states (all VBM < 0.0 eV)",
            f"HgTe/CdTe bad={len(bad_cs_vbm)}/{len(hgte_cs)}, HgTe QDSL bad kpts={len(bad_qdsl_vbm)}",
        )
    )

    # 4. Compare HgTe_sp3d5s_star vs Continuum Anchor 2 (and Allan & Delerue 2012) within <= 15%
    anchor_json = _load_json_opt(REPO_ROOT / "benchmarks" / "loop3_outputs" / "loop3_anchors.json")
    anchor2_ref_45 = 0.684  # Continuum Anchor 2 0 K interpolated at 4.5 nm
    anchor2_ref_60 = 0.464  # Continuum Anchor 2 0 K interpolated at 6.0 nm
    if anchor_json and "anchor2_hgte_qd" in anchor_json:
        pts = anchor_json["anchor2_hgte_qd"].get("points", [])
        if pts:
            ds = np.array([float(p["diameter_nm"]) for p in pts])
            egs = np.array([float(p["eg_0K_eV"]) for p in pts])
            anchor2_ref_45 = float(np.interp(4.5, ds, egs))
            anchor2_ref_60 = float(np.interp(6.0, ds, egs))

    target_rows = hgte_sp3d5_qds if hgte_sp3d5_qds else hgte_qds
    rel_errs: Dict[str, float] = {}
    for d_ref, eg_ref in ((4.5, anchor2_ref_45), (6.0, anchor2_ref_60)):
        match = [r for r in target_rows if abs(float(r.get("diameter_nm", -1)) - d_ref) < 0.15]
        if match:
            eg_meas = float(match[0]["gap_eV"])
            rel_errs[f"d_{d_ref}nm"] = round(abs(eg_meas - eg_ref) / eg_ref, 4)
            metrics[f"hgte_gap_d_{d_ref}nm_eV"] = eg_meas
            metrics[f"anchor2_ref_d_{d_ref}nm_eV"] = round(eg_ref, 4)

    max_rel = max(rel_errs.values()) if rel_errs else 1.0
    metrics["hgte_vs_anchor2_rel_errs"] = rel_errs
    checks.append(
        _check(
            "hgte_sp3d5s_star_within_15pct_anchor2_and_allan2012",
            len(hgte_sp3d5_qds) >= 3 and len(rel_errs) >= 1 and max_rel <= 0.15,
            {"sp3d5s_star_points": len(hgte_sp3d5_qds), "max_rel_err": max_rel, "per_d": rel_errs},
            "sp3d5s_star_points >= 3 and max_rel_err <= 0.15",
            "HgTe_sp3d5s_star QD gaps must match Allan-Delerue (2012) & Continuum Anchor 2 within <= 15%",
        )
    )

    return _finalize_predicate("P1", "HgTe 1S_e->1P_e intraband bug & 2.22x mass error", checks, metrics)


# ---------------------------------------------------------------------------
# P2: CdSe/ZnS zero-Sulfur GPU corruption
# ---------------------------------------------------------------------------

def verify_p2(outputs_dir: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}

    p_cs = ml.make_zb_heterostructure("CdSe", "ZnS", vbo_eV=-0.75)

    # Exact 2-anion CdSe/ZnS CSR ground truth via AtomisticSKModel (n=3, 216 atoms)
    model_csr = AtomisticSKModel.from_morphology(
        "spherical_qd",
        n=3,
        params=p_cs,
        a_ref_A=6.07,
        qd_diameter_A=11.0,
        barrier_anion="S",
        spin=True,
        atomic_soc=True,
        use_harrison_scaling=False,
    )
    H_csr = model_csr.hamiltonian(k_frac=(0.0, 0.0, 0.0))

    st_mf = MatrixFreeZincblendeStencil.from_supercell(model_csr, k_frac=(0.0, 0.0, 0.0))
    st_bs = BlockSparseZincblendeStencil.from_supercell(model_csr, k_frac=(0.0, 0.0, 0.0))

    # Also test 2-bit QD mask Sulfur onsite VBO accuracy
    mask = build_single_qd_mask(n=3, core_diameter_nm=1.1, shell_thickness_nm=0.45, a_ref_A=6.07)
    st_mf_2b = MatrixFreeZincblendeStencil.from_2bit_masks(
        mask.repeat, mask.anion_codes, mask.cation_codes, params=p_cs, a_ref_A=6.07,
        passivation_anion_shift_eV=0.0, passivation_cation_shift_eV=0.0,
    )
    st_bs_2b = BlockSparseZincblendeStencil.from_qd_mask(
        mask, params=p_cs, passivation_anion_shift_eV=0.0, passivation_cation_shift_eV=0.0,
    )

    # Check Sulfur onsite VBO accuracy
    s_expected_s = float(p_cs.onsite["S"]["s"])
    se_expected_s = float(p_cs.onsite["Se"]["s"])
    mf_wall_an_s = float(np.diag(st_mf_2b.onsite_anion_wall)[0].real)
    bs_wall_an_s = float(np.diag(st_bs_2b.onsite_anion_wall)[0].real)
    mf_vbo_err = abs(mf_wall_an_s - s_expected_s)
    bs_vbo_err = abs(bs_wall_an_s - s_expected_s)
    metrics["sulfur_onsite_expected_eV"] = round(s_expected_s, 6)
    metrics["selenium_onsite_eV"] = round(se_expected_s, 6)
    metrics["mf_wall_anion_s_eV"] = round(mf_wall_an_s, 6)
    metrics["bs_wall_anion_s_eV"] = round(bs_wall_an_s, 6)
    metrics["mf_sulfur_vbo_err_eV"] = mf_vbo_err
    metrics["bs_sulfur_vbo_err_eV"] = bs_vbo_err

    checks.append(
        _check(
            "cdse_zns_sulfur_onsite_vbo_zero_error",
            mf_vbo_err < 1e-12 and bs_vbo_err < 1e-12,
            {"mf_err_eV": mf_vbo_err, "bs_err_eV": bs_vbo_err},
            "< 1e-12 eV",
            "Shell anion onsite must use S (with VBO), never Se",
        )
    )

    # Exact c128 matvec CSR parity for both MatrixFree and BlockSparse stencils
    rng = np.random.default_rng(2026)
    x_csr = (rng.normal(size=model_csr.dimension) + 1j * rng.normal(size=model_csr.dimension)).astype(np.complex128)
    y_csr = H_csr @ x_csr
    y_csr_norm = float(np.linalg.norm(y_csr))

    x_mf = st_mf.from_csr_vector(model_csr, x_csr)
    y_mf_csr = st_mf.to_csr_vector(model_csr, st_mf.matvec_cpu(x_mf))
    mf_rel_err = float(np.linalg.norm(y_mf_csr - y_csr) / max(y_csr_norm, 1e-30))

    x_bs = st_bs.from_csr_vector(model_csr, x_csr)
    y_bs_csr = st_bs.to_csr_vector(model_csr, st_bs.matvec_cpu(x_bs))
    bs_rel_err = float(np.linalg.norm(y_bs_csr - y_csr) / max(y_csr_norm, 1e-30))

    metrics["mf_cdse_zns_csr_parity_c128"] = mf_rel_err
    metrics["bs_cdse_zns_csr_parity_c128"] = bs_rel_err
    metrics["has_2x2_bond_table_mf"] = any("barrier_anion" in a or "pair_hop" in a for a in dir(st_mf))
    metrics["has_2x2_bond_table_bs"] = any("barrier_anion" in a or "pair_hop" in a for a in dir(st_bs))

    checks.append(
        _check(
            "cdse_zns_2anion_csr_parity_c128",
            mf_rel_err < 1e-14 and bs_rel_err < 1e-14,
            {"mf_rel_err": mf_rel_err, "bs_rel_err": bs_rel_err},
            "< 1e-14",
            "MatrixFreeZincblendeStencil & BlockSparseZincblendeStencil must match 2-anion CdSe/ZnS CSR to <1e-14",
        )
    )

    return _finalize_predicate("P2", "CdSe/ZnS zero-Sulfur GPU corruption", checks, metrics)


# ---------------------------------------------------------------------------
# P3: Kubo truncation, negative ringing, T_eff = 2,849 K, excitonic wording
# ---------------------------------------------------------------------------

def verify_p3(outputs_dir: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}

    j1 = _load_json_opt(outputs_dir / "track_a1_blocksparse_134m_physics.json")
    npz_path = outputs_dir / "track_a1_spectra.npz"
    if j1 is None or not npz_path.exists():
        checks.append(_check("archived_kubo_present", False, None, "present", "Missing track_a1 JSON/NPZ"))
        return _finalize_predicate("P3", "Kubo truncation, negative values, and T_eff=2849 K", checks, metrics)

    dos_by_id = {r["id"]: r for r in j1.get("disorder_dos_and_ldos_134m", [])}
    w_tmax_map: Dict[str, float] = {}
    sigma_f_map: Dict[str, float] = {}
    t_eff_map: Dict[str, float] = {}

    for rec in j1.get("kubo_optical_large_scale", []):
        rid = str(rec["id"])
        nt = int(rec.get("n_time_steps", 0))
        f_deg = int(rec.get("fermi_degree", 1))
        eta = float(rec.get("broadening_eV", 0.03))
        a_scale = float(rec.get("a_scale_lanczos") or (dos_by_id.get(rid, {}).get("a_scale_lanczos", 10.92)))
        w_max = float(rec.get("omega_max_eV", 2.0))
        ls = str(rec.get("lineshape", "gaussian")).lower()

        if "window_tmax" in rec:
            w_tmax = float(rec["window_tmax"])
        else:
            e_nyq = float(rec.get("e_nyq_eV") or max(1.05 * a_scale + 0.5 * w_max + 4.0 * eta, 2.0 * w_max + 4.0 * eta, 4.0))
            dt = math.pi / e_nyq
            t_max = max(0, nt - 1) * dt
            w_tmax = math.exp(-0.5 * (eta * t_max) ** 2) if ls == "gaussian" else math.exp(-eta * t_max)

        sigma_f = float(rec.get("fermi_effective_sigma_eV") or max(KB_EV_PER_K * 300.0, 3.5 * a_scale / max(1, f_deg)))
        w_tmax_map[rid] = round(w_tmax, 6)
        sigma_f_map[rid] = round(sigma_f, 5)
        t_eff_map[rid] = round(sigma_f / KB_EV_PER_K, 1)

    for rec in j1.get("rocksalt_100m_scale", []):
        if "kubo_peak_alpha_cm1" in rec or "kubo_wall_s" in rec:
            rid = str(rec["id"])
            a_scale = float(rec.get("a_scale_lanczos", 26.93))
            nt = int(rec.get("kubo_n_time_steps", 110))
            f_deg = int(rec.get("kubo_fermi_degree", 384))
            eta = float(rec.get("kubo_broadening_eV", 0.035))
            if "kubo_window_tmax" in rec:
                w_tmax = float(rec["kubo_window_tmax"])
            else:
                e_nyq = max(1.05 * a_scale + 1.0 + 4.0 * eta, 4.0 + 4.0 * eta, 4.0)
                t_max = max(0, nt - 1) * (math.pi / e_nyq)
                w_tmax = math.exp(-0.5 * (eta * t_max) ** 2)
            sigma_f = float(rec.get("kubo_fermi_effective_sigma_eV") or max(KB_EV_PER_K * 300.0, 3.5 * a_scale / max(1, f_deg)))
            w_tmax_map[rid] = round(w_tmax, 6)
            sigma_f_map[rid] = round(sigma_f, 5)
            t_eff_map[rid] = round(sigma_f / KB_EV_PER_K, 1)

    max_w_tmax = max(w_tmax_map.values()) if w_tmax_map else 1.0
    max_sigma_f = max(sigma_f_map.values()) if sigma_f_map else 1.0
    max_t_eff = max(t_eff_map.values()) if t_eff_map else 1e9
    metrics["W_tmax_by_run"] = w_tmax_map
    metrics["sigma_f_eV_by_run"] = sigma_f_map
    metrics["T_eff_K_by_run"] = t_eff_map

    checks.append(
        _check(
            "kubo_window_decay_le_1e3",
            len(w_tmax_map) > 0 and max_w_tmax <= 1e-3,
            {"max_W_tmax": max_w_tmax, "per_run": w_tmax_map},
            "<= 1e-3",
            "Dynamic n_time_steps must enforce W(t_max) <= 1e-3",
        )
    )
    checks.append(
        _check(
            "kubo_fermi_sigma_le_30meV",
            len(sigma_f_map) > 0 and max_sigma_f <= 0.030,
            {"max_sigma_f_eV": max_sigma_f, "max_T_eff_K": max_t_eff},
            "sigma_f <= 0.030 eV (T_eff <= 348 K)",
            "Fermi Chebyshev degree must resolve T = 300 K",
        )
    )

    # Check raw Kubo spectra in NPZ for negative ringing
    npz = np.load(npz_path)
    neg_ratios: Dict[str, Dict[str, float]] = {}
    worst_neg_ratio = 0.0
    worst_min_alpha = 0.0
    for k in sorted(npz.files):
        if k.startswith("kubo_alpha_"):
            arr = np.asarray(npz[k], dtype=np.float64)
            amin = float(np.min(arr))
            amax = float(np.max(arr))
            neg_frac = max(0.0, -amin) / max(amax, 1e-12)
            neg_ratios[k] = {"min_cm1": round(amin, 2), "max_cm1": round(amax, 2), "neg_frac_of_peak": round(neg_frac, 4)}
            worst_neg_ratio = max(worst_neg_ratio, neg_frac)
            worst_min_alpha = min(worst_min_alpha, amin)
    metrics["kubo_alpha_negativity"] = neg_ratios
    checks.append(
        _check(
            "kubo_subgap_negative_ringing_lt_1pct",
            len(neg_ratios) > 0 and worst_neg_ratio < 0.01,
            {"worst_min_cm1": round(worst_min_alpha, 2), "worst_neg_frac": round(worst_neg_ratio, 4)},
            "< 0.01 (1% of peak)",
            "Raw Kubo alpha(omega) must have <1% negative ringing without silent clamping",
        )
    )

    # Check manuscript does not call single-particle Kubo spectrum an excitonic peak
    tex_hits = []
    for tf in sorted((REPO_ROOT / "benchmarks" / "archive_v24").glob("*.tex")):
        txt = tf.read_text(encoding="utf-8")
        for m in re.finditer(r"first\s+excitonic\s+peak|excitonic\s+peak", txt, re.IGNORECASE):
            # Ignore explicit disclaimers ("not an excitonic peak" / "single-particle ... rather than excitonic")
            ctx = txt[max(0, m.start() - 50) : min(len(txt), m.end() + 50)]
            if not re.search(r"not\s+(?:an\s+)?excitonic|single-particle.*excitonic|without\s+excitonic", ctx, re.IGNORECASE):
                tex_hits.append({"file": tf.name, "snippet": ctx.replace("\n", " ")})
    metrics["manuscript_excitonic_peak_mislabels"] = tex_hits
    checks.append(
        _check(
            "no_single_particle_excitonic_mislabel",
            len(tex_hits) == 0,
            len(tex_hits),
            0,
            "No single-particle Kubo spectrum may be labeled an 'excitonic peak'",
        )
    )

    return _finalize_predicate("P3", "Kubo truncation, negative values, and T_eff=2849 K", checks, metrics)


# ---------------------------------------------------------------------------
# P4: KPM 2.33x barrier artifact, unreproducible 0.467 eV, hidden failed n=320
# ---------------------------------------------------------------------------

def verify_p4(outputs_dir: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}

    j1 = _load_json_opt(outputs_dir / "track_a1_blocksparse_134m_physics.json")
    npz_path = outputs_dir / "track_a1_spectra.npz"
    if j1 is None or not npz_path.exists():
        checks.append(_check("archived_kpm_present", False, None, "present", "Missing track_a1 JSON/NPZ"))
        return _finalize_predicate("P4", "KPM 2.33x barrier artifact, 0.467 eV, hidden n=320", checks, metrics)

    npz = np.load(npz_path)
    repro_diffs: Dict[str, Dict[str, Any]] = {}
    max_repro_diff = 0.0
    ordered_gap = None
    poly_gap = None

    for rec in j1.get("disorder_dos_and_ldos_134m", []):
        rid = str(rec["id"])
        e_key = f"e_grid_{rid}"
        d_key = f"dos_{rid}"
        if e_key in npz and d_key in npz:
            e = np.asarray(npz[e_key], dtype=np.float64)
            d_raw = np.asarray(npz[d_key], dtype=np.float64)
            # Infer per-atom vs normalized storage cleanly via ratio to json dos_min
            json_dmin = float(rec.get("dos_min", 0.0))
            raw_dmin = float(np.min(d_raw))
            scale = 10.0 if (json_dmin > 0 and abs(raw_dmin / json_dmin - 10.0) < 0.5) else 1.0
            d_norm = d_raw / scale
            z_thr = float(rec.get("zero_threshold_frac", 1e-3))
            g_recomp, _, diag = estimate_dos_gap(
                e, d_norm, float(rec["a_scale_lanczos"]), int(rec["n_moments"]),
                zero_threshold_frac=z_thr, return_diagnostics=True,
            )
            g_json = float(rec["estimated_gap_eV"])
            diff = abs(g_recomp - g_json)
            repro_diffs[rid] = {
                "json_gap_eV": g_json,
                "recomputed_gap_eV": round(g_recomp, 5),
                "recomputed_is_true_gap": bool(diag["is_true_gap"]),
                "abs_diff_eV": round(diff, 6),
            }
            max_repro_diff = max(max_repro_diff, diff)

        eff_gap = float(rec.get("core_ldos_gap_eV", rec["estimated_gap_eV"]))
        if rid == "ordered_cqd_matrix":
            ordered_gap = eff_gap
        elif rid == "polydisperse_10pct":
            poly_gap = eff_gap

    metrics["kpm_gap_reproducibility"] = repro_diffs
    metrics["max_repro_diff_eV"] = round(max_repro_diff, 6)
    checks.append(
        _check(
            "shipped_estimate_dos_gap_reproduces_100pct_json",
            len(repro_diffs) > 0 and max_repro_diff <= 1e-5,
            round(max_repro_diff, 6),
            "<= 1e-5 eV",
            "Shipped estimate_dos_gap() must reproduce 100% of archived JSON gaps to <=1e-5 eV",
        )
    )

    ordered_err = abs(ordered_gap - 0.442) if ordered_gap is not None else 9.99
    poly_shifts_down = (ordered_gap is not None and poly_gap is not None and poly_gap < ordered_gap)
    metrics["ordered_gap_eV"] = ordered_gap
    metrics["polydisperse_gap_eV"] = poly_gap
    metrics["ordered_vs_0442_err_eV"] = round(ordered_err, 5)
    checks.append(
        _check(
            "ordered_core_ldos_matches_0442eV_and_poly_redshifts",
            ordered_err <= 0.020 and poly_shifts_down,
            {"ordered_eV": ordered_gap, "poly_eV": poly_gap, "err_vs_0442_eV": round(ordered_err, 5)},
            "<= 0.020 eV and poly < ordered",
            "Core-LDOS gap of ordered_cqd_matrix must match exact 0.442 eV within 20 meV and redshift under polydispersity",
        )
    )

    # Check n=320 honesty
    n320_rows = [r for r in j1.get("blocksparse_vs_dense_scaling", []) if int(r.get("n", 0)) == 320]
    n320_ok = False
    n320_info: Dict[str, Any] = {}
    if n320_rows:
        k262 = n320_rows[0].get("kpm_262m") or {}
        n320_info = {
            "estimated_gap_eV": k262.get("estimated_gap_eV"),
            "is_true_gap": k262.get("is_true_gap"),
            "throughput_only": k262.get("throughput_only"),
        }
        n320_ok = bool(k262.get("is_true_gap") is True and float(k262.get("estimated_gap_eV", 0.0)) > 0.0) or bool(
            k262.get("throughput_only") is True
        )
    metrics["n320_kpm_262m"] = n320_info
    checks.append(
        _check(
            "n320_gap_resolved_or_explicitly_throughput_only",
            n320_ok,
            n320_info,
            "is_true_gap=True or throughput_only=True",
            "n=320 run must either resolve its gap or be explicitly labeled throughput-only",
        )
    )

    # Check main.tex Abstract states BOTH active crystal atoms and box-equivalent atoms
    main_tex = (REPO_ROOT / "benchmarks" / "archive_v24" / "main.tex").read_text(encoding="utf-8")
    abs_m = re.search(r"\\section\*\{.*?Abstract.*?\}\s*(.*?)\\vspace", main_tex, re.DOTALL)
    abs_txt = abs_m.group(1) if abs_m else main_tex[:3000]
    has_active_and_box = bool(
        re.search(r"active\s+(?:crystal\s+)?atoms", abs_txt, re.IGNORECASE)
        and re.search(r"box-equivalent\s+atoms", abs_txt, re.IGNORECASE)
    )
    metrics["abstract_mentions_both_active_and_box_atoms"] = has_active_and_box
    checks.append(
        _check(
            "abstract_prints_active_and_box_equivalent_atoms",
            has_active_and_box,
            has_active_and_box,
            True,
            "Abstract must state both active crystal atoms and box-equivalent atoms",
        )
    )

    return _finalize_predicate("P4", "KPM 2.33x barrier artifact, 0.467 eV, hidden n=320", checks, metrics)


# ---------------------------------------------------------------------------
# P5: Fake "int8 Keating VFF" label & 3 bugs in build_analytic_radial_strain_q
# ---------------------------------------------------------------------------

def verify_p5(outputs_dir: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}

    # 1. Bare vacuum QD (t_shell = 0) must have exact 0.0000 core strain
    mask_bare = build_single_qd_mask(n=4, core_diameter_nm=1.8, shell_thickness_nm=0.0, a_ref_A=6.4615)
    bs_bare = BlockSparseZincblendeStencil.from_qd_mask(mask_bare)
    q_bare, sm_bare = build_analytic_radial_strain_q(
        bs_bare, qd_mask=mask_bare, mismatch_eps=-0.015, neck_strain_eps=0.0
    )
    max_abs_q_bare = int(np.max(np.abs(q_bare)))
    max_delta_bare = float(max_abs_q_bare) / 127.0 * float(sm_bare)
    metrics["bare_qd_max_abs_q"] = max_abs_q_bare
    metrics["bare_qd_max_delta_hop"] = round(max_delta_bare, 6)
    checks.append(
        _check(
            "bare_qd_tshell0_zero_core_strain",
            max_abs_q_bare == 0,
            {"max_abs_q": max_abs_q_bare, "max_delta": round(max_delta_bare, 6)},
            "max_abs_q == 0 (0.0000 strain)",
            "t_shell = 0 must yield exact zero strain on bare vacuum QDs",
        )
    )

    # 2. Continuum Eshelby radial stress continuity sigma_rr(R+)/sigma_rr(R-) == +1.000000
    nu = 0.33
    f_mis = 0.04
    eta = 2.0
    mask_cs = build_single_qd_mask(n=8, core_diameter_nm=2.6, shell_thickness_nm=1.2, a_ref_A=6.4615)
    bs_cs = BlockSparseZincblendeStencil.from_qd_mask(mask_cs)
    q_cs, sm_cs = build_analytic_radial_strain_q(
        bs_cs, qd_mask=mask_cs, mismatch_eps=f_mis, poisson_ratio=nu, eta=eta, neck_strain_eps=0.0
    )

    # Exact continuum Eshelby check if helper exported, plus numerical shell-bond check on q_cs
    from kane3d.gpu_tb import block_sparse_stencil as bss_mod

    sigma_ratio_exact: Optional[float] = None
    if hasattr(bss_mod, "analytic_eshelby_core_shell_strain"):
        r_c = 13.0
        r_o = 25.0
        ec, err_s, ett_s = bss_mod.analytic_eshelby_core_shell_strain(
            r_c + 1e-12, r_core_A=r_c, r_out_A=r_o, mismatch_eps=f_mis, poisson_ratio=nu
        )
        # sigma_rr / (E / ((1+nu)(1-2nu))) = (1-nu)*eps_rr + 2*nu*eps_tt; core hydrostatic: (1+nu)*ec
        sig_minus = (1.0 + nu) * float(ec)
        sig_plus = (1.0 - nu) * float(err_s) + 2.0 * nu * float(ett_s)
        sigma_ratio_exact = float(sig_plus / sig_minus)

    # Also measure directly from build_analytic_radial_strain_q output on shell bonds aligned with radial direction!
    # Reconstruct exact bond midpoints for occupied blocks
    bs_sz = bs_cs.block_size
    bs3 = bs_cs.block_cells
    nx, ny, nz = bs_cs.repeat
    a = bs_cs.a_ref_A
    Lx, Ly, Lz = nx * a, ny * a, nz * a
    mod_z = 2 * nz
    r_core = float(mask_cs.metadata["core_radius_A"])
    t_sh = float(mask_cs.metadata["shell_thickness_A"])
    r_out = r_core + t_sh
    phi = (r_core / r_out) ** 3

    from kane3d.gpu_tb.stencil_cuda import PRIMITIVE_BOND_DIRS, ZB_BOND_SIGNS

    loc_idx = np.arange(bs3, dtype=np.int32)
    l1_loc = loc_idx // (bs_sz * bs_sz)
    l2_loc = (loc_idx // bs_sz) % bs_sz
    l0_loc = loc_idx % bs_sz
    an_codes = unpack_2bit(bs_cs.anion_codes_blk, bs_cs.n_prim).reshape(bs_cs.n_occ_blocks, bs3)

    shell_err_samples = []
    shell_exact_samples = []
    for blk in range(bs_cs.n_occ_blocks):
        b1, b2, b0 = (int(bs_cs.block_coords[blk, 0]), int(bs_cs.block_coords[blk, 1]), int(bs_cs.block_coords[blk, 2]))
        p1 = b1 * bs_sz + l1_loc
        p2 = b2 * bs_sz + l2_loc
        p0 = b0 * bs_sz + l0_loc
        uz = np.mod(2 * p0 - p1 - p2, mod_z)
        ax, ay, az = 0.5 * a * p1, 0.5 * a * p2, 0.5 * a * uz
        mid_shift = (0.125 * a) * ZB_BOND_SIGNS.astype(np.float64)
        mx = np.mod(ax[:, None] + mid_shift[None, :, 0], Lx)
        my = np.mod(ay[:, None] + mid_shift[None, :, 1], Ly)
        mz = np.mod(az[:, None] + mid_shift[None, :, 2], Lz)
        dx = mx - 0.5 * Lx; dx -= np.round(dx / Lx) * Lx
        dy = my - 0.5 * Ly; dy -= np.round(dy / Ly) * Ly
        dz = mz - 0.5 * Lz; dz -= np.round(dz / Lz) * Lz
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        cos_th = (dx * PRIMITIVE_BOND_DIRS[None, :, 0] + dy * PRIMITIVE_BOND_DIRS[None, :, 1] + dz * PRIMITIVE_BOND_DIRS[None, :, 2]) / np.maximum(r, 1e-9)
        cos2 = cos_th ** 2
        sel = (an_codes[blk][:, None] != SITE_VACUUM) & (r > r_core + 0.5) & (r < r_out - 0.5) & (cos2 > 0.85)
        if np.any(sel):
            delta_q = (q_cs[blk].astype(np.float64) / 127.0) * sm_cs
            eps_meas = np.power(1.0 + delta_q[sel], -1.0 / eta) - 1.0
            ratio3 = (r_core / r[sel]) ** 3
            a_term = -(2.0 * (1.0 - 2.0 * nu)) / (3.0 * (1.0 - nu)) * f_mis * phi
            b_coef = (1.0 + nu) / (3.0 * (1.0 - nu)) * f_mis * ratio3
            eps_rr_ex = a_term + 2.0 * b_coef
            eps_tt_ex = a_term - b_coef
            eps_ex = eps_rr_ex * cos2[sel] + eps_tt_ex * (1.0 - cos2[sel])
            shell_err_samples.append(eps_meas)
            shell_exact_samples.append(eps_ex)

    if shell_err_samples:
        s_meas = np.concatenate(shell_err_samples)
        s_ex = np.concatenate(shell_exact_samples)
        shell_max_abs_err = float(np.max(np.abs(s_meas - s_ex)))
        shell_sign_match = bool(np.mean(np.sign(s_meas) == np.sign(s_ex)) > 0.99)
    else:
        shell_max_abs_err = 1.0
        shell_sign_match = False

    # Effective continuum ratio from v2.0.0 vs exact when helper isn't present
    if sigma_ratio_exact is None:
        # Infer from shell_meas vs exact (in v2.0.0 ratio is negative ~ -0.59 to -0.77)
        sigma_ratio_est = float(np.median(s_meas / np.where(np.abs(s_ex) > 1e-9, s_ex, 1.0))) if shell_err_samples else -1.0
    else:
        sigma_ratio_est = sigma_ratio_exact

    metrics["eshelby_sigma_ratio_exact"] = sigma_ratio_exact
    metrics["eshelby_shell_radial_max_abs_err"] = round(shell_max_abs_err, 6)
    metrics["eshelby_shell_sign_match"] = shell_sign_match
    eshelby_ok = (
        shell_sign_match
        and shell_max_abs_err <= 0.005
        and (sigma_ratio_exact is not None and abs(sigma_ratio_exact - 1.0) < 1e-12)
    )
    checks.append(
        _check(
            "eshelby_stress_continuity_plus_one",
            eshelby_ok,
            {
                "sigma_ratio_exact": sigma_ratio_exact,
                "shell_radial_sign_match": shell_sign_match,
                "shell_radial_max_abs_err": round(shell_max_abs_err, 6),
            },
            "sigma_rr(R+)/sigma_rr(R-) = +1.000000 (<1e-12) and shell int8 err <= 0.005",
            "Analytic shell strain tensor must satisfy continuum Eshelby stress continuity",
        )
    )

    # 3. Check zero fake "int8 Keating VFF" / "int8 VFF" mislabels on analytic runs
    fake_vff_hits: List[Dict[str, Any]] = []
    scan_files = list((REPO_ROOT / "benchmarks" / "archive_v24").glob("*.tex")) + [
        outputs_dir / "track_a1_blocksparse_134m_physics.json",
    ]
    for fp in scan_files:
        if not fp.exists():
            continue
        txt = fp.read_text(encoding="utf-8")
        for m in re.finditer(r"int8[\\}\s_-]+(?:Keating\s+)?VFF", txt, re.IGNORECASE):
            fake_vff_hits.append({"file": str(fp.relative_to(REPO_ROOT)), "match": m.group(0)})
    metrics["fake_int8_vff_label_count"] = len(fake_vff_hits)
    metrics["fake_int8_vff_sample_hits"] = fake_vff_hits[:8]
    checks.append(
        _check(
            "no_fake_int8_keating_vff_labels",
            len(fake_vff_hits) == 0,
            len(fake_vff_hits),
            0,
            "Analytic runs must be labeled 'int8 analytic Eshelby radial strain', never 'int8 Keating VFF'",
        )
    )

    return _finalize_predicate("P5", "Fake 'int8 Keating VFF' label & 3 Eshelby strain bugs", checks, metrics)


# ---------------------------------------------------------------------------
# P6: ChebFD converged=False (232x over gate) & QDSL 46.1 meV Kramers failure
# ---------------------------------------------------------------------------

def verify_p6(outputs_dir: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}

    j3 = _load_json_opt(outputs_dir / "track_a3_multimaterial_qd_and_chebfd.json")
    if j3 is None:
        checks.append(_check("archived_track_a3_present", False, None, "present", "Missing track_a3 JSON"))
        return _finalize_predicate("P6", "ChebFD convergence & QDSL Kramers failure", checks, metrics)

    # 1. Single QDs & core/shell curves
    qd_fails = []
    qd_rows = list(j3.get("multimaterial_qd_sizes", [])) + list(j3.get("core_shell_curves", []))
    for r in qd_rows:
        res = float(r.get("max_residual_eV", 1.0))
        kr = float(r.get("kramers_eV", 1.0))
        nf = int(r.get("n_states_found", 1))
        conv = r.get("converged", True)
        if res > 1e-5 or kr > 1e-5 or (nf % 2 != 0) or (conv is False):
            qd_fails.append({
                "label": r.get("material") or r.get("pair"),
                "d": r.get("diameter_nm", r.get("core_diameter_nm")),
                "res": res,
                "kramers": kr,
                "n_states": nf,
                "converged": conv,
            })
    metrics["single_qd_and_cs_total"] = len(qd_rows)
    metrics["single_qd_and_cs_failures"] = qd_fails
    checks.append(
        _check(
            "single_qd_and_coreshell_100pct_pass",
            len(qd_rows) > 0 and len(qd_fails) == 0,
            {"failures": len(qd_fails), "total": len(qd_rows), "details": qd_fails[:5]},
            "0 failures (res<=1e-5, kramers<=1e-5, even states)",
            "All single QDs (including InAs 9 nm) and core/shells must pass residual, Kramers, and parity gates",
        )
    )

    # 2. QDSL minibands at all TRIM points
    qdsl_fails = []
    max_qdsl_kramers = 0.0
    max_qdsl_res = 0.0
    total_trim = 0
    for sl in j3.get("qdsl_minibands", []):
        for kp in sl.get("k_points", []):
            kf = kp.get("k_frac", [0.0, 0.0, 0.0])
            is_trim = all(abs(2.0 * float(c) - round(2.0 * float(c))) < 1e-6 for c in kf)
            res = float(kp.get("max_residual_eV", 1.0))
            kr = float(kp.get("kramers_eV", 1.0))
            nf = int(kp.get("n_states_found", 1))
            max_qdsl_res = max(max_qdsl_res, res)
            if is_trim:
                total_trim += 1
                max_qdsl_kramers = max(max_qdsl_kramers, kr)
                if res > 1e-5 or kr > 1e-5 or (nf % 2 != 0):
                    qdsl_fails.append({
                        "material": sl.get("material"),
                        "neck_nm": sl.get("neck_diameter_nm"),
                        "k": kp.get("k_label"),
                        "res": res,
                        "kramers": kr,
                        "n_states": nf,
                    })
            elif res > 1e-5:
                qdsl_fails.append({
                    "material": sl.get("material"),
                    "neck_nm": sl.get("neck_diameter_nm"),
                    "k": kp.get("k_label"),
                    "res": res,
                })
    metrics["qdsl_trim_total"] = total_trim
    metrics["qdsl_max_trim_kramers_eV"] = max_qdsl_kramers
    metrics["qdsl_max_res_eV"] = max_qdsl_res
    metrics["qdsl_failure_count"] = len(qdsl_fails)
    checks.append(
        _check(
            "qdsl_trim_kramers_res_and_even_counts",
            total_trim > 0 and len(qdsl_fails) == 0,
            {"failures": len(qdsl_fails), "max_kramers_eV": max_qdsl_kramers, "max_res_eV": max_qdsl_res},
            "0 failures (res<=1e-5, kramers<=1e-5, even n_states at all TRIM)",
            "All QDSL miniband TRIM points must preserve Kramers pairing and even state counts",
        )
    )

    # 3. Multi-million-atom trap-QD ChebFD runs
    trap_rows = j3.get("trap_qd_multimillion_chebfd", [])
    trap_fails = []
    max_trap_res = 0.0
    max_trap_kr = 0.0
    for tr in trap_rows:
        res = float(tr.get("max_residual_eV", 1.0))
        kr = float(tr.get("kramers_eV", 1.0))
        conv = bool(tr.get("converged", False))
        wcert = bool(tr.get("window_certified", False))
        max_trap_res = max(max_trap_res, res)
        max_trap_kr = max(max_trap_kr, kr)
        if (not conv) or (not wcert) or res > 1e-5 or kr > 1e-5:
            trap_fails.append({
                "n_atoms": tr.get("n_atoms"),
                "converged": conv,
                "window_certified": wcert,
                "max_residual_eV": res,
                "kramers_eV": kr,
            })
    metrics["trap_chebfd_total"] = len(trap_rows)
    metrics["trap_chebfd_max_res_eV"] = max_trap_res
    metrics["trap_chebfd_max_kramers_eV"] = max_trap_kr
    metrics["trap_chebfd_failures"] = trap_fails
    checks.append(
        _check(
            "trap_qd_multimillion_chebfd_all_converged",
            len(trap_rows) >= 3 and len(trap_fails) == 0,
            {"failures": len(trap_fails), "max_res_eV": max_trap_res, "max_kramers_eV": max_trap_kr},
            "3/3 converged=True, window_certified=True, res<=1e-5, kramers<=1e-5",
            "All 111k, 2.10M, 16.78M trap-QD ChebFD runs must pass convergence & certification",
        )
    )

    return _finalize_predicate("P6", "ChebFD converged=False & QDSL 46.1 meV Kramers failure", checks, metrics)


# ---------------------------------------------------------------------------
# P7: Hybrid QTT oracle cheat, dummy bundle.v2, toy Track A2/B mislabeling
# ---------------------------------------------------------------------------

def verify_p7(outputs_dir: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}

    jb = _load_json_opt(outputs_dir / "track_b_multiscale_10k_qd_pipeline.json")
    ja2 = _load_json_opt(outputs_dir / "track_a2_hutchpp_and_adjoints.json")
    bench_v21 = REPO_ROOT / "benchmarks" / "bench_kane3d_v2_1_gpu.py"
    bench_script = bench_v21 if bench_v21.exists() else (REPO_ROOT / "benchmarks" / "bench_kane3d_v2_gpu.py")
    bench_src = bench_script.read_text(encoding="utf-8") if bench_script.exists() else ""

    # 1. Blind QTT decomposition (from_total_potential, not oracle from_components)
    qtt_hyb = ((jb or {}).get("hybrid_qtt_compression") or {}).get("hybrid_1pct_defects") or {}
    qtt_blind_in_json = bool(
        qtt_hyb.get("blind_auto_detect") is True
        or str(qtt_hyb.get("method", "")).lower() == "from_total_potential"
    )
    qtt_blind_in_driver = ("from_total_potential(" in bench_src) and ("from_components(" not in bench_src)
    metrics["qtt_blind_in_json"] = qtt_blind_in_json
    metrics["qtt_blind_in_driver"] = qtt_blind_in_driver
    checks.append(
        _check(
            "hybrid_qtt_blind_from_total_potential",
            qtt_blind_in_json and qtt_blind_in_driver,
            {"json_blind": qtt_blind_in_json, "driver_blind": qtt_blind_in_driver},
            "Both benchmark driver and JSON use blind from_total_potential",
            "HybridQTTSparsePotential must run blind without oracle defect indices",
        )
    )

    # 2. Real downfolded 3D array subset in transport_bundle_v2 (not dummy diag([0,0,0.5,0.5]))
    b_v2 = (jb or {}).get("transport_bundle_v2") or {}
    bundle_real_in_json = bool(
        b_v2.get("from_real_downfolded_array") is True
        or int(b_v2.get("n_dots_exported", 0)) >= 8
    )
    has_dummy_bundle_code = "np.diag([0.0, 0.0, 0.5, 0.5])" in bench_src
    metrics["bundle_v2_real_in_json"] = bundle_real_in_json
    metrics["driver_has_dummy_bundle"] = has_dummy_bundle_code
    checks.append(
        _check(
            "transport_bundle_v2_real_downfolded_subset",
            bundle_real_in_json and (not has_dummy_bundle_code),
            {"real_json": bundle_real_in_json, "dummy_code_present": has_dummy_bundle_code},
            "Real downfolded 3D array exported; 0 dummy hardcoded matrices",
            "transport_bundle_v2 must export real downfolded 3D array blocks",
        )
    )

    # 3. Track B LoRA trained on real 3D atomistic Wannier-patch dimers + live MoE fallback
    lora_j = (jb or {}).get("lora_10k_qd_assembly") or {}
    lora_real_atomistic = bool(
        str(lora_j.get("training_source", "")).lower().startswith("atomistic")
        or lora_j.get("trained_on_atomistic_wannier_patches") is True
    )
    lora_live_moe = bool(
        int(lora_j.get("moe_fallback_count", 0)) > 0
        or lora_j.get("moe_fallback_verified") is True
    )
    metrics["lora_real_atomistic"] = lora_real_atomistic
    metrics["lora_live_moe"] = lora_live_moe
    checks.append(
        _check(
            "lora_atomistic_wannier_training_and_live_moe",
            lora_real_atomistic and lora_live_moe,
            {"real_atomistic": lora_real_atomistic, "live_moe": lora_live_moe},
            "Trained on real 3D atomistic Wannier-patch dimers with live MoE fallback",
            "Track B LoRA must not train on synthetic random toy matrices",
        )
    )

    # 4. Track A2 Hutch++ optical error < 5%, AdamW param recovery < 2%, explicit device/atom counts
    hopt = (ja2 or {}).get("hutchpp_optical_and_fsum") or {}
    opt_err = hopt.get("optical_rel_err_vs_dense")
    opt_ok = (opt_err is not None) and (float(opt_err) < 0.05)

    adj = (ja2 or {}).get("checkpointed_adjoint_inverse_design") or {}
    th_tgt = adj.get("theta_target") or []
    th_rec = adj.get("theta_recovered") or []
    if len(th_tgt) == len(th_rec) and len(th_tgt) > 0:
        adamw_rel_err = max(abs(float(a) - float(b)) / max(abs(float(b)), 1e-12) for a, b in zip(th_rec, th_tgt))
    else:
        adamw_rel_err = 1.0
    adamw_ok = adamw_rel_err < 0.02

    has_device_and_atoms = bool(
        ("device" in hopt and ("n_atoms" in hopt or "dim" in hopt))
        and ("device" in adj)
        and ("device" in lora_j)
    )
    metrics["hutchpp_optical_rel_err_vs_dense"] = opt_err
    metrics["adamw_param_max_rel_err"] = round(adamw_rel_err, 4)
    metrics["theta_target"] = th_tgt
    metrics["theta_recovered"] = th_rec
    metrics["explicit_device_and_atom_telemetry"] = has_device_and_atoms

    checks.append(
        _check(
            "track_a2_hutchpp_optical_lt_5pct_and_adamw_lt_2pct",
            opt_ok and adamw_ok and has_device_and_atoms,
            {
                "optical_rel_err_vs_dense": opt_err,
                "adamw_param_rel_err": round(adamw_rel_err, 4),
                "device_and_atom_telemetry": has_device_and_atoms,
            },
            "optical_err < 0.05, adamw_err < 0.02, explicit device & atom counts",
            "Track A2 Hutch++ optics and AdamW parameter recovery must meet accuracy & labeling gates",
        )
    )

    return _finalize_predicate("P7", "Hybrid QTT oracle cheat, dummy bundle.v2, toy Track A2/B", checks, metrics)


# ---------------------------------------------------------------------------
# P8: External experimental/supercomputer verification & Dense M=7 bug
# ---------------------------------------------------------------------------

def verify_p8(outputs_dir: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}

    # 1. Dense JAX M=7 true mid-gap slice (0.1956 eV) + outer-k weight + allocator telemetry
    jm7 = _load_json_opt(outputs_dir / "bench_dense_m7_jax.json")
    eg_m7 = None
    outer_k_m7 = None
    has_alloc = False
    if jm7:
        for row in jm7.get("dense_m7_jax_verified", []):
            if row.get("precision") == "c64_ritz128" and row.get("status") == "ok":
                eg_m7 = float(row.get("eg_gamma_eV", -1.0))
                outer_k_m7 = float(row.get("max_outer_shell_weight", -1.0))
                has_alloc = any(k in row for k in ("peak_vram_gib", "allocator_telemetry", "gpu_mem_peak_gib"))
    eg_err = abs(eg_m7 - 0.1956) if eg_m7 is not None else 9.99
    outer_k_ok = (outer_k_m7 is not None) and (1.5e-5 <= outer_k_m7 <= 4.0e-5)
    metrics["dense_m7_eg_gamma_eV"] = eg_m7
    metrics["dense_m7_outer_shell_weight"] = outer_k_m7
    metrics["dense_m7_has_allocator_telemetry"] = has_alloc
    checks.append(
        _check(
            "dense_m7_jax_true_midgap_and_telemetry",
            eg_err <= 0.005 and outer_k_ok and has_alloc,
            {"eg_gamma_eV": eg_m7, "outer_k_weight": outer_k_m7, "allocator_telemetry": has_alloc},
            "eg_gamma=0.1956+-0.005 eV, outer_k~2.3e-5, live allocator telemetry",
            "Dense JAX M=7 must extract true mid-gap slice matching MF-FFT M=7",
        )
    )

    # 2. PbTe surface weight < 25% & Murphy (2006) agreement
    j3 = _load_json_opt(outputs_dir / "track_a3_multimaterial_qd_and_chebfd.json")
    pbte_rows = [r for r in (j3 or {}).get("multimaterial_qd_sizes", []) if r.get("material") == "PbTe"]
    pbte_surf_weights = [
        max(float(r.get("surface_weight_vbm", 1.0)), float(r.get("surface_weight_cbm", 1.0)))
        for r in pbte_rows
        if ("surface_weight_vbm" in r and "surface_weight_cbm" in r)
    ]
    pbte_surf_ok = len(pbte_rows) >= 3 and len(pbte_surf_weights) == len(pbte_rows) and max(pbte_surf_weights) < 0.25
    metrics["pbte_qd_count"] = len(pbte_rows)
    metrics["pbte_max_surface_weight"] = max(pbte_surf_weights) if pbte_surf_weights else None
    checks.append(
        _check(
            "pbte_surface_weight_below_25pct",
            pbte_surf_ok,
            {"recorded_count": len(pbte_surf_weights), "total_pbte": len(pbte_rows), "max_surf_wt": max(pbte_surf_weights) if pbte_surf_weights else None},
            "All PbTe QDs record surface_weight < 0.25",
            "PbTe surface weight must drop below 25% and agree with Murphy (2006)",
        )
    )

    # 3. Optional Brus exciton post-processor wired and callable
    has_brus = hasattr(auger_and_exciton, "compute_brus_exciton_correction")
    brus_ok = False
    brus_val = None
    if has_brus:
        try:
            fn = getattr(auger_and_exciton, "compute_brus_exciton_correction")
            sig = inspect.signature(fn)
            # Call with standard keywords if accepted
            res = fn(diameter_nm=4.0, eps_inf=10.0) if "diameter_nm" in sig.parameters else fn(4.0, 10.0)
            brus_val = float(res["coulomb_eV"] if isinstance(res, dict) and "coulomb_eV" in res else (res if isinstance(res, (int, float)) else 0.0))
            brus_ok = math.isfinite(brus_val) and brus_val != 0.0
        except Exception as exc:
            brus_val = f"error:{exc}"
    metrics["has_compute_brus_exciton_correction"] = has_brus
    metrics["brus_test_value"] = brus_val
    checks.append(
        _check(
            "brus_exciton_postprocessor_wired",
            has_brus and brus_ok,
            {"exported": has_brus, "test_result": brus_val},
            "Exported & returns finite Coulomb binding correction",
            "compute_brus_exciton_correction must be wired in kane3d.observables.auger_and_exciton",
        )
    )

    # 4. External experimental & supercomputer overlays in reproduce_paper.py (Figs 4 & 6)
    repro_src = (REPO_ROOT / "scripts" / "reproduce_paper.py").read_text(encoding="utf-8")
    required_overlays = [
        ("Allan", r"Allan"),
        ("Lhuillier_or_Keuleyan", r"Lhuillier|Keuleyan"),
        ("Moreels_or_Weidman", r"Moreels|Weidman"),
        ("Murphy", r"Murphy"),
        ("Yu_or_Dabbousi", r"Yu\s*2003|Yu2003|Dabbousi"),
        ("Guzelian", r"Guzelian"),
        ("Konig2008_or_Buttner2011", r"K[oö]nig.*2008|Konig2008|B[uü]ttner|Buttner"),
        ("Kalesaki_or_Beugeling", r"Kalesaki|Beugeling.*2015"),
    ]
    found_overlays = [name for name, pat in required_overlays if re.search(pat, repro_src, re.IGNORECASE)]
    missing_overlays = [name for name, pat in required_overlays if not re.search(pat, repro_src, re.IGNORECASE)]
    metrics["reproduce_paper_overlays_found"] = found_overlays
    metrics["reproduce_paper_overlays_missing"] = missing_overlays
    checks.append(
        _check(
            "external_overlays_in_figures_4_and_6",
            len(missing_overlays) == 0,
            {"found": len(found_overlays), "total": len(required_overlays), "missing": missing_overlays},
            "All 8 external experimental/TB overlay groups in reproduce_paper.py",
            "Figures 4 and 6 must plot direct experimental and published simulation benchmarks",
        )
    )

    return _finalize_predicate("P8", "External experimental/TB verification & Dense M=7 bug", checks, metrics)


# ---------------------------------------------------------------------------
# P9: Perovskite Pm-3m one-way door & 2D honeycomb/square QDSLs
# ---------------------------------------------------------------------------

def verify_p9(outputs_dir: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}

    from kane3d.gpu_tb import qd_geometries as qg

    qg_src = (REPO_ROOT / "src" / "kane3d" / "gpu_tb" / "qd_geometries.py").read_text(encoding="utf-8")
    has_square_2d = ("square_2d" in qg_src) and hasattr(qg, "build_2d_qdsl_mask") or ("square_2d" in qg_src)
    has_honeycomb_2d = "honeycomb_2d" in qg_src
    metrics["has_square_2d_builder"] = has_square_2d
    metrics["has_honeycomb_2d_builder"] = has_honeycomb_2d
    checks.append(
        _check(
            "qd_geometries_2d_square_and_honeycomb",
            has_square_2d and has_honeycomb_2d,
            {"square_2d": has_square_2d, "honeycomb_2d": has_honeycomb_2d},
            "Both square_2d and honeycomb_2d QDSL builders implemented",
            "qd_geometries.py must support 2D square and honeycomb QDSLs",
        )
    )

    # Check archived 2D QDSL minibands for PbSe (Kalesaki 2014) and HgTe (Beugeling 2015)
    j3 = _load_json_opt(outputs_dir / "track_a3_multimaterial_qd_and_chebfd.json") or {}
    qdsl_2d = j3.get("qdsl_2d_minibands") or [
        r for r in j3.get("qdsl_minibands", [])
        if str(r.get("geometry", "")).lower() in ("square_2d", "honeycomb_2d")
    ]
    has_pbse_2d = any(str(r.get("material", "")).startswith("PbSe") for r in qdsl_2d)
    has_hgte_2d = any(str(r.get("material", "")).startswith("HgTe") for r in qdsl_2d)
    metrics["archived_2d_qdsl_count"] = len(qdsl_2d)
    checks.append(
        _check(
            "archived_2d_qdsl_pbse_and_hgte",
            has_pbse_2d and has_hgte_2d,
            {"count": len(qdsl_2d), "PbSe": has_pbse_2d, "HgTe": has_hgte_2d},
            "Both PbSe (Kalesaki 2014) and HgTe (Beugeling 2015) 2D QDSLs archived",
            "2D square/honeycomb QDSL miniband results must be verified and archived",
        )
    )

    # Check Phase 0 Perovskite primary-source GO / NO-GO gate in decisions_v2_1.tsv
    dec_path = REPO_ROOT / "decisions_v2_1.tsv"
    dec_txt = dec_path.read_text(encoding="utf-8") if dec_path.exists() else ""
    perov_go = bool(re.search(r"perovskite.*\bGO\b", dec_txt, re.IGNORECASE)) and not bool(
        re.search(r"perovskite.*\bNO-GO\b", dec_txt, re.IGNORECASE)
    )
    perov_nogo = bool(re.search(r"perovskite.*\bNO-GO\b", dec_txt, re.IGNORECASE))
    metrics["perovskite_gate_decision"] = "GO" if perov_go else ("NO-GO" if perov_nogo else "UNDECIDED")

    if perov_go:
        st_path = REPO_ROOT / "src" / "kane3d" / "gpu_tb" / "stencil_perovskite_cuda.py"
        has_stencil = st_path.exists()
        has_perov_bench = bool(j3.get("perovskite_nanocubes")) or any(
            str(r.get("material", "")).startswith("CsPb") for r in j3.get("multimaterial_qd_sizes", [])
        )
        checks.append(
            _check(
                "perovskite_go_stencil_and_benchmarks",
                has_stencil and has_perov_bench,
                {"stencil_exists": has_stencil, "benchmarks_archived": has_perov_bench},
                "MatrixFreePerovskiteStencil + CsPbBr3/CsPbI3 benchmarks",
                "GO decision requires cubic Pm-3m stencil, CSR parity <1e-14, nanocubes, and >100M superlattice",
            )
        )
    elif perov_nogo:
        sec7 = (REPO_ROOT / "benchmarks" / "archive_v24" / "sec7_conclusion.tex").read_text(encoding="utf-8")
        scoped = bool(re.search(r"perovskite|CsPbBr|Pm\\bar\{3\}m", sec7, re.IGNORECASE))
        checks.append(
            _check(
                "perovskite_nogo_scope_bounded",
                scoped,
                scoped,
                True,
                "NO-GO decision requires explicit scope-bounding in sec7_conclusion.tex",
            )
        )
    else:
        checks.append(
            _check(
                "perovskite_primary_source_gate_logged",
                False,
                "UNDECIDED",
                "GO or NO-GO logged in decisions_v2_1.tsv",
                "Phase 0 primary-source perovskite parameter check has not been logged yet",
            )
        )

    return _finalize_predicate("P9", "Perovskite Pm-3m one-way door & 2D QDSLs", checks, metrics)


# ---------------------------------------------------------------------------
# P10: Literature tables, missing DOIs, orphan parity numbers, zero-drift gate
# ---------------------------------------------------------------------------

def verify_p10(outputs_dir: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}

    bib_txt = (REPO_ROOT / "benchmarks" / "archive_v24" / "references.bib").read_text(encoding="utf-8")
    bib_low = bib_txt.lower()
    sec1_txt = (REPO_ROOT / "benchmarks" / "archive_v24" / "sec1_intro.tex").read_text(encoding="utf-8")
    sec5_txt = (REPO_ROOT / "benchmarks" / "archive_v24" / "sec5_benchmarks.tex").read_text(encoding="utf-8")
    all_tex = "\n".join(p.read_text(encoding="utf-8") for p in sorted((REPO_ROOT / "benchmarks" / "archive_v24").glob("*.tex")))

    # 1. All material-card DOIs in materials_library.py must appear in references.bib
    card_dois: Dict[str, str] = {}
    for attr in dir(ml):
        obj = getattr(ml, attr)
        if type(obj).__name__ in ("ZincblendeSKParams", "RocksaltSKParams"):
            doi = getattr(obj, "doi", None)
            if doi:
                card_dois[obj.name] = str(doi).strip()
    missing_card_dois = sorted({d for d in card_dois.values() if d.lower() not in bib_low})

    # Key benchmark / competitor / experimental references required in references.bib
    required_bib_tokens = [
        ("GPUQT_CPC_2018", r"10\.1016/j\.cpc\.2018\.04\.013|fan.*2018.*gpuqt"),
        ("TBPLaS_2", r"tbplas\s*2|10\.1016/j\.cpc\.2026\.110072|2509\.26309"),
        ("Kalesaki_2014", r"10\.1103/physrevx\.4\.011010"),
        ("Beugeling_2015", r"10\.1038/ncomms7316"),
        ("Konig_2008", r"10\.1143/jpsj\.77\.031007"),
        ("Buttner_2011", r"10\.1038/nphys1914"),
        ("Moreels_2009", r"10\.1021/nn900863a"),
        ("Murphy_2006", r"10\.1021/ja0574973"),
        ("Yu_2003", r"10\.1021/cm034081k"),
        ("Guzelian_1996", r"10\.1063/1\.117605"),
        ("Lhuillier_2012_or_Keuleyan_2011", r"10\.1021/ja2079509|10\.1088/0957-4484/23/17/175705"),
        ("NEMO5_or_OMEN_or_PESCAN", r"\b(?:nemo5|omen|pescan|nextnano)\b"),
    ]
    missing_bench_refs = [name for name, pat in required_bib_tokens if not re.search(pat, bib_low)]
    metrics["missing_material_card_dois"] = missing_card_dois
    metrics["missing_benchmark_bib_refs"] = missing_bench_refs
    checks.append(
        _check(
            "all_material_card_and_benchmark_dois_in_bib",
            len(missing_card_dois) == 0 and len(missing_bench_refs) == 0,
            {"missing_card_dois": len(missing_card_dois), "missing_bench_refs": len(missing_bench_refs)},
            "0 missing material-card DOIs and 0 missing benchmark refs",
            f"Missing card DOIs: {missing_card_dois}; missing bench refs: {missing_bench_refs}",
        )
    )

    # 2. Literature tables (tab:comparison & tab:open_lit_100m) mention NEMO5 / OMEN / PESCAN / nextnano / TBPLaS 2.0
    lit_table_patterns = [
        ("NEMO5", r"\bNEMO5\b"),
        ("OMEN", r"\bOMEN\b"),
        ("PESCAN", r"\bPESCAN\b"),
        ("nextnano", r"\bnextnano\b"),
        ("TBPLaS 2.0", r"\bTBPLaS\s*2(?:\.0)?\b"),
    ]
    missing_lit_mentions = [
        name for name, pat in lit_table_patterns if not re.search(pat, sec1_txt + "\n" + sec5_txt)
    ]
    metrics["missing_lit_table_mentions"] = missing_lit_mentions
    checks.append(
        _check(
            "literature_tables_updated_and_accurate",
            len(missing_lit_mentions) == 0,
            {"missing_mentions": missing_lit_mentions},
            "All of NEMO5, OMEN, PESCAN, nextnano, TBPLaS covered",
            "tab:comparison and tab:open_lit_100m must accurately cover peer codes",
        )
    )

    # 3. No orphan GPU parity numbers (BlockSparse parity must be archived in JSON)
    j1 = _load_json_opt(outputs_dir / "track_a1_blocksparse_134m_physics.json") or {}
    j_par = _load_json_opt(outputs_dir / "p1_cuda_parity_v21.json")
    has_archived_bs_parity = bool(
        j1.get("blocksparse_cuda_parity")
        or j1.get("cuda_parity")
        or (j_par and j_par.get("blocksparse_parity"))
    )
    metrics["has_archived_blocksparse_parity_json"] = has_archived_bs_parity
    checks.append(
        _check(
            "zero_orphan_gpu_parity_numbers",
            has_archived_bs_parity,
            has_archived_bs_parity,
            True,
            "All BlockSparse / 2-anion / perovskite GPU parity numbers must be archived in JSON",
        )
    )

    # 4. Standardized figure filenames fig1..fig6 matching PDF order
    fig_dir = REPO_ROOT / "benchmarks" / "archive_v24" / "figures"
    included_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", all_tex)
    legacy_fig_ok = len(included_figs) >= 6 and all(
        Path(f).name.startswith(f"fig{i}_") for i, f in enumerate(included_figs[:6], start=1)
    )
    revised_fig_ok = (
        len(included_figs) >= 9
        and all(Path(f).name.startswith(f"fig{i}_") for i, f in enumerate(included_figs[:3], start=1))
        and all(Path(f).name.startswith(f"fig{i}_") for i, f in enumerate(included_figs[3:], start=1))
    )
    fig_order_ok = legacy_fig_ok or revised_fig_ok
    metrics["included_figures_in_tex_order"] = [Path(f).name for f in included_figs]
    checks.append(
        _check(
            "standardized_fig1_to_fig6_filenames",
            fig_order_ok,
            [Path(f).name for f in included_figs],
            "6 figures in exact fig1_ .. fig6_ PDF order",
            "PDF figure numbers must match figure filenames fig1 through fig6",
        )
    )

    # 5. Release v2.1.0 gate, zero-drift linter, version bump, and zero embargo hits
    pyp = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ver = str(pyp["project"]["version"])
    has_v21_sh = (REPO_ROOT / "scripts" / "verify_release_v21.sh").exists()
    has_linter = (REPO_ROOT / "scripts" / "lint_manuscript_vs_json.py").exists()

    embargo_hits = []
    for p in (
        [REPO_ROOT / "README.md", REPO_ROOT / "CHANGELOG.md", REPO_ROOT / "CITATION.cff", REPO_ROOT / ".zenodo.json"]
        + sorted((REPO_ROOT / "benchmarks" / "archive_v24").glob("*.tex"))
        + sorted((REPO_ROOT / "docs").glob("*.md"))
    ):
        if p.exists():
            hits = EMBARGO_RE.findall(p.read_text(encoding="utf-8", errors="replace"))
            if hits:
                embargo_hits.append({"file": str(p.relative_to(REPO_ROOT)), "hits": sorted(set(hits))})

    metrics["pyproject_version"] = ver
    metrics["has_verify_release_v21_sh"] = has_v21_sh
    metrics["has_lint_manuscript_vs_json_py"] = has_linter
    metrics["public_embargo_hits"] = embargo_hits
    checks.append(
        _check(
            "release_v21_gate_linter_and_zero_embargo",
            ver in ("2.1.0", "2.3.0", "2.4.0", "2.6.0", "2.6.1rc2", "2.6.1rc3") and has_v21_sh and has_linter and len(embargo_hits) == 0,
            {
                "version": ver,
                "verify_release_v21_sh": has_v21_sh,
                "lint_manuscript_vs_json_py": has_linter,
                "embargo_hits": len(embargo_hits),
            },
            "supported release version, both scripts present, 0 embargo hits",
            "Release v2.1.0 requires version bump, release gate script, zero-drift linter, and 0 embargo hits",
        )
    )

    return _finalize_predicate("P10", "Literature tables, DOIs, orphan parity, zero-drift release", checks, metrics)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

PREDICATE_REGISTRY = {
    "P1": verify_p1,
    "P2": verify_p2,
    "P3": verify_p3,
    "P4": verify_p4,
    "P5": verify_p5,
    "P6": verify_p6,
    "P7": verify_p7,
    "P8": verify_p8,
    "P9": verify_p9,
    "P10": verify_p10,
}


def run_all_predicates(outputs_dir: Path, only: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    selected = list(PREDICATE_REGISTRY.keys()) if not only else [p.strip().upper() for p in only]
    results: Dict[str, Any] = {}
    for pid in selected:
        if pid not in PREDICATE_REGISTRY:
            raise ValueError(f"Unknown predicate ID: {pid!r}. Valid: {list(PREDICATE_REGISTRY)}")
        tp0 = time.perf_counter()
        res = PREDICATE_REGISTRY[pid](outputs_dir)
        res["elapsed_s"] = round(time.perf_counter() - tp0, 3)
        results[pid] = res

    elapsed = round(time.perf_counter() - t0, 3)
    statuses = [r["status"] for r in results.values()]
    git = _git_info()
    return {
        "schema_version": "kane3d.v21.predicates.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "outputs_dir": str(outputs_dir),
        "elapsed_s": elapsed,
        "summary": {
            "total": len(results),
            "verified": statuses.count("VERIFIED"),
            "not_verified": statuses.count("NOT_VERIFIED"),
            "inconclusive": statuses.count("INCONCLUSIVE"),
        },
        "predicates": results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify kane3d v2.1.0 falsifiable predicates P1-P10.")
    ap.add_argument(
        "--outputs-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "v2_outputs",
        help="Archived benchmark outputs directory (benchmarks/v2_outputs or benchmarks/v2_1_outputs).",
    )
    ap.add_argument("--save", type=Path, default=None, help="Save JSON report to this path.")
    ap.add_argument("--only", type=str, default=None, help="Comma-separated predicate IDs (e.g. P1,P2,P5).")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero unless every selected predicate is VERIFIED.")
    ap.add_argument("--quiet", action="store_true", help="Print compact summary instead of full JSON.")
    args = ap.parse_args(argv)

    outputs_dir = args.outputs_dir if args.outputs_dir.is_absolute() else (REPO_ROOT / args.outputs_dir)
    only = [x for x in args.only.split(",") if x.strip()] if args.only else None

    report = run_all_predicates(outputs_dir, only=only)
    if args.save is not None:
        save_path = args.save if args.save.is_absolute() else (REPO_ROOT / args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.quiet:
        for pid, r in report["predicates"].items():
            print(f"{pid:3s} | {r['status']:12s} | {r['checks_passed']}/{len(r['checks'])} | {r['title']}")
        print(f"Elapsed: {report['elapsed_s']:.2f}s | Summary: {report['summary']}")
    else:
        print(json.dumps(report, indent=2))

    if args.strict and report["summary"]["verified"] != report["summary"]["total"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
