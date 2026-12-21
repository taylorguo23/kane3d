#!/usr/bin/env python3
"""GPU Atomistic Quality Ablations & 3D Mesoscopic Quality Phase Maps (kane3d v1.0.0).

Executes two coupled multi-scale quality experiments across HgTe, PbSe, and PbS with
incremental atomic JSON checkpointing and generates three publication figures:

1. GPU Experiment 1 — Atomistic Superlattice Quality Ablations (31k-112k spin-orbitals):
   - Neck-width ablation: pinched/thin neck (0.30*D) vs nominal (0.50-0.61*D) vs
     wide/over-fused neck (0.72*D) via matrix-free CuPy KPM region-projected LDOS
     (dot center vs neck) and GPU Kubo-Greenwood IR optical absorption.
   - Surface passivation & site-disorder ablation: clean passivated vs unpassivated
     dangling bonds vs unpassivated + site-diagonal electrostatic/surface perturbation,
     quantifying sub-gap atomistic LDOS trap-tail density.

2. GPU Experiment 2 — Dense Predictive "Better vs. Worse Quality" Phase Diagrams:
   - HgTe (MWIR 3-5 um, D=8.4 nm, 200 K), PbSe (eSWIR/MWIR, D=6.5 nm, 300 K),
     and PbS (SWIR, D=5.4 nm, 300 K):
     * Grid A: size_polydispersity_frac (1.5%..14%) x (d_neck / D) (0.0..0.65)
     * Grid B: broken_neck_fraction (0%..60%) x trap_density_cm3 (1e14..1e18 cm^-3)

3. Publication Figures (benchmarks/results/quality_maps_and_audit/figures/ and paper/scipost_codebases/figures/:
   fig5_atomistic_quality_ablations, fig6_mesoscopic_quality_phase_maps, fig7_literature_envelope_audit):
   - fig_w2_literature_antihero_audit.png
   - fig_w2_quality_phase_maps_hgte_pbse_pbs.png
   - fig_w2_gpu_atomistic_quality_ablations.png
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

for _blas_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_env, "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kane3d.gpu_tb.kpm_and_chefsi import compute_region_projected_ldos
from kane3d.gpu_tb.qd_geometries import build_qdsl_mask
from kane3d.gpu_tb.stencil_cuda import (
    SITE_SURFACE,
    SITE_VACUUM,
    MatrixFreeZincblendeStencil,
    unpack_2bit,
)
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.schema.crystal_contract import (
    certify_hopping_graph,
    compute_material_card_sha256,
)
from kane3d.solvers.atomistic_optical_extractor import (
    build_atomistic_region_masks,
    compute_file_sha256,
    compute_provenance_sha256,
    compute_subgap_ldos_contrast,
    evaluate_multik_batched_kubo_optics,
    extract_ldos_gap_and_subgap_metrics,
    find_midgap_fermi_eV,
    plan_nominal_first_ablation_order,
    run_kubo_precision_parity_check,
    summarize_region_mask_counts,
    validate_checkpoint_provenance,
)
from kane3d.solvers.cqd_superlattice_transport import (
    SuperlatticeQualitySpec,
    solve_cqd_superlattice_transport,
)
from kane3d.solvers.literature_envelope_audit import (
    compute_blip_detectivity_jones,
    load_literature_records,
    run_literature_audit_suite,
)

_DISORDER_KERNELS: Dict[Tuple[Any, ...], Any] = {}

REGIME_TO_CODE: Dict[str, int] = {
    "trap_pinned_insulator": 0,
    "percolative_hopping": 1,
    "weak_localization_crossover": 2,
    "coherent_miniband": 3,
}


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def make_site_disorder_vector(
    base: Any,
    *,
    sigma_core_eV: float = 0.08,
    sigma_surf_eV: float = 0.35,
    seed: int = 20261217,
) -> np.ndarray:
    """Deterministic per-atom Gaussian potential (core=sigma_core, code-3 surface=sigma_surf, code-0 vacuum=0)."""
    if hasattr(base, "unpack_site_codes"):
        an, cat = base.unpack_site_codes()
    else:
        an = unpack_2bit(base.anion_codes, int(base.n_prim))
        cat = unpack_2bit(base.cation_codes, int(base.n_prim))
    codes = np.stack((an, cat), axis=-1).reshape(-1)
    active = codes != SITE_VACUUM
    surface = codes == SITE_SURFACE
    if not np.any(active):
        raise ValueError("Cannot disorder a stencil with no active atoms")
    rng = np.random.default_rng(int(seed))
    v = np.zeros(int(base.n_atoms), dtype=np.float64)
    core = active & ~surface
    v[core] = float(sigma_core_eV) * np.clip(
        rng.standard_normal(int(np.count_nonzero(core))), -3.0, 3.0
    )
    v[surface] = float(sigma_surf_eV) * np.clip(
        rng.standard_normal(int(np.count_nonzero(surface))), -3.0, 3.0
    )
    v[~active] = 0.0
    return v


class SiteDisorderStencilWrapper:
    """Matrix-free site-diagonal disorder decorator for CPU & CuPy GPU tight-binding stencils.

    Implements H_dis = H_base + diag(repeat(v_atom_eV, local_dim)). Because a site-scalar
    potential commutes identically with atomic position r_alpha, velocity_matvec_{cpu,gpu}
    delegates unchanged to H_base.
    """

    def __init__(self, base: Any, v_atom_eV: np.ndarray) -> None:
        self.base = base
        self.v_atom_eV = np.asarray(v_atom_eV, dtype=np.float64).reshape(-1).copy()
        if self.v_atom_eV.size != int(base.n_atoms):
            raise ValueError("v_atom_eV length must equal base.n_atoms")
        if not np.all(np.isfinite(self.v_atom_eV)):
            raise ValueError("v_atom_eV must be finite")
        if bool(getattr(base, "has_vacuum", False)):
            active = np.asarray(base.active_atom_mask_cpu(), dtype=bool).reshape(-1)
            if np.any(self.v_atom_eV[~active] != 0.0):
                raise ValueError("Vacuum atoms must carry strictly zero site disorder")

        self.dimension = int(base.dimension)
        self.n_atoms = int(base.n_atoms)
        self.n_prim = int(base.n_prim)
        self.local_dim = int(base.local_dim)
        self.grid_shape = tuple(base.grid_shape)
        self._v_dof_cpu = np.repeat(self.v_atom_eV, self.local_dim)
        self._on_gpu = False
        self._gpu_v: Any = None
        self._gpu_dtype_key: Optional[str] = None
        self._cp: Any = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    @property
    def xbar_actual(self) -> Any:
        return self.base.xbar_actual

    @property
    def has_vacuum(self) -> bool:
        return bool(self.base.has_vacuum)

    @property
    def k_frac(self) -> Any:
        return self.base.k_frac

    @property
    def a_ref_A(self) -> float:
        return float(self.base.a_ref_A)

    def active_atom_mask_cpu(self) -> np.ndarray:
        return self.base.active_atom_mask_cpu()

    def set_k_frac(self, k_frac: Any) -> Any:
        return self.base.set_k_frac(k_frac)

    def zero_vacuum_inplace(self, vec: Any, backend: str = "auto") -> Any:
        return self.base.zero_vacuum_inplace(vec, backend=backend)

    def bytes_per_matvec(self, dtype: Any) -> int:
        return int(self.base.bytes_per_matvec(dtype))

    def estimate_spectral_bounds(self, margin: float = 0.05) -> Tuple[float, float]:
        lo, hi = self.base.estimate_spectral_bounds(margin=margin)
        d = float(np.max(np.abs(self.v_atom_eV))) if self.v_atom_eV.size else 0.0
        return float(lo) - d, float(hi) + d

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        return self.base.matvec_cpu(x) + self._v_dof_cpu.astype(x.dtype, copy=False).reshape(x.shape) * x

    def chebyshev_step_cpu(self, v_cur: np.ndarray, v_old: np.ndarray, a_scale: float, b_shift: float) -> None:
        a, b = float(a_scale), float(b_shift)
        dt = np.float32 if v_old.dtype == np.complex64 else np.float64
        hv = np.asarray(self.base.matvec_cpu(v_cur), dtype=v_old.dtype)
        vd = self._v_dof_cpu.astype(dt, copy=False).reshape(v_cur.shape)
        nxt = dt(2.0 / a) * (hv - dt(b) * v_cur + vd * v_cur)
        v_old[...] = nxt - v_old

    def chebyshev_step_fused_cpu(self, v_cur: np.ndarray, v_old: np.ndarray, a_scale: float, b_shift: float) -> Tuple[float, float]:
        self.chebyshev_step_cpu(v_cur, v_old, a_scale, b_shift)
        vc = v_cur.astype(np.complex128, copy=False).reshape(-1)
        vn = v_old.astype(np.complex128, copy=False).reshape(-1)
        return float(np.vdot(vc, vc).real), float(np.vdot(vn, vc).real)

    def velocity_matvec_cpu(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        return self.base.velocity_matvec_cpu(x, axis=axis)

    def to_gpu(self) -> "SiteDisorderStencilWrapper":
        if not self._on_gpu:
            import cupy as cp  # type: ignore[import-not-found]
            self._cp = cp
            self.base.to_gpu()
            self._gpu_v = cp.asarray(self._v_dof_cpu, dtype=cp.float64)
            self._gpu_dtype_key = "c128"
            self._on_gpu = True
        return self

    def _ensure_gpu_dtype(self, dtype: Any) -> Any:
        import cupy as cp  # type: ignore[import-not-found]
        self.to_gpu()
        dt = np.dtype(dtype)
        key = "c64" if dt == np.dtype(np.complex64) else "c128"
        if self._gpu_dtype_key != key or self._gpu_v is None:
            self._gpu_v = cp.asarray(
                self._v_dof_cpu, dtype=cp.float32 if key == "c64" else cp.float64
            )
            self._gpu_dtype_key = key
        if hasattr(self.base, "_ensure_gpu_dtype"):
            return self.base._ensure_gpu_dtype(dt)
        return None

    def matvec_gpu(self, x: Any, y: Any = None) -> Any:
        self._ensure_gpu_dtype(x.dtype)
        res = self.base.matvec_gpu(x, y)
        out = y if res is None else res
        out.reshape(-1, self.dimension)[:] += self._gpu_v[None, :] * x.reshape(-1, self.dimension)
        return out

    def chebyshev_step_gpu(self, v_cur: Any, v_old: Any, a_scale: float, b_shift: float) -> Any:
        self._ensure_gpu_dtype(v_old.dtype)
        res = self.base.chebyshev_step_gpu(v_cur, v_old, float(a_scale), float(b_shift))
        v_next = (v_old if res is None else res).reshape(-1, self.dimension)
        scale_val = self._gpu_v.dtype.type(2.0 / float(a_scale))
        v_next[:] += (scale_val * self._gpu_v)[None, :] * v_cur.reshape(-1, self.dimension)
        return res

    def chebyshev_step_fused_gpu(
        self,
        v_cur: Any,
        v_old: Any,
        a_scale: float,
        b_shift: float,
        norm2_dev: Any = None,
        dot_dev: Any = None,
    ) -> Tuple[Any, Any]:
        res = self.chebyshev_step_gpu(v_cur, v_old, a_scale, b_shift)
        v_next = (v_old if res is None else res).reshape(-1)
        vc = v_cur.reshape(-1)
        norm2 = self._cp.sum(vc.real * vc.real + vc.imag * vc.imag, dtype=self._cp.float64)
        dot_re = self._cp.sum(v_next.real * vc.real + v_next.imag * vc.imag, dtype=self._cp.float64)
        if norm2_dev is not None:
            norm2_dev[0] = norm2
        if dot_dev is not None:
            dot_dev[0] = dot_re
        return norm2, dot_re

    def velocity_matvec_gpu(self, x: Any, out: Any = None, axis: int = 0) -> Any:
        self._ensure_gpu_dtype(x.dtype)
        return self.base.velocity_matvec_gpu(x, out=out, axis=axis)

    def free_gpu(self) -> None:
        if hasattr(self.base, "free_gpu"):
            self.base.free_gpu()
        self._gpu_v = None
        self._gpu_dtype_key = None
        self._on_gpu = False


def _atomistic_material_baselines(smoke: bool) -> List[Dict[str, Any]]:
    if smoke:
        return [
            {
                "material": "HgTe",
                "lattice": "zincblende",
                "repeat": (4, 4, 4),
                "core_diameter_nm": 2.1,
                "nominal_neck_ratio": 0.50,
                "dot_shape": "truncated_cube",
                "vacuum_z_nm": 0.45,
                "ef_window_eV": (-0.30, 0.30),
                "refractive_index": 3.3,
            },
            {
                "material": "PbSe",
                "lattice": "rocksalt",
                "repeat": (4, 4, 4),
                "core_diameter_nm": 2.0,
                "nominal_neck_ratio": 0.55,
                "dot_shape": "truncated_cube",
                "vacuum_z_nm": 0.45,
                "ef_window_eV": (-0.15, 0.45),
                "refractive_index": 3.7,
            },
            {
                "material": "PbS",
                "lattice": "rocksalt",
                "repeat": (4, 4, 4),
                "core_diameter_nm": 2.0,
                "nominal_neck_ratio": 0.55,
                "dot_shape": "truncated_cube",
                "vacuum_z_nm": 0.45,
                "ef_window_eV": (-0.10, 0.55),
                "refractive_index": 3.4,
            },
        ]
    return [
        {
            "material": "HgTe",
            "lattice": "zincblende",
            "repeat": (8, 8, 8),
            "core_diameter_nm": 4.8,
            "nominal_neck_ratio": 0.50,
            "dot_shape": "cube",
            "vacuum_z_nm": 0.35,
            "ef_window_eV": (-0.32, 0.25),
            "refractive_index": 3.3,
        },
        {
            "material": "PbSe",
            "lattice": "rocksalt",
            "repeat": (10, 10, 10),
            "core_diameter_nm": 5.7,
            "nominal_neck_ratio": round(3.5 / 5.7, 4),  # 0.6140*D = 3.50 nm (Kavrik 2022 anchor)
            "dot_shape": "truncated_cube",
            "vacuum_z_nm": 0.90,
            "ef_window_eV": (-0.10, 0.38),
            "refractive_index": 3.7,
        },
        {
            "material": "PbS",
            "lattice": "rocksalt",
            "repeat": (9, 9, 9),
            "core_diameter_nm": 5.0,
            "nominal_neck_ratio": 0.50,  # 2.50 nm
            "dot_shape": "truncated_cube",
            "vacuum_z_nm": 0.65,
            "ef_window_eV": (-0.05, 0.50),
            "refractive_index": 3.4,
        },
    ]


def _build_ablation_variants(nom_r: float) -> List[Dict[str, Any]]:
    """Return preregistered Wave 3C atomistic quality ablation & control matrix (nominal first)."""
    raw_variants = [
        {
            "case_id": "neck_nominal_clean",
            "ablation_axis": "baseline_nominal_clean",
            "neck_ratio": float(nom_r),
            "surface_mode": "passivated",
            "sigma_core_eV": 0.0,
            "sigma_surf_eV": 0.0,
        },
        {
            "case_id": "neck_pinched_0p30D",
            "ablation_axis": "neck_width",
            "neck_ratio": 0.30,
            "surface_mode": "passivated",
            "sigma_core_eV": 0.0,
            "sigma_surf_eV": 0.0,
        },
        {
            "case_id": "neck_wide_0p72D",
            "ablation_axis": "neck_width",
            "neck_ratio": 0.72,
            "surface_mode": "passivated",
            "sigma_core_eV": 0.0,
            "sigma_surf_eV": 0.0,
        },
        {
            "case_id": "surface_zero_shift_control",
            "ablation_axis": "surface_control",
            "neck_ratio": float(nom_r),
            "surface_mode": "zero_shift",
            "sigma_core_eV": 0.0,
            "sigma_surf_eV": 0.0,
        },
        {
            "case_id": "surface_passivated_core_only_disordered",
            "ablation_axis": "surface_control",
            "neck_ratio": float(nom_r),
            "surface_mode": "passivated",
            "sigma_core_eV": 0.08,
            "sigma_surf_eV": 0.0,
        },
        {
            "case_id": "surface_passivated_disordered",
            "ablation_axis": "surface_control",
            "neck_ratio": float(nom_r),
            "surface_mode": "passivated",
            "sigma_core_eV": 0.08,
            "sigma_surf_eV": 0.35,
        },
        {
            "case_id": "surface_unpassivated_dangling",
            "ablation_axis": "surface_disorder",
            "neck_ratio": float(nom_r),
            "surface_mode": "unpassivated",
            "sigma_core_eV": 0.0,
            "sigma_surf_eV": 0.0,
        },
        {
            "case_id": "surface_unpassivated_disordered",
            "ablation_axis": "surface_disorder",
            "neck_ratio": float(nom_r),
            "surface_mode": "unpassivated",
            "sigma_core_eV": 0.08,
            "sigma_surf_eV": 0.35,
        },
    ]
    return plan_nominal_first_ablation_order(raw_variants, nominal_case_id="neck_nominal_clean")


def _resolve_surface_shifts_eV(lattice: str, surface_mode: str) -> Tuple[float, float]:
    mode = str(surface_mode).strip().lower()
    if lattice == "zincblende":
        if mode == "passivated":
            return (-15.0, 15.0)
        if mode in ("zero_shift", "unpassivated"):
            return (0.0, 0.0)
        raise ValueError(f"Unknown zincblende surface_mode={surface_mode!r}")
    if mode == "passivated":
        return (-0.30, 0.30)
    if mode == "zero_shift":
        return (0.0, 0.0)
    if mode == "unpassivated":
        return (0.18, -0.18)
    raise ValueError(f"Unknown rocksalt surface_mode={surface_mode!r}")


def _run_experiment1_atomistic_ablations(
    payload: Dict[str, Any],
    out_json: Path,
    *,
    backend: str,
    smoke: bool,
    cp: Any,
    dev_name: str,
    case_digests: Mapping[str, str],
    shuffle_non_nominal_seed: Optional[int] = None,
) -> None:
    precision_dtype = "c128"
    n_moments = 256 if smoke else 1536
    n_probes = 4 if smoke else 8
    k_pts = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)]
    k_wts = [0.5, 0.5]

    kubo_n_subbatches = 2 if smoke else 3
    kubo_probes_per_subbatch_per_k = 2
    kubo_fermi_deg = 48 if smoke else None
    kubo_time_steps = 24 if smoke else None
    kubo_eta_eV = 0.08 if smoke else 0.06

    exp1 = payload.setdefault("experiment1_gpu_atomistic_ablations", {})
    exp1["solver_engine"] = "gpu_or_cpu_2d_atomistic_tight_binding_sp3s_sp3d5s_soc"
    exp1["settings"] = {
        "precision_dtype": precision_dtype,
        "n_moments": n_moments,
        "n_probes": n_probes,
        "k_points": [list(k) for k in k_pts],
        "k_weights": k_wts,
        "kubo_n_subbatches": kubo_n_subbatches,
        "kubo_probes_per_subbatch_per_k": kubo_probes_per_subbatch_per_k,
        "kubo_total_probe_k_evaluations": kubo_n_subbatches * len(k_pts) * kubo_probes_per_subbatch_per_k,
        "kubo_broadening_eV": kubo_eta_eV,
        "disorder_sigma_core_eV": 0.08,
        "disorder_sigma_surface_eV": 0.35,
        "nominal_first_enforced": True,
    }
    mat_store = exp1.setdefault("materials", {})

    e_grid = np.linspace(-2.2, 2.4, 921 if not smoke else 461, dtype=np.float64)
    omega_opt = np.linspace(0.08, 2.10, 120 if not smoke else 48, dtype=np.float64)

    for mcfg in _atomistic_material_baselines(smoke):
        mat_name = mcfg["material"]
        m_entry = mat_store.setdefault(mat_name, {"cases": {}})
        cases_dict = m_entry.setdefault("cases", {})
        d_core = float(mcfg["core_diameter_nm"])
        nom_r = float(mcfg["nominal_neck_ratio"])

        ordered_variants = _build_ablation_variants(nom_r)
        if shuffle_non_nominal_seed is not None:
            rng_shuf = np.random.default_rng(int(shuffle_non_nominal_seed))
            tail = list(ordered_variants[1:])
            perm = rng_shuf.permutation(len(tail))
            shuffled_in = [tail[int(i)] for i in perm] + [ordered_variants[0]]
            ordered_variants = plan_nominal_first_ablation_order(shuffled_in)

        card = get_material_card(mat_name)
        card_sha = compute_material_card_sha256(card)
        raw_a0 = card.a0_A
        a0_A = float(
            raw_a0.get(mat_name, next(iter(raw_a0.values())))
            if isinstance(raw_a0, dict)
            else raw_a0
        )
        m_entry["material_card_id"] = card.name
        m_entry["card_sha256"] = card_sha

        for var in ordered_variants:
            cid = str(var["case_id"])
            case_dig_key = f"exp1::{mat_name}::{cid}"
            expected_case_sha = case_digests[case_dig_key]

            if (
                cid in cases_dict
                and cases_dict[cid].get("completed") is True
                and cases_dict[cid].get("case_provenance_sha256") == expected_case_sha
            ):
                print(f"[Exp1 Skip Resume] {mat_name}/{cid} already completed (digest verified)", flush=True)
                continue

            t_c0 = time.perf_counter()
            d_neck = round(float(var["neck_ratio"]) * d_core, 4)
            mask = build_qdsl_mask(
                geometry="square_2d",
                n=mcfg["repeat"],
                core_diameter_nm=d_core,
                neck_diameter_nm=d_neck,
                dot_shape=mcfg["dot_shape"],
                truncation_q=0.45,
                neck_mode="epitaxial_contact",
                lattice=mcfg["lattice"],
                a_ref_A=a0_A,
                vacuum_z_nm=mcfg["vacuum_z_nm"],
                mark_surface_sites=True,
            )
            cert = certify_hopping_graph(
                mask,
                card,
                expected_periodic_winding_ranks=[2],
                require_vacuum_isolation=True,
            )

            surf_mode = str(var["surface_mode"])
            shift_an_eV, shift_cat_eV = _resolve_surface_shifts_eV(mcfg["lattice"], surf_mode)
            is_pass = surf_mode == "passivated"
            sig_core = float(var["sigma_core_eV"])
            sig_surf = float(var["sigma_surf_eV"])
            has_dis = (sig_core > 0.0) or (sig_surf > 0.0)

            if mcfg["lattice"] == "zincblende":
                base_stencil: Any = MatrixFreeZincblendeStencil.from_2bit_masks(
                    repeat=mask.repeat,
                    anion_codes=mask.anion_codes,
                    cation_codes=mask.cation_codes,
                    params=card,  # type: ignore[arg-type]
                    a_ref_A=mask.a_ref_A,
                    k_frac=(0.0, 0.0, 0.0),
                    passivation_anion_shift_eV=shift_an_eV,
                    passivation_cation_shift_eV=shift_cat_eV,
                )
            else:
                base_stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
                    repeat=mask.repeat,
                    anion_codes=mask.anion_codes,
                    cation_codes=mask.cation_codes,
                    params=card.to_gpu_stencil_params(),  # type: ignore[union-attr]
                    a_ref_A=mask.a_ref_A,
                    k_frac=(0.0, 0.0, 0.0),
                    include_nnn=False,
                    surface_anion_shift_eV=shift_an_eV,
                    surface_cation_shift_eV=shift_cat_eV,
                )

            if has_dis:
                v_dis = make_site_disorder_vector(
                    base_stencil,
                    sigma_core_eV=sig_core,
                    sigma_surf_eV=sig_surf,
                    seed=20261217,
                )
                stencil: Any = SiteDisorderStencilWrapper(base_stencil, v_dis)
            else:
                stencil = base_stencil

            print(
                f"[Wave2 Exp1] {mat_name}/{cid}: D={d_core} nm, neck={d_neck:.3f} nm "
                f"({cert.active_spin_orbitals} spin-orbitals, mode={surf_mode}, dis=({sig_core},{sig_surf})) "
                f"on {dev_name} (backend={backend}, dtype={precision_dtype})",
                flush=True,
            )

            reg_masks = build_atomistic_region_masks(
                mask,
                mcfg["lattice"],
                core_diameter_nm=d_core,
                neck_diameter_nm=d_neck,
            )
            mask_counts = summarize_region_mask_counts(
                reg_masks,
                bridged_neck_superset=np.asarray(mask.region_mask("bridged_neck"), dtype=bool).ravel(),
            )
            ldos_res = compute_region_projected_ldos(
                stencil,
                reg_masks,
                n_moments=n_moments,
                n_probes=n_probes,
                probe_type="rademacher",
                kernel="pos_kb2",
                kernel_beta=6.0,
                e_grid=e_grid,
                bounds_method="lanczos",
                lanczos_steps=48,
                safety_pad_frac=0.02,
                k_points=k_pts,
                k_weights=k_wts,
                backend=backend,
                dtype=precision_dtype,
                seed=20261217,
            )

            case_intrinsic_ef = find_midgap_fermi_eV(
                ldos_res["full"].e_grid,
                ldos_res["full"].ldos_per_atom,
                mcfg["ef_window_eV"],
            )

            # Strictly lock common Fermi reference, sub-gap window & optical window from neck_nominal_clean
            if cid == "neck_nominal_clean":
                ef_ref = case_intrinsic_ef
                prelim_nom = extract_ldos_gap_and_subgap_metrics(
                    ldos_res,
                    reg_masks,
                    fermi_reference_eV=ef_ref,
                    subgap_window_eV=(ef_ref - 0.10, ef_ref + 0.10),
                )
                clean_gap_ref = float(prelim_nom["full_ldos_gap_eV"])
                sub_half = 0.30 * max(clean_gap_ref, 0.25)
                locked_sub_win = (ef_ref - sub_half, ef_ref + sub_half)
                locked_opt_win = (
                    max(float(omega_opt[0]), 0.35 * max(clean_gap_ref, 0.25)),
                    min(float(omega_opt[-1]), max(clean_gap_ref, 0.25) + 0.95),
                )
                m_entry["locked_nominal_reference"] = {
                    "fermi_reference_eV": round(ef_ref, 8),
                    "clean_full_gap_eV": round(clean_gap_ref, 8),
                    "subgap_window_eV": [round(locked_sub_win[0], 8), round(locked_sub_win[1], 8)],
                    "optical_search_window_eV": [round(locked_opt_win[0], 8), round(locked_opt_win[1], 8)],
                }
            else:
                if "neck_nominal_clean" not in cases_dict:
                    raise RuntimeError(
                        f"Run-order invariant violated: neck_nominal_clean missing before {mat_name}/{cid}"
                    )
                nom_lock = m_entry.get("locked_nominal_reference")
                if not isinstance(nom_lock, Mapping):
                    c_nom_ldos = cases_dict["neck_nominal_clean"]["kpm_ldos"]
                    ef_ref = float(c_nom_ldos["fermi_reference_eV"])
                    clean_gap_ref = float(c_nom_ldos["full_ldos_gap_eV"])
                    sub_half = 0.30 * max(clean_gap_ref, 0.25)
                    locked_sub_win = (ef_ref - sub_half, ef_ref + sub_half)
                    locked_opt_win = (
                        max(float(omega_opt[0]), 0.35 * max(clean_gap_ref, 0.25)),
                        min(float(omega_opt[-1]), max(clean_gap_ref, 0.25) + 0.95),
                    )
                else:
                    ef_ref = float(nom_lock["fermi_reference_eV"])
                    locked_sub_win = (
                        float(nom_lock["subgap_window_eV"][0]),
                        float(nom_lock["subgap_window_eV"][1]),
                    )
                    locked_opt_win = (
                        float(nom_lock["optical_search_window_eV"][0]),
                        float(nom_lock["optical_search_window_eV"][1]),
                    )

            ldos_metrics = extract_ldos_gap_and_subgap_metrics(
                ldos_res,
                reg_masks,
                fermi_reference_eV=ef_ref,
                subgap_window_eV=locked_sub_win,
            )

            lx_A = mask.repeat[0] * float(mask.a_ref_A)
            ly_A = mask.repeat[1] * float(mask.a_ref_A)
            lz_slab_A = max(10.0 * d_core, lx_A * 0.85)

            kubo_eval = evaluate_multik_batched_kubo_optics(
                stencil,
                omega_eV=omega_opt,
                fermi_eV=ef_ref,
                temperature_K=300.0,
                broadening_eV=kubo_eta_eV,
                k_points=k_pts,
                k_weights=k_wts,
                n_subbatches=kubo_n_subbatches,
                probes_per_subbatch_per_k=kubo_probes_per_subbatch_per_k,
                fermi_degree=kubo_fermi_deg,
                n_time_steps=kubo_time_steps,
                bounds=ldos_res["full"].spectral_bounds,
                slab_area_A2=float(lx_A * ly_A),
                slab_thickness_A=float(lz_slab_A),
                refractive_index=float(mcfg["refractive_index"]),
                search_window_eV=locked_opt_win,
                backend=backend,
                dtype=precision_dtype,
                seed=1729,
            )

            peak_vram_mb = max(
                float(ldos_res["full"].peak_vram_mb),
                float(kubo_eval["peak_vram_mb"]),
            )
            if cp is not None:
                pool_mb = float(cp.get_default_memory_pool().total_bytes()) / (1024.0 * 1024.0)
                peak_vram_mb = max(peak_vram_mb, pool_mb)

            z_mask = (e_grid >= -1.0) & (e_grid <= 1.3)
            wall_s = round(time.perf_counter() - t_c0, 3)

            neck_gap_v = ldos_metrics["bridge_only_neck_gap_eV"]
            neck_gap_se_v = ldos_metrics["bridge_only_neck_gap_se_eV"]
            opt_on_v = kubo_eval["optical_onset_50pct_eV"]
            opt_on_se_v = kubo_eval["optical_onset_se_eV"]

            cases_dict[cid] = {
                "completed": True,
                "case_provenance_sha256": expected_case_sha,
                "ablation_axis": var["ablation_axis"],
                "surface_mode": surf_mode,
                "surface_shifts_eV": [shift_an_eV, shift_cat_eV],
                "passivated": is_pass,
                "site_disorder": has_dis,
                "disorder_sigma_core_eV": sig_core,
                "disorder_sigma_surface_eV": sig_surf,
                "geometry": {
                    "repeat": list(mcfg["repeat"]),
                    "dot_shape": mcfg["dot_shape"],
                    "pitch_nm": round(0.1 * lx_A, 6),
                    "core_diameter_nm": d_core,
                    "neck_diameter_nm": d_neck,
                    "neck_over_core_ratio": round(d_neck / d_core, 4),
                    "assumed_slab_thickness_nm": round(0.1 * lz_slab_A, 6),
                    "active_atoms": int(cert.active_atoms),
                    "active_spin_orbitals": int(cert.active_spin_orbitals),
                    "periodic_winding_ranks": list(cert.periodic_winding_ranks),
                    "region_atom_counts": mask_counts,
                    "mask_sha256": mask.mask_sha256,
                },
                "kpm_ldos": {
                    "dtype": precision_dtype,
                    "fermi_reference_eV": round(ef_ref, 6),
                    "case_intrinsic_midgap_eV": round(case_intrinsic_ef, 6),
                    "kpm_effective_sigma_eV": round(float(ldos_metrics["kpm_effective_sigma_eV"]), 6),
                    "gap_resolved": bool(ldos_metrics["gap_resolved"]),
                    "gap_collapsed": bool(ldos_metrics["gap_collapsed"]),
                    "full_ldos_gap_eV": round(float(ldos_metrics["full_ldos_gap_eV"]), 6),
                    "full_ldos_gap_se_eV": round(float(ldos_metrics["full_ldos_gap_se_eV"]), 6),
                    "dot_center_gap_eV": round(float(ldos_metrics["dot_center_gap_eV"]), 6),
                    "dot_center_gap_se_eV": round(float(ldos_metrics["dot_center_gap_se_eV"]), 6),
                    "bridge_only_neck_gap_eV": (
                        round(float(neck_gap_v), 6) if neck_gap_v is not None else None
                    ),
                    "bridge_only_neck_gap_se_eV": (
                        round(float(neck_gap_se_v), 6) if neck_gap_se_v is not None else None
                    ),
                    "bridge_neck_minus_dot_contrast_meV": (
                        round(float(ldos_metrics["bridge_neck_minus_dot_contrast_meV"]), 2)
                        if ldos_metrics["bridge_neck_minus_dot_contrast_meV"] is not None
                        else None
                    ),
                    "bridge_neck_minus_dot_contrast_se_meV": (
                        round(float(ldos_metrics["bridge_neck_minus_dot_contrast_se_meV"]), 2)
                        if ldos_metrics["bridge_neck_minus_dot_contrast_se_meV"] is not None
                        else None
                    ),
                    "subgap_window_eV": [round(locked_sub_win[0], 5), round(locked_sub_win[1], 5)],
                    "subgap_integrated_states_per_atom": float(
                        ldos_metrics["subgap_integrated_states_per_atom"]
                    ),
                    "subgap_integrated_se_states_per_atom": float(
                        ldos_metrics["subgap_integrated_se_states_per_atom"]
                    ),
                    "subgap_mean_ldos_states_per_eV_atom": round(
                        float(ldos_metrics["subgap_mean_ldos_states_per_eV_atom"]), 6
                    ),
                    "kpm_leakage_floor_states_per_atom": float(
                        ldos_metrics["kpm_leakage_floor_states_per_atom"]
                    ),
                    "surface_subgap_states_per_atom": (
                        round(float(ldos_metrics["surface_subgap_states_per_atom"]), 6)
                        if ldos_metrics["surface_subgap_states_per_atom"] is not None
                        else None
                    ),
                    "core_interior_subgap_states_per_atom": (
                        round(float(ldos_metrics["core_interior_subgap_states_per_atom"]), 6)
                        if ldos_metrics["core_interior_subgap_states_per_atom"] is not None
                        else None
                    ),
                    "surface_to_core_subgap_ratio": (
                        round(float(ldos_metrics["surface_to_core_subgap_ratio"]), 4)
                        if ldos_metrics["surface_to_core_subgap_ratio"] is not None
                        else None
                    ),
                    "matvec_count": int(ldos_res["full"].matvec_count),
                    "gpu_kernel_ms": round(float(ldos_res["full"].gpu_kernel_ms), 3),
                    "elapsed_s": round(float(ldos_res["full"].elapsed_s), 3),
                    "cpu_fallback": bool(ldos_res["full"].cpu_fallback),
                    "zoom_e_grid_eV": [round(float(x), 4) for x in e_grid[z_mask]],
                    "zoom_ldos_full": [round(float(x), 6) for x in ldos_res["full"].ldos_per_atom[z_mask]],
                    "zoom_ldos_dot": [round(float(x), 6) for x in ldos_res["dot_center"].ldos_per_atom[z_mask]],
                    "zoom_ldos_bridge_neck": [
                        round(float(x), 6) for x in ldos_res["bridge_only_neck"].ldos_per_atom[z_mask]
                    ],
                    "zoom_ldos_surface": [
                        round(float(x), 6) for x in ldos_res["surface"].ldos_per_atom[z_mask]
                    ],
                },
                "kubo_optics": {
                    "dtype": precision_dtype,
                    "resolved": bool(kubo_eval["resolved"]),
                    "peak_positive_resolved": bool(kubo_eval["peak_positive_resolved"]),
                    "resolution_status": str(kubo_eval["resolution_status"]),
                    "search_window_eV": [round(locked_opt_win[0], 5), round(locked_opt_win[1], 5)],
                    "assumed_slab_thickness_nm": round(float(kubo_eval["assumed_slab_thickness_nm"]), 6),
                    "refractive_index": float(kubo_eval["refractive_index"]),
                    "k_points": kubo_eval["k_points"],
                    "k_weights": kubo_eval["k_weights"],
                    "n_subbatches": int(kubo_eval["n_subbatches"]),
                    "probes_per_subbatch_per_k": int(kubo_eval["probes_per_subbatch_per_k"]),
                    "total_probe_k_evaluations": int(kubo_eval["total_probe_k_evaluations"]),
                    "optical_onset_50pct_eV": (
                        round(float(opt_on_v), 6) if opt_on_v is not None else None
                    ),
                    "optical_onset_se_eV": (
                        round(float(opt_on_se_v), 6) if opt_on_se_v is not None else None
                    ),
                    "optical_cutoff_wavelength_um": (
                        round(float(kubo_eval["optical_cutoff_wavelength_um"]), 4)
                        if kubo_eval["optical_cutoff_wavelength_um"] is not None
                        else None
                    ),
                    "optical_peak_energy_eV": (
                        round(float(kubo_eval["optical_peak_energy_eV"]), 6)
                        if kubo_eval["optical_peak_energy_eV"] is not None
                        else None
                    ),
                    "optical_peak_alpha_cm1": (
                        round(float(kubo_eval["optical_peak_alpha_cm1"]), 2)
                        if kubo_eval["optical_peak_alpha_cm1"] is not None
                        else None
                    ),
                    "optical_peak_sheet_conductance_S": (
                        float(f"{float(kubo_eval['optical_peak_sheet_conductance_S']):.6e}")
                        if kubo_eval["optical_peak_sheet_conductance_S"] is not None
                        else None
                    ),
                    "optical_peak_sheet_conductance_se_S": (
                        float(f"{float(kubo_eval['optical_peak_sheet_conductance_se_S']):.6e}")
                        if kubo_eval["optical_peak_sheet_conductance_se_S"] is not None
                        else None
                    ),
                    "raw_min_alpha_cm1": round(float(kubo_eval["raw_min_alpha_cm1"]), 2),
                    "raw_max_alpha_cm1": round(float(kubo_eval["raw_max_alpha_cm1"]), 2),
                    "negative_sample_count": int(kubo_eval["negative_sample_count"]),
                    "statistically_significant_negative_count_2sigma": int(
                        kubo_eval["statistically_significant_negative_count_2sigma"]
                    ),
                    "elapsed_s": round(float(kubo_eval["elapsed_s"]), 3),
                    "omega_eV": [round(float(x), 4) for x in kubo_eval["omega_eV"]],
                    "alpha_signed_cm1": [round(float(x), 2) for x in kubo_eval["alpha_signed_cm1"]],
                    "alpha_se_cm1": [round(float(x), 2) for x in kubo_eval["alpha_se_cm1"]],
                    "sheet_conductance_S": [
                        float(f"{float(x):.6e}") for x in kubo_eval["sheet_conductance_S"]
                    ],
                    "sheet_conductance_se_S": [
                        float(f"{float(x):.6e}") for x in kubo_eval["sheet_conductance_se_S"]
                    ],
                },
                "telemetry": {
                    "wall_s": wall_s,
                    "peak_vram_mb": round(peak_vram_mb, 3),
                },
            }
            _atomic_write_json(out_json, payload)

            on_s = f"{opt_on_v:.4f}" if opt_on_v is not None else "unresolved"
            nk_s = f"{neck_gap_v:.4f}" if neck_gap_v is not None else "n/a"
            print(
                f"  -> {mat_name}/{cid} done in {wall_s}s: full_gap={float(ldos_metrics['full_ldos_gap_eV']):.4f} eV "
                f"(resolved={ldos_metrics['gap_resolved']}, dot={float(ldos_metrics['dot_center_gap_eV']):.4f}, "
                f"bridge_neck={nk_s}), subgap={float(ldos_metrics['subgap_integrated_states_per_atom']):.5f} st/at, "
                f"Kubo onset={on_s} eV",
                flush=True,
            )

            if hasattr(stencil, "free_gpu"):
                stencil.free_gpu()
            del stencil, base_stencil
            if cp is not None:
                cp.get_default_memory_pool().free_all_blocks()
            gc.collect()

        # Summarize material-level ablation deltas with exact separate shift labels & gap-collapse honesty
        c_pin = cases_dict["neck_pinched_0p30D"]
        c_nom = cases_dict["neck_nominal_clean"]
        c_wid = cases_dict["neck_wide_0p72D"]

        full_shift_meV = 1000.0 * (
            float(c_pin["kpm_ldos"]["full_ldos_gap_eV"]) - float(c_wid["kpm_ldos"]["full_ldos_gap_eV"])
        )
        full_shift_se_meV = 1000.0 * math.hypot(
            float(c_pin["kpm_ldos"]["full_ldos_gap_se_eV"]),
            float(c_wid["kpm_ldos"]["full_ldos_gap_se_eV"]),
        )

        dot_shift_meV = 1000.0 * (
            float(c_pin["kpm_ldos"]["dot_center_gap_eV"]) - float(c_wid["kpm_ldos"]["dot_center_gap_eV"])
        )
        dot_shift_se_meV = 1000.0 * math.hypot(
            float(c_pin["kpm_ldos"]["dot_center_gap_se_eV"]),
            float(c_wid["kpm_ldos"]["dot_center_gap_se_eV"]),
        )

        pin_bn = c_pin["kpm_ldos"]["bridge_only_neck_gap_eV"]
        wid_bn = c_wid["kpm_ldos"]["bridge_only_neck_gap_eV"]
        if pin_bn is not None and wid_bn is not None:
            bn_shift_meV: Optional[float] = 1000.0 * (float(pin_bn) - float(wid_bn))
            bn_shift_se_meV: Optional[float] = 1000.0 * math.hypot(
                float(c_pin["kpm_ldos"]["bridge_only_neck_gap_se_eV"] or 0.0),
                float(c_wid["kpm_ldos"]["bridge_only_neck_gap_se_eV"] or 0.0),
            )
            sign_disagree = bool((full_shift_meV * bn_shift_meV) < 0.0)
        else:
            bn_shift_meV = None
            bn_shift_se_meV = None
            sign_disagree = False

        pin_opt = c_pin["kubo_optics"]["optical_onset_50pct_eV"]
        wid_opt = c_wid["kubo_optics"]["optical_onset_50pct_eV"]
        if (
            bool(c_pin["kubo_optics"]["resolved"])
            and bool(c_wid["kubo_optics"]["resolved"])
            and pin_opt is not None
            and wid_opt is not None
        ):
            opt_shift_meV: Optional[float] = 1000.0 * (float(pin_opt) - float(wid_opt))
            opt_shift_se_meV: Optional[float] = 1000.0 * math.hypot(
                float(c_pin["kubo_optics"]["optical_onset_se_eV"] or 0.0),
                float(c_wid["kubo_optics"]["optical_onset_se_eV"] or 0.0),
            )
        else:
            opt_shift_meV = None
            opt_shift_se_meV = None

        surface_contrasts: Dict[str, Any] = {}
        for surf_cid in (
            "surface_zero_shift_control",
            "surface_passivated_core_only_disordered",
            "surface_passivated_disordered",
            "surface_unpassivated_dangling",
            "surface_unpassivated_disordered",
        ):
            raw_c = compute_subgap_ldos_contrast(
                cases_dict[surf_cid]["kpm_ldos"],
                c_nom["kpm_ldos"],
            )
            surface_contrasts[surf_cid] = {
                "gap_resolved": bool(raw_c["gap_resolved"]),
                "gap_collapsed": bool(raw_c["gap_collapsed"]),
                "subgap_ldos_ratio": (
                    round(float(raw_c["subgap_ldos_ratio"]), 4)
                    if raw_c["subgap_ldos_ratio"] is not None
                    else None
                ),
                "subgap_ldos_ratio_se": (
                    round(float(raw_c["subgap_ldos_ratio_se"]), 4)
                    if raw_c["subgap_ldos_ratio_se"] is not None
                    else None
                ),
                "subgap_delta_states_per_atom": round(float(raw_c["subgap_delta_states_per_atom"]), 6),
                "subgap_delta_se_states_per_atom": round(
                    float(raw_c["subgap_delta_se_states_per_atom"]), 6
                ),
                "kpm_leakage_floor_states_per_atom": round(
                    float(raw_c["kpm_leakage_floor_states_per_atom"]), 6
                ),
                "exceeds_kpm_leakage_floor": bool(raw_c["exceeds_kpm_leakage_floor"]),
                "surface_to_core_subgap_ratio": (
                    round(float(raw_c["surface_to_core_subgap_ratio"]), 4)
                    if raw_c["surface_to_core_subgap_ratio"] is not None
                    else None
                ),
                "note": str(raw_c["note"]),
            }

        m_entry["ablation_summary"] = {
            "full_gap_shift_pinched_minus_wide_meV": round(full_shift_meV, 2),
            "full_gap_shift_se_meV": round(full_shift_se_meV, 2),
            "bridge_only_neck_gap_shift_meV": (
                round(bn_shift_meV, 2) if bn_shift_meV is not None else None
            ),
            "bridge_only_neck_gap_shift_se_meV": (
                round(bn_shift_se_meV, 2) if bn_shift_se_meV is not None else None
            ),
            "dot_center_gap_shift_meV": round(dot_shift_meV, 2),
            "dot_center_gap_shift_se_meV": round(dot_shift_se_meV, 2),
            "kubo_onset_shift_meV": (
                round(opt_shift_meV, 2) if opt_shift_meV is not None else None
            ),
            "kubo_onset_shift_se_meV": (
                round(opt_shift_se_meV, 2) if opt_shift_se_meV is not None else None
            ),
            "full_vs_bridge_neck_sign_disagreement": sign_disagree,
            "clean_nominal_kpm_leakage_floor_states_per_atom": round(
                float(c_nom["kpm_ldos"]["kpm_leakage_floor_states_per_atom"]), 6
            ),
            "surface_and_disorder_contrasts": surface_contrasts,
        }
        _atomic_write_json(out_json, payload)


def _exp2_platforms() -> List[Dict[str, Any]]:
    return [
        {
            "platform_id": "HgTe_MWIR_200K",
            "material": "HgTe",
            "core_diameter_nm": 8.4,
            "temperature_K": 200.0,
            "label": "HgTe MWIR (D=8.4 nm, 200 K)",
        },
        {
            "platform_id": "PbSe_SWIR_MWIR_300K",
            "material": "PbSe",
            "core_diameter_nm": 6.5,
            "temperature_K": 300.0,
            "label": "PbSe SWIR/MWIR (D=6.5 nm, 300 K)",
        },
        {
            "platform_id": "PbS_SWIR_300K",
            "material": "PbS",
            "core_diameter_nm": 5.4,
            "temperature_K": 300.0,
            "label": "PbS SWIR (D=5.4 nm, 300 K)",
        },
    ]


def _extract_mesoscopic_mixing_and_shares(rep: Any) -> Tuple[float, float, float]:
    """Return (coherence_mixing_weight, coherent_conductivity_share, free_carrier_fraction) separately."""
    tot_dc = float(rep.dc_conductivity_S_m)
    if tot_dc > 0.0:
        mix_w = (
            float(rep.electron_dc_conductivity_S_m) * float(rep.coherence_weight_electron)
            + float(rep.hole_dc_conductivity_S_m) * float(rep.coherence_weight_hole)
        ) / tot_dc
        coh_share = float(rep.weighted_coherent_conductivity_S_m) / tot_dc
    else:
        mix_w = 0.5 * (float(rep.coherence_weight_electron) + float(rep.coherence_weight_hole))
        coh_share = 0.0
    free_frac = float(rep.trap_drift_factor)
    return float(mix_w), float(coh_share), free_frac


def _evaluate_anchor_convergence_bands(
    *,
    mat: str,
    d_core: float,
    t_k: float,
    smoke: bool,
) -> Dict[str, Any]:
    """Quantify seed, Bloch-twist (n_k_twist=2 vs 4), and supercell (2^3 vs 3^3) uncertainty bands."""
    seeds = (0, 42, 123) if smoke else (0, 1, 3, 42, 123)
    n_real = 1 if smoke else 2
    anchors = {
        "clean_wide_neck": {
            "poly": 0.015,
            "neck_ratio": 0.65,
            "p_brk": 0.05,
            "n_trap": 1.0e15,
        },
        "nominal_mid_quality": {
            "poly": 0.045,
            "neck_ratio": 0.48,
            "p_brk": 0.12,
            "n_trap": 1.0e16,
        },
        "disordered_unnecked": {
            "poly": 0.140,
            "neck_ratio": 0.0,
            "p_brk": 0.05,
            "n_trap": 1.0e15,
        },
    }
    out: Dict[str, Any] = {}
    for a_name, acfg in anchors.items():
        seed_mus: List[float] = []
        for sd in seeds:
            rep_s = solve_cqd_superlattice_transport(
                SuperlatticeQualitySpec(
                    material=mat,
                    lattice_topology="simple_cubic_3d",
                    core_diameter_nm=d_core,
                    size_polydispersity_frac=float(acfg["poly"]),
                    neck_diameter_nm=round(float(acfg["neck_ratio"]) * d_core, 5),
                    ligand_length_nm=0.45,
                    broken_neck_fraction=float(acfg["p_brk"]),
                    neck_width_disorder_frac=0.08,
                    trap_density_cm3=float(acfg["n_trap"]),
                    doping_cm3=5.0e16,
                    kappa_matrix=3.2,
                    temperature_K=t_k,
                    supercell_shape=(2, 2, 2),
                    n_disorder_realizations=n_real,
                    n_k_twist=2,
                    seed=int(sd),
                )
            )
            seed_mus.append(float(rep_s.effective_mobility_cm2_Vs))

        rep_tw2 = solve_cqd_superlattice_transport(
            SuperlatticeQualitySpec(
                material=mat,
                lattice_topology="simple_cubic_3d",
                core_diameter_nm=d_core,
                size_polydispersity_frac=float(acfg["poly"]),
                neck_diameter_nm=round(float(acfg["neck_ratio"]) * d_core, 5),
                ligand_length_nm=0.45,
                broken_neck_fraction=float(acfg["p_brk"]),
                neck_width_disorder_frac=0.08,
                trap_density_cm3=float(acfg["n_trap"]),
                doping_cm3=5.0e16,
                kappa_matrix=3.2,
                temperature_K=t_k,
                supercell_shape=(2, 2, 2),
                n_disorder_realizations=n_real,
                n_k_twist=2,
                seed=42,
            )
        )
        rep_tw4 = solve_cqd_superlattice_transport(
            SuperlatticeQualitySpec(
                material=mat,
                lattice_topology="simple_cubic_3d",
                core_diameter_nm=d_core,
                size_polydispersity_frac=float(acfg["poly"]),
                neck_diameter_nm=round(float(acfg["neck_ratio"]) * d_core, 5),
                ligand_length_nm=0.45,
                broken_neck_fraction=float(acfg["p_brk"]),
                neck_width_disorder_frac=0.08,
                trap_density_cm3=float(acfg["n_trap"]),
                doping_cm3=5.0e16,
                kappa_matrix=3.2,
                temperature_K=t_k,
                supercell_shape=(2, 2, 2),
                n_disorder_realizations=n_real,
                n_k_twist=4,
                seed=42,
            )
        )

        sc_hi = (2, 2, 2) if smoke else (3, 3, 3)
        rep_sc3 = solve_cqd_superlattice_transport(
            SuperlatticeQualitySpec(
                material=mat,
                lattice_topology="simple_cubic_3d",
                core_diameter_nm=d_core,
                size_polydispersity_frac=float(acfg["poly"]),
                neck_diameter_nm=round(float(acfg["neck_ratio"]) * d_core, 5),
                ligand_length_nm=0.45,
                broken_neck_fraction=float(acfg["p_brk"]),
                neck_width_disorder_frac=0.08,
                trap_density_cm3=float(acfg["n_trap"]),
                doping_cm3=5.0e16,
                kappa_matrix=3.2,
                temperature_K=t_k,
                supercell_shape=sc_hi,
                n_disorder_realizations=1 if smoke else 2,
                n_k_twist=2,
                seed=42,
            )
        )

        arr_s = np.asarray(seed_mus, dtype=np.float64)
        mu_mean = float(np.mean(arr_s))
        mu_std = float(np.std(arr_s, ddof=1)) if arr_s.size >= 2 else 0.0
        mu_se = mu_std / math.sqrt(float(arr_s.size))
        mu_tw2 = float(rep_tw2.effective_mobility_cm2_Vs)
        mu_tw4 = float(rep_tw4.effective_mobility_cm2_Vs)
        mu_sc3 = float(rep_sc3.effective_mobility_cm2_Vs)
        twist_diff = abs(mu_tw4 - mu_tw2)
        sc_diff = abs(mu_sc3 - mu_tw2)
        combined_half_band = math.sqrt((1.96 * mu_se) ** 2 + twist_diff ** 2 + sc_diff ** 2)

        out[a_name] = {
            "seeds_evaluated": list(seeds),
            "seed_mean_mobility_cm2_Vs": round(mu_mean, 6),
            "seed_std_mobility_cm2_Vs": round(mu_std, 6),
            "seed_se_mobility_cm2_Vs": round(mu_se, 6),
            "mobility_n_k_twist_2_cm2_Vs": round(mu_tw2, 6),
            "mobility_n_k_twist_4_cm2_Vs": round(mu_tw4, 6),
            "twist_2_vs_4_rel_diff": round(twist_diff / max(mu_tw4, 1.0e-15), 6),
            "supercell_compare_shape": list(sc_hi),
            "mobility_supercell_compare_cm2_Vs": round(mu_sc3, 6),
            "supercell_2_vs_compare_rel_diff": round(sc_diff / max(mu_sc3, 1.0e-15), 6),
            "combined_uncertainty_band_cm2_Vs": [
                round(max(0.0, mu_mean - combined_half_band), 6),
                round(mu_mean + combined_half_band, 6),
            ],
        }
    return out


def _run_experiment2_phase_diagrams(
    payload: Dict[str, Any],
    out_json: Path,
    *,
    smoke: bool,
    case_digests: Mapping[str, str],
) -> None:
    exp2 = payload.setdefault("experiment2_quality_phase_diagrams", {})
    exp2["solver_engine"] = "cpu_mesoscopic_numpy_scipy_3d"
    exp2["distinct_from_experiment1_2d_gpu_atomistics"] = True
    exp2["baseline_convention"] = (
        "Matched kappa_matrix=3.2 and true zero-hop isolated-dot reference (override_t_c_eV=0, override_t_v_eV=0)."
    )
    n_grid = 4 if smoke else 11

    poly_vals = np.linspace(0.015, 0.14, n_grid, dtype=np.float64)
    neck_ratios = np.linspace(0.0, 0.65, n_grid, dtype=np.float64)

    broken_vals = np.linspace(0.0, 0.60, n_grid, dtype=np.float64)
    trap_vals = np.geomspace(1.0e14, 1.0e18, n_grid, dtype=np.float64)

    platforms = _exp2_platforms()

    exp2["axes"] = {
        "grid_a_polydispersity_frac": [round(float(x), 5) for x in poly_vals],
        "grid_a_neck_over_core_ratio": [round(float(x), 5) for x in neck_ratios],
        "grid_b_broken_neck_fraction": [round(float(x), 5) for x in broken_vals],
        "grid_b_trap_density_cm3": [float(f"{x:.4e}") for x in trap_vals],
        "regime_code_legend": REGIME_TO_CODE,
    }
    plat_store = exp2.setdefault("platforms", {})

    sc_shape = (2, 2, 2)
    n_real = 1 if smoke else 2
    shared_kappa_matrix = 3.2

    for pcfg in platforms:
        pid = str(pcfg["platform_id"])
        expected_plat_sha = case_digests[f"exp2::{pid}"]
        if (
            pid in plat_store
            and plat_store[pid].get("completed") is True
            and plat_store[pid].get("case_provenance_sha256") == expected_plat_sha
        ):
            print(f"[Exp2 Skip Resume] {pid} already completed (digest verified)", flush=True)
            continue

        t_p0 = time.perf_counter()
        mat = str(pcfg["material"])
        d_core = float(pcfg["core_diameter_nm"])
        t_k = float(pcfg["temperature_K"])

        # True zero-hop isolated-dot reference (t_c = t_v = 0) at matched kappa_matrix = 3.2
        ref_spec = SuperlatticeQualitySpec(
            material=mat,
            lattice_topology="simple_cubic_3d",
            core_diameter_nm=d_core,
            size_polydispersity_frac=0.015,
            neck_diameter_nm=0.0,
            ligand_length_nm=0.45,
            broken_neck_fraction=0.05,
            neck_width_disorder_frac=0.08,
            trap_density_cm3=1.0e15,
            doping_cm3=5.0e16,
            kappa_matrix=shared_kappa_matrix,
            temperature_K=t_k,
            supercell_shape=sc_shape,
            n_disorder_realizations=n_real,
            n_k_twist=2,
            seed=42,
            override_t_c_eV=0.0,
            override_t_v_eV=0.0,
        )
        ref_rep = solve_cqd_superlattice_transport(ref_spec)
        lc_zero_hop_um: Optional[float] = (
            float(ref_rep.cutoff_wavelength_um) if ref_rep.cutoff_wavelength_um is not None else None
        )

        # Grid A: shape (n_poly, n_neck) with matched kappa_matrix & uniform background disorder knobs
        ga_ood = np.zeros((n_grid, n_grid), dtype=bool)
        ga_mu = np.zeros((n_grid, n_grid), dtype=np.float64)
        ga_mix_w = np.zeros((n_grid, n_grid), dtype=np.float64)
        ga_coh_share = np.zeros((n_grid, n_grid), dtype=np.float64)
        ga_free_frac = np.zeros((n_grid, n_grid), dtype=np.float64)
        ga_edge_spread = np.zeros((n_grid, n_grid), dtype=np.float64)
        ga_urbach: List[List[Optional[float]]] = [[None] * n_grid for _ in range(n_grid)]
        ga_lc: List[List[Optional[float]]] = [[None] * n_grid for _ in range(n_grid)]
        ga_dlc: List[List[Optional[float]]] = [[None] * n_grid for _ in range(n_grid)]
        ga_reg = np.zeros((n_grid, n_grid), dtype=np.int32)
        max_fsum_err = 0.0

        for i_p, poly in enumerate(poly_vals):
            for j_n, n_rat in enumerate(neck_ratios):
                sp_a = SuperlatticeQualitySpec(
                    material=mat,
                    lattice_topology="simple_cubic_3d",
                    core_diameter_nm=d_core,
                    size_polydispersity_frac=float(poly),
                    neck_diameter_nm=round(float(n_rat) * d_core, 5),
                    ligand_length_nm=0.45,
                    broken_neck_fraction=0.05,
                    neck_width_disorder_frac=0.08,
                    trap_density_cm3=1.0e15,
                    doping_cm3=5.0e16,
                    kappa_matrix=shared_kappa_matrix,
                    temperature_K=t_k,
                    supercell_shape=sc_shape,
                    n_disorder_realizations=n_real,
                    n_k_twist=2,
                    seed=42,
                )
                rep_a = solve_cqd_superlattice_transport(sp_a)
                is_ood_a = bool(rep_a.out_of_domain)
                ga_ood[i_p, j_n] = is_ood_a
                if is_ood_a:
                    continue
                mix_w, coh_sh, free_f = _extract_mesoscopic_mixing_and_shares(rep_a)
                ga_mu[i_p, j_n] = float(rep_a.effective_mobility_cm2_Vs)
                ga_mix_w[i_p, j_n] = mix_w
                ga_coh_share[i_p, j_n] = coh_sh
                ga_free_frac[i_p, j_n] = free_f
                ga_edge_spread[i_p, j_n] = 1000.0 * float(rep_a.resolved_interband_edge_std_eV)
                ga_urbach[i_p][j_n] = (
                    round(float(rep_a.urbach_energy_meV), 3)
                    if rep_a.urbach_energy_meV is not None
                    else None
                )
                if rep_a.cutoff_wavelength_um is not None:
                    lc_val = float(rep_a.cutoff_wavelength_um)
                    ga_lc[i_p][j_n] = round(lc_val, 4)
                    if lc_zero_hop_um is not None:
                        ga_dlc[i_p][j_n] = round(lc_val - lc_zero_hop_um, 4)
                ga_reg[i_p, j_n] = REGIME_TO_CODE[rep_a.transport_regime]
                max_fsum_err = max(max_fsum_err, float(rep_a.peierls_f_sum.rel_err))

        # Grid B: shape (n_broken, n_trap) at nominal neck = 0.48*D, poly = 4.5%
        gb_ood = np.zeros((n_grid, n_grid), dtype=bool)
        gb_mu = np.zeros((n_grid, n_grid), dtype=np.float64)
        gb_mix_w = np.zeros((n_grid, n_grid), dtype=np.float64)
        gb_coh_share = np.zeros((n_grid, n_grid), dtype=np.float64)
        gb_free_frac = np.zeros((n_grid, n_grid), dtype=np.float64)
        gb_deloc = np.zeros((n_grid, n_grid), dtype=np.float64)
        gb_reg = np.zeros((n_grid, n_grid), dtype=np.int32)

        for i_b, p_brk in enumerate(broken_vals):
            for j_t, n_tr in enumerate(trap_vals):
                sp_b = SuperlatticeQualitySpec(
                    material=mat,
                    lattice_topology="simple_cubic_3d",
                    core_diameter_nm=d_core,
                    size_polydispersity_frac=0.045,
                    neck_diameter_nm=round(0.48 * d_core, 5),
                    ligand_length_nm=0.45,
                    broken_neck_fraction=float(p_brk),
                    neck_width_disorder_frac=0.10,
                    trap_density_cm3=float(n_tr),
                    doping_cm3=5.0e16,
                    kappa_matrix=shared_kappa_matrix,
                    temperature_K=t_k,
                    supercell_shape=sc_shape,
                    n_disorder_realizations=n_real,
                    n_k_twist=2,
                    seed=42,
                )
                rep_b = solve_cqd_superlattice_transport(sp_b)
                is_ood_b = bool(rep_b.out_of_domain)
                gb_ood[i_b, j_t] = is_ood_b
                if is_ood_b:
                    continue
                mix_wb, coh_shb, free_fb = _extract_mesoscopic_mixing_and_shares(rep_b)
                gb_mu[i_b, j_t] = float(rep_b.effective_mobility_cm2_Vs)
                gb_mix_w[i_b, j_t] = mix_wb
                gb_coh_share[i_b, j_t] = coh_shb
                gb_free_frac[i_b, j_t] = free_fb
                gb_deloc[i_b, j_t] = float(rep_b.delocalization_fraction)
                gb_reg[i_b, j_t] = REGIME_TO_CODE[rep_b.transport_regime]
                max_fsum_err = max(max_fsum_err, float(rep_b.peierls_f_sum.rel_err))

        conv_bands = _evaluate_anchor_convergence_bands(
            mat=mat,
            d_core=d_core,
            t_k=t_k,
            smoke=smoke,
        )

        # Compute summary scalars strictly over in-domain (out_of_domain == False) points!
        in_dom_mu_a = [
            float(ga_mu[i, j])
            for i in range(n_grid)
            for j in range(n_grid)
            if not ga_ood[i, j]
        ]
        valid_dlc = [
            float(val_d)
            for i in range(n_grid)
            for j, val_d in enumerate(ga_dlc[i])
            if (not ga_ood[i, j]) and (val_d is not None)
        ]
        u_worse = None if ga_ood[-1, 0] else ga_urbach[-1][0]
        u_clean = None if ga_ood[0, -1] else ga_urbach[0][-1]
        urbach_red: Optional[float] = (
            round(float(u_worse - u_clean), 2)
            if (u_worse is not None and u_clean is not None)
            else None
        )
        clean_mu_a_val: Optional[float] = (
            float(ga_mu[0, -1]) if (not ga_ood[0, -1]) else (max(in_dom_mu_a) if in_dom_mu_a else None)
        )
        worse_mu_a_val: Optional[float] = (
            float(ga_mu[-1, 0]) if (not ga_ood[-1, 0]) else (min(in_dom_mu_a) if in_dom_mu_a else None)
        )
        better_over_worse_gain: Optional[float] = (
            round(clean_mu_a_val / max(worse_mu_a_val, 1.0e-12), 2)
            if (clean_mu_a_val is not None and worse_mu_a_val is not None)
            else None
        )
        edge_spread_red: Optional[float] = (
            round(float(ga_edge_spread[-1, 0] - ga_edge_spread[0, -1]), 2)
            if (not ga_ood[-1, 0] and not ga_ood[0, -1])
            else None
        )

        in_dom_mu_b = [
            float(gb_mu[i, j])
            for i in range(n_grid)
            for j in range(n_grid)
            if not gb_ood[i, j]
        ]
        intact_low_trap_mu: Optional[float] = (
            round(float(gb_mu[0, 0]), 4)
            if (not gb_ood[0, 0])
            else (round(max(in_dom_mu_b), 4) if in_dom_mu_b else None)
        )
        broken_high_trap_mu: Optional[float] = (
            round(float(gb_mu[-1, -1]), 9)
            if (not gb_ood[-1, -1])
            else (round(min(in_dom_mu_b), 9) if in_dom_mu_b else None)
        )

        wall_p = round(time.perf_counter() - t_p0, 3)
        plat_store[pid] = {
            "completed": True,
            "case_provenance_sha256": expected_plat_sha,
            "solver_engine": "cpu_mesoscopic_numpy_scipy_3d",
            "material": mat,
            "label": pcfg["label"],
            "core_diameter_nm": d_core,
            "temperature_K": t_k,
            "matched_kappa_matrix": shared_kappa_matrix,
            "zero_hop_reference": {
                "override_t_c_eV": 0.0,
                "override_t_v_eV": 0.0,
                "kappa_matrix": shared_kappa_matrix,
                "t_c_nominal_eV": float(ref_rep.t_c_nominal_eV),
                "t_v_nominal_eV": float(ref_rep.t_v_nominal_eV),
                "dc_conductivity_S_m": float(ref_rep.dc_conductivity_S_m),
                "cutoff_wavelength_um": (
                    round(lc_zero_hop_um, 4) if lc_zero_hop_um is not None else None
                ),
                "optical_gap_eV": round(float(ref_rep.optical_gap_eV), 6),
            },
            "isolated_reference_cutoff_um": (
                round(lc_zero_hop_um, 4) if lc_zero_hop_um is not None else None
            ),
            "max_peierls_f_sum_rel_err": max_fsum_err,
            "anchor_convergence_uncertainty": conv_bands,
            "wall_s": wall_p,
            "grid_a": {
                "out_of_domain_mask": [[bool(ga_ood[i, j]) for j in range(n_grid)] for i in range(n_grid)],
                "out_of_domain_count": int(np.count_nonzero(ga_ood)),
                "in_domain_count": int(np.count_nonzero(~ga_ood)),
                "mobility_cm2_Vs": [
                    [None if ga_ood[i, j] else round(float(ga_mu[i, j]), 6) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "coherence_mixing_weight": [
                    [None if ga_ood[i, j] else round(float(ga_mix_w[i, j]), 4) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "coherent_conductivity_share": [
                    [None if ga_ood[i, j] else round(float(ga_coh_share[i, j]), 4) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "free_carrier_fraction": [
                    [None if ga_ood[i, j] else round(float(ga_free_frac[i, j]), 6) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "interband_edge_spread_meV": [
                    [None if ga_ood[i, j] else round(float(ga_edge_spread[i, j]), 3) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "urbach_meV": [
                    [None if ga_ood[i, j] else ga_urbach[i][j] for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "cutoff_um": [
                    [None if ga_ood[i, j] else ga_lc[i][j] for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "cutoff_shift_um": [
                    [None if ga_ood[i, j] else ga_dlc[i][j] for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "regime_code": [
                    [None if ga_ood[i, j] else int(ga_reg[i, j]) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "clean_wide_neck_mobility_cm2_Vs": (
                    round(clean_mu_a_val, 4) if clean_mu_a_val is not None else None
                ),
                "disordered_unnecked_mobility_cm2_Vs": (
                    round(worse_mu_a_val, 6) if worse_mu_a_val is not None else None
                ),
                "better_over_worse_mobility_gain": better_over_worse_gain,
                "max_in_domain_mobility_cm2_Vs": (
                    round(max(in_dom_mu_a), 4) if in_dom_mu_a else None
                ),
                "min_in_domain_mobility_cm2_Vs": (
                    round(min(in_dom_mu_a), 6) if in_dom_mu_a else None
                ),
                "in_domain_max_over_min_mobility_gain": (
                    round(max(in_dom_mu_a) / max(min(in_dom_mu_a), 1.0e-12), 2)
                    if in_dom_mu_a
                    else None
                ),
                "urbach_reduction_meV": urbach_red,
                "edge_spread_reduction_meV": edge_spread_red,
                "max_cutoff_redshift_um": (
                    round(float(max(valid_dlc)), 4) if valid_dlc else None
                ),
            },
            "grid_b": {
                "out_of_domain_mask": [[bool(gb_ood[i, j]) for j in range(n_grid)] for i in range(n_grid)],
                "out_of_domain_count": int(np.count_nonzero(gb_ood)),
                "in_domain_count": int(np.count_nonzero(~gb_ood)),
                "mobility_cm2_Vs": [
                    [None if gb_ood[i, j] else round(float(gb_mu[i, j]), 6) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "coherence_mixing_weight": [
                    [None if gb_ood[i, j] else round(float(gb_mix_w[i, j]), 4) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "coherent_conductivity_share": [
                    [None if gb_ood[i, j] else round(float(gb_coh_share[i, j]), 4) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "free_carrier_fraction": [
                    [None if gb_ood[i, j] else round(float(gb_free_frac[i, j]), 6) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "trap_drift_factor": [
                    [None if gb_ood[i, j] else round(float(gb_free_frac[i, j]), 6) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "delocalization_fraction": [
                    [None if gb_ood[i, j] else round(float(gb_deloc[i, j]), 4) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "regime_code": [
                    [None if gb_ood[i, j] else int(gb_reg[i, j]) for j in range(n_grid)]
                    for i in range(n_grid)
                ],
                "intact_low_trap_mobility_cm2_Vs": intact_low_trap_mu,
                "broken_high_trap_mobility_cm2_Vs": broken_high_trap_mu,
            },
        }
        _atomic_write_json(out_json, payload)
        tw_rel = conv_bands["clean_wide_neck"]["twist_2_vs_4_rel_diff"]
        print(
            f"[Wave2 Exp2 CPU-Meso] {pid} done in {wall_p}s: mu_clean={clean_mu_a_val} "
            f"(twist2v4_rel={tw_rel:.3f}) vs mu_worse={worse_mu_a_val} cm^2/Vs, "
            f"ood_a={int(np.count_nonzero(ga_ood))}, ood_b={int(np.count_nonzero(gb_ood))}, "
            f"max_fsum_err={max_fsum_err:.2e}",
            flush=True,
        )


def _extract_claim_derived_secondary_mobilities(row: Mapping[str, Any]) -> List[Tuple[float, str]]:
    """Derive secondary/comparator mobilities (e.g. THz local or max champion device) purely from record claims/notes."""
    rm = row.get("reported_metrics", {})
    if not isinstance(rm, Mapping):
        return []
    mu_primary = rm.get("mobility_cm2_Vs")
    if mu_primary is None or float(mu_primary) <= 0.0:
        return []
    notes = str(rm.get("measurement_notes") or "")
    if not notes:
        return []

    found: List[Tuple[float, str]] = []
    for clause in re.split(r"[;.]", notes):
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*cm\^?2\s*/?\s*V[-·\s]*s", clause, flags=re.IGNORECASE):
            val = float(m.group(1))
            if val > 1.8 * float(mu_primary):
                cl_lc = clause.lower()
                tag = "THz local" if "thz" in cl_lc else ("max champion" if ("up to" in cl_lc or "champion" in cl_lc or "max" in cl_lc) else "alt claim")
                if all(abs(val - prev_v) > 1.0e-6 for prev_v, _ in found):
                    found.append((val, tag))
    return found


def _render_publication_figures(payload: Dict[str, Any], out_dir: Path) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.6,
            "figure.dpi": 220,
        }
    )

    generated: List[str] = []

    # -------------------------------------------------------------------------
    # Figure 1: 20-Paper Anti-Hero Literature Audit (Envelopes + Conditional BLIP)
    # -------------------------------------------------------------------------
    lit_json = out_dir / "literature_20_extracted.json"
    if not lit_json.is_file():
        lit_json = REPO_ROOT / "benchmarks/results/quality_maps_and_audit/literature_20_extracted.json"
    audit_json = out_dir / "literature_audit_report.json"
    if audit_json.is_file():
        audit_rep = json.loads(audit_json.read_text(encoding="utf-8"))
    else:
        recs = load_literature_records(lit_json)
        audit_rep = run_literature_audit_suite(recs)["report"]

    verdict_colors = {
        "CONSISTENT_WITH_REPORTED_QUALITY": "#1b9e77",
        "REQUIRES_UNSTATED_HIGH_QUALITY": "#d95f02",
        "EXCEEDS_CLEAN_CEILING": "#e7298a",
        "BELOW_PESSIMISTIC_ENVELOPE": "#7570b3",
        "UNTESTABLE_INSUFFICIENT_SPEC": "#64748b",
        "OUTSIDE_MODEL_DOMAIN": "#94a3b8",
        "THEORY_OR_REVIEW_REFERENCE": "#475569",
    }
    verdict_short = {
        "CONSISTENT_WITH_REPORTED_QUALITY": "Consistent w/ Reported Quality",
        "REQUIRES_UNSTATED_HIGH_QUALITY": "Requires Unstated High Quality",
        "EXCEEDS_CLEAN_CEILING": "Exceeds Clean Ceiling",
        "BELOW_PESSIMISTIC_ENVELOPE": "Below Pessimistic Envelope",
        "UNTESTABLE_INSUFFICIENT_SPEC": "Untestable (Insufficient Spec)",
        "OUTSIDE_MODEL_DOMAIN": "Outside CQD Model Domain",
        "THEORY_OR_REVIEW_REFERENCE": "Theory / Review Reference",
    }

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.5), gridspec_kw={"width_ratios": [1.24, 1.0]})

    env_rows = [
        r
        for r in audit_rep["results"]
        if isinstance(r.get("envelopes"), Mapping)
        and "nominal_reported" in r["envelopes"]
    ]
    y_pos = np.arange(len(env_rows))
    for idx, r in enumerate(env_rows):
        pess = max(float(r["envelopes"]["pessimistic_disorder"]["effective_mobility_cm2_Vs"]), 1.0e-6)
        nom = max(float(r["envelopes"]["nominal_reported"]["effective_mobility_cm2_Vs"]), 1.0e-6)
        clean = max(float(r["envelopes"]["clean_single_grain_ceiling"]["effective_mobility_cm2_Vs"]), 1.0e-6)
        col = verdict_colors.get(r["classification"], "#475569")

        ax1.plot([pess, clean], [idx, idx], color="#cbd5e1", lw=6.0, solid_capstyle="round", zorder=1)
        ax1.plot([pess, nom], [idx, idx], color="#64748b", lw=6.0, solid_capstyle="round", zorder=2)
        ax1.scatter([nom], [idx], color="#0f172a", marker="|", s=95, lw=2.0, zorder=3)

        rm_row = r.get("reported_metrics", {})
        mu_rep = rm_row.get("mobility_cm2_Vs") if isinstance(rm_row, Mapping) else None
        if mu_rep is not None and float(mu_rep) > 0.0:
            ax1.scatter(
                [float(mu_rep)],
                [idx],
                color=col,
                edgecolor="black",
                linewidth=0.8,
                s=72,
                zorder=5,
            )
        else:
            ax1.scatter([nom], [idx], facecolors="none", edgecolors=col, linewidth=1.5, marker="s", s=46, zorder=4)

        for alt_mu, alt_tag in _extract_claim_derived_secondary_mobilities(r):
            ax1.scatter([alt_mu], [idx], marker="*", s=98, color="#e7298a", edgecolor="black", lw=0.6, zorder=6)
            ax1.annotate(
                alt_tag,
                (alt_mu, idx),
                xytext=(-44, 5),
                textcoords="offset points",
                fontsize=7.0,
                color="#9d174d",
            )

    ax1.set_xscale("log")
    ax1.set_xlim(4.0e-8, 8.0e2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(
        [f"{r['paper_id']} ({r.get('audited_material') or r.get('material')}, {r['year']})" for r in env_rows],
        fontsize=8.2,
    )
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Carrier Mobility $\mu$ [$\mathrm{cm^2\,V^{-1}\,s^{-1}}$] (Target-Blind Scenario Envelopes)")
    ax1.set_title("(a) CQD Literature Claims vs. Pre-Registered Scenario Envelopes", fontweight="bold")
    ax1.grid(True, which="major", axis="x", linestyle="--", alpha=0.35)

    leg_elems = [
        Line2D([0], [0], color="#64748b", lw=6, label="Pessimistic to Nominal Scenario"),
        Line2D([0], [0], color="#cbd5e1", lw=6, label="Nominal to Clean Single-Grain Ceiling"),
        Line2D([0], [0], marker="|", color="#0f172a", lw=0, markersize=9, label="Nominal Scenario Mobility"),
    ]
    counts_map = audit_rep.get("classification_counts", {})
    for v_key, v_col in verdict_colors.items():
        cnt = int(counts_map.get(v_key, 0))
        if cnt > 0:
            leg_elems.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=v_col,
                    markeredgecolor="black",
                    markersize=7.2,
                    label=f"{verdict_short[v_key]} (n={cnt})",
                )
            )
    ax1.legend(handles=leg_elems, loc="lower left", frameon=True, framealpha=0.93, fontsize=7.1)

    # Panel (b): Conditional Step-QE 300 K Planck BLIP Reference Curves vs Keyed Detector Claims
    lam_grid = np.linspace(1.15, 11.5, 220)
    blip_pv_180 = np.array(
        [compute_blip_detectivity_jones(float(l), 300.0, 180.0, 1.0, "photovoltaic") for l in lam_grid]
    )
    blip_pc_180 = np.array(
        [compute_blip_detectivity_jones(float(l), 300.0, 180.0, 1.0, "photoconductive") for l in lam_grid]
    )
    blip_pc_60 = np.array(
        [compute_blip_detectivity_jones(float(l), 300.0, 60.0, 1.0, "photoconductive") for l in lam_grid]
    )
    blip_pc_thin = np.array(
        [compute_blip_detectivity_jones(float(l), 300.0, 180.0, 0.22, "photoconductive") for l in lam_grid]
    )

    ax2.fill_between(
        lam_grid,
        blip_pv_180,
        1.0e18,
        color="#fee2e2",
        alpha=0.45,
        label=r"Above Conditional $180^\circ$ Step-QE PV Ref. ($300$ K, $\eta=1$)",
    )
    ax2.plot(
        lam_grid,
        blip_pv_180,
        color="#0f172a",
        lw=2.0,
        label=r"Conditional Step-QE PV BLIP ($\eta=1.0$, $180^\circ$ FOV)",
    )
    ax2.plot(
        lam_grid,
        blip_pc_60,
        color="#0284c7",
        lw=1.3,
        ls="-.",
        label=r"Conditional Step-QE PC BLIP ($\eta=1.0$, $60^\circ$ FOV)",
    )
    ax2.plot(
        lam_grid,
        blip_pc_180,
        color="#334155",
        lw=1.5,
        ls="--",
        label=r"Conditional Step-QE PC BLIP ($\eta=1.0$, $180^\circ$ FOV)",
    )
    ax2.plot(
        lam_grid,
        blip_pc_thin,
        color="#dc2626",
        lw=1.5,
        ls=":",
        label=r"Conditional Scenario PC BLIP ($\eta_{\mathrm{abs}}=0.22$, $180^\circ$ FOV)",
    )

    det_points: List[Tuple[float, float, Mapping[str, Any], Mapping[str, Any]]] = []
    for r in audit_rep["results"]:
        p = r.get("pecunia_blip_check", {})
        if isinstance(p, Mapping) and p.get("evaluated") and p.get("d_star_reported_jones") and p.get("cutoff_um_used"):
            det_points.append((float(p["cutoff_um_used"]), float(p["d_star_reported_jones"]), r, p))

    det_points.sort(key=lambda item: (item[0], item[1]))
    offset_cycle = [(20, 14), (20, -24), (22, 16), (20, -22), (-74, -22), (-76, 14)]
    for rank_i, (lx, dy, r, p) in enumerate(det_points):
        col = verdict_colors.get(r["classification"], "#475569")
        mk = "^" if p.get("detector_mode") == "photoconductive" else "o"
        ax2.scatter([lx], [dy], color=col, edgecolor="black", s=85, marker=mk, lw=0.9, zorder=7)
        score = float(p.get("internal_metadata_completeness_score", p.get("pecunia_completeness_score", 0.0)))
        # Derive claim material directly from photodetector claim_key if available
        det_claims = [c for c in r.get("claims", []) if c.get("claim_domain") == "photodetector"]
        mat_disp = (
            det_claims[0]["claim_key"]["material"]
            if det_claims and isinstance(det_claims[0].get("claim_key"), Mapping)
            else r.get("material")
        )
        ox, oy = offset_cycle[rank_i % len(offset_cycle)]
        ax2.annotate(
            f"{r['paper_id']} ({mat_disp})\nChecklist={score:.2f}",
            (lx, dy),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.1,
            fontweight="bold",
            zorder=8,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": col, "alpha": 0.92, "lw": 0.9},
            arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.8},
        )

    ax2.set_yscale("log")
    ax2.set_xlim(1.1, 11.2)
    ax2.set_ylim(5.0e9, 1.0e17)
    ax2.set_xlabel(r"Evaluated Cutoff / Peak Proxy Wavelength $\lambda$ [$\mathrm{\mu m}$]")
    ax2.set_ylabel(r"Specific Detectivity $D^*$ [Jones, $\mathrm{cm\,Hz^{1/2}\,W^{-1}}$]")
    ax2.set_title("(b) Conditional 300 K Step-QE BLIP Curves & Detector Provenance", fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.30)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.0)

    fig1.tight_layout()
    f1_path = fig_dir / "fig_w2_literature_antihero_audit.png"
    fig1.savefig(f1_path, dpi=240)
    plt.close(fig1)
    generated.append(str(f1_path))

    # -------------------------------------------------------------------------
    # Figure 2: 3D CPU Mesoscopic Quality Phase Diagrams (3x3)
    # -------------------------------------------------------------------------
    exp2 = payload["experiment2_quality_phase_diagrams"]
    poly_pct = 100.0 * np.asarray(exp2["axes"]["grid_a_polydispersity_frac"], dtype=np.float64)
    neck_rat = np.asarray(exp2["axes"]["grid_a_neck_over_core_ratio"], dtype=np.float64)
    brk_pct = 100.0 * np.asarray(exp2["axes"]["grid_b_broken_neck_fraction"], dtype=np.float64)
    log_trap = np.log10(np.asarray(exp2["axes"]["grid_b_trap_density_cm3"], dtype=np.float64))

    plat_keys = ["HgTe_MWIR_200K", "PbSe_SWIR_MWIR_300K", "PbS_SWIR_300K"]
    fig2, axes2 = plt.subplots(3, 3, figsize=(14.8, 11.8))
    fig2.suptitle(
        "Experiment 2: 3D CPU Mesoscopic Effective-Hamiltonian + Kirchhoff Quality Phase Maps "
        r"(NumPy/SciPy, Matched $\kappa_{\mathrm{matrix}}=3.2$, True Zero-Hop Reference)",
        fontsize=11.0,
        fontweight="bold",
        y=0.995,
    )

    from matplotlib.patches import Patch, Rectangle

    def _to_nan_array(grid_rows: Sequence[Sequence[Any]]) -> np.ndarray:
        return np.array(
            [[np.nan if v is None else float(v) for v in row] for row in grid_rows],
            dtype=np.float64,
        )

    def _cell_edges(centers: np.ndarray) -> np.ndarray:
        c = np.asarray(centers, dtype=np.float64)
        if c.size < 2:
            return np.array([float(c[0]) - 0.5, float(c[0]) + 0.5], dtype=np.float64)
        mids = 0.5 * (c[:-1] + c[1:])
        left = c[0] - 0.5 * (c[1] - c[0])
        right = c[-1] + 0.5 * (c[-1] - c[-2])
        return np.concatenate([[left], mids, [right]])

    def _overlay_ood_hatched_cells(
        ax: Any,
        x_centers: np.ndarray,
        y_centers: np.ndarray,
        ood_mask: np.ndarray,
    ) -> None:
        if not np.any(ood_mask):
            return
        xe = _cell_edges(x_centers)
        ye = _cell_edges(y_centers)
        ny_m, nx_m = ood_mask.shape
        for iy in range(ny_m):
            for ix in range(nx_m):
                if bool(ood_mask[iy, ix]):
                    ax.add_patch(
                        Rectangle(
                            (float(xe[ix]), float(ye[iy])),
                            float(xe[ix + 1] - xe[ix]),
                            float(ye[iy + 1] - ye[iy]),
                            facecolor="#cbd5e1",
                            edgecolor="#334155",
                            hatch="///",
                            linewidth=0.8,
                            alpha=0.88,
                            zorder=4,
                        )
                    )
        ax.set_xlim(float(x_centers[0]), float(x_centers[-1]))
        ax.set_ylim(float(y_centers[0]), float(y_centers[-1]))

    X_a, Y_a = np.meshgrid(neck_rat, poly_pct)
    X_b, Y_b = np.meshgrid(log_trap, brk_pct)

    for col_i, pk in enumerate(plat_keys):
        pdata = exp2["platforms"][pk]
        ga = pdata["grid_a"]
        gb = pdata["grid_b"]
        conv_clean = pdata.get("anchor_convergence_uncertainty", {}).get("clean_wide_neck", {})
        tw_pct = 100.0 * float(conv_clean.get("twist_2_vs_4_rel_diff", 0.0))

        ood_a = np.asarray(
            ga.get("out_of_domain_mask", np.zeros((poly_pct.size, neck_rat.size), dtype=bool)),
            dtype=bool,
        )
        ood_b = np.asarray(
            gb.get("out_of_domain_mask", np.zeros((brk_pct.size, log_trap.size), dtype=bool)),
            dtype=bool,
        )

        mu_a_raw = _to_nan_array(ga["mobility_cm2_Vs"])
        mu_a = np.ma.masked_invalid(np.log10(np.maximum(mu_a_raw, 1.0e-6)))
        eu_raw = _to_nan_array(ga["urbach_meV"])
        dlc_raw = _to_nan_array(ga["cutoff_shift_um"])
        spread_a = np.ma.masked_invalid(
            _to_nan_array(ga.get("interband_edge_spread_meV", ga["mobility_cm2_Vs"]))
        )
        reg_a = np.ma.masked_invalid(_to_nan_array(ga["regime_code"]))

        mu_b_raw = _to_nan_array(gb["mobility_cm2_Vs"])
        mu_b = np.ma.masked_invalid(np.log10(np.maximum(mu_b_raw, 1.0e-6)))
        free_b = np.ma.masked_invalid(
            _to_nan_array(gb.get("free_carrier_fraction", gb["trap_drift_factor"]))
        )

        # Row 0: Grid A log10(mu_eff) + regime contours + hatched OOD mask
        ax_r0 = axes2[0, col_i]
        im0 = ax_r0.contourf(X_a, Y_a, mu_a, levels=16, cmap="viridis")
        if reg_a.count() >= 4 and float(np.ptp(reg_a.compressed())) > 0:
            ax_r0.contour(X_a, Y_a, reg_a, levels=[1.5, 2.5], colors="white", linewidths=1.4, linestyles="--")
        _overlay_ood_hatched_cells(ax_r0, neck_rat, poly_pct, ood_a)
        fig2.colorbar(im0, ax=ax_r0, label=r"$\log_{10}\mu_{\mathrm{eff}}$ [$\mathrm{cm^2/Vs}$]")
        ax_r0.set_title(
            f"{pdata['label']}\nGrid A (3D CPU): Mobility ($\\Delta_{{k=2\\to 4}}={tw_pct:.1f}\\%$)",
            fontweight="bold",
        )
        ax_r0.set_xlabel(r"Neck Ratio $d_{\mathrm{neck}} / D$")
        if col_i == 0:
            ax_r0.set_ylabel(r"Size Polydispersity $\sigma_D / D$ [%]")
        ax_r0.scatter([0.60], [2.0], marker="*", s=105, color="#fef08a", edgecolor="black", zorder=5)
        ax_r0.scatter([0.05], [12.5], marker="X", s=65, color="#fca5a5", edgecolor="black", zorder=5)
        if col_i == 0:
            r0_leg: List[Any] = [
                Line2D([0], [0], marker="*", color="w", markerfacecolor="#fef08a", markeredgecolor="black", markersize=9, label="Clean Fused Target"),
                Line2D([0], [0], marker="X", color="w", markerfacecolor="#fca5a5", markeredgecolor="black", markersize=7, label="Disordered Unfused"),
                Line2D([0], [0], color="white", lw=1.4, ls="--", label="Regime Crossover"),
            ]
            if np.any(ood_a):
                r0_leg.append(
                    Patch(facecolor="#cbd5e1", edgecolor="#334155", hatch="///", label="Out-of-Domain (Masked)")
                )
            ax_r0.legend(handles=r0_leg, loc="center left", frameon=True, facecolor="#1e293b", labelcolor="white", framealpha=0.82, fontsize=7.0)

        # Row 1: Grid A Interband Disorder Edge Spread (or valid masked Urbach E_U) + Zero-Hop Cutoff Shift contours
        ax_r1 = axes2[1, col_i]
        finite_eu_count = int(np.count_nonzero(np.isfinite(eu_raw)))
        if finite_eu_count >= max(6, int(0.5 * eu_raw.size)):
            field_r1 = np.ma.masked_invalid(eu_raw)
            cbar_lbl_r1 = r"Resolved Urbach $E_U$ [meV]"
            title_r1 = r"Grid A: Resolved Urbach $E_U$ & $\Delta\lambda_c$ (vs $t=0$)"
        else:
            field_r1 = spread_a
            cbar_lbl_r1 = r"Interband Edge Std $\sigma_{E,\mathrm{edge}}$ [meV]"
            title_r1 = r"Grid A: Interband Edge Spread & $\Delta\lambda_c$ (vs $t=0$)"
        im1 = ax_r1.contourf(X_a, Y_a, field_r1, levels=16, cmap="YlOrRd")
        dlc_masked = np.ma.masked_invalid(dlc_raw)
        if dlc_masked.count() >= 4 and float(np.ptp(dlc_masked.compressed())) > 0.01:
            cs1 = ax_r1.contour(X_a, Y_a, dlc_masked, levels=4, colors="#0f172a", linewidths=1.25, linestyles="-")
            clbls = ax_r1.clabel(cs1, fmt=r"$\Delta\lambda_c$=%+.2f $\mu$m", fontsize=7.0)
            for txt_obj in clbls:
                txt_obj.set_bbox({"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.78})
        _overlay_ood_hatched_cells(ax_r1, neck_rat, poly_pct, ood_a)
        fig2.colorbar(im1, ax=ax_r1, label=cbar_lbl_r1)
        ax_r1.set_title(title_r1, fontweight="bold")
        ax_r1.set_xlabel(r"Neck Ratio $d_{\mathrm{neck}} / D$")
        if col_i == 0:
            ax_r1.set_ylabel(r"Size Polydispersity $\sigma_D / D$ [%]")

        # Row 2: Grid B Broken-Neck Percolation x Trap-Pinning Collapse
        reg_b = np.ma.masked_invalid(_to_nan_array(gb["regime_code"]))
        ax_r2 = axes2[2, col_i]
        im2 = ax_r2.contourf(X_b, Y_b, mu_b, levels=16, cmap="plasma")
        if reg_b.count() >= 4 and float(np.min(reg_b.compressed())) < 0.5 < float(np.max(reg_b.compressed())):
            ax_r2.contour(X_b, Y_b, reg_b, levels=[0.5], colors="white", linewidths=1.7, linestyles="-")
        if free_b.count() >= 4 and float(np.min(free_b.compressed())) < 0.50 < float(np.max(free_b.compressed())):
            ax_r2.contour(X_b, Y_b, free_b, levels=[0.50], colors="#bae6fd", linewidths=1.3, linestyles="--")
        _overlay_ood_hatched_cells(ax_r2, log_trap, brk_pct, ood_b)
        fig2.colorbar(im2, ax=ax_r2, label=r"$\log_{10}\mu_{\mathrm{eff}}$ [$\mathrm{cm^2/Vs}$]")
        ax_r2.set_title("Grid B (3D CPU): Percolation & Trap Capture", fontweight="bold")
        ax_r2.set_xlabel(r"$\log_{10} N_{\mathrm{trap}}$ [$\mathrm{cm^{-3}}$]")
        if col_i == 0:
            ax_r2.set_ylabel(r"Broken-Neck Fraction $p_{\mathrm{broken}}$ [%]")
            r2_leg: List[Any] = [
                Line2D([0], [0], color="white", lw=1.7, ls="-", label="Trap-Pinned Boundary"),
                Line2D([0], [0], color="#bae6fd", lw=1.2, ls="--", label=r"Free Carrier Frac. $=0.50$"),
            ]
            if np.any(ood_b):
                r2_leg.append(
                    Patch(facecolor="#cbd5e1", edgecolor="#334155", hatch="///", label="Out-of-Domain (Masked)")
                )
            ax_r2.legend(handles=r2_leg, loc="lower left", frameon=True, facecolor="#1e293b", labelcolor="white", framealpha=0.82, fontsize=7.0)

    fig2.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    f2_path = fig_dir / "fig_w2_quality_phase_maps_hgte_pbse_pbs.png"
    fig2.savefig(f2_path, dpi=240)
    plt.close(fig2)
    generated.append(str(f2_path))

    # -------------------------------------------------------------------------
    # Figure 3: 2D GPU Atomistic Superlattice Quality Ablations (2x3, Unclipped c128)
    # -------------------------------------------------------------------------
    exp1 = payload["experiment1_gpu_atomistic_ablations"]
    mats_order = ["HgTe", "PbSe", "PbS"]
    fig3, axes3 = plt.subplots(2, 3, figsize=(15.0, 8.6))
    fig3.suptitle(
        "Experiment 1: 2D GPU Atomistic Tight-Binding Quality Ablations "
        r"(complex128, $\Gamma+X$ BZ, Unclipped Signed $\alpha \pm 1\,\mathrm{SE}$)",
        fontsize=11.0,
        fontweight="bold",
        y=0.995,
    )

    neck_styles = [
        ("neck_pinched_0p30D", "Pinched Neck (0.30 D)", "#dc2626", "--"),
        ("neck_nominal_clean", "Nominal Neck (0.50-0.61 D)", "#2563eb", "-"),
        ("neck_wide_0p72D", "Wide/Over-Fused (0.72 D)", "#059669", "-."),
    ]
    surf_styles = [
        ("neck_nominal_clean", "Clean Passivated", "#2563eb", "-", 2.2, 2),
        ("surface_zero_shift_control", "Zero-Shift Control (0,0)", "#64748b", ":", 1.4, 3),
        ("surface_passivated_disordered", "Passivated + Disorder", "#0d9488", "-.", 1.5, 4),
        ("surface_unpassivated_dangling", "Unpassivated Dangling", "#d97706", "--", 1.5, 5),
        ("surface_unpassivated_disordered", "Unpassivated + Disorder", "#be123c", "-", 1.7, 6),
    ]

    for col_i, mname in enumerate(mats_order):
        mdata = exp1["materials"][mname]
        cases = mdata["cases"]
        asum = mdata["ablation_summary"]
        n_orbs = cases["neck_nominal_clean"]["geometry"]["active_spin_orbitals"]

        # Row 0: Neck-width Kubo-Greenwood IR optical absorption ablation (UNCLIPPED SIGNED!)
        ax_opt = axes3[0, col_i]
        ax_opt.axhline(0.0, color="#64748b", lw=0.9, ls=":")
        y_min_opt = 0.0
        y_max_opt = 5.0
        for cid, lbl, col, ls in neck_styles:
            ko = cases[cid]["kubo_optics"]
            w_ev = np.asarray(ko["omega_eV"], dtype=np.float64)
            alp_signed = np.asarray(ko["alpha_signed_cm1"], dtype=np.float64) * 1.0e-4
            alp_se = np.asarray(ko["alpha_se_cm1"], dtype=np.float64) * 1.0e-4
            y_min_opt = min(y_min_opt, float(np.min(alp_signed - alp_se)))
            y_max_opt = max(y_max_opt, float(np.max(alp_signed + alp_se)))
            gap_v = cases[cid]["kpm_ldos"]["full_ldos_gap_eV"]
            ax_opt.plot(w_ev, alp_signed, color=col, ls=ls, lw=1.8, label=f"{lbl} ($E_g={gap_v:.2f}$ eV)")
            ax_opt.fill_between(w_ev, alp_signed - alp_se, alp_signed + alp_se, color=col, alpha=0.14)

        ax_opt.set_ylim(min(-0.8, 1.15 * y_min_opt), max(12.0, 1.12 * y_max_opt))
        dfull = asum["full_gap_shift_pinched_minus_wide_meV"]
        dbn = asum["bridge_only_neck_gap_shift_meV"]
        dbn_str = f"{dbn:+.0f}" if dbn is not None else "n/a"
        ax_opt.set_title(
            f"{mname} ({n_orbs:,} spin-orbs)\n"
            f"$\\Delta E_{{\\mathrm{{full}}}}={dfull:+.0f}$ meV, $\\Delta E_{{\\mathrm{{bridge}}}}={dbn_str}$ meV",
            fontweight="bold",
        )
        ax_opt.set_xlabel(r"Photon Energy $\hbar\omega$ [eV]")
        if col_i == 0:
            ax_opt.set_ylabel(r"Signed Kubo $\alpha$ [$10^4\,\mathrm{cm^{-1}}$]")
        ax_opt.grid(True, linestyle="--", alpha=0.30)
        ax_opt.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)

        # Row 1: Surface passivation, controls & disorder sub-gap KPM LDOS
        ax_ldos = axes3[1, col_i]
        sub_win = cases["neck_nominal_clean"]["kpm_ldos"]["subgap_window_eV"]
        sub_span = max(float(sub_win[1]) - float(sub_win[0]), 1.0e-6)
        leak_density = float(asum["clean_nominal_kpm_leakage_floor_states_per_atom"]) / sub_span
        ax_ldos.axvspan(sub_win[0], sub_win[1], color="#fef3c7", alpha=0.58, label="Sub-Gap Window")
        if leak_density > 0.0:
            ax_ldos.axhline(
                max(leak_density, 1.0e-5),
                color="#475569",
                lw=1.0,
                ls="--",
                label="KPM Leakage Floor",
            )
        for cid, lbl, col, ls, lw_s, zo in surf_styles:
            if cid not in cases:
                continue
            kl = cases[cid]["kpm_ldos"]
            eg_z = np.asarray(kl["zoom_e_grid_eV"], dtype=np.float64)
            dos_z = np.maximum(1.0e-5, np.asarray(kl["zoom_ldos_full"], dtype=np.float64))
            sub_s = float(kl["subgap_integrated_states_per_atom"])
            ax_ldos.plot(eg_z, dos_z, color=col, ls=ls, lw=lw_s, zorder=zo, label=f"{lbl} ({sub_s:.4f})")

        unp_dis_c = asum["surface_and_disorder_contrasts"]["surface_unpassivated_disordered"]
        if unp_dis_c["gap_collapsed"] or unp_dis_c["subgap_ldos_ratio"] is None:
            ratio_title = f"{mname}: Perturbed Full Gap Collapsed (Sub-Gap Ratio = N/A)"
        else:
            ratio_title = (
                f"{mname}: Resolved Sub-Gap LDOS Ratio = "
                f"{float(unp_dis_c['subgap_ldos_ratio']):.2f}x"
            )
        ax_ldos.set_yscale("log")
        ax_ldos.set_xlim(-0.85, 1.15)
        ax_ldos.set_ylim(1.5e-4, 18.0)
        ax_ldos.set_title(ratio_title, fontweight="bold")
        ax_ldos.set_xlabel("Energy $E$ [eV]")
        if col_i == 0:
            ax_ldos.set_ylabel(r"KPM LDOS [$\mathrm{states\,eV^{-1}\,atom^{-1}}$]")
        ax_ldos.grid(True, which="both", linestyle="--", alpha=0.30)
        ax_ldos.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=6.5, ncol=2)

    fig3.tight_layout(rect=(0.0, 0.0, 1.0, 0.972))
    f3_path = fig_dir / "fig_w2_gpu_atomistic_quality_ablations.png"
    fig3.savefig(f3_path, dpi=240)
    plt.close(fig3)
    generated.append(str(f3_path))

    return generated


def _build_wave2_provenance_digests(
    *,
    smoke: bool,
    backend: str,
) -> Tuple[str, Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Build top-level and per-case SHA-256 provenance digests covering code, cards, geometry & seeds."""
    code_hashes = {
        "bench_wave2_sha256": compute_file_sha256(Path(__file__)),
        "atomistic_optical_extractor_sha256": compute_file_sha256(
            SRC_DIR / "kane3d/solvers/atomistic_optical_extractor.py"
        ),
        "kubo_optical_gpu_sha256": compute_file_sha256(
            SRC_DIR / "kane3d/gpu_tb/kubo_optical_gpu.py"
        ),
        "kpm_and_chefsi_sha256": compute_file_sha256(
            SRC_DIR / "kane3d/gpu_tb/kpm_and_chefsi.py"
        ),
        "cqd_superlattice_transport_sha256": compute_file_sha256(
            SRC_DIR / "kane3d/solvers/cqd_superlattice_transport.py"
        ),
        "literature_envelope_audit_sha256": compute_file_sha256(
            SRC_DIR / "kane3d/solvers/literature_envelope_audit.py"
        ),
    }

    baselines = _atomistic_material_baselines(smoke)
    card_hashes: Dict[str, str] = {}
    variants_by_mat: Dict[str, List[Dict[str, Any]]] = {}
    for mcfg in baselines:
        mname = str(mcfg["material"])
        card = get_material_card(mname)
        card_hashes[mname] = compute_material_card_sha256(card)
        variants_by_mat[mname] = _build_ablation_variants(float(mcfg["nominal_neck_ratio"]))

    exp1_num = {
        "precision_dtype": "c128",
        "backend": backend,
        "n_moments": 256 if smoke else 1536,
        "n_probes": 4 if smoke else 8,
        "k_points": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        "k_weights": [0.5, 0.5],
        "kubo_n_subbatches": 2 if smoke else 3,
        "kubo_probes_per_subbatch_per_k": 2,
        "kubo_fermi_deg": 48 if smoke else None,
        "kubo_time_steps": 24 if smoke else None,
        "kubo_broadening_eV": 0.08 if smoke else 0.06,
        "kpm_seed": 20261217,
        "disorder_seed": 20261217,
        "kubo_seed": 1729,
    }
    exp2_num = {
        "solver_engine": "cpu_mesoscopic_numpy_scipy_3d",
        "n_grid": 4 if smoke else 11,
        "n_realizations": 1 if smoke else 2,
        "supercell_shape": [2, 2, 2],
        "n_k_twist": 2,
        "matched_kappa_matrix": 3.2,
        "zero_hop_override": [0.0, 0.0],
        "seed": 42,
    }
    platforms = _exp2_platforms()

    top_manifest = {
        "schema_version": "kane3d.v250.wave2_gpu_quality_maps.v2",
        "smoke_mode": smoke,
        "code_hashes": code_hashes,
        "material_card_sha256s": card_hashes,
        "exp1_baselines": baselines,
        "exp1_variants": variants_by_mat,
        "exp1_numerical": exp1_num,
        "exp2_platforms": platforms,
        "exp2_numerical": exp2_num,
    }
    top_sha = compute_provenance_sha256(top_manifest)

    case_digests: Dict[str, str] = {}
    for mcfg in baselines:
        mname = str(mcfg["material"])
        for var in variants_by_mat[mname]:
            cid = str(var["case_id"])
            case_digests[f"exp1::{mname}::{cid}"] = compute_provenance_sha256(
                {
                    "parent_provenance_sha256": top_sha,
                    "experiment": "exp1_gpu_atomistic",
                    "material": mname,
                    "card_sha256": card_hashes[mname],
                    "material_baseline": mcfg,
                    "variant": var,
                    "numerical": exp1_num,
                }
            )
    for pcfg in platforms:
        pid = str(pcfg["platform_id"])
        case_digests[f"exp2::{pid}"] = compute_provenance_sha256(
            {
                "parent_provenance_sha256": top_sha,
                "experiment": "exp2_cpu_mesoscopic",
                "platform": pcfg,
                "numerical": exp2_num,
                "transport_code_sha256": code_hashes["cqd_superlattice_transport_sha256"],
            }
        )

    return top_sha, case_digests, code_hashes, card_hashes


def _verify_preserved_exp1_gpu_provenance(
    payload: Dict[str, Any],
    *,
    smoke: bool,
    current_code_hashes: Mapping[str, str],
    current_card_hashes: Mapping[str, str],
) -> Tuple[str, Dict[str, str]]:
    """Verify all 24 completed c128 GPU Experiment 1 entries and their immutable atomistic provenance."""
    if payload.get("smoke_mode") is not bool(smoke):
        raise RuntimeError(
            f"Cannot run --exp2-only: checkpoint smoke_mode={payload.get('smoke_mode')!r} != {bool(smoke)!r}"
        )
    exp1 = payload.get("experiment1_gpu_atomistic_ablations")
    if not isinstance(exp1, dict):
        raise RuntimeError("Cannot run --exp2-only: missing experiment1_gpu_atomistic_ablations in checkpoint")

    stored_exp1_code = dict(exp1.get("exp1_code_hashes") or payload.get("code_hashes") or {})
    stored_exp1_parent_sha = str(
        exp1.get("exp1_parent_provenance_sha256") or payload.get("provenance_sha256") or ""
    )
    if not stored_exp1_code or not stored_exp1_parent_sha:
        raise RuntimeError("Cannot run --exp2-only: missing Experiment 1 provenance hashes in checkpoint")

    # Atomistic GPU solver files and material cards MUST match current on-disk hashes bit-for-bit!
    for atomistic_key in (
        "atomistic_optical_extractor_sha256",
        "kubo_optical_gpu_sha256",
        "kpm_and_chefsi_sha256",
    ):
        if stored_exp1_code.get(atomistic_key) != current_code_hashes.get(atomistic_key):
            raise RuntimeError(
                f"Cannot preserve Experiment 1 under --exp2-only: {atomistic_key} changed on disk "
                f"({stored_exp1_code.get(atomistic_key)!r} != {current_code_hashes.get(atomistic_key)!r})"
            )

    stored_cards = payload.get("material_card_sha256s") or {}
    if dict(stored_cards) != dict(current_card_hashes):
        raise RuntimeError("Cannot preserve Experiment 1 under --exp2-only: material_card_sha256s changed on disk")

    env = payload.get("environment") or {}
    exp1_backend = str(env.get("backend_executed") or ("cpu" if smoke else "gpu"))
    baselines = _atomistic_material_baselines(smoke)
    variants_by_mat = {
        str(mcfg["material"]): _build_ablation_variants(float(mcfg["nominal_neck_ratio"]))
        for mcfg in baselines
    }
    exp1_num = {
        "precision_dtype": "c128",
        "backend": exp1_backend,
        "n_moments": 256 if smoke else 1536,
        "n_probes": 4 if smoke else 8,
        "k_points": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        "k_weights": [0.5, 0.5],
        "kubo_n_subbatches": 2 if smoke else 3,
        "kubo_probes_per_subbatch_per_k": 2,
        "kubo_fermi_deg": 48 if smoke else None,
        "kubo_time_steps": 24 if smoke else None,
        "kubo_broadening_eV": 0.08 if smoke else 0.06,
        "kpm_seed": 20261217,
        "disorder_seed": 20261217,
        "kubo_seed": 1729,
    }

    mats = exp1.get("materials") or {}
    verified_count = 0
    for mcfg in baselines:
        mname = str(mcfg["material"])
        cases = (mats.get(mname) or {}).get("cases") or {}
        for var in variants_by_mat[mname]:
            cid = str(var["case_id"])
            c_entry = cases.get(cid)
            if not isinstance(c_entry, Mapping) or c_entry.get("completed") is not True:
                raise RuntimeError(f"Cannot run --exp2-only: Experiment 1 case {mname}/{cid} is not completed")
            expected_c_sha = compute_provenance_sha256(
                {
                    "parent_provenance_sha256": stored_exp1_parent_sha,
                    "experiment": "exp1_gpu_atomistic",
                    "material": mname,
                    "card_sha256": current_card_hashes[mname],
                    "material_baseline": mcfg,
                    "variant": var,
                    "numerical": exp1_num,
                }
            )
            got_c_sha = c_entry.get("case_provenance_sha256")
            if got_c_sha != expected_c_sha:
                raise RuntimeError(
                    f"Experiment 1 digest mismatch at {mname}/{cid}: got {got_c_sha!r}, expected {expected_c_sha!r}"
                )
            verified_count += 1

    if verified_count != 24:
        raise RuntimeError(f"Expected 24 completed Experiment 1 cases, verified {verified_count}")

    return stored_exp1_parent_sha, stored_exp1_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("gpu", "cpu", "auto"), default="gpu")
    ap.add_argument("--smoke", action="store_true", help="Run fast CPU-safe smoke verification")
    ap.add_argument(
        "--exp2-only",
        action="store_true",
        help="Preserve digest-verified 24/24 GPU Experiment 1 c128 results and re-run only CPU Experiment 2 + figures",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Resume from existing digest-verified checkpoint JSON if present (default: True)",
    )
    ap.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Overwrite existing checkpoint JSON cleanly from scratch",
    )
    ap.add_argument(
        "--shuffle-non-nominal-seed",
        type=int,
        default=None,
        help="Optional RNG seed to shuffle non-nominal Experiment 1 variants (proves nominal-first invariance)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks/results/quality_maps_and_audit",
    )
    args = ap.parse_args(argv)

    smoke = bool(args.smoke)
    exp2_only = bool(args.exp2_only)
    out_json = args.out_dir / "gpu_quality_ablations_and_maps.json"
    t0 = time.perf_counter()

    if exp2_only:
        if not out_json.is_file():
            raise RuntimeError(f"--exp2-only requires existing checkpoint file at {out_json}")
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        preserved_env = dict(payload.get("environment") or {})
        backend_for_manifest = str(preserved_env.get("backend_executed") or ("cpu" if smoke else "gpu"))
        provenance_sha, case_digests, code_hashes, card_hashes = _build_wave2_provenance_digests(
            smoke=smoke,
            backend=backend_for_manifest,
        )
        exp1_parent_sha, exp1_code_hashes = _verify_preserved_exp1_gpu_provenance(
            payload,
            smoke=smoke,
            current_code_hashes=code_hashes,
            current_card_hashes=card_hashes,
        )
        payload["experiment1_gpu_atomistic_ablations"]["exp1_parent_provenance_sha256"] = exp1_parent_sha
        payload["experiment1_gpu_atomistic_ablations"]["exp1_code_hashes"] = exp1_code_hashes
        payload.setdefault("experiment2_quality_phase_diagrams", {})["platforms"] = {}
        ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        preserved_env["exp2_cpu_refresh_timestamp_utc"] = ts_now
        payload.update(
            {
                "schema_version": "kane3d.v250.wave2_gpu_quality_maps.v2",
                "provenance_sha256": provenance_sha,
                "code_hashes": code_hashes,
                "material_card_sha256s": card_hashes,
                "timestamp_utc": ts_now,
                "smoke_mode": smoke,
                "environment": preserved_env,
            }
        )
        _run_experiment2_phase_diagrams(
            payload,
            out_json,
            smoke=smoke,
            case_digests=case_digests,
        )
        fig_paths = _render_publication_figures(payload, args.out_dir)
        payload["generated_figures"] = [
            str(Path(p).relative_to(REPO_ROOT)) if Path(p).is_relative_to(REPO_ROOT) else str(p)
            for p in fig_paths
        ]
        payload["exp2_refresh_wall_s"] = round(time.perf_counter() - t0, 3)
        _atomic_write_json(out_json, payload)
        print(
            f"[Wave2 Exp2-Only Refresh] Preserved 24/24 c128 GPU Exp1 cases (parent={exp1_parent_sha[:12]}), "
            f"re-ran CPU Exp2 + {len(fig_paths)} figures in {payload['exp2_refresh_wall_s']}s -> {out_json} "
            f"(provenance={provenance_sha[:12]})",
            flush=True,
        )
        return 0

    backend = "cpu" if smoke else args.backend

    gpu_available = False
    dev_name = "CPU"
    cupy_ver = None
    total_vram_mb = 0.0
    cp = None

    if backend in ("gpu", "auto"):
        try:
            import cupy as _cp  # type: ignore[import-not-found]
            cp = _cp
            props = cp.cuda.runtime.getDeviceProperties(0)
            dev_name = (
                props["name"].decode("utf-8")
                if isinstance(props["name"], bytes)
                else str(props["name"])
            )
            cupy_ver = str(cp.__version__)
            total_vram_mb = round(float(props["totalGlobalMem"]) / (1024.0 * 1024.0), 2)
            gpu_available = True
            backend = "gpu"
        except Exception as exc:
            if args.backend == "gpu" and not smoke:
                raise RuntimeError(
                    f"GPU backend requested (--backend gpu) but CuPy/CUDA unavailable: {exc}"
                ) from exc
            backend = "cpu"

    provenance_sha, case_digests, code_hashes, card_hashes = _build_wave2_provenance_digests(
        smoke=smoke,
        backend=backend,
    )

    if args.resume and out_json.is_file():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        validate_checkpoint_provenance(
            payload,
            expected_provenance_sha256=provenance_sha,
            expected_smoke_mode=smoke,
            expected_case_digests=case_digests,
        )
    else:
        payload = {}

    if "precision_and_convergence_parity" not in payload:
        payload["precision_and_convergence_parity"] = run_kubo_precision_parity_check(
            backend=backend,
            smoke=smoke,
        )

    payload.update(
        {
            "schema_version": "kane3d.v250.wave2_gpu_quality_maps.v2",
            "provenance_sha256": provenance_sha,
            "code_hashes": code_hashes,
            "material_card_sha256s": card_hashes,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "smoke_mode": smoke,
            "environment": {
                "backend_executed": backend,
                "precision_dtype": "c128",
                "gpu_available": gpu_available,
                "device_name": dev_name,
                "cupy_version": cupy_ver,
                "total_vram_mb": total_vram_mb,
            },
        }
    )

    _run_experiment1_atomistic_ablations(
        payload,
        out_json,
        backend=backend,
        smoke=smoke,
        cp=cp,
        dev_name=dev_name,
        case_digests=case_digests,
        shuffle_non_nominal_seed=args.shuffle_non_nominal_seed,
    )
    _run_experiment2_phase_diagrams(
        payload,
        out_json,
        smoke=smoke,
        case_digests=case_digests,
    )

    fig_paths = _render_publication_figures(payload, args.out_dir)
    payload["generated_figures"] = [
        str(Path(p).relative_to(REPO_ROOT)) if Path(p).is_relative_to(REPO_ROOT) else str(p)
        for p in fig_paths
    ]
    payload["total_wall_s"] = round(time.perf_counter() - t0, 3)
    _atomic_write_json(out_json, payload)

    print(
        f"[Wave2 GPU Quality Maps] Completed in {payload['total_wall_s']}s -> {out_json} "
        f"({len(fig_paths)} figures rendered, provenance={provenance_sha[:12]})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
