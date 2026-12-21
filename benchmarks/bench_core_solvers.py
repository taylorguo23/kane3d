#!/usr/bin/env python3
"""WO-3 Verified v2.4 Paired CPU vs Colab L4 GPU Benchmark & Kavrik 2022 Blind Holdout.

Modes:
  --mode cpu-verify : Local CPU verification (Path P1 vs Shift-Invert ARPACK vs ChebFD+OF-RR
                      with >=5 interleaved cold/warm pairs, median + IQR, Path P1-vs-P2
                      small-cell Pos-KB2 LDOS cross-check, and G3-compliant CPU telemetry).
  --mode colab-l4   : Live NVIDIA L4 GPU benchmark with native CuPy + hardware-synchronized
                      cupy.cuda.Event telemetry, CPU-vs-GPU ChebFD band-edge parity <= 1 meV,
                      CPU-vs-GPU Path P2 LDOS parity, oversized n=320 SKIPPED_MEM_GUARD entry,
                      and single-shot locked Kavrik et al. (Nat. Commun. 2022) 5.7 nm dot /
                      3.5 nm neck PbSe holdout evaluation with zero post-hoc retuning.
"""
from __future__ import annotations

import os

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kane3d.gpu_tb.chebfd_gpu import solve_chebfd
from kane3d.gpu_tb.kpm_and_chefsi import (
    _gpu_sync,
    _gpu_vram_used_gb,
    _process_peak_ram_mb,
    compute_region_projected_ldos,
    extract_locked_ldos_onset_gap,
    reconstruct_exact_eigenpair_region_ldos,
)
from kane3d.gpu_tb.qd_geometries import QDMaskResult, atom_positions_A, build_2d_qdsl_mask
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil
from kane3d.hamiltonians.layer0_symmetry import build_canonical_hopping_table_from_mask
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.schema.crystal_contract import (
    HoppingGraphCertificate,
    RealizedCrystalSpec,
    certify_hopping_graph,
)
from kane3d.solvers.contact_slicing import (
    ContactBlockSystem,
    SparseHermitianLDL,
    solve_contact_slicing,
)


def _atomic_write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _median_and_iqr(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return float(q50), float(max(0.0, q75 - q25))


def _git_head_sha(explicit_sha: Optional[str] = None) -> str:
    if explicit_sha is not None and str(explicit_sha).strip() and str(explicit_sha).strip() != "unknown":
        return str(explicit_sha).strip()
    env_sha = os.environ.get("P13_GIT_HEAD", "").strip()
    if env_sha and env_sha != "unknown":
        return env_sha
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _probe_gpu_environment(require_gpu: bool) -> Tuple[Optional[Any], Dict[str, Any]]:
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu_available": False,
        "cupy_version": None,
        "cuda_runtime_version": None,
        "device_name": None,
        "total_vram_mb": 0.0,
    }
    try:
        import cupy as cp

        n_dev = int(cp.cuda.runtime.getDeviceCount())
        if n_dev > 0:
            props = cp.cuda.runtime.getDeviceProperties(0)
            raw_name = props.get("name", b"CUDA_GPU")
            dev_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            _, total_b = cp.cuda.runtime.memGetInfo()
            info.update(
                {
                    "gpu_available": True,
                    "cupy_version": str(cp.__version__),
                    "cuda_runtime_version": int(cp.cuda.runtime.runtimeGetVersion()),
                    "device_name": dev_name,
                    "total_vram_mb": float(total_b) / float(1024 ** 2),
                }
            )
            return cp, info
    except Exception as exc:
        info["gpu_probe_error"] = str(exc)

    if require_gpu:
        raise RuntimeError(
            f"Colab GPU mode requires an operational CUDA GPU with CuPy; probe returned: {info}"
        )
    return None, info


def load_and_verify_preregistration(
    prereg_yaml_path: Path,
    lock_json_path: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """Load preregistration YAML and verify its SHA-256 against preregistration_lock.json."""
    if not prereg_yaml_path.is_file():
        raise FileNotFoundError(f"Missing preregistration YAML: {prereg_yaml_path}")
    if not lock_json_path.is_file():
        raise FileNotFoundError(f"Missing preregistration lock JSON: {lock_json_path}")

    raw_bytes = prereg_yaml_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    lock_data = json.loads(lock_json_path.read_text(encoding="utf-8"))
    expected_sha = str(lock_data.get("preregistration_sha256", "")).strip()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Preregistration SHA-256 mismatch! YAML={actual_sha}, lock={expected_sha}. "
            "Post-hoc modification of preregistration is strictly forbidden."
        )

    prereg = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(prereg, dict):
        raise ValueError("Preregistration YAML did not parse to a mapping.")
    if not bool(lock_data.get("locked_before_holdout_evaluation", False)):
        raise RuntimeError("preregistration_lock.json must attest locked_before_holdout_evaluation=true.")
    yaml_card_sha = str(prereg.get("material_card", {}).get("card_sha256", "")).strip()
    if lock_data.get("card_sha256") and str(lock_data["card_sha256"]).strip() != yaml_card_sha:
        raise RuntimeError("card_sha256 mismatch between preregistration YAML and lock JSON.")
    yaml_mask_sha = str(
        prereg.get("kavrik_2022_holdout", {}).get("expected_graph_certificate", {}).get("mask_sha256", "")
    ).strip()
    if lock_data.get("kavrik_mask_sha256") and str(lock_data["kavrik_mask_sha256"]).strip() != yaml_mask_sha:
        raise RuntimeError("kavrik_mask_sha256 mismatch between preregistration YAML and lock JSON.")
    return prereg, lock_data, actual_sha


def _build_certified_pbse_cell(
    *,
    n: Tuple[int, int, int],
    core_diameter_nm: float,
    neck_diameter_nm: float,
    dot_shape: str,
    neck_mode: str,
    vacuum_z_nm: float,
    expected_card_sha256: str,
    expected_mask_sha256: Optional[str] = None,
) -> Tuple[Any, QDMaskResult, RealizedCrystalSpec, HoppingGraphCertificate]:
    card = get_material_card("PbSe")
    mask = build_2d_qdsl_mask(
        geometry="square_2d",
        n=tuple(int(x) for x in n),
        n_dots_xy=(1, 1),
        core_diameter_nm=float(core_diameter_nm),
        neck_diameter_nm=float(neck_diameter_nm),
        dot_shape=str(dot_shape),
        neck_mode=str(neck_mode),
        vacuum_z_nm=float(vacuum_z_nm),
        lattice="rocksalt",
        a_ref_A=float(card.a0_A),
    )
    spec = RealizedCrystalSpec.from_mask_and_card(mask, card)
    if spec.card_sha256 != expected_card_sha256:
        raise RuntimeError(
            f"PbSe card_sha256 mismatch: realized={spec.card_sha256}, expected={expected_card_sha256}"
        )
    cert = certify_hopping_graph(
        mask,
        spec=spec,
        expected_rank=2,
        expected_periodic_winding_ranks=(2,),
        require_vacuum_isolation=True,
    )
    if expected_mask_sha256 is not None and cert.mask_sha256 != expected_mask_sha256:
        raise RuntimeError(
            f"Mask SHA-256 mismatch: realized={cert.mask_sha256}, expected={expected_mask_sha256}"
        )
    return card, mask, spec, cert


def build_kavrik_spatial_probe_masks(
    mask: QDMaskResult,
    probe_cfg: Dict[str, Any],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Construct and verify locked disjoint dot_center, neck, shell, and full masks."""
    active_full = np.asarray(mask.region_mask("active"), dtype=bool).reshape(-1)
    n_sites = int(active_full.size)
    pos_nm = atom_positions_A(mask.repeat, mask.a_ref_A, lattice="rocksalt").reshape(-1, 3) * 0.1
    species_is_pb = np.tile(np.array([False, True], dtype=bool), n_sites // 2)

    dot_cfg = probe_cfg["dot_center"]
    center_nm = np.asarray(dot_cfg["center_nm"], dtype=np.float64).reshape(3)
    r_probe_nm = float(dot_cfg["r_probe_nm"])
    d_dot = np.linalg.norm(pos_nm - center_nm[None, :], axis=1)
    dot_center_mask = active_full & (d_dot <= r_probe_nm)

    neck_cfg = probe_cfg["neck"]
    box_nm = np.asarray(mask.metadata["box_A"], dtype=np.float64).reshape(3) * 0.1
    half_slab = float(neck_cfg["boundary_half_slab_nm"])
    trans_half = float(neck_cfg["transverse_half_width_nm"])
    min_d_dot = float(neck_cfg["min_distance_from_dot_center_nm"])

    dx_b = np.minimum(pos_nm[:, 0], box_nm[0] - pos_nm[:, 0])
    dy_b = np.minimum(pos_nm[:, 1], box_nm[1] - pos_nm[:, 1])
    in_x_bridge = (dx_b <= half_slab) & (np.abs(pos_nm[:, 1] - center_nm[1]) <= trans_half)
    in_y_bridge = (dy_b <= half_slab) & (np.abs(pos_nm[:, 0] - center_nm[0]) <= trans_half)
    neck_mask = active_full & (in_x_bridge | in_y_bridge) & (d_dot >= min_d_dot)

    overlap = int(np.count_nonzero(dot_center_mask & neck_mask))
    if bool(probe_cfg.get("disjointness_required", True)) and overlap != 0:
        raise RuntimeError(f"Kavrik spatial probes must be disjoint; found overlap={overlap} atoms.")

    shell_mask = active_full & (~dot_center_mask) & (~neck_mask)

    dot_total = int(np.count_nonzero(dot_center_mask))
    dot_pb = int(np.count_nonzero(dot_center_mask & species_is_pb))
    dot_se = int(np.count_nonzero(dot_center_mask & (~species_is_pb)))
    neck_total = int(np.count_nonzero(neck_mask))
    neck_pb = int(np.count_nonzero(neck_mask & species_is_pb))
    neck_se = int(np.count_nonzero(neck_mask & (~species_is_pb)))

    if "expected_active_atoms" in dot_cfg and dot_total != int(dot_cfg["expected_active_atoms"]):
        raise RuntimeError(
            f"dot_center atom count mismatch: got {dot_total}, expected {dot_cfg['expected_active_atoms']}"
        )
    if "expected_active_atoms" in neck_cfg and neck_total != int(neck_cfg["expected_active_atoms"]):
        raise RuntimeError(
            f"neck atom count mismatch: got {neck_total}, expected {neck_cfg['expected_active_atoms']}"
        )

    diagnostics = {
        "dot_center": {
            "active_atoms": dot_total,
            "pb_atoms": dot_pb,
            "se_atoms": dot_se,
            "physical_spin_orbitals": 20 * dot_total,
            "r_probe_nm": r_probe_nm,
            "center_nm": [float(x) for x in center_nm],
        },
        "neck": {
            "active_atoms": neck_total,
            "pb_atoms": neck_pb,
            "se_atoms": neck_se,
            "physical_spin_orbitals": 20 * neck_total,
            "boundary_half_slab_nm": half_slab,
            "transverse_half_width_nm": trans_half,
            "min_distance_from_dot_center_nm": min_d_dot,
        },
        "shell": {
            "active_atoms": int(np.count_nonzero(shell_mask)),
            "physical_spin_orbitals": 20 * int(np.count_nonzero(shell_mask)),
        },
        "full": {
            "active_atoms": int(np.count_nonzero(active_full)),
            "physical_spin_orbitals": 20 * int(np.count_nonzero(active_full)),
        },
        "overlap_dot_and_neck_atoms": overlap,
    }
    masks = {
        "dot_center": dot_center_mask,
        "neck": neck_mask,
        "shell": shell_mask,
        "full": active_full,
    }
    return masks, diagnostics


def _run_interleaved_cold_warm(
    *,
    name: str,
    pairs: int,
    precision: str,
    active_physical_orbitals: int,
    cpu_baseline: bool,
    cold_reset_fn: Callable[[], None],
    run_once_fn: Callable[[str, int], Dict[str, Any]],
) -> Dict[str, Any]:
    """Execute ``pairs`` (>=5) interleaved cold/warm trials (2*pairs entries alternating cold/warm)."""
    if int(pairs) < 5:
        raise ValueError(f"G3 requires repeats >= 5 cold/warm pairs, got {pairs}.")
    paired_timings: List[Dict[str, Any]] = []
    all_wall_ms: List[float] = []
    cold_wall_ms: List[float] = []
    warm_wall_ms: List[float] = []
    kernel_ms_list: List[float] = []
    transfer_ms_list: List[float] = []
    peak_ram_mb = 0.0
    peak_vram_mb = 0.0
    cpu_fallback_any = False
    phase_breakdowns: List[Dict[str, float]] = []
    extra_last: Dict[str, Any] = {}

    for trial_idx in range(int(pairs)):
        for phase in ("cold", "warm"):
            if phase == "cold":
                cold_reset_fn()
            sample = run_once_fn(phase, trial_idx)
            w_ms = float(sample["wall_ms"])
            k_ms = float(sample.get("gpu_kernel_ms", 0.0))
            t_ms = float(sample.get("host_device_transfer_ms", 0.0))
            r_mb = float(sample.get("peak_ram_mb", _process_peak_ram_mb()))
            v_mb = float(sample.get("peak_vram_mb", 0.0))
            fb = bool(sample.get("cpu_fallback", False))

            paired_timings.append(
                {
                    "trial": int(trial_idx),
                    "phase": phase,
                    "wall_ms": w_ms,
                    "gpu_kernel_ms": k_ms,
                    "host_device_transfer_ms": t_ms,
                }
            )
            all_wall_ms.append(w_ms)
            if phase == "cold":
                cold_wall_ms.append(w_ms)
            else:
                warm_wall_ms.append(w_ms)
            kernel_ms_list.append(k_ms)
            transfer_ms_list.append(t_ms)
            peak_ram_mb = max(peak_ram_mb, r_mb)
            peak_vram_mb = max(peak_vram_mb, v_mb)
            cpu_fallback_any = cpu_fallback_any or fb
            if "phase_breakdown_ms" in sample:
                phase_breakdowns.append(dict(sample["phase_breakdown_ms"]))
            if "extra" in sample:
                extra_last = dict(sample["extra"])

    med_ms, iqr_ms = _median_and_iqr(all_wall_ms)
    c_med, c_iqr = _median_and_iqr(cold_wall_ms)
    w_med, w_iqr = _median_and_iqr(warm_wall_ms)
    k_med, k_iqr = _median_and_iqr(kernel_ms_list)
    t_med, t_iqr = _median_and_iqr(transfer_ms_list)

    avg_breakdown: Dict[str, float] = {}
    if phase_breakdowns:
        keys = sorted(phase_breakdowns[0].keys())
        for bk in keys:
            avg_breakdown[bk] = float(np.median([pb.get(bk, 0.0) for pb in phase_breakdowns]))

    op_record: Dict[str, Any] = {
        "name": name,
        "execution_mode": "cpu" if cpu_baseline else "gpu",
        "cpu_baseline": bool(cpu_baseline),
        "declared_cpu_baseline": bool(cpu_baseline),
        "cpu_fallback": bool(cpu_fallback_any) if not cpu_baseline else False,
        "gpu_kernel_ms": float(k_med) if not cpu_baseline else 0.0,
        "gpu_kernel_iqr_ms": float(k_iqr) if not cpu_baseline else 0.0,
        "host_device_transfer_ms": float(t_med) if not cpu_baseline else 0.0,
        "host_device_transfer_iqr_ms": float(t_iqr) if not cpu_baseline else 0.0,
        "peak_ram_mb": float(max(peak_ram_mb, _process_peak_ram_mb())),
        "peak_vram_mb": float(peak_vram_mb) if not cpu_baseline else 0.0,
        "precision": str(precision),
        "active_physical_orbitals": int(active_physical_orbitals),
        "repeats": int(pairs),
        "interleaved": True,
        "warm_cold_interleaved": True,
        "median_ms": float(med_ms),
        "iqr_ms": float(iqr_ms),
        "cold_median_ms": float(c_med),
        "cold_iqr_ms": float(c_iqr),
        "warm_median_ms": float(w_med),
        "warm_iqr_ms": float(w_iqr),
        "paired_timings_ms": paired_timings,
        "itemized_median_phase_ms": avg_breakdown,
    }
    if extra_last:
        op_record["solver_diagnostics"] = extra_last
    return op_record


def _build_n320_mem_guard_operation(pairs: int, total_vram_mb: float) -> Dict[str, Any]:
    """Construct G3-compliant SKIPPED_MEM_GUARD operation for oversized n=320 dense baseline."""
    n_cubic = 320
    # 8 atoms per conventional rocksalt cell * 20 spin-orbitals = 160 orbitals/cell -> 160 * 320^3
    # (or 4 primitive sites * 2 atoms * 20 = 5,242,880,000 box orbitals; active ~50% = 2,621,440,000)
    active_orbs = 2_621_440_000
    dense_matrix_mb = float(active_orbs) * float(active_orbs) * 16.0 / float(1024 ** 2)
    paired = []
    for t_idx in range(int(pairs)):
        for ph in ("cold", "warm"):
            paired.append(
                {
                    "trial": int(t_idx),
                    "phase": ph,
                    "wall_ms": 0.0,
                    "gpu_kernel_ms": "SKIPPED_MEM_GUARD",
                    "host_device_transfer_ms": 0.0,
                }
            )
    return {
        "name": "dense_eigh_n320_mem_guard",
        "execution_mode": "gpu_mem_guard",
        "cpu_baseline": False,
        "declared_cpu_baseline": False,
        "cpu_fallback": False,
        "gpu_kernel_ms": "SKIPPED_MEM_GUARD",
        "host_device_transfer_ms": 0.0,
        "peak_ram_mb": float(_process_peak_ram_mb()),
        "peak_vram_mb": 0.0,
        "precision": "c128",
        "active_physical_orbitals": int(active_orbs),
        "repeats": int(pairs),
        "interleaved": True,
        "warm_cold_interleaved": True,
        "median_ms": 0.0,
        "iqr_ms": 0.0,
        "paired_timings_ms": paired,
        "mem_guard_reason": {
            "n_cubic": n_cubic,
            "estimated_dense_c128_mb": dense_matrix_mb,
            "available_vram_mb": float(total_vram_mb),
            "decision": "SKIPPED_MEM_GUARD",
        },
    }


def _run_arpack_shift_invert_window(
    tbl: Any,
    k_points: Sequence[Sequence[float]],
    window_eV: Tuple[float, float],
    sigma_eV: float,
    expected_counts: Sequence[int],
) -> Dict[str, Any]:
    """Run Sparse Shift-Invert ARPACK (SuperLU splu + eigsh) across k_points with itemized phases."""
    t_total0 = time.perf_counter()
    setup_s = 0.0
    factor_s = 0.0
    ksweep_s = 0.0
    resid_s = 0.0
    max_lu_nnz = 0
    max_h_nnz = 0
    max_res_eV = 0.0
    k_eigenvalues: List[np.ndarray] = []

    e_lo, e_hi = float(window_eV[0]), float(window_eV[1])
    sig = float(sigma_eV)

    for kp, exp_cnt in zip(k_points, expected_counts):
        ts0 = time.perf_counter()
        Hk = tbl.assemble_csr(kp, gauge="primitive")
        dim = int(Hk.shape[0])
        max_h_nnz = max(max_h_nnz, int(Hk.nnz))
        shifted_csc = (Hk - sig * sp.eye(dim, format="csr", dtype=np.complex128)).tocsc()
        setup_s += time.perf_counter() - ts0

        tf0 = time.perf_counter()
        lu = spla.splu(shifted_csc)
        factor_s += time.perf_counter() - tf0
        max_lu_nnz = max(max_lu_nnz, int(lu.nnz))

        tk0 = time.perf_counter()
        op_inv = spla.LinearOperator(
            shape=(dim, dim),
            matvec=lu.solve,
            matmat=lu.solve,
            dtype=np.complex128,
        )
        k_ask = min(dim - 2, max(10, int(exp_cnt) + 6))
        rng = np.random.default_rng(1789)
        v0 = rng.standard_normal(dim) + 1.0j * rng.standard_normal(dim)
        evals, evecs = spla.eigsh(
            Hk,
            k=k_ask,
            sigma=sig,
            OPinv=op_inv,
            which="LM",
            tol=1e-9,
            v0=v0,
        )
        ksweep_s += time.perf_counter() - tk0

        tr0 = time.perf_counter()
        in_mask = (evals >= e_lo) & (evals <= e_hi)
        ev_in = np.asarray(evals[in_mask], dtype=np.float64)
        psi_in = evecs[:, in_mask]
        order = np.argsort(ev_in)
        ev_in = ev_in[order]
        psi_in = psi_in[:, order]
        if ev_in.size > 0:
            r_mat = Hk.dot(psi_in) - psi_in * ev_in[None, :]
            r_norms = np.linalg.norm(r_mat, axis=0)
            max_res_eV = max(max_res_eV, float(np.max(r_norms)))
        resid_s += time.perf_counter() - tr0
        k_eigenvalues.append(ev_in)

    total_s = time.perf_counter() - t_total0
    return {
        "wall_ms": total_s * 1000.0,
        "k_eigenvalues": k_eigenvalues,
        "max_residual_eV": max_res_eV,
        "max_h_nnz": max_h_nnz,
        "max_lu_nnz": max_lu_nnz,
        "lu_fill_in_ratio": float(max_lu_nnz) / float(max(1, max_h_nnz)),
        "phase_breakdown_ms": {
            "setup_ms": setup_s * 1000.0,
            "factorization_or_filter_build_ms": factor_s * 1000.0,
            "k_sweep_ms": ksweep_s * 1000.0,
            "interior_reconstruction_ms": 0.0,
            "residual_check_ms": resid_s * 1000.0,
        },
    }


def _run_nk_breakeven_sweep(
    *,
    tbl: Any,
    cert: HoppingGraphCertificate,
    mask: QDMaskResult,
    spec: RealizedCrystalSpec,
    card: Any,
    k_points_all: Sequence[Sequence[float]],
    nk_values: Sequence[int],
    window_eV: Tuple[float, float],
    sigma_eV: float,
    expected_counts_all: Sequence[int],
    include_gpu_chebfd: bool,
    cp: Optional[Any],
) -> Dict[str, Any]:
    """Measure multi-N_k timings and fit T(N_k) = T_0 + N_k * t_k for break-even analysis."""
    p1_ms_by_nk: Dict[str, float] = {}
    arpack_ms_by_nk: Dict[str, float] = {}
    chebfd_cpu_ms_by_nk: Dict[str, float] = {}
    chebfd_gpu_ms_by_nk: Dict[str, float] = {}

    sys_cb = ContactBlockSystem.from_table_and_certificate(tbl, cert, mask=mask, n_occ=spec.n_occ)
    # Measure P1 interior LDL fill-in once for reporting
    fac_probe = SparseHermitianLDL(
        sys_cb.D_csr,
        shift_eV=float(sigma_eV),
        symbolic=sys_cb.get_symbolic(),
        coupling_R=sys_cb.R_csr if sys_cb.contact_dim > 0 else None,
        keep_factors=True,
    )
    d_nnz = int(sys_cb.D_csr.nnz)
    ldl_factor_entries = int(
        sum(
            int(arr.size)
            for fac_node in (getattr(fac_probe, "_factors", None) or [])
            if fac_node is not None
            for arr in (
                vars(fac_node).values()
                if hasattr(fac_node, "__dict__")
                else (fac_node if isinstance(fac_node, (tuple, list)) else [])
            )
            if isinstance(arr, np.ndarray) and np.iscomplexobj(arr)
        )
    )
    del fac_probe

    stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=mask.repeat,
        anion_codes=mask.anion_codes,
        cation_codes=mask.cation_codes,
        params=card.to_gpu_stencil_params(),
        a_ref_A=mask.a_ref_A,
        k_frac=(0.0, 0.0, 0.0),
        include_nnn=False,
    )

    for nk in nk_values:
        k_sub = list(k_points_all[: int(nk)])
        exp_sub = list(expected_counts_all[: int(nk)])

        t0 = time.perf_counter()
        _ = solve_contact_slicing(
            sys_cb,
            k_sub,
            window_eV,
            sigma_eV=sigma_eV,
            warm_start_across_k=True,
        )
        p1_ms_by_nk[str(nk)] = (time.perf_counter() - t0) * 1000.0

        arp = _run_arpack_shift_invert_window(tbl, k_sub, window_eV, sigma_eV, exp_sub)
        arpack_ms_by_nk[str(nk)] = float(arp["wall_ms"])

        t0 = time.perf_counter()
        for kp in k_sub:
            _ = solve_chebfd(
                stencil,
                window_eV,
                subspace_dim=16,
                max_outer_iters=6,
                tol=1e-5,
                k_frac=kp,
                polish_c128=False,
                allow_c128_filter_upgrade=False,
                backend="cpu",
                filter_dtype="c64",
                ritz_dtype="c128",
                rayleigh_ritz_mode="ofrr",
            )
        chebfd_cpu_ms_by_nk[str(nk)] = (time.perf_counter() - t0) * 1000.0

        if include_gpu_chebfd and cp is not None:
            _gpu_sync(cp)
            t0 = time.perf_counter()
            for kp in k_sub:
                _ = solve_chebfd(
                    stencil,
                    window_eV,
                    subspace_dim=16,
                    max_outer_iters=6,
                    tol=1e-5,
                    k_frac=kp,
                    polish_c128=False,
                    allow_c128_filter_upgrade=False,
                    backend="gpu",
                    filter_dtype="c64",
                    ritz_dtype="c128",
                    rayleigh_ritz_mode="ofrr",
                )
            _gpu_sync(cp)
            chebfd_gpu_ms_by_nk[str(nk)] = (time.perf_counter() - t0) * 1000.0

    nk_arr = np.asarray([float(x) for x in nk_values], dtype=np.float64)

    def _fit_affine(ms_map: Dict[str, float]) -> Dict[str, float]:
        y = np.asarray([ms_map[str(int(x))] for x in nk_values], dtype=np.float64)
        slope, intercept = np.polyfit(nk_arr, y, 1)
        return {"setup_intercept_ms": float(intercept), "per_k_slope_ms": float(slope)}

    fit_p1 = _fit_affine(p1_ms_by_nk)
    fit_arpack = _fit_affine(arpack_ms_by_nk)
    fit_cheb_cpu = _fit_affine(chebfd_cpu_ms_by_nk)

    def _compute_breakeven(fit_a: Dict[str, float], fit_b: Dict[str, float], label_a: str, label_b: str) -> Dict[str, Any]:
        # Solve T_a(N_k) = T_b(N_k) -> N_k* = (T0_a - T0_b) / (tk_b - tk_a)
        d_t0 = fit_a["setup_intercept_ms"] - fit_b["setup_intercept_ms"]
        d_tk = fit_b["per_k_slope_ms"] - fit_a["per_k_slope_ms"]
        if abs(d_tk) <= 1e-9:
            return {"comparison": f"{label_a}_vs_{label_b}", "breakeven_Nk": None, "regime": "parallel_slopes"}
        nk_star = d_t0 / d_tk
        if d_tk > 0.0 and nk_star <= 1.0:
            return {
                "comparison": f"{label_a}_vs_{label_b}",
                "breakeven_Nk": 1.0,
                "exact_intersection_Nk": float(nk_star),
                "regime": f"{label_a}_faster_for_all_Nk_ge_1",
            }
        if d_tk > 0.0 and nk_star > 1.0:
            return {
                "comparison": f"{label_a}_vs_{label_b}",
                "breakeven_Nk": float(math.ceil(nk_star)),
                "exact_intersection_Nk": float(nk_star),
                "regime": f"{label_a}_wins_above_breakeven_Nk",
            }
        if nk_star > 1.0:
            return {
                "comparison": f"{label_a}_vs_{label_b}",
                "breakeven_Nk": float(nk_star),
                "regime": f"{label_b}_wins_above_Nk",
            }
        return {
            "comparison": f"{label_a}_vs_{label_b}",
            "breakeven_Nk": None,
            "exact_intersection_Nk": float(nk_star),
            "regime": f"{label_b}_faster_for_all_Nk_ge_1",
        }

    out: Dict[str, Any] = {
        "nk_values": [int(x) for x in nk_values],
        "timings_ms": {
            "path_p1_contact_slicing_cpu": p1_ms_by_nk,
            "sparse_shift_invert_arpack_cpu": arpack_ms_by_nk,
            "matrix_free_chebfd_ofrr_cpu": chebfd_cpu_ms_by_nk,
        },
        "affine_fits": {
            "path_p1_contact_slicing_cpu": fit_p1,
            "sparse_shift_invert_arpack_cpu": fit_arpack,
            "matrix_free_chebfd_ofrr_cpu": fit_cheb_cpu,
        },
        "breakeven_analysis": {
            "p1_cpu_vs_chebfd_cpu": _compute_breakeven(fit_p1, fit_cheb_cpu, "path_p1_cpu", "chebfd_cpu"),
            "p1_cpu_vs_uncertified_arpack_cpu": _compute_breakeven(fit_p1, fit_arpack, "path_p1_cpu", "arpack_cpu"),
        },
        "fill_in_accounting": {
            "interior_D_csr_nnz": d_nnz,
            "p1_ldl_factor_entries": ldl_factor_entries,
            "p1_fill_in_ratio": float(ldl_factor_entries) / float(max(1, d_nnz)),
            "matrix_free_chebfd_csr_bytes": 0,
        },
    }
    if include_gpu_chebfd and chebfd_gpu_ms_by_nk:
        fit_cheb_gpu = _fit_affine(chebfd_gpu_ms_by_nk)
        out["timings_ms"]["matrix_free_chebfd_ofrr_gpu"] = chebfd_gpu_ms_by_nk
        out["affine_fits"]["matrix_free_chebfd_ofrr_gpu"] = fit_cheb_gpu
        out["breakeven_analysis"]["p1_cpu_vs_chebfd_gpu"] = _compute_breakeven(
            fit_p1, fit_cheb_gpu, "path_p1_cpu", "chebfd_gpu"
        )
    return out


def run_p1_vs_p2_small_cell_ldos_crosscheck(
    *,
    mask: QDMaskResult,
    card: Any,
    spec: RealizedCrystalSpec,
    cert: HoppingGraphCertificate,
    tbl: Any,
    include_gpu: bool,
    cp: Optional[Any],
) -> Dict[str, Any]:
    """Cross-check Path P2 Pos-KB2 region LDOS against Path P1 certified eigenpairs (<= 10^4 orbitals)."""
    if cert.active_spin_orbitals > 10_000:
        raise ValueError(
            f"Small-cell P1-vs-P2 cross-check requires <= 10^4 orbitals, got {cert.active_spin_orbitals}."
        )

    active_full = np.asarray(mask.region_mask("active"), dtype=bool).reshape(-1)
    pos_nm = atom_positions_A(mask.repeat, mask.a_ref_A, lattice="rocksalt").reshape(-1, 3) * 0.1
    center_nm = np.asarray(mask.metadata["dot_centers_A"][0], dtype=np.float64) * 0.1
    box_nm = np.asarray(mask.metadata["box_A"], dtype=np.float64) * 0.1
    d_dot = np.linalg.norm(pos_nm - center_nm[None, :], axis=1)

    dot_mask = active_full & (d_dot <= 0.55)
    dx_b = np.minimum(pos_nm[:, 0], box_nm[0] - pos_nm[:, 0])
    dy_b = np.minimum(pos_nm[:, 1], box_nm[1] - pos_nm[:, 1])
    neck_mask = active_full & ((dx_b <= 0.35) | (dy_b <= 0.35)) & (d_dot >= 0.75)
    reg_masks = {"dot_center": dot_mask, "neck": neck_mask, "full": active_full}

    # Path P1 certified eigenpairs in [-1.00, +1.25] eV at Gamma
    sys_cb = ContactBlockSystem.from_table_and_certificate(tbl, cert, mask=mask, n_occ=spec.n_occ)
    p1_win = (-1.00, 1.25)
    p1_res = solve_contact_slicing(sys_cb, [(0.0, 0.0, 0.0)], p1_win, sigma_eV=0.11, allow_shift_nudge=True)
    kr0 = p1_res.k_results[0]

    stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=mask.repeat,
        anion_codes=mask.anion_codes,
        cation_codes=mask.cation_codes,
        params=card.to_gpu_stencil_params(),
        a_ref_A=mask.a_ref_A,
        k_frac=(0.0, 0.0, 0.0),
        include_nnn=False,
    )

    # Evaluate on interior test grid [-0.70, +0.95] eV (>= 0.30 eV inside P1 window boundaries
    # where Pos-KB2(M=2048, beta=6.0) out-of-window tail leakage is < 1.5e-5).
    e_check = np.linspace(-0.70, 0.95, 331, dtype=np.float64)
    n_mom_check = 2048
    beta_check = 6.0
    p2_cpu = compute_region_projected_ldos(
        stencil,
        reg_masks,
        n_moments=n_mom_check,
        n_probes=32,
        probe_type="rademacher",
        kernel="pos_kb2",
        kernel_beta=beta_check,
        e_grid=e_check,
        backend="cpu",
        dtype="c64",
        seed=202603,
    )
    a_sc = p2_cpu["full"].a_scale
    b_sh = p2_cpu["full"].b_shift

    p1_exact_ldos = reconstruct_exact_eigenpair_region_ldos(
        kr0.eigenvalues_eV,
        kr0.eigenvectors,
        reg_masks,
        e_check,
        a_scale=a_sc,
        b_shift=b_sh,
        n_moments=n_mom_check,
        local_dim=20,
        active_atom_mask=active_full,
        kernel="pos_kb2",
        kernel_beta=beta_check,
    )

    region_metrics: Dict[str, Any] = {}
    for rname in ("dot_center", "neck", "full"):
        diff = np.abs(p2_cpu[rname].ldos_per_atom - p1_exact_ldos[rname])
        jk_se = p2_cpu[rname].ldos_jackknife_se
        region_metrics[rname] = {
            "active_region_atoms": int(p2_cpu[rname].active_region_atoms),
            "min_ldos_per_atom": float(np.min(p2_cpu[rname].ldos_per_atom)),
            "strictly_nonnegative": bool(np.all(p2_cpu[rname].ldos_per_atom >= 0.0)),
            "rms_abs_diff_p1_vs_p2": float(np.sqrt(np.mean(diff ** 2))),
            "max_abs_diff_p1_vs_p2": float(np.max(diff)),
            "mean_jackknife_se": float(np.mean(jk_se)),
            "midgap_ldos_at_0p11eV": float(
                p2_cpu[rname].ldos_per_atom[int(np.argmin(np.abs(e_check - 0.11)))]
            ),
        }

    cpu_gpu_ldos_parity: Optional[Dict[str, float]] = None
    if include_gpu and cp is not None:
        raw_matched = (
            b_sh - a_sc * (1.0 - 0.005),
            b_sh + a_sc * (1.0 - 0.005),
        )
        p2_cpu_m = compute_region_projected_ldos(
            stencil,
            reg_masks,
            n_moments=n_mom_check,
            n_probes=32,
            probe_type="rademacher",
            kernel="pos_kb2",
            kernel_beta=beta_check,
            e_grid=e_check,
            bounds=raw_matched,
            backend="cpu",
            dtype="c64",
            seed=202603,
        )
        p2_gpu_m = compute_region_projected_ldos(
            stencil,
            reg_masks,
            n_moments=n_mom_check,
            n_probes=32,
            probe_type="rademacher",
            kernel="pos_kb2",
            kernel_beta=beta_check,
            e_grid=e_check,
            bounds=raw_matched,
            backend="gpu",
            dtype="c64",
            seed=202603,
        )
        cpu_gpu_ldos_parity = {
            rname: float(np.max(np.abs(p2_cpu_m[rname].ldos_per_atom - p2_gpu_m[rname].ldos_per_atom)))
            for rname in ("dot_center", "neck", "full")
        }

    return {
        "active_physical_orbitals": int(cert.active_spin_orbitals),
        "p1_window_eV": list(p1_win),
        "p1_certified_eigenpair_count": int(kr0.eigenvalues_eV.size),
        "p1_all_counts_match": bool(p1_res.all_counts_match),
        "p1_max_residual_eV": float(p1_res.max_residual_eV),
        "interior_check_interval_eV": [float(e_check[0]), float(e_check[-1])],
        "n_moments": n_mom_check,
        "kernel": "pos_kb2",
        "kernel_beta": beta_check,
        "n_probes": 32,
        "regions": region_metrics,
        "cpu_vs_gpu_max_abs_ldos_diff": cpu_gpu_ldos_parity,
    }


def validate_reused_locked_holdout(
    reuse_path: Path,
    *,
    prereg_sha256: str,
    expected_mask_sha256: str,
    erratum_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], bytes, str]:
    """Fail-closed whole-file SHA-256 and embedded-hash verification for --reuse-locked-holdout."""
    if not reuse_path.is_file():
        raise FileNotFoundError(f"--reuse-locked-holdout path not found (fail-closed): {reuse_path}")
    resolved_erratum = (
        erratum_path
        if erratum_path is not None
        else (REPO_ROOT / "benchmarks" / "results" / "core_solvers" / "preregistration_erratum.json")
    )
    if not resolved_erratum.is_file():
        raise FileNotFoundError(
            f"preregistration_erratum.json required to verify locked holdout SHA-256, not found: {resolved_erratum}"
        )
    erratum_obj = json.loads(resolved_erratum.read_text(encoding="utf-8"))
    expected_sha256 = str(erratum_obj.get("single_shot_holdout_artifact_sha256", "")).strip().lower()
    if len(expected_sha256) != 64:
        raise RuntimeError(
            f"Missing or invalid single_shot_holdout_artifact_sha256 in {resolved_erratum}."
        )
    raw_bytes = reuse_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"Locked holdout artifact SHA-256 mismatch (fail-closed): {actual_sha256} != {expected_sha256}"
        )
    existing_payload = json.loads(raw_bytes.decode("utf-8"))
    if str(existing_payload.get("preregistration_sha256", "")) != str(prereg_sha256):
        raise RuntimeError(
            "Locked holdout artifact preregistration_sha256 does not match locked YAML SHA-256."
        )
    cert_loaded = existing_payload.get("hopping_graph_certificate", {})
    if str(cert_loaded.get("mask_sha256", "")) != str(expected_mask_sha256):
        raise RuntimeError("Locked holdout artifact mask_sha256 does not match certified Kavrik cell.")
    return existing_payload, raw_bytes, actual_sha256


def run_kavrik_2022_single_shot_holdout(
    *,
    prereg: Dict[str, Any],
    prereg_sha256: str,
    backend: str,
    cp: Optional[Any],
    pairs_for_g3: int,
    git_head: Optional[str] = None,
    reuse_locked_holdout_path: Optional[Path] = None,
    erratum_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
    """Run G3 telemetry on the n=10 Kavrik stencil and evaluate (or verify locked) single-shot Kavrik 2022 holdout."""
    mat_cfg = prereg["material_card"]
    kav_cfg = prereg["kavrik_2022_holdout"]
    geo_cfg = kav_cfg["geometry_builder"]
    exp_cert = kav_cfg["expected_graph_certificate"]
    probe_cfg = kav_cfg["spatial_probes"]
    kpm_cfg = kav_cfg["kpm_ldos_protocol"]
    onset_cfg = kav_cfg["onset_extraction_rule"]
    comp_cfg = kav_cfg["experimental_comparator"]

    card, mask, spec, cert = _build_certified_pbse_cell(
        n=tuple(int(x) for x in geo_cfg["n"]),
        core_diameter_nm=float(geo_cfg["core_diameter_nm"]),
        neck_diameter_nm=float(geo_cfg["neck_diameter_nm"]),
        dot_shape=str(geo_cfg["dot_shape"]),
        neck_mode=str(geo_cfg["neck_mode"]),
        vacuum_z_nm=float(geo_cfg["vacuum_z_nm"]),
        expected_card_sha256=str(mat_cfg["card_sha256"]),
        expected_mask_sha256=str(exp_cert["mask_sha256"]),
    )

    if int(cert.min_neck_cross_section_atoms) != int(exp_cert["min_neck_cross_section_atoms"]):
        raise RuntimeError(
            f"min_neck_cross_section_atoms mismatch: {cert.min_neck_cross_section_atoms} != {exp_cert['min_neck_cross_section_atoms']}"
        )
    if int(cert.active_spin_orbitals) != int(exp_cert["active_spin_orbitals"]):
        raise RuntimeError(
            f"active_spin_orbitals mismatch: {cert.active_spin_orbitals} != {exp_cert['active_spin_orbitals']}"
        )

    prevalidated_holdout: Optional[Dict[str, Any]] = None
    if reuse_locked_holdout_path is not None:
        prevalidated_holdout, _, _ = validate_reused_locked_holdout(
            reuse_locked_holdout_path,
            prereg_sha256=prereg_sha256,
            expected_mask_sha256=cert.mask_sha256,
            erratum_path=erratum_path,
        )

    probe_masks, probe_diag = build_kavrik_spatial_probe_masks(mask, probe_cfg)

    stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=mask.repeat,
        anion_codes=mask.anion_codes,
        cation_codes=mask.cation_codes,
        params=card.to_gpu_stencil_params(),
        a_ref_A=mask.a_ref_A,
        k_frac=(0.0, 0.0, 0.0),
        include_nnn=False,
    )

    e_grid = np.linspace(
        float(kpm_cfg["e_grid_min_eV"]),
        float(kpm_cfg["e_grid_max_eV"]),
        int(kpm_cfg["e_grid_points"]),
        dtype=np.float64,
    )

    # 1. G3 interleaved cold/warm GPU telemetry operation on the 106,660-orbital Kavrik stencil
    # Identical numerical workload (lanczos bounds + M=512, R=4) across cold and warm;
    # cold starts after freeing GPU buffers/pools, warm starts with stencil buffers resident on GPU.
    def _cold_reset_kavrik() -> None:
        if hasattr(stencil, "free_gpu"):
            stencil.free_gpu()
        if cp is not None:
            try:
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass
        gc.collect()

    def _run_kavrik_g3_probe(phase: str, trial_idx: int) -> Dict[str, Any]:
        del phase
        t0 = time.perf_counter()
        res_g3 = compute_region_projected_ldos(
            stencil,
            {"dot_center": probe_masks["dot_center"], "neck": probe_masks["neck"]},
            n_moments=512,
            n_probes=4,
            probe_type=str(kpm_cfg["probe_type"]),
            kernel=str(kpm_cfg["kernel"]),
            kernel_beta=float(kpm_cfg["pos_kb2_beta"]),
            e_grid=e_grid,
            bounds_method="lanczos",
            lanczos_steps=32,
            backend=backend,
            dtype=str(kpm_cfg["dtype"]),
            seed=int(kpm_cfg["seed"]) + 1000 + trial_idx,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        k_ms = sum(r.gpu_kernel_ms for r in res_g3.values())
        t_ms = sum(r.host_device_transfer_ms for r in res_g3.values())
        v_mb = max(r.peak_vram_mb for r in res_g3.values())
        r_mb = max(r.peak_ram_mb for r in res_g3.values())
        fb = any(r.cpu_fallback for r in res_g3.values())
        return {
            "wall_ms": wall_ms,
            "gpu_kernel_ms": k_ms,
            "host_device_transfer_ms": t_ms,
            "peak_ram_mb": r_mb,
            "peak_vram_mb": v_mb,
            "cpu_fallback": fb,
        }

    kavrik_g3_op = _run_interleaved_cold_warm(
        name="kavrik_n10_kpm_pos_kb2_ldos_telemetry",
        pairs=int(pairs_for_g3),
        precision=str(kpm_cfg["dtype"]),
        active_physical_orbitals=int(cert.active_spin_orbitals),
        cpu_baseline=(backend == "cpu"),
        cold_reset_fn=_cold_reset_kavrik,
        run_once_fn=_run_kavrik_g3_probe,
    )

    if prevalidated_holdout is not None:
        return prevalidated_holdout, kavrik_g3_op, True

    # 2. Single-shot full locked Kavrik 2022 holdout evaluation (M=3072, R=24, 2x2 2D BZ k-mesh)
    _cold_reset_kavrik()
    t_holdout0 = time.perf_counter()
    ldos_res = compute_region_projected_ldos(
        stencil,
        {
            "dot_center": probe_masks["dot_center"],
            "neck": probe_masks["neck"],
            "shell": probe_masks["shell"],
            "full": probe_masks["full"],
        },
        n_moments=int(kpm_cfg["n_moments"]),
        n_probes=int(kpm_cfg["n_probes_R"]),
        probe_type=str(kpm_cfg["probe_type"]),
        kernel=str(kpm_cfg["kernel"]),
        kernel_beta=float(kpm_cfg["pos_kb2_beta"]),
        e_grid=e_grid,
        bounds_method=str(kpm_cfg["bounds_method"]),
        lanczos_steps=int(kpm_cfg["lanczos_steps"]),
        safety_pad_frac=float(kpm_cfg["safety_pad_frac"]),
        k_points=[tuple(float(c) for c in kp) for kp in kpm_cfg["k_mesh_2d_frac"]],
        k_weights=[float(w) for w in kpm_cfg["k_weights"]],
        backend=backend,
        dtype=str(kpm_cfg["dtype"]),
        seed=int(kpm_cfg["seed"]),
    )
    holdout_wall_s = time.perf_counter() - t_holdout0

    ef_ref = float(onset_cfg["fermi_reference_eV"])
    win_span = float(onset_cfg["edge_reference_window_span_eV"])
    alpha_thr = float(onset_cfg["alpha_threshold"])

    onset_by_region: Dict[str, Any] = {}
    for rname in ("dot_center", "neck", "shell", "full"):
        rr = ldos_res[rname]
        onset_by_region[rname] = extract_locked_ldos_onset_gap(
            rr.e_grid,
            rr.ldos_per_atom,
            fermi_reference_eV=ef_ref,
            edge_reference_window_span_eV=win_span,
            alpha_threshold=alpha_thr,
            probe_ldos_per_atom=rr.probe_ldos_per_atom,
        )

    e_gap_dot = float(onset_by_region["dot_center"]["E_gap_eV"])
    e_gap_neck = float(onset_by_region["neck"]["E_gap_eV"])
    se_dot = float(onset_by_region["dot_center"]["E_gap_jackknife_se_eV"])
    se_neck = float(onset_by_region["neck"]["E_gap_jackknife_se_eV"])
    contrast = float(e_gap_neck - e_gap_dot)
    # Region probe seeds are spawned independently per region, so variance of neck-minus-dot is additive.
    se_contrast_independent = float(math.hypot(se_dot, se_neck))

    exp_dot = float(comp_cfg["exp_E_gap_dot_eV"])
    exp_neck = float(comp_cfg["exp_E_gap_neck_eV"])
    exp_contrast = float(comp_cfg["exp_Delta_E_neck_minus_dot_eV"])

    holdout_payload: Dict[str, Any] = {
        "schema_version": "v2.4-wo3-kavrik-2022-holdout",
        "git_head": _git_head_sha(git_head),
        "preregistration_path": "tests/fixtures/kavrik_2022_preregistration.yaml",
        "preregistration_sha256": prereg_sha256,
        "zero_post_hoc_retuning": True,
        "backend": backend,
        "holdout_wall_s": float(holdout_wall_s),
        "total_gpu_kernel_ms": float(sum(r.gpu_kernel_ms for r in ldos_res.values())),
        "total_host_device_transfer_ms": float(sum(r.host_device_transfer_ms for r in ldos_res.values())),
        "realized_crystal_spec": spec.to_dict(),
        "hopping_graph_certificate": {
            "certificate_version": cert.certificate_version,
            "mask_sha256": cert.mask_sha256,
            "active_atoms": int(cert.active_atoms),
            "active_spin_orbitals": int(cert.active_spin_orbitals),
            "periodic_winding_ranks": list(cert.periodic_winding_ranks),
            "vacuum_axis_rank": int(cert.vacuum_axis_rank),
            "min_neck_cross_section_atoms": int(cert.min_neck_cross_section_atoms),
            "crossing_bond_count": int(cert.crossing_bond_count),
            "crossing_bonds_per_axis": list(cert.crossing_bonds_per_axis),
            "gauged_bloch_null_residual": float(cert.gauged_bloch_null_residual),
            "rank0_axis_residual": float(cert.rank0_axis_residual),
            "contact_dim_B": len(cert.contact_orbital_indices_B),
            "interior_dim_I": len(cert.interior_orbital_indices_I),
        },
        "spatial_probe_diagnostics": probe_diag,
        "kpm_spectral_parameters": {
            "kernel": ldos_res["dot_center"].kernel,
            "kernel_beta": float(ldos_res["dot_center"].kernel_beta),
            "n_moments": int(ldos_res["dot_center"].n_moments),
            "effective_sigma_eV": float(ldos_res["dot_center"].effective_sigma_eV),
            "a_scale_eV": float(ldos_res["dot_center"].a_scale),
            "b_shift_eV": float(ldos_res["dot_center"].b_shift),
            "spectral_bounds_eV": list(ldos_res["dot_center"].spectral_bounds),
            "probe_type": ldos_res["dot_center"].probe_type,
            "n_probes_R": int(ldos_res["dot_center"].n_probes),
            "k_points": [list(kp) for kp in ldos_res["dot_center"].k_points],
            "k_weights": list(ldos_res["dot_center"].k_weights),
        },
        "extracted_onsets_and_gaps": {
            "dot_center": onset_by_region["dot_center"],
            "neck": onset_by_region["neck"],
            "shell": onset_by_region["shell"],
            "full": onset_by_region["full"],
            "E_gap_dot_eV": e_gap_dot,
            "E_gap_dot_jackknife_se_eV": se_dot,
            "E_gap_neck_eV": e_gap_neck,
            "E_gap_neck_jackknife_se_eV": se_neck,
            "Delta_E_neck_minus_dot_eV": contrast,
            "Delta_E_jackknife_se_eV": se_contrast_independent,
        },
        "experimental_comparison_kavrik_2022": {
            "citation": comp_cfg["citation"],
            "doi": comp_cfg["doi"],
            "exp_E_gap_dot_eV": exp_dot,
            "exp_E_gap_neck_eV": exp_neck,
            "exp_Delta_E_neck_minus_dot_eV": exp_contrast,
            "model_minus_exp_E_gap_dot_eV": float(e_gap_dot - exp_dot),
            "model_minus_exp_E_gap_neck_eV": float(e_gap_neck - exp_neck),
            "model_minus_exp_Delta_E_contrast_eV": float(contrast - exp_contrast),
            "neck_wider_gap_than_dot": bool(contrast > 0.0),
        },
        "ldos_curves": {
            "e_grid_eV": [round(float(x), 6) for x in e_grid],
            "dot_center_ldos_per_atom": [float(x) for x in ldos_res["dot_center"].ldos_per_atom],
            "dot_center_jackknife_se": [float(x) for x in ldos_res["dot_center"].ldos_jackknife_se],
            "neck_ldos_per_atom": [float(x) for x in ldos_res["neck"].ldos_per_atom],
            "neck_jackknife_se": [float(x) for x in ldos_res["neck"].ldos_jackknife_se],
            "full_ldos_per_atom": [float(x) for x in ldos_res["full"].ldos_per_atom],
            "full_jackknife_se": [float(x) for x in ldos_res["full"].ldos_jackknife_se],
        },
    }
    return holdout_payload, kavrik_g3_op, False


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="kane3d v1.0.0 Core Solvers Benchmark & Kavrik 2022 Holdout")
    parser.add_argument(
        "--mode",
        choices=("cpu-verify", "colab-l4"),
        required=True,
        help="Execution mode: local CPU verification or live Colab L4 GPU run.",
    )
    parser.add_argument(
        "--out-dir",
        default="benchmarks/results/core_solvers",
        help="Output directory for JSON artifacts (default: benchmarks/results/core_solvers).",
    )
    parser.add_argument(
        "--preregistration",
        default="tests/fixtures/kavrik_2022_preregistration.yaml",
        help="Path to locked preregistration YAML.",
    )
    parser.add_argument(
        "--lock-json",
        default="benchmarks/results/core_solvers/preregistration_lock.json",
        help="Path to preregistration SHA-256 lock JSON.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of interleaved cold/warm pairs (>=5 -> >=10 alternating runs).",
    )
    parser.add_argument(
        "--paired-nk",
        type=int,
        default=1,
        help="Number of k-points per repeated trial in the 10-run paired loop (default: 1; multi-Nk sweep runs [1,2,4,6]).",
    )
    parser.add_argument(
        "--git-head",
        default=None,
        help="Explicit git commit SHA recorded in outputs (used when running inside an uploaded Colab archive without .git).",
    )
    parser.add_argument(
        "--reuse-locked-holdout",
        default=None,
        help="Optional path to an already-evaluated single-shot kavrik_2022_holdout.json (preserves single-shot blind discipline while re-running G3 telemetry).",
    )
    args = parser.parse_args(argv)

    if int(args.repeats) < 5:
        raise ValueError(f"--repeats must be >= 5 for G3 compliance, got {args.repeats}.")

    resolved_git_head = _git_head_sha(args.git_head)

    prereg_path = (REPO_ROOT / args.preregistration).resolve() if not Path(args.preregistration).is_absolute() else Path(args.preregistration)
    lock_path = (REPO_ROOT / args.lock_json).resolve() if not Path(args.lock_json).is_absolute() else Path(args.lock_json)
    out_dir = (REPO_ROOT / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prereg, lock_data, prereg_sha256 = load_and_verify_preregistration(prereg_path, lock_path)
    is_colab_gpu = args.mode == "colab-l4"
    cp, env_info = _probe_gpu_environment(require_gpu=is_colab_gpu)

    t4_cfg = prereg["paired_benchmark_target4"]
    cell_cfg = t4_cfg["certified_superlattice_cell"]
    mat_cfg = prereg["material_card"]

    card, mask4, spec4, cert4 = _build_certified_pbse_cell(
        n=tuple(int(x) for x in cell_cfg["n"]),
        core_diameter_nm=float(cell_cfg["core_diameter_nm"]),
        neck_diameter_nm=float(cell_cfg["neck_diameter_nm"]),
        dot_shape=str(cell_cfg["dot_shape"]),
        neck_mode=str(cell_cfg["neck_mode"]),
        vacuum_z_nm=float(cell_cfg["vacuum_z_nm"]),
        expected_card_sha256=str(mat_cfg["card_sha256"]),
    )
    tbl4 = build_canonical_hopping_table_from_mask(mask4, card)[0]

    window_eV = (float(cell_cfg["energy_window_eV"][0]), float(cell_cfg["energy_window_eV"][1]))
    sigma_eV = float(cell_cfg["shift_sigma_eV"])
    k_points_all = [tuple(float(c) for c in kp) for kp in cell_cfg["k_points_frac"]]
    k_paired = k_points_all[: max(1, min(int(args.paired_nk), len(k_points_all)))]

    # Reference P1 solve across all 6 k-points to obtain exact certified root counts
    sys_ref = ContactBlockSystem.from_table_and_certificate(tbl4, cert4, mask=mask4, n_occ=spec4.n_occ)
    p1_all_ref = solve_contact_slicing(sys_ref, k_points_all, window_eV, sigma_eV=sigma_eV, warm_start_across_k=True)
    if not p1_all_ref.all_counts_match:
        raise RuntimeError("Path P1 certified root-count equality failed on Target 4 PbSe cell.")
    expected_counts_all = [int(kr.eigenvalues_eV.size) for kr in p1_all_ref.k_results]
    expected_counts_paired = expected_counts_all[: len(k_paired)]

    operations: List[Dict[str, Any]] = []

    # ---- Operation 1: Path P1 (ContactBlockSystem + solve_contact_slicing, CPU) ----
    p1_state: Dict[str, Any] = {"sys": None}

    def _p1_cold_reset() -> None:
        p1_state["sys"] = None
        gc.collect()

    def _p1_run_once(phase: str, trial_idx: int) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ts0 = time.perf_counter()
        if phase == "cold" or p1_state["sys"] is None:
            p1_state["sys"] = ContactBlockSystem.from_table_and_certificate(
                tbl4, cert4, mask=mask4, n_occ=spec4.n_occ
            )
            _ = p1_state["sys"].get_symbolic()
        sys_cur: ContactBlockSystem = p1_state["sys"]
        setup_ms = (time.perf_counter() - ts0) * 1000.0

        res = solve_contact_slicing(
            sys_cur,
            k_paired,
            window_eV,
            sigma_eV=sigma_eV,
            warm_start_across_k=False,
            seed=1789 + trial_idx,
        )
        tr0 = time.perf_counter()
        max_res = float(res.max_residual_eV)
        for kr_chk in res.k_results:
            if kr_chk.eigenvectors.shape[1] > 0:
                hv_chk = sys_cur.apply_H_contact(kr_chk.k_frac, kr_chk.eigenvectors)
                r_vec = np.linalg.norm(
                    hv_chk - kr_chk.eigenvectors * kr_chk.eigenvalues_eV[np.newaxis, :],
                    axis=0,
                )
                max_res = max(max_res, float(np.max(r_vec)))
        resid_ms = (time.perf_counter() - tr0) * 1000.0
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "wall_ms": wall_ms,
            "gpu_kernel_ms": 0.0,
            "host_device_transfer_ms": 0.0,
            "peak_ram_mb": max(float(res.peak_rss_mib), _process_peak_ram_mb()),
            "peak_vram_mb": 0.0,
            "cpu_fallback": False,
            "phase_breakdown_ms": {
                "setup_ms": setup_ms,
                "factorization_or_filter_build_ms": float(res.setup_wall_s * 1000.0),
                "k_sweep_ms": float(res.solve_wall_s * 1000.0),
                "interior_reconstruction_ms": 0.0,
                "residual_check_ms": resid_ms,
            },
            "extra": {
                "all_counts_match": bool(res.all_counts_match),
                "max_residual_eV": max_res,
                "max_orthogonality_defect": float(res.max_orthogonality_defect),
                "contact_dim_B": int(sys_cur.contact_dim),
                "interior_dim_I": int(sys_cur.interior_dim),
            },
        }

    op_p1 = _run_interleaved_cold_warm(
        name="path_p1_contact_slicing_cpu_n4",
        pairs=int(args.repeats),
        precision="c128",
        active_physical_orbitals=int(cert4.active_spin_orbitals),
        cpu_baseline=True,
        cold_reset_fn=_p1_cold_reset,
        run_once_fn=_p1_run_once,
    )
    operations.append(op_p1)

    # ---- Operation 2: Sparse Shift-Invert ARPACK (CPU) ----
    def _arpack_cold_reset() -> None:
        gc.collect()

    def _arpack_run_once(phase: str, trial_idx: int) -> Dict[str, Any]:
        del phase, trial_idx
        arp = _run_arpack_shift_invert_window(
            tbl4, k_paired, window_eV, sigma_eV, expected_counts_paired
        )
        return {
            "wall_ms": float(arp["wall_ms"]),
            "gpu_kernel_ms": 0.0,
            "host_device_transfer_ms": 0.0,
            "peak_ram_mb": _process_peak_ram_mb(),
            "peak_vram_mb": 0.0,
            "cpu_fallback": False,
            "phase_breakdown_ms": arp["phase_breakdown_ms"],
            "extra": {
                "max_residual_eV": float(arp["max_residual_eV"]),
                "max_h_nnz": int(arp["max_h_nnz"]),
                "max_lu_nnz": int(arp["max_lu_nnz"]),
                "lu_fill_in_ratio": float(arp["lu_fill_in_ratio"]),
            },
        }

    op_arpack = _run_interleaved_cold_warm(
        name="sparse_shift_invert_arpack_cpu_n4",
        pairs=int(args.repeats),
        precision="c128",
        active_physical_orbitals=int(cert4.active_spin_orbitals),
        cpu_baseline=True,
        cold_reset_fn=_arpack_cold_reset,
        run_once_fn=_arpack_run_once,
    )
    operations.append(op_arpack)

    # ---- Operation 3: Matrix-Free ChebFD + OF-RR (CPU baseline) ----
    cheb_cpu_state: Dict[str, Any] = {"stencil": None}
    last_cheb_cpu_gamma_evals: Optional[np.ndarray] = None

    def _cheb_cpu_cold_reset() -> None:
        cheb_cpu_state["stencil"] = None
        gc.collect()

    def _cheb_cpu_run_once(phase: str, trial_idx: int) -> Dict[str, Any]:
        nonlocal last_cheb_cpu_gamma_evals
        t0 = time.perf_counter()
        ts0 = time.perf_counter()
        if phase == "cold" or cheb_cpu_state["stencil"] is None:
            cheb_cpu_state["stencil"] = MatrixFreeRocksaltStencil.from_2bit_masks(
                repeat=mask4.repeat,
                anion_codes=mask4.anion_codes,
                cation_codes=mask4.cation_codes,
                params=card.to_gpu_stencil_params(),
                a_ref_A=mask4.a_ref_A,
                k_frac=(0.0, 0.0, 0.0),
                include_nnn=False,
            )
        st_cpu: MatrixFreeRocksaltStencil = cheb_cpu_state["stencil"]
        setup_ms = (time.perf_counter() - ts0) * 1000.0

        ksweep_ms = 0.0
        max_res = 0.0
        for kp_i, kp in enumerate(k_paired):
            tk0 = time.perf_counter()
            r_c = solve_chebfd(
                st_cpu,
                window_eV,
                subspace_dim=16,
                max_outer_iters=8,
                tol=1e-5,
                bounds=None,
                k_frac=kp,
                polish_c128=False,
                allow_c128_filter_upgrade=False,
                backend="cpu",
                filter_dtype="c64",
                ritz_dtype="c128",
                rayleigh_ritz_mode="ofrr",
                seed=1729 + trial_idx,
            )
            ksweep_ms += (time.perf_counter() - tk0) * 1000.0
            if r_c.filter_dtype != "c64" or r_c.ritz_dtype != "c128" or r_c.rayleigh_ritz_mode != "ofrr":
                raise RuntimeError(
                    f"Unexpected CPU ChebFD precision/mode executed: filter={r_c.filter_dtype} ritz={r_c.ritz_dtype} rr={r_c.rayleigh_ritz_mode}"
                )
            max_res = max(max_res, float(r_c.max_residual_eV))
            if kp_i == 0:
                last_cheb_cpu_gamma_evals = r_c.energies.copy()

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "wall_ms": wall_ms,
            "gpu_kernel_ms": 0.0,
            "host_device_transfer_ms": 0.0,
            "peak_ram_mb": _process_peak_ram_mb(),
            "peak_vram_mb": 0.0,
            "cpu_fallback": False,
            "phase_breakdown_ms": {
                "setup_ms": setup_ms,
                "factorization_or_filter_build_ms": 0.0,
                "k_sweep_ms": ksweep_ms,
                "interior_reconstruction_ms": 0.0,
                "residual_check_ms": 0.0,
            },
            "extra": {"max_residual_eV": max_res, "rayleigh_ritz_mode": "ofrr"},
        }

    op_cheb_cpu = _run_interleaved_cold_warm(
        name="matrix_free_chebfd_ofrr_cpu_n4",
        pairs=int(args.repeats),
        precision="c64_filter_c128_rr",
        active_physical_orbitals=int(cert4.active_spin_orbitals),
        cpu_baseline=True,
        cold_reset_fn=_cheb_cpu_cold_reset,
        run_once_fn=_cheb_cpu_run_once,
    )
    operations.append(op_cheb_cpu)

    # Verify CPU P1 vs ChebFD band-edge parity at Gamma
    p1_gamma_evals = p1_all_ref.k_results[0].eigenvalues_eV
    assert last_cheb_cpu_gamma_evals is not None
    if last_cheb_cpu_gamma_evals.size != p1_gamma_evals.size:
        raise RuntimeError(
            f"CPU ChebFD Gamma root count {last_cheb_cpu_gamma_evals.size} != P1 certified count {p1_gamma_evals.size}"
        )
    cpu_p1_vs_chebfd_max_meV = float(np.max(np.abs(p1_gamma_evals - last_cheb_cpu_gamma_evals)) * 1e3)
    if cpu_p1_vs_chebfd_max_meV > 1.0:
        raise RuntimeError(f"CPU P1 vs ChebFD parity exceeded 1 meV: {cpu_p1_vs_chebfd_max_meV:.6f} meV")

    # ---- GPU Operations (when --mode colab-l4) ----
    cpu_vs_gpu_chebfd_max_meV: Optional[float] = None
    last_cheb_gpu_gamma_evals: Optional[np.ndarray] = None
    kavrik_holdout_payload: Optional[Dict[str, Any]] = None
    reused_locked_holdout = False

    if is_colab_gpu:
        assert cp is not None
        cheb_gpu_state: Dict[str, Any] = {"stencil": None}

        def _cheb_gpu_cold_reset() -> None:
            st = cheb_gpu_state.get("stencil")
            if st is not None and hasattr(st, "free_gpu"):
                st.free_gpu()
            cheb_gpu_state["stencil"] = None
            try:
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass
            gc.collect()

        def _cheb_gpu_run_once(phase: str, trial_idx: int) -> Dict[str, Any]:
            nonlocal last_cheb_gpu_gamma_evals
            _gpu_sync(cp)
            t0 = time.perf_counter()
            ts0 = time.perf_counter()
            if phase == "cold" or cheb_gpu_state["stencil"] is None:
                st_new = MatrixFreeRocksaltStencil.from_2bit_masks(
                    repeat=mask4.repeat,
                    anion_codes=mask4.anion_codes,
                    cation_codes=mask4.cation_codes,
                    params=card.to_gpu_stencil_params(),
                    a_ref_A=mask4.a_ref_A,
                    k_frac=(0.0, 0.0, 0.0),
                    include_nnn=False,
                )
                cheb_gpu_state["stencil"] = st_new
            st_gpu: MatrixFreeRocksaltStencil = cheb_gpu_state["stencil"]
            _gpu_sync(cp)
            setup_ms = (time.perf_counter() - ts0) * 1000.0

            k_ms_total = 0.0
            t_ms_total = 0.0
            peak_v_mb = float(_gpu_vram_used_gb(cp) * 1024.0)
            peak_r_mb = _process_peak_ram_mb()
            max_res = 0.0
            fb_any = False

            for kp_i, kp in enumerate(k_paired):
                r_g = solve_chebfd(
                    st_gpu,
                    window_eV,
                    subspace_dim=16,
                    max_outer_iters=8,
                    tol=1e-5,
                    bounds=None,
                    k_frac=kp,
                    polish_c128=False,
                    allow_c128_filter_upgrade=False,
                    backend="gpu",
                    filter_dtype="c64",
                    ritz_dtype="c128",
                    rayleigh_ritz_mode="ofrr",
                    seed=1729 + trial_idx,
                )
                if r_g.filter_dtype != "c64" or r_g.ritz_dtype != "c128" or r_g.rayleigh_ritz_mode != "ofrr":
                    raise RuntimeError(
                        f"Unexpected GPU ChebFD precision/mode executed: filter={r_g.filter_dtype} ritz={r_g.ritz_dtype} rr={r_g.rayleigh_ritz_mode}"
                    )
                k_ms_total += float(r_g.gpu_kernel_ms)
                t_ms_total += float(r_g.host_device_transfer_ms)
                peak_v_mb = max(peak_v_mb, float(r_g.peak_vram_mb))
                peak_r_mb = max(peak_r_mb, float(r_g.peak_ram_mb))
                max_res = max(max_res, float(r_g.max_residual_eV))
                fb_any = fb_any or bool(r_g.cpu_fallback)
                if kp_i == 0:
                    last_cheb_gpu_gamma_evals = r_g.energies.copy()

            _gpu_sync(cp)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "wall_ms": wall_ms,
                "gpu_kernel_ms": k_ms_total,
                "host_device_transfer_ms": t_ms_total,
                "peak_ram_mb": peak_r_mb,
                "peak_vram_mb": peak_v_mb,
                "cpu_fallback": fb_any,
                "phase_breakdown_ms": {
                    "setup_ms": setup_ms,
                    "factorization_or_filter_build_ms": 0.0,
                    "k_sweep_ms": k_ms_total,
                    "interior_reconstruction_ms": 0.0,
                    "host_device_transfer_ms": t_ms_total,
                    "residual_check_ms": 0.0,
                },
                "extra": {"max_residual_eV": max_res, "rayleigh_ritz_mode": "ofrr"},
            }

        op_cheb_gpu = _run_interleaved_cold_warm(
            name="matrix_free_chebfd_ofrr_gpu_n4",
            pairs=int(args.repeats),
            precision="c64_filter_c128_rr",
            active_physical_orbitals=int(cert4.active_spin_orbitals),
            cpu_baseline=False,
            cold_reset_fn=_cheb_gpu_cold_reset,
            run_once_fn=_cheb_gpu_run_once,
        )
        operations.append(op_cheb_gpu)

        assert last_cheb_gpu_gamma_evals is not None
        if last_cheb_gpu_gamma_evals.size != last_cheb_cpu_gamma_evals.size:
            raise RuntimeError(
                f"GPU ChebFD Gamma root count {last_cheb_gpu_gamma_evals.size} != CPU count {last_cheb_cpu_gamma_evals.size}"
            )
        cpu_vs_gpu_chebfd_max_meV = float(
            np.max(np.abs(last_cheb_cpu_gamma_evals - last_cheb_gpu_gamma_evals)) * 1e3
        )
        if cpu_vs_gpu_chebfd_max_meV > 1.0:
            raise RuntimeError(
                f"CPU vs GPU ChebFD band-edge parity exceeded 1.0 meV: {cpu_vs_gpu_chebfd_max_meV:.6f} meV"
            )

        reuse_path: Optional[Path] = None
        if args.reuse_locked_holdout:
            reuse_path = (
                (REPO_ROOT / args.reuse_locked_holdout).resolve()
                if not Path(args.reuse_locked_holdout).is_absolute()
                else Path(args.reuse_locked_holdout)
            )

        # Single-shot Kavrik 2022 holdout + n=10 G3 telemetry operation
        kavrik_holdout_payload, kavrik_g3_op, reused_locked_holdout = run_kavrik_2022_single_shot_holdout(
            prereg=prereg,
            prereg_sha256=prereg_sha256,
            backend="gpu",
            cp=cp,
            pairs_for_g3=int(args.repeats),
            git_head=resolved_git_head,
            reuse_locked_holdout_path=reuse_path,
        )
        operations.append(kavrik_g3_op)

    # ---- Operation: Path P2 KPM Pos-KB2 LDOS on n=4 control cell ----
    p2_backend = "gpu" if is_colab_gpu else "cpu"
    active_full4 = np.asarray(mask4.region_mask("active"), dtype=bool).reshape(-1)
    st_p2_state: Dict[str, Any] = {"stencil": None}

    def _p2_cold_reset() -> None:
        st = st_p2_state.get("stencil")
        if st is not None and hasattr(st, "free_gpu"):
            st.free_gpu()
        st_p2_state["stencil"] = None
        if cp is not None:
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
        gc.collect()

    def _p2_run_once(phase: str, trial_idx: int) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if phase == "cold" or st_p2_state["stencil"] is None:
            st_new = MatrixFreeRocksaltStencil.from_2bit_masks(
                repeat=mask4.repeat,
                anion_codes=mask4.anion_codes,
                cation_codes=mask4.cation_codes,
                params=card.to_gpu_stencil_params(),
                a_ref_A=mask4.a_ref_A,
                k_frac=(0.0, 0.0, 0.0),
                include_nnn=False,
            )
            st_p2_state["stencil"] = st_new
        r_p2 = compute_region_projected_ldos(
            st_p2_state["stencil"],
            {"full": active_full4},
            n_moments=1024,
            n_probes=8,
            probe_type="rademacher",
            kernel="pos_kb2",
            kernel_beta=6.0,
            e_grid=np.linspace(-1.5, 1.8, 661, dtype=np.float64),
            bounds_method="lanczos",
            backend=p2_backend,
            dtype="c64",
            seed=2026 + trial_idx,
        )["full"]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "wall_ms": wall_ms,
            "gpu_kernel_ms": float(r_p2.gpu_kernel_ms),
            "host_device_transfer_ms": float(r_p2.host_device_transfer_ms),
            "peak_ram_mb": float(r_p2.peak_ram_mb),
            "peak_vram_mb": float(r_p2.peak_vram_mb),
            "cpu_fallback": bool(r_p2.cpu_fallback),
        }

    op_p2_n4 = _run_interleaved_cold_warm(
        name=f"path_p2_kpm_pos_kb2_ldos_{p2_backend}_n4",
        pairs=int(args.repeats),
        precision="c64",
        active_physical_orbitals=int(cert4.active_spin_orbitals),
        cpu_baseline=(not is_colab_gpu),
        cold_reset_fn=_p2_cold_reset,
        run_once_fn=_p2_run_once,
    )
    operations.append(op_p2_n4)

    # ---- Operation: Oversized n=320 dense memory guard ----
    operations.append(
        _build_n320_mem_guard_operation(
            pairs=int(args.repeats),
            total_vram_mb=float(env_info.get("total_vram_mb", 0.0)),
        )
    )

    # ---- Multi-N_k break-even sweep & Small-cell P1-vs-P2 LDOS cross-check ----
    nk_sweep_report = _run_nk_breakeven_sweep(
        tbl=tbl4,
        cert=cert4,
        mask=mask4,
        spec=spec4,
        card=card,
        k_points_all=k_points_all,
        nk_values=[int(x) for x in cell_cfg["nk_sweep_points"]],
        window_eV=window_eV,
        sigma_eV=sigma_eV,
        expected_counts_all=expected_counts_all,
        include_gpu_chebfd=is_colab_gpu,
        cp=cp,
    )

    p1_vs_p2_report = run_p1_vs_p2_small_cell_ldos_crosscheck(
        mask=mask4,
        card=card,
        spec=spec4,
        cert=cert4,
        tbl=tbl4,
        include_gpu=is_colab_gpu,
        cp=cp,
    )

    g3_payload = {
        "schema_version": "v2.4-wo3-g3-telemetry",
        "mode": args.mode,
        "git_head": resolved_git_head,
        "preregistration_sha256": prereg_sha256,
        "environment": env_info,
        "operations": operations,
    }

    erratum_path = REPO_ROOT / "benchmarks" / "results" / "core_solvers" / "preregistration_erratum.json"
    erratum_data = (
        json.loads(erratum_path.read_text(encoding="utf-8"))
        if erratum_path.is_file()
        else None
    )

    bench_summary = {
        "schema_version": "v2.4-wo3-verified-benchmark",
        "mode": args.mode,
        "git_head": resolved_git_head,
        "preregistration_sha256": prereg_sha256,
        "preregistration_lock": lock_data,
        "preregistration_erratum": erratum_data,
        "environment": env_info,
        "target4_superlattice_cell": {
            "realized_crystal_spec": spec4.to_dict(),
            "mask_sha256": cert4.mask_sha256,
            "active_atoms": int(cert4.active_atoms),
            "active_physical_orbitals": int(cert4.active_spin_orbitals),
            "contact_dim_B": len(cert4.contact_orbital_indices_B),
            "interior_dim_I": len(cert4.interior_orbital_indices_I),
            "periodic_winding_ranks": list(cert4.periodic_winding_ranks),
            "window_eV": list(window_eV),
            "sigma_eV": sigma_eV,
            "paired_loop_k_points": [list(kp) for kp in k_paired],
        },
        "band_edge_parity": {
            "cpu_p1_vs_cpu_chebfd_gamma_max_meV": cpu_p1_vs_chebfd_max_meV,
            "cpu_chebfd_vs_gpu_chebfd_gamma_max_meV": cpu_vs_gpu_chebfd_max_meV,
            "p1_gamma_eigenvalues_eV": [float(x) for x in p1_gamma_evals],
            "cpu_chebfd_gamma_eigenvalues_eV": [float(x) for x in last_cheb_cpu_gamma_evals],
            "gpu_chebfd_gamma_eigenvalues_eV": (
                [float(x) for x in last_cheb_gpu_gamma_evals]
                if last_cheb_gpu_gamma_evals is not None
                else None
            ),
            "rayleigh_ritz_mode": "ofrr",
            "pass_1meV_gate": bool(
                cpu_p1_vs_chebfd_max_meV <= 1.0
                and (cpu_vs_gpu_chebfd_max_meV is None or cpu_vs_gpu_chebfd_max_meV <= 1.0)
            ),
        },
        "p1_vs_p2_small_cell_ldos_crosscheck": p1_vs_p2_report,
        "nk_breakeven_sweep": nk_sweep_report,
        "operations": operations,
    }

    if is_colab_gpu:
        assert kavrik_holdout_payload is not None
        holdout_out_path = out_dir / "kavrik_2022_holdout.json"
        if reused_locked_holdout and args.reuse_locked_holdout:
            src_holdout = (
                (REPO_ROOT / args.reuse_locked_holdout).resolve()
                if not Path(args.reuse_locked_holdout).is_absolute()
                else Path(args.reuse_locked_holdout)
            )
            _, raw_bytes, kavrik_sha = validate_reused_locked_holdout(
                src_holdout,
                prereg_sha256=prereg_sha256,
                expected_mask_sha256=str(
                    prereg["kavrik_2022_holdout"]["expected_graph_certificate"]["mask_sha256"]
                ),
                erratum_path=erratum_path,
            )
            if holdout_out_path.resolve() != src_holdout.resolve():
                holdout_out_path.write_bytes(raw_bytes)
        else:
            kavrik_sha = _atomic_write_json(holdout_out_path, kavrik_holdout_payload)
        bench_summary["kavrik_2022_holdout_summary"] = {
            "artifact_path": "benchmarks/results/core_solvers/kavrik_2022_holdout.json",
            "artifact_sha256": kavrik_sha,
            "single_shot_locked_artifact_preserved": bool(reused_locked_holdout),
            "canonical_comparator_doi": "10.1038/s41467-022-33955-w",
            "extracted_onsets_and_gaps": kavrik_holdout_payload["extracted_onsets_and_gaps"],
            "experimental_comparison_kavrik_2022": kavrik_holdout_payload[
                "experimental_comparison_kavrik_2022"
            ],
        }
        _atomic_write_json(out_dir / "g3_telemetry.json", g3_payload)
        _atomic_write_json(out_dir / "bench_core_solvers_colab_l4.json", bench_summary)
    else:
        _atomic_write_json(out_dir / "g3_telemetry_cpu.json", g3_payload)
        _atomic_write_json(out_dir / "bench_core_solvers_cpu_verify.json", bench_summary)

    print(
        json.dumps(
            {
                "mode": args.mode,
                "status": "OK",
                "operations_count": len(operations),
                "cpu_p1_vs_chebfd_max_meV": cpu_p1_vs_chebfd_max_meV,
                "cpu_vs_gpu_chebfd_max_meV": cpu_vs_gpu_chebfd_max_meV,
                "out_dir": str(out_dir),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
