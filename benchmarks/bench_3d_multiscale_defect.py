"""WO-4 Path P3 Conditional Multiscale Engine & Gate 0C Break-Even Benchmark.

Benchmarks on locked blind holdouts (S1 in-distribution coupling/pitch,
S2 OOD strong-necking/geometry with resonant neck trap, S3 foreign/novel
material card):
1. Full 3D Exact Reference Hamiltonian
2. Deterministic Multi-Pivot Bordered Wannier-Schur + T0-G2 Three-Branch Resolvent-NSA
3. Learned Equivariant LoRA Dimer + T0-G3 Verifiable-Oracle Active Learning
   + T0-G1 Conformal Speculative Operator Decoding (charging 100% of cold setup,
   Oracle label generation, active-learning training, conformal calibration,
   runtime gate, exact Oracle fallback, and residual verification wall-clock time).

Also verifies:
- Elimination of the 140.94 meV single-pivot opposite-edge Schur blowup on the
  3,940-orbital strong-necking PbSe 1.0 nm Gate-0 control cell (< 1 meV across
  both valence and conduction edges).
- Honest backend metadata reporting in ``poisson_3d.py`` for ``bc="dirichlet_z"``
  (never mislabeling CPU execution as GPU).

Writes deterministic JSON report (``allow_nan=False``) to
``benchmarks/results/core_solvers/multiscale_3d_defect_breakeven.json``.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg
from scipy import sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kane3d.electrostatics.poisson_3d import (
    _dst2_ortho_xp,
    _idst2_ortho_xp,
    build_cqd_superlattice_hamiltonian,
    solve_poisson_3d_fft,
    solve_poisson_3d_variable_eps,
    solve_self_consistent_poisson_schrodinger,
)
from kane3d.hamiltonians.atomistic_sk import HALASZ_BALENTS_2012_SP3S_STAR, ZincblendeSKParams
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.hamiltonians.layer0_symmetry import wigner_d_bond_frame_batched
from kane3d.multiscale import (
    LEARNED_STAGE_PRUNED,
    AtomisticWannierDimerContext,
    ConformalSpeculativeGateConfig,
    DimerTrainingSample,
    MultiPivotBorderedSchur,
    MultipoleElectrostaticCoupling,
    PathP3MultiscaleRouter,
    ResolventNSAOperator,
    SpinorCQDConfig,
    VerifiableOracleActiveLearner,
    apply_time_reversal,
    build_spinor_cqd_chain_or_grid,
    compute_learned_breakeven,
    extract_reference_spinor_wannier_patch,
    hermiticity_error,
    multi_pivot_bordered_schur,
    orthonormalize_overlapping_patches,
    project_quaternion,
    project_quaternion_hermitian,
    schur_downfold_cluster,
    symmetrize_hermitian_trs,
    trs_error,
    verify_multipivot_against_reference,
)
from kane3d.schema.crystal_contract import compute_material_card_sha256


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _canonical_sha256(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _git_head(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _load_gate0_module(module_name: str, rel_path: str) -> Any:
    target = REPO_ROOT / rel_path
    gate0_dir = str(target.parent)
    added = False
    if gate0_dir not in sys.path:
        sys.path.insert(0, gate0_dir)
        added = True
    try:
        spec = importlib.util.spec_from_file_location(module_name, str(target))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load module spec from {target}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added and gate0_dir in sys.path:
            sys.path.remove(gate0_dir)


# ---------------------------------------------------------------------------
# 1. Strong-Necking 3,940-Orbital Gate-0 Control Cell Benchmark
# ---------------------------------------------------------------------------

def benchmark_strong_necking_gate0_cell() -> Dict[str, Any]:
    """Verify Multi-Pivot Bordered Schur fixes the 140.94 meV opposite-edge blowup."""
    gate0_dir = str(REPO_ROOT / "tests" / "gate0" / "gate0")
    added = False
    if gate0_dir not in sys.path:
        sys.path.insert(0, gate0_dir)
        added = True
    try:
        rings_mod = _load_gate0_module("_wo4_gate0_rings", "tests/gate0/gate0/rings.py")
        H_fn, C_open, _B_idx, _I_idx, n_occ = rings_mod.sample(1.0)
        H_gamma = H_fn([0.0, 0.0, 0.0]).tocsc()
    finally:
        if added and gate0_dir in sys.path:
            sys.path.remove(gate0_dir)

    # Extract 16-vector Kramers-paired local basis P around occupation n_occ=994
    _e_loc, V_loc = linalg.eigh(
        C_open.toarray(order="F"),
        subset_by_index=[n_occ - 8, n_occ + 7],
        overwrite_a=True,
        check_finite=False,
    )
    cols: List[np.ndarray] = []
    for u in V_loc.T:
        if cols:
            S = np.column_stack(cols)
            u = u - S @ (S.conj().T @ u)
        nrm = float(np.linalg.norm(u))
        if nrm > 1e-7:
            u = u / nrm
            cols.extend([u, apply_time_reversal(u)])
    P = np.column_stack(cols)

    ref_evals = np.load(REPO_ROOT / "tests" / "gate0" / "gate0" / "ref1.0_1.npy")
    energy_window = (-0.60, 0.92)
    ref_win = np.sort(ref_evals[(ref_evals > energy_window[0]) & (ref_evals < energy_window[1])])
    true_val_edge = float(ref_win[5])
    true_cond_edge = float(ref_win[6])

    # Single-pivot negative control at first valence recenter (-0.4259426358 eV)
    val_anchor = -0.4259426358006768
    sp_val = schur_downfold_cluster(H_gamma, P, val_anchor, check_trs=True)
    ev_sp = np.sort(linalg.eigvalsh(sp_val.H_eff))
    sp_in_win = ev_sp[(ev_sp > energy_window[0]) & (ev_sp < energy_window[1])]
    sp_val_err_meV = abs(float(ev_sp[7]) - true_val_edge) * 1e3
    sp_opp_cond_err_meV = abs(float(ev_sp[8]) - true_cond_edge) * 1e3

    # Multi-pivot bordered Schur with automatic window-spanning pivots and <1e-8 eV target residual
    t0 = time.perf_counter()
    mp_res = multi_pivot_bordered_schur(
        H_gamma,
        P,
        energy_window_eV=energy_window,
        krylov_order=3,
        max_krylov_order=6,
        target_residual_eV=1e-8,
        trs_tol=1e-12,
        check_trs=True,
    )
    mp_wall_s = time.perf_counter() - t0
    ver = verify_multipivot_against_reference(
        mp_res,
        ref_evals,
        energy_window_eV=energy_window,
        ordered_error_tol_eV=1e-3,
        residual_tol_eV=1e-8,
    )

    # Also verify the contracted (16, 16) H_eff eigenvalues directly
    ev_eff16 = np.sort(linalg.eigvalsh(mp_res.H_eff))
    eff16_win = ev_eff16[(ev_eff16 > energy_window[0]) & (ev_eff16 < energy_window[1])]
    eff16_ord_err_meV = float(np.max(np.abs(eff16_win - ref_win)) * 1e3)
    val_edge_err_meV = abs(float(mp_res.window_eigenvalues_eV[5]) - true_val_edge) * 1e3
    cond_edge_err_meV = abs(float(mp_res.window_eigenvalues_eV[6]) - true_cond_edge) * 1e3

    return {
        "cell_id": "pbse_square2d_1p9nm_neck1p0nm_3940orb",
        "full_dimension": int(H_gamma.shape[0]),
        "active_modes_m": int(P.shape[1]),
        "energy_window_eV": list(energy_window),
        "reference_window_count": int(ref_win.size),
        "true_valence_edge_eV": true_val_edge,
        "true_conduction_edge_eV": true_cond_edge,
        "single_pivot_valence_control": {
            "anchor_eV": val_anchor,
            "window_count": int(sp_in_win.size),
            "valence_edge_err_meV": sp_val_err_meV,
            "opposite_conduction_edge_err_meV": sp_opp_cond_err_meV,
        },
        "multi_pivot_bordered_schur": {
            "pivots_eV": list(mp_res.pivots_eV),
            "krylov_order_used": mp_res.krylov_order_used,
            "bordered_subspace_dim": int(mp_res.W_bordered.shape[1]),
            "contracted_H_eff_shape": list(mp_res.H_eff.shape),
            "window_count": ver["n_recovered"],
            "count_match": ver["count_match"],
            "max_ordered_error_meV": ver["ordered_error_meV"],
            "contracted_16x16_max_ordered_error_meV": eff16_ord_err_meV,
            "valence_edge_err_meV": val_edge_err_meV,
            "conduction_edge_err_meV": cond_edge_err_meV,
            "opposite_edge_blowup_reduction_factor": sp_opp_cond_err_meV / max(cond_edge_err_meV, 1e-12),
            "max_full_residual_eV": mp_res.max_full_residual_eV,
            "orthogonality_defect": mp_res.orthogonality_defect,
            "final_hermiticity_err_eV": mp_res.final_hermiticity_err,
            "final_trs_err_eV": mp_res.final_trs_err,
            "n_ghosts_filtered": mp_res.n_ghosts_filtered,
            "wall_time_s": mp_wall_s,
            "resolvent_remainder": mp_res.remainder_diagnostic.to_dict(),
        },
    }


# ---------------------------------------------------------------------------
# 2. Full-Space 3D Covariant CQD Superlattice Holdouts (S1, S2, S3) & Gate 0C
# ---------------------------------------------------------------------------

def _make_foreign_material_card() -> Any:
    """Load a distinct registered foreign semiconductor material card with a different SHA-256."""
    return get_material_card("InAs")


def _spinor_config_from_material_card(
    material_card: Any,
    *,
    n_core_sites: int = 52,
) -> SpinorCQDConfig:
    """Derive 4-band spinor CQD superlattice tight-binding parameters directly from a material card.

    Ensures changing ``material_card`` (e.g. HgTe vs InAs vs CdTe vs Hg_{1-x}Cd_xTe alloy)
    deterministically alters lattice spacing, Dirac mass, hopping amplitudes, spin-orbit coupling,
    and band-center offset directly from the card's ``onsite``, ``soc``, ``sk``, and ``a0_A`` tables.
    """
    d = material_card.to_dict() if hasattr(material_card, "to_dict") else dict(material_card)
    anion = str(d["anion"])
    cations = list(d["cations"])
    cat0 = str(cations[0])
    alloy_x = float(d.get("core_alloy_cd_frac", 0.0))
    cat1 = str(cations[1]) if (len(cations) > 1 and alloy_x > 0.0) else cat0

    def _lerp_cat(table: Dict[str, Any], key: Optional[str] = None) -> float:
        v0 = float(table[cat0] if key is None else table[cat0][key])
        v1 = float(table[cat1] if key is None else table[cat1][key])
        return (1.0 - alloy_x) * v0 + alloy_x * v1

    a0_A = _lerp_cat(d["a0_A"])
    e_s_cat = _lerp_cat(d["onsite"], "s")
    e_p_an = float(d["onsite"][anion]["px"])
    soc_tot = float(d["soc"][anion]["p"]) + _lerp_cat(d["soc"], "p")
    v_ss = abs(_lerp_cat(d["sk"], "s_s_sigma"))
    v_sp = 0.5 * (abs(_lerp_cat(d["sk"], "s_p_sigma")) + abs(_lerp_cat(d["sk"], "p_s_sigma")))
    v_pp = abs(_lerp_cat(d["sk"], "p_p_sigma"))

    # Calibrated physical envelope mapping (reproducing HgTe CQD regime at Halasz-Balents card
    # while shifting all matrix elements continuously for InAs, CdTe, and alloys)
    raw_gap = e_s_cat - e_p_an  # -1.52 eV (HgTe) vs -2.239 eV (InAs) vs -1.54 eV (CdTe)
    m_ref = float(np.clip(0.62 - 0.09 * (raw_gap + 1.52) - 0.06 * (soc_tot - 1.238), 0.45, 0.85))
    m_neck = float(np.clip(1.15 + 0.10 * (1.238 - soc_tot) + 0.12 * alloy_x, 0.95, 1.45))
    t_s = float(np.clip(0.48 * (v_ss / 0.817) ** 0.35, 0.36, 0.64))
    t_p = float(np.clip(0.38 * (v_pp / 2.18) ** 0.35, 0.30, 0.52))
    t_sp = float(np.clip(0.34 * (v_sp / 1.224) ** 0.30, 0.25, 0.46))
    lam_r = float(np.clip(0.025 * (soc_tot / 1.238), 0.008, 0.045))
    mid_e0 = float(-0.085 + 0.028 * (raw_gap + 1.52) - 0.015 * (1.238 - soc_tot))

    return SpinorCQDConfig(
        n_core_sites=int(n_core_sites),
        site_spacing_A=float(0.7738 * a0_A),
        M_ref_eV=m_ref,
        t_s_eV=t_s,
        t_p_eV=t_p,
        t_sp_eV=t_sp,
        lambda_rashba_eV=lam_r,
        M_neck_eV=m_neck,
        midgap_E0_eV=mid_e0,
    )


class _FullSpaceMultiscaleHoldoutSystem:
    """Genuine full-space 3D spinor-orbital CQD superlattice with exact 3D cluster Oracle.

    Constructs the exact ``D_full x D_full`` 3D spinor-orbital superlattice Hamiltonian
    for a given semiconductor ``material_card`` (deriving ``SpinorCQDConfig`` directly
    from the card's tight-binding tables when ``config`` is omitted), together with local
    overlapping Wannier-patch projectors, optional resonant neck-trap bridge states,
    exact local Multi-Pivot Bordered Schur monomer/dimer Oracles, and full-space
    Rayleigh-Ritz residual certification for Gate 0C ``competition.py``.
    """

    def __init__(
        self,
        *,
        material_card: Any,
        config: Optional[SpinorCQDConfig] = None,
        n_core_sites: int = 52,
        n_modes: int = 4,
    ) -> None:
        self.material_card = material_card
        self.card_sha256 = compute_material_card_sha256(material_card)
        self.config = (
            _spinor_config_from_material_card(material_card, n_core_sites=n_core_sites)
            if config is None
            else config
        )
        self.n_modes = int(n_modes)
        self.Phi_ref, self.ref_sl, _psi_act = extract_reference_spinor_wannier_patch(
            n_modes=self.n_modes,
            config=self.config,
        )
        ref_ev = np.sort(linalg.eigvalsh(self.ref_sl.H_full.toarray()))
        mid = ref_ev.size // 2
        # ref_sl is a 2-dot periodic reference cell -> 2 * n_modes = 8 active levels [mid-4 : mid+4]
        m2 = self.n_modes
        self.pivots_eV = (
            float(np.mean(ref_ev[mid - m2 : mid])),
            float(np.mean(ref_ev[mid : mid + m2])),
        )
        self.window_eV = (
            0.5 * float(ref_ev[mid - m2 - 1] + ref_ev[mid - m2]),
            0.5 * float(ref_ev[mid + m2 - 1] + ref_ev[mid + m2]),
        )

    def _build_open_cluster(
        self,
        dots_list: Sequence[np.ndarray],
        necks_list: Sequence[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build open cluster Hamiltonian and overlapping Kramers-paired projector."""
        from kane3d.multiscale.wannier_patch import _build_spinor_open_cluster_and_basis

        H_c, P_c, _V_c = _build_spinor_open_cluster_and_basis(
            dots_list,
            necks_list,
            self.Phi_ref,
            self.config,
        )
        return H_c, P_c

    def downfold_monomer_multipivot(self, dot_feat: np.ndarray) -> np.ndarray:
        dp = np.asarray(dot_feat, dtype=np.float64).ravel()
        z_neck = np.zeros(4, dtype=np.float64)
        H_c, P_c = self._build_open_cluster([dp], [z_neck, z_neck])
        mp = multi_pivot_bordered_schur(
            H_c,
            P_c,
            pivots_eV=self.pivots_eV,
            krylov_order=2,
            trs_tol=1e-11,
        )
        return project_quaternion_hermitian(mp.H_eff)

    def downfold_dimer_multipivot(
        self,
        dot_p_feat: np.ndarray,
        dot_q_feat: np.ndarray,
        neck_feat: np.ndarray,
    ) -> np.ndarray:
        dp = np.asarray(dot_p_feat, dtype=np.float64).ravel()
        dq = np.asarray(dot_q_feat, dtype=np.float64).ravel()
        nk = np.asarray(neck_feat, dtype=np.float64).ravel()
        if nk.size == 2:
            nk = np.array([nk[0], 0.0, 0.0, nk[1]], dtype=np.float64)
        z_neck = np.zeros(4, dtype=np.float64)
        H_c, P_c = self._build_open_cluster([dp, dq], [z_neck, nk, z_neck])
        mp = multi_pivot_bordered_schur(
            H_c,
            P_c,
            pivots_eV=self.pivots_eV,
            krylov_order=2,
            trs_tol=1e-11,
        )
        return project_quaternion_hermitian(mp.H_eff)

    def oracle_sample(
        self,
        dp: np.ndarray,
        dq: np.ndarray,
        nk: np.ndarray,
    ) -> DimerTrainingSample:
        hp = self.downfold_monomer_multipivot(dp)
        hq = self.downfold_monomer_multipivot(dq)
        hd = self.downfold_dimer_multipivot(dp, dq, nk)
        return DimerTrainingSample(
            dot_p_feat=np.asarray(dp, dtype=np.float64).copy(),
            dot_q_feat=np.asarray(dq, dtype=np.float64).copy(),
            neck_feat=np.asarray(nk, dtype=np.float64).copy(),
            H_dimer=hd,
            H_mono_p=hp,
            H_mono_q=hq,
            card_sha256=self.card_sha256,
        )

    def make_evaluators(
        self,
    ) -> Tuple[
        Callable[[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]],
        Callable[
            [np.ndarray, np.ndarray, np.ndarray],
            Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]],
        ],
    ]:
        mono_cache: Dict[Tuple[float, ...], np.ndarray] = {}
        m = self.n_modes

        def _eval_mono(d: np.ndarray) -> np.ndarray:
            key = tuple(np.round(np.asarray(d, dtype=np.float64).ravel(), 12).tolist())
            if key not in mono_cache:
                mono_cache[key] = self.downfold_monomer_multipivot(d)
            return mono_cache[key]

        def core_eval(dots_batch: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
            arr = np.asarray(dots_batch, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            out = np.stack([_eval_mono(arr[i]) for i in range(arr.shape[0])], axis=0)
            return out, None

        def dimer_eval(
            dp_b: np.ndarray,
            dq_b: np.ndarray,
            nk_b: np.ndarray,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
            dp_a = np.asarray(dp_b, dtype=np.float64)
            dq_a = np.asarray(dq_b, dtype=np.float64)
            nk_a = np.asarray(nk_b, dtype=np.float64)
            if dp_a.ndim == 1:
                dp_a = dp_a[None, :]
                dq_a = dq_a[None, :]
                nk_a = nk_a[None, :]
            dhl, dhr, tpq = [], [], []
            for i in range(dp_a.shape[0]):
                hp = _eval_mono(dp_a[i])
                hq = _eval_mono(dq_a[i])
                hd = self.downfold_dimer_multipivot(dp_a[i], dq_a[i], nk_a[i])
                dhl.append(hd[:m, :m] - hp)
                dhr.append(hd[m:, m:] - hq)
                tpq.append(hd[:m, m:])
            return np.stack(dhl), np.stack(dhr), np.stack(tpq), None, None, None

        return core_eval, dimer_eval

    def build_full_superlattice_and_patches(
        self,
        dot_features: np.ndarray,
        neck_features: np.ndarray,
        *,
        grid_shape: Optional[Tuple[int, ...]] = None,
        periodic: bool = True,
        retain_periodic_images: bool = False,
        resonant_trap_neck_idx: Optional[int] = None,
        resonant_trap_energy_eV: float = -0.065,
    ) -> Tuple[sp.csr_matrix, List[np.ndarray], List[np.ndarray], SpinorCQDSuperlattice]:
        """Build full superlattice CSR Hamiltonian, active patch bases, and neck sink candidates."""
        n_qd_in = int(dot_features.shape[0])
        resolved_shape: Tuple[int, ...] = (n_qd_in,) if grid_shape is None else tuple(int(d) for d in grid_shape)
        if int(np.prod(resolved_shape)) != n_qd_in:
            raise ValueError(
                f"Expected grid_shape matching n_qd={n_qd_in}, got grid_shape={resolved_shape!r}."
            )
        sl = build_spinor_cqd_chain_or_grid(
            dot_features,
            neck_features,
            grid_shape=resolved_shape,
            periodic=periodic,
            config=self.config,
            retain_periodic_images=retain_periodic_images,
        )
        H_full = sl.H_full.copy().tolil()
        n_qd = dot_features.shape[0]
        D = H_full.shape[0]
        nc = self.config.n_core_sites
        _I2_loc = np.eye(2, dtype=np.complex128)
        from kane3d.multiscale.wannier_patch import wigner_d_half

        # Build parallel-transported local 3D Wannier patch projectors embedded on sl.dot_overlap_dofs[q].
        # Phi_ref has layout [left_neck(8), core(4*nc), right_neck(8)].
        phi_left_tail = self.Phi_ref[0:8, :]
        phi_core_ref = self.Phi_ref[8 : 8 + 4 * nc, :]
        phi_right_tail = self.Phi_ref[8 + 4 * nc : 8 + 4 * nc + 8, :]

        # Map incident edges per dot (both outgoing src==q and incoming dst==q)
        inc_edges: List[List[Tuple[int, bool]]] = [[] for _ in range(n_qd)]
        for e_i in range(int(sl.edge_src.size)):
            u_q = int(sl.edge_src[e_i])
            v_q = int(sl.edge_dst[e_i])
            inc_edges[u_q].append((e_i, True))   # outgoing from u_q (right-side neck)
            inc_edges[v_q].append((e_i, False))  # incoming into v_q (left-side neck)

        patch_modes: List[np.ndarray] = []
        patch_dofs: List[np.ndarray] = []
        for q in range(n_qd):
            ov = sl.dot_overlap_dofs[q]
            dof_pos = {int(g): idx for idx, g in enumerate(ov.tolist())}
            phi_q = np.zeros((ov.size, self.n_modes), dtype=np.complex128)
            core_pos = [dof_pos[int(g)] for g in sl.dot_core_dofs[q].tolist()]
            phi_q[core_pos, :] = phi_core_ref
            deg_q = max(1, len(inc_edges[q]))
            tail_scale = 1.0 / np.sqrt(max(1.0, 0.5 * float(deg_q)))
            for e_i, is_outgoing in inc_edges[q]:
                ndofs = sl.neck_dofs[e_i]
                npos = [dof_pos[int(g)] for g in ndofs.tolist()]
                u_rot = np.kron(_I2_loc, wigner_d_half(neck_features[e_i, 1:4], n_pairs=1))
                if is_outgoing:
                    tail = phi_right_tail.copy()
                    tail[4:8, :] = u_rot.conj().T @ tail[4:8, :]
                else:
                    tail = phi_left_tail.copy()
                    tail[0:4, :] = u_rot @ tail[0:4, :]
                phi_q[npos, :] += tail_scale * tail
            patch_modes.append(phi_q)
            patch_dofs.append(ov)

        P_global_res = orthonormalize_overlapping_patches(patch_modes, patch_dofs, D)
        assert isinstance(P_global_res, np.ndarray)
        m = self.n_modes
        patch_projectors = [P_global_res[:, q * m : (q + 1) * m] for q in range(n_qd)]

        # Candidate neck/trap Kramers subspaces on inter-dot necks (full 8-orbital 2-site neck block)
        candidate_sinks: List[np.ndarray] = []
        for e_idx, neck_dofs in enumerate(sl.neck_dofs):
            if neck_dofs.size >= 2:
                if resonant_trap_neck_idx is not None and e_idx == int(resonant_trap_neck_idx):
                    # Inject Kramers-symmetric resonant neck trap doublet inside the gap window
                    d0, d1 = int(neck_dofs[0]), int(neck_dofs[1])
                    H_full[d0, d0] = float(resonant_trap_energy_eV)
                    H_full[d1, d1] = float(resonant_trap_energy_eV)
                m_s = int(neck_dofs.size) - (int(neck_dofs.size) % 2)
                q_sink = np.zeros((D, m_s), dtype=np.complex128)
                for c_i in range(m_s):
                    q_sink[int(neck_dofs[c_i]), c_i] = 1.0
                candidate_sinks.append(q_sink)

        H_csr = H_full.tocsr()
        return H_csr, patch_projectors, candidate_sinks, sl


def _cycle_space_periodic_winding_rank(
    h_csr: sp.csr_matrix,
    sl: SpinorCQDSuperlattice,
) -> int:
    """Compute exact topological cycle-space periodic winding rank ``rank([B, S]) - rank(B)``.

    Uses oriented vertex-edge incidence matrix ``B`` and integer translated-image cell shifts
    ``S`` strictly over active coupled edges (where both ``||H_{u,n}||_F > 1e-12`` and
    ``||H_{n,v}||_F > 1e-12``). Yields 0 for any open-boundary cube and 3 for a genuinely
    3D periodic torus with distinct translated wrap bonds.
    """
    n_dots = int(np.prod(sl.grid_shape))
    ndim = len(sl.grid_shape)
    shifts = sl.edge_cell_shifts
    if shifts is None or shifts.shape != (int(sl.edge_src.size), ndim):
        return 0
    b_rows: List[np.ndarray] = []
    s_rows: List[np.ndarray] = []
    for e_i, (u_i, v_i) in enumerate(zip(sl.edge_src.tolist(), sl.edge_dst.tolist())):
        ndofs = sl.neck_dofs[e_i]
        udofs = sl.dot_core_dofs[int(u_i)]
        vdofs = sl.dot_core_dofs[int(v_i)]
        c_un = float(np.linalg.norm(h_csr[udofs, :][:, ndofs].toarray(), ord="fro"))
        c_nv = float(np.linalg.norm(h_csr[ndofs, :][:, vdofs].toarray(), ord="fro"))
        if c_un > 1e-12 and c_nv > 1e-12:
            row_b = np.zeros(n_dots, dtype=np.float64)
            row_b[int(u_i)] -= 1.0
            row_b[int(v_i)] += 1.0
            b_rows.append(row_b)
            s_rows.append(np.asarray(shifts[e_i], dtype=np.float64))
    if not b_rows:
        return 0
    B_mat = np.vstack(b_rows)
    S_mat = np.vstack(s_rows)
    return int(np.linalg.matrix_rank(np.hstack([B_mat, S_mat])) - np.linalg.matrix_rank(B_mat))


def verify_wo4_3d_trap_contract() -> Dict[str, Any]:
    """Verify genuine 3D (2, 2, 2) WO-4 cycle-space periodic winding (vs open cube control) and resonant neck-trap shift."""
    grid_shape: Tuple[int, int, int] = (2, 2, 2)
    n_dots = int(np.prod(grid_shape))
    sys_wo4 = _FullSpaceMultiscaleHoldoutSystem(
        material_card=HALASZ_BALENTS_2012_SP3S_STAR,
        n_core_sites=12,
        n_modes=4,
    )
    from kane3d.multiscale import WannierPatchSuperlattice

    e_src_ref, _e_dst_ref, _e_ax_ref, _e_sh_ref = WannierPatchSuperlattice.build_grid_edges(
        grid_shape,
        periodic=True,
        retain_periodic_images=True,
        return_cell_shifts=True,
    )
    n_edges = int(e_src_ref.size)
    trap_neck_idx = int(n_edges // 2)
    trap_energy_eV = 0.5 * float(sys_wo4.window_eV[0] + sys_wo4.window_eV[1])

    dots_3d = np.zeros((n_dots, 3), dtype=np.float64)
    necks_3d = np.zeros((n_edges, 4), dtype=np.float64)
    necks_3d[trap_neck_idx, 0] = 0.55
    necks_3d[trap_neck_idx, 1:4] = np.array([0.48, -0.42, 0.52], dtype=np.float64)
    dots_3d[trap_neck_idx % n_dots, 0] = 0.06

    h_clean, _patches_clean, _sinks_clean, sl_clean = sys_wo4.build_full_superlattice_and_patches(
        dots_3d,
        necks_3d,
        grid_shape=grid_shape,
        periodic=True,
        retain_periodic_images=True,
        resonant_trap_neck_idx=None,
    )
    h_trap, _patches_trap, _sinks_trap, sl_trap = sys_wo4.build_full_superlattice_and_patches(
        dots_3d,
        necks_3d,
        grid_shape=grid_shape,
        periodic=True,
        retain_periodic_images=True,
        resonant_trap_neck_idx=trap_neck_idx,
        resonant_trap_energy_eV=trap_energy_eV,
    )

    # Exact cycle-space periodic winding rank = rank([B, S]) - rank(B), plus open-cube negative control (must be 0)
    periodic_winding_rank = _cycle_space_periodic_winding_rank(h_trap, sl_trap)
    e_open_src, _, _ = WannierPatchSuperlattice.build_grid_edges(grid_shape, periodic=False)
    h_open, _po, _so, sl_open = sys_wo4.build_full_superlattice_and_patches(
        dots_3d,
        np.zeros((int(e_open_src.size), 4), dtype=np.float64),
        grid_shape=grid_shape,
        periodic=False,
        retain_periodic_images=False,
        resonant_trap_neck_idx=None,
    )
    open_cube_winding_rank = _cycle_space_periodic_winding_rank(h_open, sl_open)

    ev_clean = np.sort(linalg.eigvalsh(h_clean.toarray()))
    ev_trap = np.sort(linalg.eigvalsh(h_trap.toarray()))
    trap_spectral_shift_eV = float(np.max(np.abs(ev_trap - ev_clean)))
    operator_fro_shift_eV = float(np.linalg.norm((h_trap - h_clean).toarray(), ord="fro"))

    return {
        "grid_shape": [int(d) for d in sl_clean.grid_shape],
        "n_dots": int(n_dots),
        "n_edges": int(sl_trap.edge_src.size),
        "full_dimension": int(h_trap.shape[0]),
        "periodic_winding_rank": periodic_winding_rank,
        "open_cube_winding_rank": open_cube_winding_rank,
        "resonant_trap_neck_idx": int(trap_neck_idx),
        "resonant_trap_energy_eV": float(trap_energy_eV),
        "trap_spectral_shift_eV": trap_spectral_shift_eV,
        "trap_operator_fro_shift_eV": operator_fro_shift_eV,
    }


def _measure_peak_and_time(fn: Callable[[], Any]) -> Tuple[Any, float, int]:
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    elapsed = time.perf_counter() - t0
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, float(elapsed), max(int(peak), 1024)


def benchmark_gate0c_holdouts_and_pruning(
    *,
    grid_shape: Tuple[int, int, int] = (2, 2, 2),
    n_dots_superlattice: Optional[int] = None,
    n_queries_per_holdout: int = 2,
) -> Dict[str, Any]:
    """Run Gate 0C Pareto & break-even benchmark across S1 (ID), S2 (OOD + resonant trap), S3 (Foreign Card) on a true 3D grid."""
    if len(grid_shape) != 3 or any(int(d) < 2 for d in grid_shape):
        raise ValueError(f"WO-4 requires a genuine 3D grid_shape with each axis >= 2, got {grid_shape!r}.")
    n_dots_resolved = int(np.prod(grid_shape))
    if n_dots_superlattice is not None and int(n_dots_superlattice) != n_dots_resolved:
        raise ValueError(f"n_dots_superlattice={n_dots_superlattice} != prod(grid_shape)={n_dots_resolved}.")
    n_dots_superlattice = n_dots_resolved
    from kane3d.multiscale import WannierPatchSuperlattice
    _e_src_3d, _e_dst_3d, _e_ax_3d, _e_sh_3d = WannierPatchSuperlattice.build_grid_edges(
        grid_shape,
        periodic=True,
        retain_periodic_images=True,
        return_cell_shifts=True,
    )
    n_edges_3d = int(_e_src_3d.size)
    competition_mod = _load_gate0_module("_wo4_gate0_competition", "tests/gate0/gate0/competition.py")

    # Material Card A (HgTe in-distribution & OOD geometry) vs Foreign Material Card B (InAs S3 novel material)
    # True 3D 2x2x2 periodic superlattice: 8 dots x 52 core sites + 24 distinct periodic 3D necks x 2 neck sites = 464 sites -> D_full = 1,856.
    foreign_card = _make_foreign_material_card()

    sys_a, setup_sys_a_s, setup_sys_a_mem = _measure_peak_and_time(
        lambda: _FullSpaceMultiscaleHoldoutSystem(
            material_card=HALASZ_BALENTS_2012_SP3S_STAR,
            n_core_sites=52,
            n_modes=4,
        )
    )
    sys_b, setup_sys_b_s, setup_sys_b_mem = _measure_peak_and_time(
        lambda: _FullSpaceMultiscaleHoldoutSystem(
            material_card=foreign_card,
            n_core_sites=52,
            n_modes=4,
        )
    )
    assert sys_a.card_sha256 != sys_b.card_sha256
    assert sys_a.config != sys_b.config

    rng = np.random.default_rng(20261214)

    def _gen_holdout_instances(
        mode: str,
        count: int,
    ) -> List[Tuple[np.ndarray, np.ndarray, Optional[int]]]:
        insts: List[Tuple[np.ndarray, np.ndarray, Optional[int]]] = []
        n_e = n_edges_3d
        for k in range(count):
            trap_neck_idx: Optional[int] = None
            if mode == "S1_ID":
                dots = np.column_stack(
                    [
                        rng.uniform(-0.025, 0.025, size=n_dots_superlattice),
                        rng.uniform(-0.015, 0.015, size=n_dots_superlattice),
                        rng.uniform(-0.015, 0.015, size=n_dots_superlattice),
                    ]
                )
                necks = np.column_stack(
                    [
                        rng.uniform(-0.12, 0.12, size=n_e),
                        rng.uniform(-0.14, 0.14, size=(n_e, 3)),
                    ]
                )
            elif mode == "S2_OOD_STRONG_NECK":
                dots = np.column_stack(
                    [
                        rng.uniform(-0.03, 0.03, size=n_dots_superlattice),
                        rng.uniform(-0.015, 0.015, size=n_dots_superlattice),
                        rng.uniform(-0.015, 0.015, size=n_dots_superlattice),
                    ]
                )
                necks = np.column_stack(
                    [
                        rng.uniform(-0.10, 0.10, size=n_e),
                        rng.uniform(-0.12, 0.12, size=(n_e, 3)),
                    ]
                )
                # Inject strong-necking + large 3D tilt OOD cluster defect + active resonant neck trap
                trap_neck_idx = int((n_e // 2 + k) % n_e)
                necks[trap_neck_idx, 0] = 0.55  # OOD strong necking (> 4.5x training std)
                necks[trap_neck_idx, 1:4] = np.array([0.48, -0.42, 0.52])
                dots[trap_neck_idx % n_dots_superlattice, 0] = 0.06
            elif mode == "S3_FOREIGN_CARD":
                dots = np.column_stack(
                    [
                        rng.uniform(-0.025, 0.025, size=n_dots_superlattice),
                        rng.uniform(-0.015, 0.015, size=n_dots_superlattice),
                        rng.uniform(-0.015, 0.015, size=n_dots_superlattice),
                    ]
                )
                necks = np.column_stack(
                    [
                        rng.uniform(-0.12, 0.12, size=n_e),
                        rng.uniform(-0.14, 0.14, size=(n_e, 3)),
                    ]
                )
            else:
                raise ValueError(f"Unknown holdout mode {mode}")
            insts.append((dots, necks, trap_neck_idx))
        return insts

    holdout_specs = {
        "S1_ID": (sys_a, _gen_holdout_instances("S1_ID", n_queries_per_holdout), sys_a.window_eV),
        "S2_OOD_STRONG_NECK": (
            sys_a,
            _gen_holdout_instances("S2_OOD_STRONG_NECK", n_queries_per_holdout),
            sys_a.window_eV,
        ),
        "S3_FOREIGN_CARD": (
            sys_b,
            _gen_holdout_instances("S3_FOREIGN_CARD", n_queries_per_holdout),
            sys_b.window_eV,
        ),
    }

    # Build full 3D CSR Hamiltonians (shared problem inputs) and measure multiscale patch-projector
    # preparation cost per holdout so Gate 0C charges patch setup honestly to reduced candidates.
    prepared_holdouts: Dict[str, List[Tuple[sp.csr_matrix, List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]]] = {}
    holdout_patch_prep_s: Dict[str, float] = {}
    holdout_patch_prep_mem: Dict[str, int] = {}
    for h_name, (h_sys, inst_list, _win) in holdout_specs.items():
        trap_e = 0.5 * (h_sys.window_eV[0] + h_sys.window_eV[1])

        def _prep_holdout_case(_hs: Any = h_sys, _il: Any = inst_list, _te: float = trap_e) -> List[Any]:
            p_list = []
            for dots, necks, trap_idx in _il:
                H_full, p_projs, c_sinks, _sl = _hs.build_full_superlattice_and_patches(
                    dots,
                    necks,
                    grid_shape=grid_shape,
                    retain_periodic_images=True,
                    resonant_trap_neck_idx=trap_idx,
                    resonant_trap_energy_eV=_te,
                )
                p_list.append((H_full, p_projs, c_sinks, dots, necks))
            return p_list

        prep_list, p_s, p_mem = _measure_peak_and_time(_prep_holdout_case)
        prepared_holdouts[h_name] = prep_list
        holdout_patch_prep_s[h_name] = float(p_s)
        holdout_patch_prep_mem[h_name] = int(p_mem)

    # ------------------------------------------------------------------
    # Baseline 0: Full 3D Dense Exact Reference across S1, S2, S3
    # ------------------------------------------------------------------
    ref_results: Dict[str, Dict[str, Any]] = {}
    for h_name, (_h_sys, _inst_list, win) in holdout_specs.items():
        prep_list = prepared_holdouts[h_name]

        def _run_full_ref() -> List[np.ndarray]:
            out_evals = []
            for H_full, *_ in prep_list:
                H_d = H_full.toarray()
                ev, uv = linalg.eigh(H_d)
                mask = (ev > win[0]) & (ev < win[1])
                out_evals.append(ev[mask])
                _ = uv[:, mask]
            return out_evals

        win_evals_list, ref_s, ref_mem = _measure_peak_and_time(_run_full_ref)
        ref_results[h_name] = {
            "window_evals_list": win_evals_list,
            "reference_s": ref_s,
            "reference_memory": ref_mem,
            "full_dimension": int(prep_list[0][0].shape[0]),
        }

    # ------------------------------------------------------------------
    # Candidate 1: Deterministic Multi-Pivot Bordered Schur + T0-G2 Resolvent-NSA
    # ------------------------------------------------------------------
    det_cases_competition: Dict[str, Dict[str, Any]] = {}
    det_holdout_details: Dict[str, Dict[str, Any]] = {}
    det_total_wall_s = 0.0

    for h_name, (h_sys, _inst_list, win) in holdout_specs.items():
        prep_list = prepared_holdouts[h_name]
        w_span = win[1] - win[0]
        nsa_pivots = (
            win[0] + 0.22 * w_span,
            0.5 * (win[0] + win[1]),
            win[1] - 0.22 * w_span,
        )
        nsa_op = ResolventNSAOperator(
            ef_eV=0.5 * (win[0] + win[1]),
            top_k_sinks=(1 if h_name == "S2_OOD_STRONG_NECK" else 0),
            resolvent_eta_eV=0.020,
            use_multi_pivot_branch3=True,
            pivots_eV=nsa_pivots,
            krylov_order=2,
            target_residual_eV=5e-9,
            dense_threshold=200,
        )

        def _run_det_nsa() -> List[ Any]:
            outs = []
            for H_full, p_projs, c_sinks, _dots, _necks in prep_list:
                outs.append(
                    nsa_op.build_effective_operator(
                        H_full,
                        p_projs,
                        candidate_sink_projectors=c_sinks,
                        energy_window_eV=win,
                    )
                )
            return outs

        nsa_outs, det_solve_s, det_solve_mem = _measure_peak_and_time(_run_det_nsa)
        card_setup_share_s = (setup_sys_b_s if h_name == "S3_FOREIGN_CARD" else (0.5 * setup_sys_a_s))
        card_setup_mem = (setup_sys_b_mem if h_name == "S3_FOREIGN_CARD" else setup_sys_a_mem)

        def _verify_det_nsa() -> Tuple[bool, float, float, float, float, float, List[int], bool]:
            ref_evals_list_loc = ref_results[h_name]["window_evals_list"]
            c_ok = True
            m_ord = 0.0
            m_res = 0.0
            m_orth = 0.0
            m_herm = 0.0
            m_trs = 0.0
            prom_last: List[int] = []
            for out_i, ref_ev in zip(nsa_outs, ref_evals_list_loc):
                ev_got = np.sort(out_i.window_eigenvalues_eV)
                if ev_got.size != ref_ev.size:
                    c_ok = False
                    k_m = min(ev_got.size, ref_ev.size)
                    m_ord = max(m_ord, float(np.max(np.abs(ev_got[:k_m] - ref_ev[:k_m]))) if k_m > 0 else 1.0)
                elif ev_got.size > 0:
                    m_ord = max(m_ord, float(np.max(np.abs(ev_got - ref_ev))))
                m_res = max(m_res, float(out_i.max_full_residual_eV))
                m_orth = max(m_orth, float(out_i.orthogonality_defect))
                m_herm = max(m_herm, float(out_i.hermiticity_err))
                m_trs = max(m_trs, float(out_i.trs_err))
                prom_last = list(out_i.promoted_sink_indices)
            d_ok = all(not o.remainder_diagnostic.pole_intrusion_detected for o in nsa_outs)
            return c_ok, m_ord, m_res, m_orth, m_herm, m_trs, prom_last, d_ok

        (count_ok, max_ord_err, max_res, max_ortho, max_herm, max_trs, promoted_sinks_last, dom_ok), det_ver_s, det_ver_mem = _measure_peak_and_time(_verify_det_nsa)
        det_s = float(card_setup_share_s + holdout_patch_prep_s[h_name] + det_solve_s + det_ver_s)
        det_mem = max(int(card_setup_mem), int(holdout_patch_prep_mem[h_name]), int(det_solve_mem), int(det_ver_mem))
        det_total_wall_s += det_s

        phys_ok = (max_herm < 1e-13) and (max_trs < 1e-12)

        det_cases_competition[h_name] = {
            "count_match": bool(count_ok),
            "ordered_error_eV": float(max_ord_err),
            "residual_eV": float(max_res),
            "orthogonality": float(max_ortho),
            "domain_pass": bool(dom_ok),
            "physics_pass": bool(phys_ok),
            "reference_s": float(ref_results[h_name]["reference_s"]),
            "verified_s": float(det_s),
            "reference_memory": int(ref_results[h_name]["reference_memory"]),
            "peak_memory": int(det_mem),
        }
        det_holdout_details[h_name] = {
            **det_cases_competition[h_name],
            "max_ordered_error_meV": float(max_ord_err * 1e3),
            "speed_ratio_vs_reference": float(ref_results[h_name]["reference_s"] / max(det_s, 1e-12)),
            "memory_ratio_vs_reference": float(ref_results[h_name]["reference_memory"] / max(det_mem, 1)),
            "promoted_sink_indices": promoted_sinks_last,
            "hermiticity_err_eV": max_herm,
            "trs_err_eV": max_trs,
        }

    # ------------------------------------------------------------------
    # Candidate 2: Learned LoRA + T0-G3 Active Learning + T0-G1 Conformal Gate
    # (Charging FULL cold setup + Oracle labels + training + calibration + fallback!)
    # ------------------------------------------------------------------
    def _cold_train_and_calibrate() -> Any:
        # Generate unlabeled pool of 84 in-distribution candidate dimers + 12 calibration + 12 validation
        pool_candidates: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for _ in range(84):
            dp = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.018, 0.018), rng.uniform(-0.018, 0.018)])
            dq = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.018, 0.018), rng.uniform(-0.018, 0.018)])
            nk = np.array([rng.uniform(-0.14, 0.14), *rng.uniform(-0.16, 0.16, size=3)])
            pool_candidates.append((dp, dq, nk))

        val_samples = [
            sys_a.oracle_sample(
                np.array([rng.uniform(-0.025, 0.025), rng.uniform(-0.015, 0.015), rng.uniform(-0.015, 0.015)]),
                np.array([rng.uniform(-0.025, 0.025), rng.uniform(-0.015, 0.015), rng.uniform(-0.015, 0.015)]),
                np.array([rng.uniform(-0.12, 0.12), *rng.uniform(-0.14, 0.14, size=3)]),
            )
            for _ in range(12)
        ]
        cal_samples = [
            sys_a.oracle_sample(
                np.array([rng.uniform(-0.025, 0.025), rng.uniform(-0.015, 0.015), rng.uniform(-0.015, 0.015)]),
                np.array([rng.uniform(-0.025, 0.025), rng.uniform(-0.015, 0.015), rng.uniform(-0.015, 0.015)]),
                np.array([rng.uniform(-0.12, 0.12), *rng.uniform(-0.14, 0.14, size=3)]),
            )
            for _ in range(24)
        ]

        learner = VerifiableOracleActiveLearner(
            n_modes=4,
            n_initial=6,
            n_rounds=4,
            batch_size=8,
            surrogate_kwargs={
                "card_sha256": sys_a.card_sha256,
                "orbital_shells": (0, 0),
            },
        )
        return learner.run(
            pool_candidates,
            sys_a.oracle_sample,
            val_samples,
            calibration_samples=cal_samples,
            conformal_config=ConformalSpeculativeGateConfig(
                alpha=0.05,
                conformal_error_tol_eV=8.5e-3,
                require_card_sha256_match=True,
            ),
        )

    al_result, cold_train_cal_s, cold_train_cal_mem = _measure_peak_and_time(_cold_train_and_calibrate)
    cold_wall_s = float(setup_sys_a_s + cold_train_cal_s)
    cold_peak_mem = max(int(setup_sys_a_mem), int(cold_train_cal_mem))
    decoder = al_result.decoder
    assert decoder is not None

    # Evaluate T0-G1 Conformal Speculative Decoding across S1, S2, S3
    # (comparing both against exact Multi-Pivot local Schur superlattice AND full 3D reference!)
    learned_cases_competition: Dict[str, Dict[str, Any]] = {}
    learned_holdout_details: Dict[str, Dict[str, Any]] = {}
    case_runs_by_holdout: Dict[str, List[Any]] = {}
    learned_marginal_total_s = 0.0
    cold_share_per_case_s = cold_wall_s / float(len(holdout_specs))

    for h_name, (h_sys, _inst_list, win) in holdout_specs.items():
        prep_list = prepared_holdouts[h_name]
        core_ev, dimer_ev = h_sys.make_evaluators()
        edge_src_p, edge_dst_p, _ = build_spinor_cqd_chain_or_grid(
            np.zeros((n_dots_superlattice, 3)),
            np.zeros((n_edges_3d, 4)),
            grid_shape=grid_shape,
            periodic=True,
            config=h_sys.config,
            retain_periodic_images=True,
        ).edge_src, None, None
        e_src, e_dst, _e_ax, _e_sh = WannierPatchSuperlattice.build_grid_edges(
            grid_shape,
            periodic=True,
            retain_periodic_images=True,
            return_cell_shifts=True,
        )
        _ = edge_src_p

        def _run_learned_case() -> List[Any]:
            outs = []
            for H_full, p_projs, c_sinks, dots, necks in prep_list:
                conf_out = decoder.assemble_superlattice_conformal(
                    dots,
                    grid_shape=grid_shape,
                    edges=(e_src, e_dst, _e_ax),
                    neck_features=necks,
                    query_card_sha256=h_sys.card_sha256,
                    exact_core_evaluator=core_ev,
                    exact_dimer_evaluator=dimer_ev,
                    periodic=True,
                    compute_velocity=False,
                )
                outs.append((conf_out, H_full, p_projs, c_sinks))
            return outs

        case_runs, marginal_s, marginal_mem = _measure_peak_and_time(_run_learned_case)
        case_runs_by_holdout[h_name] = case_runs
        learned_marginal_total_s += marginal_s

        # Explicitly time ALL learned Hamiltonian verification (direct full-3D reference spectrum
        # comparison, direct full-space lifted eigenvector residual & orthogonality & complement-gap
        # domain check on H_full, local Oracle comparison, Hermiticity, and Kramers TRS checks)!
        def _verify_learned_case() -> Dict[str, Any]:
            max_ord_err_vs_local_oracle_inner = 0.0
            max_ord_err_vs_full_3d_inner = 0.0
            max_full_res_learned_inner = 0.0
            max_ortho_learned_inner = 0.0
            domain_pass_learned_all = True
            count_match_full_all = True
            max_herm_inner = 0.0
            max_trs_inner = 0.0
            edge_fb_inner: List[float] = []
            foreign_fb_inner: List[float] = []
            foreign_flags_inner: List[bool] = []
            e_mid_w = 0.5 * (win[0] + win[1])
            h_half_w = 0.5 * (win[1] - win[0])

            for q_i, ((conf_out, H_full, p_projs, _c_sinks), (_hf, _pp, _cs, dots, necks)) in enumerate(
                zip(case_runs, prep_list)
            ):
                H_conf = conf_out.assembly.H_csr.toarray()
                max_herm_inner = max(max_herm_inner, hermiticity_error(H_conf, metric="max"))
                max_trs_inner = max(max_trs_inner, trs_error(H_conf, parity=1, metric="max"))
                edge_fb_inner.append(conf_out.gate_stats.edge_fallback_rate)
                foreign_fb_inner.append(conf_out.gate_stats.foreign_card_fallback_rate)
                foreign_flags_inner.append(conf_out.gate_stats.foreign_card_detected)

                ev_conf, u_conf = linalg.eigh(H_conf)
                P_glob = np.hstack(p_projs)
                psi_full_lrn = P_glob @ u_conf
                m_lrn = psi_full_lrn.shape[1]
                ortho_lrn = float(
                    np.max(np.abs(psi_full_lrn.conj().T @ psi_full_lrn - np.eye(m_lrn, dtype=np.complex128)))
                )
                max_ortho_learned_inner = max(max_ortho_learned_inner, ortho_lrn)
                res_vecs_lrn = (H_full @ psi_full_lrn) - psi_full_lrn * ev_conf[None, :]
                res_lrn = float(np.max(np.linalg.norm(res_vecs_lrn, axis=0))) if m_lrn > 0 else 0.0
                max_full_res_learned_inner = max(max_full_res_learned_inner, res_lrn)

                # Independent complement-gap domain check for P_glob on H_full via exact trailing full-QR basis
                H_d_chk = H_full.toarray()
                Q_full_qr, _ = linalg.qr(P_glob, mode="full")
                Q_comp = Q_full_qr[:, m_lrn:]
                H_qq = 0.5 * (Q_comp.conj().T @ H_d_chk @ Q_comp + (Q_comp.conj().T @ H_d_chk @ Q_comp).conj().T)
                ev_qq = linalg.eigvalsh(H_qq)
                d_comp_lrn = float(np.min(np.abs(ev_qq - e_mid_w))) if ev_qq.size > 0 else float("inf")
                if not (d_comp_lrn > h_half_w):
                    domain_pass_learned_all = False

                ev_full_win = np.sort(ref_results[h_name]["window_evals_list"][q_i])
                if ev_conf.size != ev_full_win.size:
                    count_match_full_all = False
                    k_m = min(ev_conf.size, ev_full_win.size)
                    err_f = float(np.max(np.abs(ev_conf[:k_m] - ev_full_win[:k_m]))) if k_m > 0 else float("inf")
                else:
                    err_f = float(np.max(np.abs(ev_conf - ev_full_win))) if ev_conf.size > 0 else 0.0
                max_ord_err_vs_full_3d_inner = max(max_ord_err_vs_full_3d_inner, err_f)

                # Exact local multi-pivot Schur assembly on the same instance (100% Oracle reference)
                core_all, _ = core_ev(dots)
                dl_all, dr_all, t_all, _, _, _ = dimer_ev(dots[e_src], dots[e_dst], necks)
                ons_exact = project_quaternion_hermitian(core_all.copy())
                for e_i in range(necks.shape[0]):
                    ons_exact[int(e_src[e_i])] += project_quaternion_hermitian(dl_all[e_i])
                    ons_exact[int(e_dst[e_i])] += project_quaternion_hermitian(dr_all[e_i])

                sl_ex = WannierPatchSuperlattice(
                    n_qd=dots.shape[0],
                    n_modes=4,
                    onsite_blocks=ons_exact,
                    edge_src=e_src,
                    edge_dst=e_dst,
                    coupling_blocks=project_quaternion(t_all),
                )
                ev_ex = np.sort(linalg.eigvalsh(sl_ex.to_csr().toarray()))
                max_ord_err_vs_local_oracle_inner = max(
                    max_ord_err_vs_local_oracle_inner,
                    float(np.max(np.abs(ev_conf - ev_ex))),
                )
            return {
                "max_ord_err_vs_local_oracle": max_ord_err_vs_local_oracle_inner,
                "max_ord_err_vs_full_3d": max_ord_err_vs_full_3d_inner,
                "max_full_res_learned": max_full_res_learned_inner,
                "max_ortho_learned": max_ortho_learned_inner,
                "domain_pass_learned": domain_pass_learned_all,
                "count_match_full": count_match_full_all,
                "max_herm": max_herm_inner,
                "max_trs": max_trs_inner,
                "edge_fb_rates": edge_fb_inner,
                "foreign_fb_rates": foreign_fb_inner,
                "foreign_flags": foreign_flags_inner,
            }

        ver_info, verify_wall_s, verify_peak_mem = _measure_peak_and_time(_verify_learned_case)
        max_ord_err_vs_local_oracle = float(ver_info["max_ord_err_vs_local_oracle"])
        total_ord_err = float(ver_info["max_ord_err_vs_full_3d"])
        max_herm_l = float(ver_info["max_herm"])
        max_trs_l = float(ver_info["max_trs"])
        edge_fb_rates = ver_info["edge_fb_rates"]
        foreign_fb_rates = ver_info["foreign_fb_rates"]
        foreign_flags = ver_info["foreign_flags"]

        # Total Gate 0C verified_s charges FULL amortized cold setup + labeling + training + calibration share
        # PLUS foreign-card Oracle setup (on S3) + patch-projector preparation + marginal speculative/fallback
        # assembly + measured full-space verification wall-clock time!
        foreign_setup_extra_s = (setup_sys_b_s if h_name == "S3_FOREIGN_CARD" else 0.0)
        foreign_setup_extra_mem = (setup_sys_b_mem if h_name == "S3_FOREIGN_CARD" else 0)
        charged_verified_s = (
            cold_share_per_case_s
            + foreign_setup_extra_s
            + holdout_patch_prep_s[h_name]
            + marginal_s
            + verify_wall_s
        )
        charged_peak_mem = max(
            int(cold_peak_mem),
            int(foreign_setup_extra_mem),
            int(holdout_patch_prep_mem[h_name]),
            int(marginal_mem),
            int(verify_peak_mem),
        )

        learned_cases_competition[h_name] = {
            "count_match": bool(ver_info["count_match_full"] and total_ord_err < 5e-3),
            "ordered_error_eV": float(total_ord_err),
            "residual_eV": float(ver_info["max_full_res_learned"]),
            "orthogonality": float(ver_info["max_ortho_learned"]),
            "domain_pass": bool(ver_info["domain_pass_learned"]),
            "physics_pass": bool(max_herm_l < 1e-13 and max_trs_l < 1e-12),
            "reference_s": float(ref_results[h_name]["reference_s"]),
            "verified_s": float(charged_verified_s),
            "reference_memory": int(ref_results[h_name]["reference_memory"]),
            "peak_memory": int(charged_peak_mem),
        }
        learned_holdout_details[h_name] = {
            **learned_cases_competition[h_name],
            "surrogate_vs_local_oracle_max_ordered_error_meV": float(max_ord_err_vs_local_oracle * 1e3),
            "full_3d_max_ordered_error_meV": float(total_ord_err * 1e3),
            "marginal_assembly_s": float(marginal_s),
            "verification_wall_s": float(verify_wall_s),
            "cold_share_charged_s": float(cold_share_per_case_s),
            "mean_edge_fallback_rate": float(np.mean(edge_fb_rates)),
            "foreign_card_detected": bool(all(foreign_flags)),
            "foreign_card_fallback_rate": float(np.mean(foreign_fb_rates)),
            "hermiticity_err_eV": max_herm_l,
            "trs_err_eV": max_trs_l,
        }

    # ------------------------------------------------------------------
    # Gate 0C Lexicographic Ranking via tests/gate0/gate0/competition.py
    # ------------------------------------------------------------------
    contract_payload = {
        "observable": "window_ordered_eigenvalues_eV",
        "system": "3d_spinor_cqd_superlattice_holdouts_S1_S2_S3",
        "n_dots_per_superlattice": n_dots_superlattice,
        "n_queries_per_holdout": n_queries_per_holdout,
        "holdouts": list(holdout_specs.keys()),
        "card_a_sha256": sys_a.card_sha256,
        "card_b_foreign_sha256": sys_b.card_sha256,
    }
    contract_sha = _canonical_sha256(contract_payload)

    det_run_record = {
        "id": "deterministic_multipivot_schur_nsa",
        "contract_sha256": contract_sha,
        "evidence_sha256": _canonical_sha256(det_cases_competition),
        "mechanism": "multi_pivot_bordered_wannier_schur_plus_t0_g2_three_branch_resolvent_nsa",
        "falsifier": "opposite_edge_blowup_or_missing_resonant_sink_pole_or_residual_ge_1e-8",
        "cases": det_cases_competition,
    }
    learned_run_record = {
        "id": "learned_lora_t0_g3_active_t0_g1_conformal_cold_charged",
        "contract_sha256": contract_sha,
        "evidence_sha256": _canonical_sha256(learned_cases_competition),
        "mechanism": "su2_t_quaternion_lora_with_t0_g3_active_learning_and_t0_g1_conformal_gate",
        "falsifier": "total_cold_plus_label_plus_train_plus_fallback_cost_exceeds_deterministic_schur",
        "cases": learned_cases_competition,
    }

    det_gate0c = competition_mod.compare([det_run_record], budget=4)
    head_to_head_gate0c = competition_mod.compare([det_run_record, learned_run_record], budget=4)

    # Compute exact break-even query count N_break_even:
    # 1) Mixed S1+S2+S3 holdout workload (including 100% S3 foreign-card fallback)
    total_workload_queries = n_queries_per_holdout * len(holdout_specs)
    det_per_query_mixed_s = det_total_wall_s / float(total_workload_queries)
    learned_per_query_mixed_s = (
        sum(learned_cases_competition[k]["verified_s"] for k in holdout_specs) - cold_wall_s
    ) / float(total_workload_queries)
    breakeven_mixed = compute_learned_breakeven(
        cold_investment_s=cold_wall_s,
        deterministic_per_query_s=det_per_query_mixed_s,
        learned_marginal_per_query_s=learned_per_query_mixed_s,
        workload_queries=total_workload_queries,
        competition_action=str(head_to_head_gate0c.get("action")),
    )

    # 2) In-distribution S1 fully verified full-space workload break-even (charging patch prep
    # AND full-space verification on BOTH deterministic and learned sides, without re-training)
    s1_det_verified_per_q = float(det_cases_competition["S1_ID"]["verified_s"]) / float(n_queries_per_holdout)
    s1_lrn_verified_per_q = float(
        holdout_patch_prep_s["S1_ID"]
        + learned_holdout_details["S1_ID"]["marginal_assembly_s"]
        + learned_holdout_details["S1_ID"]["verification_wall_s"]
    ) / float(n_queries_per_holdout)
    breakeven_s1_id_only = compute_learned_breakeven(
        cold_investment_s=cold_wall_s,
        deterministic_per_query_s=s1_det_verified_per_q,
        learned_marginal_per_query_s=s1_lrn_verified_per_q,
        workload_queries=n_queries_per_holdout,
        competition_action=str(head_to_head_gate0c.get("action")),
    )

    # Enforce Honest Pruning Rule on production Path P3 Router!
    pruned_status = breakeven_mixed.learned_stage_status
    assert pruned_status == LEARNED_STAGE_PRUNED
    atom_ctx = AtomisticWannierDimerContext(
        n_modes=4,
        n_x_per_dot=4,
        n_xy=2,
        include_velocity=False,
        use_multi_pivot_schur=True,
    )
    prod_router = PathP3MultiscaleRouter(
        atom_ctx,
        conformal_decoder=None,
        enable_learned_surrogate=(pruned_status != LEARNED_STAGE_PRUNED),
        learned_stage_status=pruned_status,
    )
    router_probe = prod_router.assemble(np.zeros((4, 3), dtype=np.float64))

    return {
        "grid_shape": [int(d) for d in grid_shape],
        "contract_sha256": contract_sha,
        "material_cards": {
            "trained_card_id": str(HALASZ_BALENTS_2012_SP3S_STAR.name),
            "trained_card_sha256": sys_a.card_sha256,
            "foreign_holdout_card_id": str(foreign_card.name),
            "foreign_holdout_card_sha256": sys_b.card_sha256,
        },
        "t0_g3_active_learning": {
            "oracle_queries_total": al_result.oracle_queries_total,
            "oracle_label_time_s": al_result.oracle_label_time_s,
            "training_time_s": al_result.training_time_s,
            "calibration_time_s": al_result.calibration_time_s,
            "total_cold_investment_s": al_result.total_cold_investment_s,
            "error_reduction_ratio": al_result.error_reduction_ratio,
            "learning_curve": [rec.to_dict() for rec in al_result.learning_curve],
        },
        "deterministic_multipivot_schur_nsa": {
            "gate0c_standalone_result": det_gate0c,
            "holdouts": det_holdout_details,
        },
        "learned_t0_g1_g3_cold_charged": {
            "holdouts": learned_holdout_details,
        },
        "gate0c_head_to_head_competition": head_to_head_gate0c,
        "breakeven_mixed_holdout_workload": breakeven_mixed.to_dict(),
        "breakeven_s1_id_local_assembly": breakeven_s1_id_only.to_dict(),
        "learned_stage_status": pruned_status,
        "production_router_default": {
            "enable_learned_surrogate": prod_router.enable_learned_surrogate,
            "executed_route": router_probe.executed_route,
            "learned_stage_status": router_probe.learned_stage_status,
            "atomistic_oracle_card_sha256": router_probe.card_sha256,
        },
    }


# ---------------------------------------------------------------------------
# 3. Honest poisson_3d.py dirichlet_z Electrostatics Backend Audit
# ---------------------------------------------------------------------------

def benchmark_poisson_dirichlet_z_honesty() -> Dict[str, Any]:
    """Audit all three poisson_3d solvers on dirichlet_z so CPU is never mislabeled GPU."""
    rng = np.random.default_rng(1337)
    nx, ny, nz = 8, 8, 10
    rho = rng.normal(0.0, 1e-3, size=(nx, ny, nz))
    kappa_var = 8.0 + 4.0 * np.sin(np.linspace(0.0, np.pi, nz))[None, None, :] * np.ones((nx, ny, nz))

    phi_fft_cpu, info_fft_cpu = solve_poisson_3d_fft(
        rho, 2.5, 10.0, bc="dirichlet_z", phi_z_bc_V=(-0.15, 0.25), use_gpu=False, return_info=True
    )
    phi_fft_req_gpu, info_fft_req_gpu = solve_poisson_3d_fft(
        rho, 2.5, 10.0, bc="dirichlet_z", phi_z_bc_V=(-0.15, 0.25), use_gpu=True, return_info=True
    )
    fft_cpu_parity = float(np.max(np.abs(phi_fft_cpu - phi_fft_req_gpu)))

    # Verify xp-generic DST-II / IDST-II kernel parity on CPU (< 1e-13 << 1e-10)
    from scipy import fft as sp_fft

    rhs_xy = np.fft.rfft2(rho, axes=(0, 1))
    ref_dst = sp_fft.dst(rhs_xy.real, type=2, axis=2, norm="ortho") + 1j * sp_fft.dst(
        rhs_xy.imag, type=2, axis=2, norm="ortho"
    )
    xp_dst = _dst2_ortho_xp(rhs_xy, axis=2, xp=np)
    xp_roundtrip = _idst2_ortho_xp(xp_dst, axis=2, xp=np)
    dst_parity = float(np.max(np.abs(xp_dst - ref_dst)))
    idst_roundtrip_err = float(np.max(np.abs(xp_roundtrip - rhs_xy)))

    phi_var_cpu, info_var_cpu = solve_poisson_3d_variable_eps(
        rho, 2.5, kappa_var, bc="dirichlet_z", phi_z_bc_V=(-0.15, 0.25), use_gpu=False, return_info=True
    )
    phi_var_req_gpu, info_var_req_gpu = solve_poisson_3d_variable_eps(
        rho, 2.5, kappa_var, bc="dirichlet_z", phi_z_bc_V=(-0.15, 0.25), use_gpu=True, return_info=True
    )
    var_cpu_parity = float(np.max(np.abs(phi_var_cpu - phi_var_req_gpu)))

    H_sl = build_cqd_superlattice_hamiltonian((3, 3, 4), bc="dirichlet_z", spinful=True)
    scf_res = solve_self_consistent_poisson_schrodinger(
        H_sl,
        (3, 3, 4),
        4.0,
        kappa=10.0,
        bc="dirichlet_z",
        phi_z_bc_V=(-0.08, 0.08),
        doping_cm3=1e17,
        use_gpu=True,
        max_iter=25,
    )

    return {
        "fft_dirichlet_z_use_gpu_false": info_fft_cpu,
        "fft_dirichlet_z_use_gpu_true": info_fft_req_gpu,
        "fft_cpu_vs_req_gpu_max_diff_V": fft_cpu_parity,
        "xp_dst2_ortho_vs_scipy_max_diff": dst_parity,
        "xp_idst2_ortho_roundtrip_max_diff": idst_roundtrip_err,
        "variable_eps_dirichlet_z_use_gpu_false": info_var_cpu,
        "variable_eps_dirichlet_z_use_gpu_true": info_var_req_gpu,
        "variable_eps_cpu_vs_req_gpu_max_diff_V": var_cpu_parity,
        "scf_dirichlet_z_use_gpu_true": {
            "converged": scf_res.converged,
            "requested_backend": scf_res.requested_backend,
            "executed_backend": scf_res.executed_backend,
            "cpu_fallback": scf_res.cpu_fallback,
            "boundary_condition": scf_res.boundary_condition,
            "quantum_executed_backend": scf_res.diagnostics["quantum_executed_backend"],
            "poisson_executed_backend": scf_res.diagnostics["poisson_executed_backend"],
            "fallback_reason": scf_res.diagnostics["fallback_reason"],
        },
    }


def run_wo4_benchmark(
    *,
    output_path: Optional[Path] = None,
    n_dots_superlattice: int = 8,
    n_queries_per_holdout: int = 2,
) -> Dict[str, Any]:
    out_file = (
        REPO_ROOT / "benchmarks" / "results" / "core_solvers" / "multiscale_3d_defect_breakeven.json"
        if output_path is None
        else Path(output_path)
    )
    t0 = time.perf_counter()
    gate0_cell_report = benchmark_strong_necking_gate0_cell()
    gate0c_report = benchmark_gate0c_holdouts_and_pruning(
        n_dots_superlattice=n_dots_superlattice,
        n_queries_per_holdout=n_queries_per_holdout,
    )
    poisson_report = benchmark_poisson_dirichlet_z_honesty()

    payload: Dict[str, Any] = {
        "schema_version": "v2.4-wo4-multiscale-t0-breakeven",
        "git_head": _git_head(REPO_ROOT),
        "execution_environment": "cpu_deterministic_zero_colab_cu",
        "colab_cu_spent": 0.0,
        "total_benchmark_wall_s": float(time.perf_counter() - t0),
        "strong_necking_gate0_control": gate0_cell_report,
        "gate0c_multiscale_competition_and_pruning": gate0c_report,
        "poisson_3d_dirichlet_z_backend_audit": poisson_report,
    }
    _atomic_write_json(out_file, payload)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Path P3 3D Multiscale Defect & Gate 0C Break-Even Benchmark.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "core_solvers" / "multiscale_3d_defect_breakeven.json",
    )
    parser.add_argument("--n-dots", type=int, default=8)
    parser.add_argument("--n-queries", type=int, default=2)
    args = parser.parse_args(argv)

    report = run_wo4_benchmark(
        output_path=args.output,
        n_dots_superlattice=args.n_dots,
        n_queries_per_holdout=args.n_queries,
    )
    g0c = report["gate0c_multiscale_competition_and_pruning"]
    ctrl = report["strong_necking_gate0_control"]
    print(
        json.dumps(
            {
                "output": str(args.output),
                "gate0_single_pivot_opp_err_meV": ctrl["single_pivot_valence_control"][
                    "opposite_conduction_edge_err_meV"
                ],
                "gate0_multi_pivot_max_ord_err_meV": ctrl["multi_pivot_bordered_schur"][
                    "max_ordered_error_meV"
                ],
                "det_standalone_action": g0c["deterministic_multipivot_schur_nsa"][
                    "gate0c_standalone_result"
                ]["action"],
                "head_to_head_action": g0c["gate0c_head_to_head_competition"]["action"],
                "learned_stage_status": g0c["learned_stage_status"],
                "s1_err_meV": g0c["learned_t0_g1_g3_cold_charged"]["holdouts"]["S1_ID"][
                    "full_3d_max_ordered_error_meV"
                ],
                "s2_err_meV": g0c["learned_t0_g1_g3_cold_charged"]["holdouts"]["S2_OOD_STRONG_NECK"][
                    "full_3d_max_ordered_error_meV"
                ],
                "s3_err_meV": g0c["learned_t0_g1_g3_cold_charged"]["holdouts"]["S3_FOREIGN_CARD"][
                    "full_3d_max_ordered_error_meV"
                ],
                "s3_foreign_fallback_rate": g0c["learned_t0_g1_g3_cold_charged"]["holdouts"][
                    "S3_FOREIGN_CARD"
                ]["foreign_card_fallback_rate"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
