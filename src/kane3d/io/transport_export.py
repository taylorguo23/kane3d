"""Standardized Tamper-Evident CQD Transport & Release Bundle Exporter (kane3d.bundle.v2).

Writes and cryptographically verifies self-contained transport bundles linking
downfolded Wannier-patch CQD Hamiltonians and self-consistent 3D electrostatics
to downstream quantum transport solvers (Kubo-Greenwood, NEGF, KMC):

Bundle directory layout (``schema_version = "kane3d.bundle.v2"``)
-----------------------------------------------------------------
- ``transport_arrays.npz``: compressed NumPy archive containing:
    * ``H_onsite``: ``(N_dots, n_orb, n_orb)`` complex128 onsite Wannier blocks ``H_on^(q)``
    * ``edge_src`` / ``edge_dst``: ``(N_edges,)`` int64 directed dot neighbor indices
    * ``edge_shift`` (optional): ``(N_edges, 3)`` int64 periodic supercell shifts ``R_pq``
    * ``T_coupling``: ``(N_edges, n_orb, n_orb)`` complex128 inter-dot coupling blocks ``T_pq``
    * ``v_eff`` (optional): downfolded velocity matrices ``v_eff`` in eV*nm (or eV*A)
    * ``U_charging_eV``: ``(N_dots,)`` float64 per-dot charging energies ``U_c`` in eV
    * ``phi_electrostatic_V``: ``(N_dots,)`` or ``(nx, ny, nz)`` float64 converged 3D potentials
    * optional auxiliary arrays (``dot_positions_nm``, ``n_electron_cm3``, ``p_hole_cm3``,
      ``time_reversal_U``)
- ``metadata.json``: canonical JSON containing ``schema_version``, dimensions,
  parameter-card DOI provenance, Kramers/Hermiticity error metrics, downfolding
  MAE, and electrostatics convergence provenance.
- ``manifest_sha256.json``: tamper-evident SHA-256 checksums and exact byte sizes
  for every file in the bundle plus a self-verifying ``manifest_payload_sha256``
  digest so any single-byte mutation anywhere in the bundle fails verification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy

import kane3d

TRANSPORT_BUNDLE_SCHEMA_VERSION: str = "kane3d.bundle.v2"

_REQUIRED_BUNDLE_FILES: Tuple[str, ...] = (
    "transport_arrays.npz",
    "metadata.json",
    "manifest_sha256.json",
)


class VerificationError(ValueError):
    """Raised when a ``kane3d.bundle.v2`` transport bundle fails integrity or symmetry checks."""

    def __init__(self, message: str, *, report: Optional["TransportBundleVerificationResult"] = None) -> None:
        super().__init__(message)
        self.report = report
        self.failures: List[str] = list(report.failures) if report is not None else [message]


@dataclass
class TransportBundleVerificationResult:
    """Structured result returned by ``verify_cqd_transport_bundle``."""

    passed: bool
    bundle_dir: str
    schema_version: str
    sha256_ok: bool
    hermiticity_ok: bool
    kramers_ok: bool
    max_hermiticity_error: float
    max_coupling_adjoint_error: float
    max_velocity_hermiticity_error: float
    max_kramers_error: float
    max_trs_operator_error: float
    checked_files: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    checks: Dict[str, Any] = field(default_factory=dict)
    failures: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize verification report to a plain JSON-compatible dictionary."""
        return {
            "passed": bool(self.passed),
            "bundle_dir": self.bundle_dir,
            "schema_version": self.schema_version,
            "sha256_ok": bool(self.sha256_ok),
            "hermiticity_ok": bool(self.hermiticity_ok),
            "kramers_ok": bool(self.kramers_ok),
            "max_hermiticity_error": float(self.max_hermiticity_error),
            "max_coupling_adjoint_error": float(self.max_coupling_adjoint_error),
            "max_velocity_hermiticity_error": float(self.max_velocity_hermiticity_error),
            "max_kramers_error": float(self.max_kramers_error),
            "max_trs_operator_error": float(self.max_trs_operator_error),
            "checked_files": dict(self.checked_files),
            "checks": dict(self.checks),
            "failures": list(self.failures),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


# ---------------------------------------------------------------------------
# Internal Hashing, JSON & Symmetry Utilities
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_canonical_json(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else str(val)
    if isinstance(obj, (complex, np.complexfloating)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_jsonable(obj.to_dict())
    return str(obj)


def default_time_reversal_unitary(n_orb: int) -> np.ndarray:
    """Return canonical spin-1/2 time-reversal unitary ``U_TR = I_{n_orb/2} kron (-i sigma_y)``.

    Matches ``kane3d``'s spin-interleaved convention ``(orb_0 up, orb_0 dn, ...)``
    where ``Theta = U_TR * K`` satisfies ``U_TR^H U_TR = I`` and ``U_TR U_TR^* = -I``.
    """
    n_o = int(n_orb)
    if n_o <= 0 or (n_o % 2 != 0):
        raise ValueError(f"Spinful time-reversal unitary requires even n_orb > 0, got {n_orb}.")
    minus_i_sy = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.complex128)
    return np.kron(np.eye(n_o // 2, dtype=np.complex128), minus_i_sy)


def _check_block_symmetries(
    H_onsite: np.ndarray,
    T_coupling: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    *,
    edge_shift: Optional[np.ndarray] = None,
    v_eff: Optional[np.ndarray] = None,
    spinful: bool = True,
    time_reversal_U: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact Hermiticity, adjoint, and Kramers/TRS symmetry errors across all blocks."""
    H_on = np.asarray(H_onsite, dtype=np.complex128)
    T_c = np.asarray(T_coupling, dtype=np.complex128)
    src = np.asarray(edge_src, dtype=np.int64).reshape(-1)
    dst = np.asarray(edge_dst, dtype=np.int64).reshape(-1)

    if H_on.ndim != 3 or H_on.shape[1] != H_on.shape[2]:
        raise ValueError(f"H_onsite must have shape (N_dots, n_orb, n_orb), got {H_on.shape}.")
    n_dots, n_orb, _ = H_on.shape
    if T_c.ndim != 3 or T_c.shape[1:] != (n_orb, n_orb):
        raise ValueError(f"T_coupling must have shape (N_edges, {n_orb}, {n_orb}), got {T_c.shape}.")
    n_edges = T_c.shape[0]
    if src.shape != (n_edges,) or dst.shape != (n_edges,):
        raise ValueError(
            f"edge_src {src.shape} and edge_dst {dst.shape} must have length N_edges={n_edges}."
        )

    # 1. Onsite Hermiticity: max_q ||H_on^(q) - (H_on^(q))^H||_max
    if n_dots > 0:
        herm_err = float(np.max(np.abs(H_on - np.swapaxes(H_on.conj(), -1, -2))))
    else:
        herm_err = 0.0

    # 2. Coupling adjoint consistency: for paired edges (p->q, R) and (q->p, -R), check T_qp == T_pq^H
    coupling_adj_err = 0.0
    n_paired_edges = 0
    if n_edges > 0:
        shifts = (
            np.zeros((n_edges, 3), dtype=np.int64)
            if edge_shift is None
            else np.asarray(edge_shift, dtype=np.int64).reshape(n_edges, 3)
        )
        edge_lookup: Dict[Tuple[int, int, int, int, int], int] = {}
        for idx in range(n_edges):
            key = (int(src[idx]), int(dst[idx]), int(shifts[idx, 0]), int(shifts[idx, 1]), int(shifts[idx, 2]))
            edge_lookup[key] = idx
        for idx in range(n_edges):
            rev_key = (
                int(dst[idx]),
                int(src[idx]),
                -int(shifts[idx, 0]),
                -int(shifts[idx, 1]),
                -int(shifts[idx, 2]),
            )
            rev_idx = edge_lookup.get(rev_key)
            if rev_idx is not None:
                n_paired_edges += 1
                err = float(np.max(np.abs(T_c[rev_idx] - T_c[idx].conj().T)))
                if err > coupling_adj_err:
                    coupling_adj_err = err

    # 3. Velocity Hermiticity (supports (3, N_dots, n_orb, n_orb), (3, D, D), or (N_edges, 3, n_orb, n_orb))
    vel_herm_err = 0.0
    vel_trs_odd_err: Optional[float] = None
    v_arr = None if v_eff is None else np.asarray(v_eff, dtype=np.complex128)
    if v_arr is not None and v_arr.size > 0:
        if v_arr.ndim == 4 and v_arr.shape[0] == 3 and v_arr.shape[2] == v_arr.shape[3]:
            vel_herm_err = float(np.max(np.abs(v_arr - np.swapaxes(v_arr.conj(), -1, -2))))
        elif v_arr.ndim == 3 and v_arr.shape[0] == 3 and v_arr.shape[1] == v_arr.shape[2]:
            vel_herm_err = float(np.max(np.abs(v_arr - np.swapaxes(v_arr.conj(), -1, -2))))
        elif v_arr.ndim == 4 and v_arr.shape[1] == 3 and v_arr.shape[0] == n_edges and v_arr.shape[2] == n_orb:
            # Directed-edge velocity blocks: check adjoint consistency v_alpha(q->p) == v_alpha(p->q)^H
            shifts = (
                np.zeros((n_edges, 3), dtype=np.int64)
                if edge_shift is None
                else np.asarray(edge_shift, dtype=np.int64).reshape(n_edges, 3)
            )
            edge_lookup_v: Dict[Tuple[int, int, int, int, int], int] = {
                (int(src[i]), int(dst[i]), int(shifts[i, 0]), int(shifts[i, 1]), int(shifts[i, 2])): i
                for i in range(n_edges)
            }
            for i in range(n_edges):
                rev = edge_lookup_v.get(
                    (int(dst[i]), int(src[i]), -int(shifts[i, 0]), -int(shifts[i, 1]), -int(shifts[i, 2]))
                )
                if rev is not None:
                    err = float(np.max(np.abs(v_arr[rev] - np.swapaxes(v_arr[i].conj(), -1, -2))))
                    if err > vel_herm_err:
                        vel_herm_err = err
        else:
            raise ValueError(
                f"v_eff shape {v_arr.shape} not recognized; expected (3, N_dots, n_orb, n_orb), "
                f"(3, D, D), or (N_edges, 3, n_orb, n_orb)."
            )

    # 4. Kramers & Time-Reversal Symmetry (TRS)
    max_kramers_err = 0.0
    max_trs_op_err = 0.0
    u_tr_valid = True
    u_tr_msg = ""

    if spinful:
        if n_orb % 2 != 0:
            u_tr_valid = False
            u_tr_msg = f"spinful=True requires even n_orb, got n_orb={n_orb}."
            max_kramers_err = math.inf
            max_trs_op_err = math.inf
        else:
            U_tr = (
                default_time_reversal_unitary(n_orb)
                if time_reversal_U is None
                else np.asarray(time_reversal_U, dtype=np.complex128)
            )
            if U_tr.shape != (n_orb, n_orb):
                u_tr_valid = False
                u_tr_msg = f"time_reversal_U has shape {U_tr.shape}, expected ({n_orb}, {n_orb})."
                max_kramers_err = math.inf
                max_trs_op_err = math.inf
            else:
                # Verify U_TR is unitary and antisymmetric (Theta^2 = U_TR U_TR^* = -I)
                unitarity_err = float(np.max(np.abs(U_tr.conj().T @ U_tr - np.eye(n_orb))))
                theta2_err = float(np.max(np.abs(U_tr @ U_tr.conj() + np.eye(n_orb))))
                if unitarity_err > 1e-12 or theta2_err > 1e-12:
                    u_tr_valid = False
                    u_tr_msg = (
                        f"Invalid spinful time_reversal_U: unitarity_err={unitarity_err:.3e}, "
                        f"||U U* + I||={theta2_err:.3e}."
                    )
                    max_kramers_err = math.inf
                    max_trs_op_err = math.inf
                else:
                    U_tr_dag = U_tr.conj().T
                    # Onsite TRS operator error & exact Kramers doublet splitting
                    for q in range(n_dots):
                        Hq = H_on[q]
                        trs_q = float(np.max(np.abs(U_tr @ Hq.conj() @ U_tr_dag - Hq)))
                        if trs_q > max_trs_op_err:
                            max_trs_op_err = trs_q
                        Hq_herm = 0.5 * (Hq + Hq.conj().T)
                        evals = np.linalg.eigvalsh(Hq_herm)
                        doublet_split = float(np.max(np.abs(evals[1::2] - evals[0::2])))
                        if doublet_split > max_kramers_err:
                            max_kramers_err = doublet_split

                    # Inter-dot coupling TRS operator error: Theta T_pq Theta^-1 == T_pq
                    for e in range(n_edges):
                        Te = T_c[e]
                        trs_e = float(np.max(np.abs(U_tr @ Te.conj() @ U_tr_dag - Te)))
                        if trs_e > max_trs_op_err:
                            max_trs_op_err = trs_e

                    # Optional diagnostic: velocity TRS-oddness Theta v Theta^-1 == -v
                    if v_arr is not None and v_arr.ndim == 4 and v_arr.shape[2:] == (n_orb, n_orb):
                        flat_v = v_arr.reshape(-1, n_orb, n_orb)
                        vel_trs_odd_err = float(
                            max(
                                (float(np.max(np.abs(U_tr @ blk.conj() @ U_tr_dag + blk))) for blk in flat_v),
                                default=0.0,
                            )
                        )
    else:
        # Spinless TRS: real-space blocks are real (H == H^*)
        if n_dots > 0:
            max_trs_op_err = float(np.max(np.abs(H_on.imag)))
        if n_edges > 0:
            max_trs_op_err = max(max_trs_op_err, float(np.max(np.abs(T_c.imag))))
        max_kramers_err = 0.0

    return {
        "max_hermiticity_error": herm_err,
        "max_coupling_adjoint_error": coupling_adj_err,
        "max_velocity_hermiticity_error": vel_herm_err,
        "max_kramers_error": max_kramers_err,
        "max_trs_operator_error": max_trs_op_err,
        "velocity_trs_odd_error": vel_trs_odd_err,
        "n_paired_edges": n_paired_edges,
        "u_tr_valid": u_tr_valid,
        "u_tr_msg": u_tr_msg,
    }


# ---------------------------------------------------------------------------
# Public Exporter, Verifier, and Loader (kane3d.bundle.v2)
# ---------------------------------------------------------------------------

def export_cqd_transport_bundle(
    out_dir: Union[str, Path],
    *,
    H_onsite: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    T_coupling: np.ndarray,
    U_charging_eV: np.ndarray,
    phi_electrostatic_V: np.ndarray,
    v_eff: Optional[np.ndarray] = None,
    edge_shift: Optional[np.ndarray] = None,
    dot_positions_nm: Optional[np.ndarray] = None,
    n_electron_cm3: Optional[np.ndarray] = None,
    p_hole_cm3: Optional[np.ndarray] = None,
    grid_shape: Optional[Tuple[int, int, int]] = None,
    spinful: Optional[bool] = None,
    time_reversal_U: Optional[np.ndarray] = None,
    parameter_card_doi: Union[str, Sequence[str]] = "",
    material_system: str = "",
    downfolding_mae_eV: Optional[float] = None,
    bulk_kramers_error_eV: Optional[float] = None,
    bulk_provenance: Optional[Mapping[str, Any]] = None,
    electrostatics_provenance: Optional[Mapping[str, Any]] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Export a standardized, tamper-evident ``kane3d.bundle.v2`` transport bundle.

    Writes ``transport_arrays.npz``, ``metadata.json``, and ``manifest_sha256.json``
    inside ``out_dir``.

    Parameters
    ----------
    out_dir : str or Path
        Target bundle directory (created if it does not exist).
    H_onsite : (N_dots, n_orb, n_orb) complex ndarray
        Compressed Wannier-patch onsite Hamiltonian blocks ``H_on^(q)`` in eV.
    edge_src : (N_edges,) int ndarray
        Source dot index ``p`` for each neighbor coupling edge.
    edge_dst : (N_edges,) int ndarray
        Destination dot index ``q`` for each neighbor coupling edge.
    T_coupling : (N_edges, n_orb, n_orb) complex ndarray
        Neighbor inter-dot coupling blocks ``T_pq`` in eV.
    U_charging_eV : (N_dots,) or 3D float ndarray
        Per-dot electrostatic charging energies ``U_c`` in eV.
    phi_electrostatic_V : (N_dots,) or 3D float ndarray
        Converged 3D electrostatic potentials ``phi_q`` in Volts.
    v_eff : ndarray, optional
        Downfolded velocity operator matrices ``v_eff = (v_x, v_y, v_z)`` of shape
        ``(3, N_dots, n_orb, n_orb)``, ``(3, D, D)``, or ``(N_edges, 3, n_orb, n_orb)``.
    edge_shift : (N_edges, 3) int ndarray, optional
        Supercell lattice translation vector ``R_pq`` for periodic neighbor couplings.
    dot_positions_nm : (N_dots, 3) float ndarray, optional
        Dot center Cartesian coordinates in nm.
    n_electron_cm3, p_hole_cm3 : ndarray, optional
        Converged electron and hole carrier densities in cm^-3.
    grid_shape : (nx, ny, nz), optional
        3D superlattice grid shape (inferred from ``phi_electrostatic_V`` if 3D).
    spinful : bool, optional
        Whether the Wannier basis is spinful (defaults to True when ``n_orb % 2 == 0``).
    time_reversal_U : (n_orb, n_orb) complex ndarray, optional
        Optional custom unitary part of ``Theta = U_TR K`` stored in the bundle.
    parameter_card_doi : str or sequence of str, default ""
        DOI provenance citation(s) for the bulk/atomistic parameter card.
    material_system : str, default ""
        Human-readable material stack identifier (e.g. ``"HgTe/CdTe CQD superlattice"``).
    downfolding_mae_eV : float, optional
        Mean absolute eigenvalue error (eV) of the Wannier-patch downfolding.
    bulk_kramers_error_eV : float, optional
        Upstream bulk Hamiltonian Kramers splitting error (eV).
    bulk_provenance : mapping, optional
        Additional bulk Hamiltonian / downfolding provenance dictionary.
    electrostatics_provenance : mapping, optional
        Additional 3D Poisson-Schrödinger convergence provenance dictionary.
    extra_metadata : mapping, optional
        Arbitrary user metadata stored in ``metadata.json``.

    Returns
    -------
    Path
        Path to the created bundle directory.
    """
    H_on = np.asarray(H_onsite, dtype=np.complex128)
    if H_on.ndim != 3 or H_on.shape[1] != H_on.shape[2]:
        raise ValueError(f"H_onsite must have shape (N_dots, n_orb, n_orb), got {H_on.shape}.")
    n_dots, n_orb, _ = H_on.shape

    src = np.asarray(edge_src, dtype=np.int64).reshape(-1)
    dst = np.asarray(edge_dst, dtype=np.int64).reshape(-1)
    T_c = np.asarray(T_coupling, dtype=np.complex128)
    if T_c.ndim != 3 or T_c.shape[1:] != (n_orb, n_orb):
        raise ValueError(f"T_coupling must have shape (N_edges, {n_orb}, {n_orb}), got {T_c.shape}.")
    n_edges = T_c.shape[0]
    if src.shape != (n_edges,) or dst.shape != (n_edges,):
        raise ValueError(
            f"edge_src {src.shape} and edge_dst {dst.shape} must match N_edges={n_edges}."
        )
    if n_edges > 0 and (np.any(src < 0) or np.any(src >= n_dots) or np.any(dst < 0) or np.any(dst >= n_dots)):
        raise ValueError(f"edge_src/edge_dst indices out of range [0, {n_dots}).")

    u_c = np.asarray(U_charging_eV, dtype=np.float64)
    if u_c.size != n_dots:
        raise ValueError(f"U_charging_eV size ({u_c.size}) != N_dots ({n_dots}).")
    phi = np.asarray(phi_electrostatic_V, dtype=np.float64)
    if phi.size != n_dots:
        raise ValueError(f"phi_electrostatic_V size ({phi.size}) != N_dots ({n_dots}).")
    if grid_shape is None and phi.ndim == 3:
        grid_shape = (int(phi.shape[0]), int(phi.shape[1]), int(phi.shape[2]))

    is_spinful = (n_orb % 2 == 0) if spinful is None else bool(spinful)

    sym = _check_block_symmetries(
        H_on,
        T_c,
        src,
        dst,
        edge_shift=edge_shift,
        v_eff=v_eff,
        spinful=is_spinful,
        time_reversal_U=time_reversal_U,
    )

    npz_payload: Dict[str, np.ndarray] = {
        "H_onsite": H_on,
        "edge_src": src,
        "edge_dst": dst,
        "T_coupling": T_c,
        "U_charging_eV": u_c,
        "phi_electrostatic_V": phi,
    }
    if edge_shift is not None:
        sh = np.asarray(edge_shift, dtype=np.int64).reshape(n_edges, 3)
        npz_payload["edge_shift"] = sh
    if v_eff is not None:
        npz_payload["v_eff"] = np.asarray(v_eff, dtype=np.complex128)
    if dot_positions_nm is not None:
        pos = np.asarray(dot_positions_nm, dtype=np.float64)
        if pos.shape != (n_dots, 3):
            raise ValueError(f"dot_positions_nm must have shape ({n_dots}, 3), got {pos.shape}.")
        npz_payload["dot_positions_nm"] = pos
    if n_electron_cm3 is not None:
        npz_payload["n_electron_cm3"] = np.asarray(n_electron_cm3, dtype=np.float64)
    if p_hole_cm3 is not None:
        npz_payload["p_hole_cm3"] = np.asarray(p_hole_cm3, dtype=np.float64)
    if time_reversal_U is not None:
        npz_payload["time_reversal_U"] = np.asarray(time_reversal_U, dtype=np.complex128)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    arrays_path = out_path / "transport_arrays.npz"
    np.savez_compressed(arrays_path, **npz_payload)

    kramers_reported = float(max(sym["max_kramers_error"], sym["max_trs_operator_error"]))
    if bulk_kramers_error_eV is not None:
        kramers_reported = max(kramers_reported, float(bulk_kramers_error_eV))

    metadata: Dict[str, Any] = {
        "schema_version": TRANSPORT_BUNDLE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "software": {
            "kane3d": getattr(kane3d, "__version__", "2.0.0"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "dimensions": {
            "n_dots": int(n_dots),
            "n_orb": int(n_orb),
            "n_edges": int(n_edges),
            "grid_shape": list(grid_shape) if grid_shape is not None else None,
            "spinful": bool(is_spinful),
            "has_velocity": v_eff is not None,
        },
        "provenance": {
            "material_system": str(material_system),
            "parameter_card_doi": _to_jsonable(parameter_card_doi),
            "kramers_error_eV": kramers_reported,
            "block_kramers_doublet_error_eV": float(sym["max_kramers_error"]),
            "block_trs_operator_error_eV": float(sym["max_trs_operator_error"]),
            "hermiticity_error_eV": float(sym["max_hermiticity_error"]),
            "coupling_adjoint_error_eV": float(sym["max_coupling_adjoint_error"]),
            "velocity_hermiticity_error": float(sym["max_velocity_hermiticity_error"]),
            "velocity_trs_odd_error": (
                None if sym["velocity_trs_odd_error"] is None else float(sym["velocity_trs_odd_error"])
            ),
            "bulk_kramers_error_eV": None if bulk_kramers_error_eV is None else float(bulk_kramers_error_eV),
            "downfolding_mae_eV": None if downfolding_mae_eV is None else float(downfolding_mae_eV),
            "bulk_provenance": _to_jsonable(dict(bulk_provenance)) if bulk_provenance is not None else {},
            "electrostatics_provenance": (
                _to_jsonable(dict(electrostatics_provenance)) if electrostatics_provenance is not None else {}
            ),
        },
        "arrays_index": {
            k: {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            for k, arr in sorted(npz_payload.items())
        },
        "extra_metadata": _to_jsonable(dict(extra_metadata)) if extra_metadata is not None else {},
    }

    metadata_path = out_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    tracked_files = ("metadata.json", "transport_arrays.npz")
    files_manifest: Dict[str, Dict[str, Any]] = {}
    for rel_name in tracked_files:
        fpath = out_path / rel_name
        files_manifest[rel_name] = {
            "sha256": _sha256_file(fpath),
            "size_bytes": int(fpath.stat().st_size),
        }

    manifest_body: Dict[str, Any] = {
        "schema_version": TRANSPORT_BUNDLE_SCHEMA_VERSION,
        "hash_algorithm": "sha256",
        "files": files_manifest,
    }
    manifest_payload_sha256 = _sha256_canonical_json(manifest_body)
    manifest = dict(manifest_body)
    manifest["manifest_payload_sha256"] = manifest_payload_sha256

    manifest_path = out_path / "manifest_sha256.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def verify_cqd_transport_bundle(
    bundle_dir: Union[str, Path],
    *,
    hermiticity_tol: float = 1e-12,
    kramers_tol: float = 1e-11,
    raise_on_error: bool = False,
) -> TransportBundleVerificationResult:
    """Cryptographically and physically verify a ``kane3d.bundle.v2`` transport bundle.

    Checks:
    1. Presence of ``manifest_sha256.json``, ``metadata.json``, and ``transport_arrays.npz``.
    2. Self-consistency of ``manifest_sha256.json`` via ``manifest_payload_sha256``.
    3. Exact byte length and SHA-256 digest of every tracked payload file.
    4. Exact ``schema_version == "kane3d.bundle.v2"`` and array schema integrity.
    5. Hermiticity of onsite blocks ``H_onsite``, adjoint consistency of reciprocal
       coupling blocks ``T_coupling``, and Hermiticity of velocity matrices ``v_eff``
       (all ``< hermiticity_tol``, default ``1e-12``).
    6. Kramers doublet degeneracy and time-reversal operator symmetry ``Theta H Theta^-1 = H``
       across all exported spinful blocks (``< kramers_tol``, default ``1e-11``).

    Parameters
    ----------
    bundle_dir : str or Path
        Directory containing a ``kane3d.bundle.v2`` transport bundle.
    hermiticity_tol : float, default 1e-12
        Maximum allowed Hermiticity / adjoint error in eV.
    kramers_tol : float, default 1e-11
        Maximum allowed Kramers splitting / TRS operator error in eV.
    raise_on_error : bool, default False
        If True, raises ``VerificationError`` immediately when any check fails.

    Returns
    -------
    TransportBundleVerificationResult
    """
    bdir = Path(bundle_dir)
    failures: List[str] = []
    checks: Dict[str, Any] = {}
    checked_files: Dict[str, Dict[str, Any]] = {}
    schema_version = ""

    def _finish(
        *,
        sha_ok: bool,
        herm_ok: bool,
        kram_ok: bool,
        max_h: float = math.inf,
        max_adj: float = math.inf,
        max_vh: float = math.inf,
        max_k: float = math.inf,
        max_trs: float = math.inf,
    ) -> TransportBundleVerificationResult:
        passed = bool(sha_ok and herm_ok and kram_ok and not failures)
        res = TransportBundleVerificationResult(
            passed=passed,
            bundle_dir=str(bdir),
            schema_version=schema_version,
            sha256_ok=bool(sha_ok),
            hermiticity_ok=bool(herm_ok),
            kramers_ok=bool(kram_ok),
            max_hermiticity_error=float(max_h),
            max_coupling_adjoint_error=float(max_adj),
            max_velocity_hermiticity_error=float(max_vh),
            max_kramers_error=float(max_k),
            max_trs_operator_error=float(max_trs),
            checked_files=checked_files,
            checks=checks,
            failures=failures,
        )
        if raise_on_error and not passed:
            raise VerificationError(
                f"Transport bundle verification failed for {bdir}: " + "; ".join(failures),
                report=res,
            )
        return res

    # 1. File presence
    for fname in _REQUIRED_BUNDLE_FILES:
        if not (bdir / fname).is_file():
            failures.append(f"Missing required bundle file: {fname}")
    if failures:
        checks["files_present"] = {"passed": False}
        return _finish(sha_ok=False, herm_ok=False, kram_ok=False)
    checks["files_present"] = {"passed": True}

    # 2. Parse & self-verify manifest_sha256.json
    manifest_path = bdir / "manifest_sha256.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest_sha256.json root must be a JSON object.")
    except Exception as exc:
        failures.append(f"Corrupt manifest_sha256.json: {exc}")
        checks["manifest_self_sha256"] = {"passed": False, "error": str(exc)}
        return _finish(sha_ok=False, herm_ok=False, kram_ok=False)

    schema_version = str(manifest.get("schema_version", ""))
    if schema_version != TRANSPORT_BUNDLE_SCHEMA_VERSION:
        failures.append(
            f"Unsupported manifest schema_version {schema_version!r}; expected {TRANSPORT_BUNDLE_SCHEMA_VERSION!r}."
        )

    expected_self_sha = manifest.get("manifest_payload_sha256")
    manifest_body = {k: v for k, v in manifest.items() if k != "manifest_payload_sha256"}
    actual_self_sha = _sha256_canonical_json(manifest_body)
    self_sha_ok = isinstance(expected_self_sha, str) and (actual_self_sha == expected_self_sha)
    checks["manifest_self_sha256"] = {
        "passed": self_sha_ok,
        "expected": expected_self_sha,
        "actual": actual_self_sha,
    }
    if not self_sha_ok:
        failures.append(
            f"manifest_sha256.json self-digest mismatch: expected {expected_self_sha}, got {actual_self_sha}."
        )

    # 3. Verify every tracked file's byte size and SHA-256 digest
    files_spec = manifest.get("files")
    all_files_sha_ok = self_sha_ok and isinstance(files_spec, dict)
    if not isinstance(files_spec, dict):
        failures.append("manifest_sha256.json is missing 'files' digest mapping.")
        all_files_sha_ok = False
    else:
        for req in ("metadata.json", "transport_arrays.npz"):
            if req not in files_spec:
                failures.append(f"manifest_sha256.json does not cover required file '{req}'.")
                all_files_sha_ok = False
        for rel_name, entry in sorted(files_spec.items()):
            fpath = bdir / rel_name
            if not fpath.is_file():
                all_files_sha_ok = False
                checked_files[rel_name] = {"passed": False, "error": "missing"}
                failures.append(f"Tracked file missing: {rel_name}")
                continue
            exp_sha = entry.get("sha256") if isinstance(entry, dict) else None
            exp_size = entry.get("size_bytes") if isinstance(entry, dict) else None
            act_sha = _sha256_file(fpath)
            act_size = int(fpath.stat().st_size)
            size_ok = (exp_size is None) or (int(exp_size) == act_size)
            digest_ok = isinstance(exp_sha, str) and (act_sha == exp_sha)
            f_ok = size_ok and digest_ok
            checked_files[rel_name] = {
                "passed": f_ok,
                "expected_sha256": exp_sha,
                "actual_sha256": act_sha,
                "expected_size_bytes": exp_size,
                "actual_size_bytes": act_size,
            }
            if not f_ok:
                all_files_sha_ok = False
                failures.append(
                    f"SHA-256 tamper detected in '{rel_name}': expected {exp_sha} ({exp_size} B), "
                    f"got {act_sha} ({act_size} B)."
                )

    checks["file_sha256"] = {"passed": all_files_sha_ok}

    # 4. Load metadata.json and transport_arrays.npz for schema & physical symmetry verification
    try:
        metadata = json.loads((bdir / "metadata.json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("metadata.json root must be a JSON object.")
    except Exception as exc:
        failures.append(f"Corrupt metadata.json: {exc}")
        return _finish(sha_ok=all_files_sha_ok, herm_ok=False, kram_ok=False)

    meta_schema = str(metadata.get("schema_version", ""))
    if meta_schema != TRANSPORT_BUNDLE_SCHEMA_VERSION:
        failures.append(
            f"metadata.json schema_version {meta_schema!r} != {TRANSPORT_BUNDLE_SCHEMA_VERSION!r}."
        )

    try:
        with np.load(bdir / "transport_arrays.npz", allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
    except Exception as exc:
        failures.append(f"Corrupt transport_arrays.npz: {exc}")
        return _finish(sha_ok=all_files_sha_ok, herm_ok=False, kram_ok=False)

    required_arrays = (
        "H_onsite",
        "edge_src",
        "edge_dst",
        "T_coupling",
        "U_charging_eV",
        "phi_electrostatic_V",
    )
    missing_arrs = [k for k in required_arrays if k not in arrays]
    if missing_arrs:
        failures.append(f"transport_arrays.npz missing required arrays: {missing_arrs}.")
        return _finish(sha_ok=all_files_sha_ok, herm_ok=False, kram_ok=False)

    dims = metadata.get("dimensions", {})
    n_orb = int(arrays["H_onsite"].shape[1]) if arrays["H_onsite"].ndim == 3 else 0
    is_spinful = bool(dims.get("spinful", (n_orb % 2 == 0)))

    try:
        sym = _check_block_symmetries(
            arrays["H_onsite"],
            arrays["T_coupling"],
            arrays["edge_src"],
            arrays["edge_dst"],
            edge_shift=arrays.get("edge_shift"),
            v_eff=arrays.get("v_eff"),
            spinful=is_spinful,
            time_reversal_U=arrays.get("time_reversal_U"),
        )
    except Exception as exc:
        failures.append(f"Array shape / symmetry verification error: {exc}")
        return _finish(sha_ok=all_files_sha_ok, herm_ok=False, kram_ok=False)

    max_h = float(sym["max_hermiticity_error"])
    max_adj = float(sym["max_coupling_adjoint_error"])
    max_vh = float(sym["max_velocity_hermiticity_error"])
    max_k = float(sym["max_kramers_error"])
    max_trs = float(sym["max_trs_operator_error"])

    herm_ok = (
        math.isfinite(max_h)
        and (max_h < hermiticity_tol)
        and math.isfinite(max_adj)
        and (max_adj < hermiticity_tol)
        and math.isfinite(max_vh)
        and (max_vh < hermiticity_tol)
    )
    checks["hermiticity"] = {
        "passed": herm_ok,
        "max_onsite_error": max_h,
        "max_coupling_adjoint_error": max_adj,
        "max_velocity_error": max_vh,
        "tolerance": float(hermiticity_tol),
    }
    if not herm_ok:
        failures.append(
            f"Hermiticity check failed (tol={hermiticity_tol:.1e}): "
            f"onsite={max_h:.3e}, coupling_adj={max_adj:.3e}, velocity={max_vh:.3e}."
        )

    kram_ok = (
        bool(sym["u_tr_valid"])
        and math.isfinite(max_k)
        and (max_k < kramers_tol)
        and math.isfinite(max_trs)
        and (max_trs < kramers_tol)
    )
    checks["kramers"] = {
        "passed": kram_ok,
        "spinful": is_spinful,
        "max_kramers_doublet_error_eV": max_k,
        "max_trs_operator_error_eV": max_trs,
        "tolerance_eV": float(kramers_tol),
    }
    if not kram_ok:
        detail = sym["u_tr_msg"] or f"doublet={max_k:.3e}, trs_op={max_trs:.3e}"
        failures.append(f"Kramers symmetry check failed (tol={kramers_tol:.1e}): {detail}.")

    return _finish(
        sha_ok=all_files_sha_ok,
        herm_ok=herm_ok,
        kram_ok=kram_ok,
        max_h=max_h,
        max_adj=max_adj,
        max_vh=max_vh,
        max_k=max_k,
        max_trs=max_trs,
    )


def extract_supercrystal_subarray_for_bundle(
    asm: Any,
    *,
    grid_shape: Optional[Tuple[int, int, int]] = None,
    sub_shape: Tuple[int, int, int] = (4, 4, 4),
    phi_3d: Optional[np.ndarray] = None,
    origin: Tuple[int, int, int] = (0, 0, 0),
    charging_energy_eV: Union[float, np.ndarray] = 0.04,
    spacing_nm: Optional[Union[float, Sequence[float]]] = None,
    include_reciprocal_edges: bool = True,
) -> Dict[str, Any]:
    """Slice a contiguous 3D sub-array from an assembled Track B supercrystal for ``kane3d.bundle.v2``.

    Extracts genuine downfolded/LoRA ``H_onsite`` blocks, 3D nearest-neighbor
    ``edge_src``/``edge_dst``/``edge_shift`` indices, reciprocal ``T_coupling``
    matrices (``T_qp = T_pq^H``), optional downfolded velocity blocks ``v_eff``,
    and the matching 3D Poisson electrostatic potential slice ``phi_electrostatic_V``
    directly out of a ``SuperlatticeAssemblyResult`` (or ``WannierPatchSuperlattice``).

    The returned dictionary unpacks directly into ``export_cqd_transport_bundle(out_dir, **sub)``.
    """
    sl = getattr(asm, "superlattice", None)
    if sl is None:
        sl = asm
    for attr in ("onsite_blocks", "edge_src", "edge_dst", "coupling_blocks"):
        if not hasattr(sl, attr):
            raise TypeError(
                f"Expected SuperlatticeAssemblyResult or WannierPatchSuperlattice with '{attr}', "
                f"got {type(asm).__name__}."
            )

    ons_all = np.asarray(sl.onsite_blocks, dtype=np.complex128)
    if ons_all.ndim != 3 or ons_all.shape[1] != ons_all.shape[2]:
        raise ValueError(f"Expected onsite_blocks shape (N_qd, m, m), got {ons_all.shape}.")
    n_qd, m, _ = ons_all.shape

    raw_parent = grid_shape if grid_shape is not None else getattr(sl, "grid_shape", None)
    if raw_parent is None or len(raw_parent) != 3:
        raise ValueError(
            f"extract_supercrystal_subarray_for_bundle requires a 3D grid_shape (Nx, Ny, Nz), got {raw_parent!r}."
        )
    parent_shape = (int(raw_parent[0]), int(raw_parent[1]), int(raw_parent[2]))
    if any(x <= 0 for x in parent_shape) or int(np.prod(parent_shape)) != n_qd:
        raise ValueError(f"grid_shape={parent_shape} product != N_qd={n_qd}.")

    if len(sub_shape) != 3 or len(origin) != 3:
        raise ValueError(f"sub_shape {sub_shape!r} and origin {origin!r} must be 3-tuples.")
    sub = (int(sub_shape[0]), int(sub_shape[1]), int(sub_shape[2]))
    orig = (int(origin[0]), int(origin[1]), int(origin[2]))
    for ax in range(3):
        if sub[ax] < 1 or orig[ax] < 0 or orig[ax] + sub[ax] > parent_shape[ax]:
            raise ValueError(
                f"Sub-array slice origin={orig}, sub_shape={sub} out of bounds for grid_shape={parent_shape}."
            )

    ox, oy, oz = orig
    sx, sy, sz = sub
    n_sub = sx * sy * sz

    parent_idx_3d = np.arange(n_qd, dtype=np.int64).reshape(parent_shape)
    sub_parent_flat = parent_idx_3d[ox : ox + sx, oy : oy + sy, oz : oz + sz].reshape(-1)

    old_to_new = np.full(n_qd, -1, dtype=np.int64)
    old_to_new[sub_parent_flat] = np.arange(n_sub, dtype=np.int64)

    H_onsite_sub = ons_all[sub_parent_flat].copy()

    src_all = np.asarray(sl.edge_src, dtype=np.int64).reshape(-1)
    dst_all = np.asarray(sl.edge_dst, dtype=np.int64).reshape(-1)
    T_all = np.asarray(sl.coupling_blocks, dtype=np.complex128)
    if src_all.size != dst_all.size or T_all.shape != (src_all.size, m, m):
        raise ValueError(
            f"Incompatible edge arrays on assembly: src={src_all.shape}, dst={dst_all.shape}, T={T_all.shape}."
        )

    vel_cpl = getattr(sl, "velocity_couplings", None)
    vel_ons = getattr(sl, "velocity_onsite", None)
    vel_axes = getattr(sl, "velocity_edge_axes", None)
    has_edge_vel = vel_cpl is not None
    if has_edge_vel:
        vel_cpl_arr = np.asarray(vel_cpl, dtype=np.complex128)
        vel_axes_arr = None if vel_axes is None else np.asarray(vel_axes, dtype=np.int64).reshape(-1)
    else:
        vel_cpl_arr = None
        vel_axes_arr = None

    def _edge_vel_3(edge_idx: int) -> np.ndarray:
        assert vel_cpl_arr is not None
        if vel_cpl_arr.ndim == 4 and vel_cpl_arr.shape[0] == 3:
            return vel_cpl_arr[:, edge_idx].copy()
        if vel_cpl_arr.ndim == 3 and vel_axes_arr is not None:
            out_v = np.zeros((3, m, m), dtype=np.complex128)
            ax_e = int(vel_axes_arr[edge_idx])
            if 0 <= ax_e < 3:
                out_v[ax_e] = vel_cpl_arr[edge_idx]
            return out_v
        raise ValueError(f"Unsupported velocity_couplings shape {vel_cpl_arr.shape}.")

    new_src_all = old_to_new[src_all]
    new_dst_all = old_to_new[dst_all]
    kept_edges = np.flatnonzero((new_src_all >= 0) & (new_dst_all >= 0))

    sub_coords = np.stack(np.unravel_index(np.arange(n_sub, dtype=np.int64), sub), axis=-1)

    src_out: List[int] = []
    dst_out: List[int] = []
    shift_out: List[Tuple[int, int, int]] = []
    T_out: List[np.ndarray] = []
    v_edge_out: List[np.ndarray] = []
    seen_directed: set[Tuple[int, int, int, int, int]] = set()

    # First pass: collect kept parent edges and compute sub-array lattice shifts
    kept_records: List[Tuple[int, int, int, Tuple[int, int, int]]] = []
    for e_idx in kept_edges.tolist():
        p_new = int(new_src_all[e_idx])
        q_new = int(new_dst_all[e_idx])
        diff = sub_coords[q_new] - sub_coords[p_new]
        sh = [0, 0, 0]
        if int(np.sum(np.abs(diff))) != 1:
            # Periodic wrap-around bond along an axis where sub_shape[d] == parent_shape[d] > 2
            nz_axes = [d for d in range(3) if int(diff[d]) != 0]
            if len(nz_axes) == 1:
                d = nz_axes[0]
                if sub[d] == parent_shape[d] and abs(int(diff[d])) == sub[d] - 1:
                    sh[d] = 1 if int(diff[d]) < 0 else -1
        shift_t = (sh[0], sh[1], sh[2])
        key = (p_new, q_new, shift_t[0], shift_t[1], shift_t[2])
        if key in seen_directed and int(np.sum(np.abs(diff))) == 1:
            # Handle n=2 periodic axis where interior (shift=0) and wrap (shift=+-1) share |diff[d]| == 1
            nz_axes = [d for d in range(3) if int(diff[d]) != 0]
            if len(nz_axes) == 1:
                d = nz_axes[0]
                if sub[d] == parent_shape[d] == 2:
                    sh[d] = -1 if int(diff[d]) > 0 else 1
                    shift_t = (sh[0], sh[1], sh[2])
                    key = (p_new, q_new, shift_t[0], shift_t[1], shift_t[2])
        if key not in seen_directed:
            seen_directed.add(key)
            kept_records.append((e_idx, p_new, q_new, shift_t))

    for e_idx, p_new, q_new, shift_t in kept_records:
        T_pq = T_all[e_idx].copy()
        src_out.append(p_new)
        dst_out.append(q_new)
        shift_out.append(shift_t)
        T_out.append(T_pq)
        if has_edge_vel:
            v_pq = _edge_vel_3(e_idx)
            v_edge_out.append(v_pq)

        if include_reciprocal_edges:
            rev_shift = (-shift_t[0], -shift_t[1], -shift_t[2])
            rev_key = (q_new, p_new, rev_shift[0], rev_shift[1], rev_shift[2])
            if rev_key not in seen_directed:
                seen_directed.add(rev_key)
                src_out.append(q_new)
                dst_out.append(p_new)
                shift_out.append(rev_shift)
                T_out.append(T_pq.conj().T.copy())
                if has_edge_vel:
                    v_edge_out.append(np.swapaxes(v_pq.conj(), -1, -2).copy())

    n_edges_sub = len(src_out)
    edge_src_sub = np.asarray(src_out, dtype=np.int64)
    edge_dst_sub = np.asarray(dst_out, dtype=np.int64)
    edge_shift_sub = (
        np.asarray(shift_out, dtype=np.int64).reshape(n_edges_sub, 3)
        if n_edges_sub > 0
        else np.zeros((0, 3), dtype=np.int64)
    )
    T_coupling_sub = (
        np.stack(T_out, axis=0)
        if n_edges_sub > 0
        else np.zeros((0, m, m), dtype=np.complex128)
    )

    v_eff_sub: Optional[np.ndarray] = None
    if has_edge_vel and n_edges_sub > 0:
        v_eff_sub = np.stack(v_edge_out, axis=0)  # (N_edges_sub, 3, m, m)
    elif vel_ons is not None:
        v_eff_sub = np.asarray(vel_ons[:, sub_parent_flat, :, :], dtype=np.complex128).copy()

    # Slice 3D Poisson electrostatic potential phi_3d cleanly
    if phi_3d is None:
        phi_sub = np.zeros(sub, dtype=np.float64)
    else:
        p_arr = np.asarray(phi_3d, dtype=np.float64)
        if p_arr.ndim == 3:
            if p_arr.shape == sub:
                phi_sub = p_arr.copy()
            elif all(p_arr.shape[d] >= orig[d] + sub[d] for d in range(3)):
                phi_sub = p_arr[ox : ox + sx, oy : oy + sy, oz : oz + sz].copy()
            else:
                raise ValueError(
                    f"phi_3d shape {p_arr.shape} cannot be sliced at origin={orig}, sub_shape={sub}."
                )
        elif p_arr.ndim == 1 and p_arr.size == n_qd:
            phi_sub = p_arr.reshape(parent_shape)[ox : ox + sx, oy : oy + sy, oz : oz + sz].copy()
        elif p_arr.ndim == 1 and p_arr.size == n_sub:
            phi_sub = p_arr.reshape(sub).copy()
        else:
            raise ValueError(
                f"phi_3d shape {p_arr.shape} incompatible with grid_shape={parent_shape} or sub_shape={sub}."
            )

    # Resolve U_charging_eV for sub-array
    u_arr = np.asarray(charging_energy_eV, dtype=np.float64)
    if u_arr.ndim == 0:
        U_sub = np.full(n_sub, float(u_arr), dtype=np.float64)
    elif u_arr.shape == parent_shape:
        U_sub = u_arr[ox : ox + sx, oy : oy + sy, oz : oz + sz].reshape(-1).copy()
    elif u_arr.size == n_qd:
        U_sub = u_arr.reshape(-1)[sub_parent_flat].copy()
    elif u_arr.size == n_sub:
        U_sub = u_arr.reshape(-1).copy()
    else:
        raise ValueError(f"charging_energy_eV shape {u_arr.shape} incompatible with sub_shape={sub}.")

    payload: Dict[str, Any] = {
        "H_onsite": H_onsite_sub,
        "edge_src": edge_src_sub,
        "edge_dst": edge_dst_sub,
        "edge_shift": edge_shift_sub,
        "T_coupling": T_coupling_sub,
        "U_charging_eV": U_sub,
        "phi_electrostatic_V": phi_sub,
        "grid_shape": sub,
    }
    if v_eff_sub is not None:
        payload["v_eff"] = v_eff_sub
    if spacing_nm is not None:
        if np.ndim(spacing_nm) == 0:
            h_vec = np.array([float(spacing_nm)] * 3, dtype=np.float64)
        else:
            h_vec = np.asarray(spacing_nm, dtype=np.float64).reshape(3)
        global_coords = sub_coords.astype(np.float64) + np.asarray(orig, dtype=np.float64)[None, :]
        payload["dot_positions_nm"] = global_coords * h_vec[None, :]

    return payload


def load_cqd_transport_bundle(
    bundle_dir: Union[str, Path],
    *,
    verify: bool = True,
    hermiticity_tol: float = 1e-12,
    kramers_tol: float = 1e-11,
) -> Dict[str, Any]:
    """Load (and optionally cryptographically verify) a ``kane3d.bundle.v2`` transport bundle."""
    bdir = Path(bundle_dir)
    verification = None
    if verify:
        verification = verify_cqd_transport_bundle(
            bdir,
            hermiticity_tol=hermiticity_tol,
            kramers_tol=kramers_tol,
            raise_on_error=True,
        )

    metadata = json.loads((bdir / "metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((bdir / "manifest_sha256.json").read_text(encoding="utf-8"))
    with np.load(bdir / "transport_arrays.npz", allow_pickle=False) as npz:
        arrays = {key: npz[key] for key in npz.files}

    return {
        "bundle_dir": str(bdir),
        "schema_version": metadata.get("schema_version", ""),
        "metadata": metadata,
        "manifest": manifest,
        "arrays": arrays,
        "verification": verification,
    }


__all__ = [
    "TRANSPORT_BUNDLE_SCHEMA_VERSION",
    "VerificationError",
    "TransportBundleVerificationResult",
    "default_time_reversal_unitary",
    "export_cqd_transport_bundle",
    "extract_supercrystal_subarray_for_bundle",
    "verify_cqd_transport_bundle",
    "load_cqd_transport_bundle",
]
