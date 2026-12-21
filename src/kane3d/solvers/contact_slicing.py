"""Sparse Contact Block Reduction (CBR) and Sylvester Inertia Window Slicing.

Upgrades dense Bunch-Kaufman window counting and shift-invert solving to a scalable
sparse 3D nested-dissection multifrontal Hermitian ``LDL^H`` solver coupled with
Contact Block Reduction on cell-shift contact-gauge tight-binding Hamiltonians:

1. ``SparseHermitianLDL``:
   - Operates directly on sparse Hermitian interior matrices ``D - t I``
     (``|I| <= 10^5``, ``complex128``) without ever materializing a dense ``|I| x |I|`` array.
   - Uses 3D plane-snapped geometric nested dissection (or 2-sweep pseudo-peripheral
     BFS algebraic nested dissection when coordinates are omitted) with exact Konig
     minimum bipartite vertex-cover separators.
   - Applies ``scipy.linalg.ldl(..., lower=True, hermitian=True)`` (LAPACK ``zhetrf``
     with ``1x1`` and ``2x2`` Bunch-Kaufman pivots) on each leaf and separator front,
     accumulating exact Sylvester negative inertia ``n_-(D - t I)``, Hager 1-norm
     reciprocal condition estimates ``rcond`` (refusing unsafe shifts with
     ``ShiftRefusedError`` when ``rcond < 1e-12``), streaming boundary Schur quadratic
     forms ``V(t) = R^H (D - t I)^{-1} R``, and reusable multi-RHS triangular solves.

2. Contact Block Reduction + Certified Window Eigensolver:
   - In contact gauge, ``D = H_{II}`` and ``R = H_{IB}`` are strictly ``k``-independent;
     only the small crossing-bond boundary block ``H_{BB}(k)`` carries Bloch phase ``k``.
   - At each shift ``t``, factors ``D - t I`` once across the entire ``k``-mesh, forms
     ``V(t) = R^H (D - t I)^{-1} R`` once, and evaluates exact ``k``-dependent counts
     ``N_k(t) = n_-(D - t I) + n_-(H_{BB}(k) - t I_B - V(t))``.
   - Applies matrix-free Woodbury / Contact Block Reduction ``(H(k) - sigma I)^{-1}``
     inside an adaptive twice-reorthogonalized block Krylov shift-invert solver,
     certifying ``found_count == N_k(b) - N_k(a)``, full-space lifted residual
     ``||H(k) psi - E psi||_2 < 1e-8 eV``, and orthogonality ``||U^H U - I|| < 1e-8``
     via immutable ``WindowCountCertificate`` records.
   - Automatically hands off systems with ``|I| > 10^5`` orbitals to matrix-free
     ``ChebFD`` + ``complex128`` orthonormalized filtered Rayleigh-Ritz (``OF-RR``).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import resource
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg
from scipy import sparse as sp


DEFAULT_RCOND_MIN: float = 1e-12
DEFAULT_RESIDUAL_TOL_EV: float = 1e-8
DEFAULT_ORTHOGONALITY_TOL: float = 1e-8
DEFAULT_LARGE_SCALE_INTERIOR_THRESHOLD: int = 100_000
DEFAULT_Z_CACHE_MAX_BYTES: int = 128 * 1024 * 1024  # 128 MiB


def _current_peak_rss_mib() -> float:
    """Return process peak resident set size (MiB) on Linux/POSIX."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On Linux ru_maxrss is in KiB
    return float(ru) / 1024.0


class ShiftRefusedError(ArithmeticError):
    """Raised when a Hermitian ``LDL^H`` shift encounters a singular or unsafe pole."""

    def __init__(
        self,
        message: str,
        *,
        shift_eV: Optional[float] = None,
        rcond: float = 0.0,
        stage: str = "interior",
    ) -> None:
        super().__init__(message)
        self.shift_eV = None if shift_eV is None else float(shift_eV)
        self.rcond = float(rcond)
        self.stage = str(stage)


@dataclass(frozen=True)
class WindowCountCertificate:
    """Immutable Sylvester-inertia and residual certificate for one ``k``-point window solve."""

    window_eV: Tuple[float, float]
    k_frac: Tuple[float, float, float]
    n_below_a: int
    n_below_b: int
    expected_count: int
    found_count: int
    count_match: bool
    max_residual_eV: float
    max_orthogonality_defect: float
    min_shift_rcond: float
    solver_path: str
    peak_rss_mib: float
    shift_sigma_eV: Optional[float] = None
    n_below_sigma: Optional[int] = None
    interior_dim_I: int = 0
    contact_dim_B: int = 0
    nudged_shifts: Tuple[Tuple[str, float, float], ...] = ()
    suspect_state_flags: Tuple[str, ...] = ()
    requested_window_eV: Optional[Tuple[float, float]] = None
    effective_window_eV: Optional[Tuple[float, float]] = None
    sliver_root_free_certified: bool = True
    requested_count_certified: Optional[bool] = None

    def __post_init__(self) -> None:
        if len(self.window_eV) != 2:
            raise ValueError(f"window_eV must be a 2-tuple (a, b), got {self.window_eV!r}.")
        a_f, b_f = float(self.window_eV[0]), float(self.window_eV[1])
        if not (math.isfinite(a_f) and math.isfinite(b_f) and a_f < b_f):
            raise ValueError(f"window_eV must satisfy finite a < b, got {(a_f, b_f)!r}.")
        object.__setattr__(self, "window_eV", (a_f, b_f))

        req_w = self.window_eV if self.requested_window_eV is None else self.requested_window_eV
        if len(req_w) != 2:
            raise ValueError(f"requested_window_eV must be a 2-tuple (a, b), got {req_w!r}.")
        ra_f, rb_f = float(req_w[0]), float(req_w[1])
        if not (math.isfinite(ra_f) and math.isfinite(rb_f) and ra_f < rb_f):
            raise ValueError(f"requested_window_eV must satisfy finite a < b, got {(ra_f, rb_f)!r}.")
        object.__setattr__(self, "requested_window_eV", (ra_f, rb_f))

        eff_w = self.window_eV if self.effective_window_eV is None else self.effective_window_eV
        if len(eff_w) != 2:
            raise ValueError(f"effective_window_eV must be a 2-tuple (a, b), got {eff_w!r}.")
        ea_f, eb_f = float(eff_w[0]), float(eff_w[1])
        if not (math.isfinite(ea_f) and math.isfinite(eb_f) and ea_f < eb_f):
            raise ValueError(f"effective_window_eV must satisfy finite a < b, got {(ea_f, eb_f)!r}.")
        object.__setattr__(self, "effective_window_eV", (ea_f, eb_f))

        sliver_ok = bool(self.sliver_root_free_certified)
        object.__setattr__(self, "sliver_root_free_certified", sliver_ok)

        if len(self.k_frac) != 3:
            raise ValueError(f"k_frac must have length 3, got {self.k_frac!r}.")
        kf = (float(self.k_frac[0]), float(self.k_frac[1]), float(self.k_frac[2]))
        if not all(math.isfinite(v) for v in kf):
            raise ValueError(f"k_frac must be finite, got {kf!r}.")
        object.__setattr__(self, "k_frac", kf)

        na = int(self.n_below_a)
        nb = int(self.n_below_b)
        exp_c = int(self.expected_count)
        fnd_c = int(self.found_count)
        cm = bool(self.count_match)
        if na < -1 or nb < -1 or exp_c < -1 or fnd_c < 0:
            raise ValueError(
                f"Invalid negative count fields in WindowCountCertificate: n_below_a={na}, n_below_b={nb}, "
                f"expected_count={exp_c}, found_count={fnd_c}."
            )
        if (na < 0) != (nb < 0):
            raise ValueError(
                f"WindowCountCertificate n_below_a ({na}) and n_below_b ({nb}) must both be >= 0 or both be -1."
            )
        if na >= 0:
            if nb < na:
                raise ValueError(f"WindowCountCertificate requires n_below_b ({nb}) >= n_below_a ({na}).")
            if exp_c != (nb - na):
                raise ValueError(
                    f"Inconsistent WindowCountCertificate counts: n_below_b ({nb}) - n_below_a ({na}) != expected_count ({exp_c})."
                )
        if cm:
            if exp_c < 0:
                raise ValueError(
                    "WindowCountCertificate cannot assert count_match=True when expected_count < 0 (uncertified window)."
                )
            if fnd_c != exp_c:
                raise ValueError(
                    f"WindowCountCertificate cannot assert count_match=True when found_count ({fnd_c}) != expected_count ({exp_c})."
                )
            if not sliver_ok:
                raise ValueError(
                    "WindowCountCertificate cannot assert count_match=True when sliver_root_free_certified is False."
                )
        req_cert = cm if self.requested_count_certified is None else bool(self.requested_count_certified)
        if req_cert and not sliver_ok:
            raise ValueError(
                "WindowCountCertificate cannot assert requested_count_certified=True when sliver_root_free_certified is False."
            )
        object.__setattr__(self, "requested_count_certified", req_cert)
        object.__setattr__(self, "n_below_a", na)
        object.__setattr__(self, "n_below_b", nb)
        object.__setattr__(self, "expected_count", exp_c)
        object.__setattr__(self, "found_count", fnd_c)
        object.__setattr__(self, "count_match", cm)

        max_res = float(self.max_residual_eV)
        max_orth = float(self.max_orthogonality_defect)
        min_rc = float(self.min_shift_rcond)
        peak_rss = float(self.peak_rss_mib)
        for fname, fval in (
            ("max_residual_eV", max_res),
            ("max_orthogonality_defect", max_orth),
            ("min_shift_rcond", min_rc),
            ("peak_rss_mib", peak_rss),
        ):
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"WindowCountCertificate {fname} must be finite and nonnegative, got {fval!r}.")
        object.__setattr__(self, "max_residual_eV", max_res)
        object.__setattr__(self, "max_orthogonality_defect", max_orth)
        object.__setattr__(self, "min_shift_rcond", min_rc)
        object.__setattr__(self, "solver_path", str(self.solver_path))
        object.__setattr__(self, "peak_rss_mib", peak_rss)
        if self.shift_sigma_eV is not None:
            sig_f = float(self.shift_sigma_eV)
            if not math.isfinite(sig_f):
                raise ValueError(f"WindowCountCertificate shift_sigma_eV must be finite, got {sig_f!r}.")
            object.__setattr__(self, "shift_sigma_eV", sig_f)
        if self.n_below_sigma is not None:
            if isinstance(self.n_below_sigma, bool):
                raise ValueError("WindowCountCertificate n_below_sigma must be an integer.")
            n_sig = int(self.n_below_sigma)
            if n_sig < 0:
                raise ValueError(f"WindowCountCertificate n_below_sigma must be nonnegative, got {n_sig}.")
            if na >= 0 and self.shift_sigma_eV is not None and a_f <= self.shift_sigma_eV <= b_f:
                if not (na <= n_sig <= nb):
                    raise ValueError(
                        f"WindowCountCertificate n_below_sigma ({n_sig}) outside [n_below_a={na}, n_below_b={nb}]."
                    )
            object.__setattr__(self, "n_below_sigma", n_sig)
        i_dim = int(self.interior_dim_I)
        b_dim = int(self.contact_dim_B)
        if i_dim < 0 or b_dim < 0:
            raise ValueError(f"WindowCountCertificate dimensions must be nonnegative, got I={i_dim}, B={b_dim}.")
        object.__setattr__(self, "interior_dim_I", i_dim)
        object.__setattr__(self, "contact_dim_B", b_dim)
        nudges_clean = []
        for lbl, r0, r1 in self.nudged_shifts:
            f0, f1 = float(r0), float(r1)
            if not (math.isfinite(f0) and math.isfinite(f1)):
                raise ValueError(f"WindowCountCertificate nudged_shifts entries must be finite, got {(lbl, r0, r1)!r}.")
            nudges_clean.append((str(lbl), f0, f1))
        object.__setattr__(self, "nudged_shifts", tuple(nudges_clean))
        object.__setattr__(self, "suspect_state_flags", tuple(str(s) for s in self.suspect_state_flags))

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "window_eV": list(self.window_eV),
            "k_frac": list(self.k_frac),
            "n_below_a": self.n_below_a,
            "n_below_b": self.n_below_b,
            "expected_count": self.expected_count,
            "found_count": self.found_count,
            "count_match": self.count_match,
            "max_residual_eV": self.max_residual_eV,
            "max_orthogonality_defect": self.max_orthogonality_defect,
            "min_shift_rcond": self.min_shift_rcond,
            "solver_path": self.solver_path,
            "peak_rss_mib": self.peak_rss_mib,
            "shift_sigma_eV": self.shift_sigma_eV,
            "n_below_sigma": self.n_below_sigma,
            "interior_dim_I": self.interior_dim_I,
            "contact_dim_B": self.contact_dim_B,
            "nudged_shifts": [[lbl, r0, r1] for (lbl, r0, r1) in self.nudged_shifts],
            "suspect_state_flags": list(self.suspect_state_flags),
            "requested_window_eV": list(self.requested_window_eV) if self.requested_window_eV is not None else list(self.window_eV),
            "effective_window_eV": list(self.effective_window_eV) if self.effective_window_eV is not None else list(self.window_eV),
            "sliver_root_free_certified": bool(self.sliver_root_free_certified),
            "requested_count_certified": bool(self.requested_count_certified),
        }
        payload["certificate_sha256"] = self.certificate_sha256()
        return payload

    def certificate_sha256(self) -> str:
        raw = {
            "window_eV": list(self.window_eV),
            "requested_window_eV": list(self.requested_window_eV) if self.requested_window_eV is not None else list(self.window_eV),
            "effective_window_eV": list(self.effective_window_eV) if self.effective_window_eV is not None else list(self.window_eV),
            "sliver_root_free_certified": bool(self.sliver_root_free_certified),
            "requested_count_certified": bool(self.requested_count_certified),
            "k_frac": list(self.k_frac),
            "n_below_a": self.n_below_a,
            "n_below_b": self.n_below_b,
            "expected_count": self.expected_count,
            "found_count": self.found_count,
            "count_match": self.count_match,
            "max_residual_eV": round(self.max_residual_eV, 16),
            "max_orthogonality_defect": round(self.max_orthogonality_defect, 16),
            "min_shift_rcond": round(self.min_shift_rcond, 16),
            "solver_path": self.solver_path,
            "shift_sigma_eV": self.shift_sigma_eV,
            "n_below_sigma": self.n_below_sigma,
            "interior_dim_I": self.interior_dim_I,
            "contact_dim_B": self.contact_dim_B,
            "nudged_shifts": [[lbl, r0, r1] for (lbl, r0, r1) in self.nudged_shifts],
            "suspect_state_flags": list(self.suspect_state_flags),
        }
        canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "WindowCountCertificate":
        raw_req_w = raw.get("requested_window_eV")
        raw_eff_w = raw.get("effective_window_eV")
        cert = cls(
            window_eV=(float(raw["window_eV"][0]), float(raw["window_eV"][1])),
            k_frac=(float(raw["k_frac"][0]), float(raw["k_frac"][1]), float(raw["k_frac"][2])),
            n_below_a=int(raw["n_below_a"]),
            n_below_b=int(raw["n_below_b"]),
            expected_count=int(raw["expected_count"]),
            found_count=int(raw["found_count"]),
            count_match=bool(raw["count_match"]),
            max_residual_eV=float(raw["max_residual_eV"]),
            max_orthogonality_defect=float(raw["max_orthogonality_defect"]),
            min_shift_rcond=float(raw["min_shift_rcond"]),
            solver_path=str(raw["solver_path"]),
            peak_rss_mib=float(raw["peak_rss_mib"]),
            shift_sigma_eV=None if raw.get("shift_sigma_eV") is None else float(raw["shift_sigma_eV"]),
            n_below_sigma=None if raw.get("n_below_sigma") is None else int(raw["n_below_sigma"]),
            interior_dim_I=int(raw.get("interior_dim_I", 0)),
            contact_dim_B=int(raw.get("contact_dim_B", 0)),
            nudged_shifts=tuple(
                (str(item[0]), float(item[1]), float(item[2])) for item in raw.get("nudged_shifts", ())
            ),
            suspect_state_flags=tuple(str(x) for x in raw.get("suspect_state_flags", ())),
            requested_window_eV=None if raw_req_w is None else (float(raw_req_w[0]), float(raw_req_w[1])),
            effective_window_eV=None if raw_eff_w is None else (float(raw_eff_w[0]), float(raw_eff_w[1])),
            sliver_root_free_certified=bool(raw.get("sliver_root_free_certified", True)),
            requested_count_certified=None if raw.get("requested_count_certified") is None else bool(raw["requested_count_certified"]),
        )
        exp_sha = raw.get("certificate_sha256")
        if exp_sha is not None and cert.certificate_sha256() != str(exp_sha).strip().lower():
            raise ValueError("WindowCountCertificate SHA-256 digest mismatch.")
        return cert

    @classmethod
    def from_json(cls, text: str) -> "WindowCountCertificate":
        data = json.loads(text)
        if not isinstance(data, Mapping):
            raise ValueError("WindowCountCertificate JSON must decode to an object.")
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# 1. Bunch-Kaufman 1x1 & 2x2 Compact Block-Diagonal Helpers & Hager 1-Norm rcond
# ---------------------------------------------------------------------------


def _extract_compact_bunch_kaufman_d(
    d_mat: np.ndarray,
    *,
    zero_tol: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, float]:
    """Extract compact ``(diag, subdiag, is_2x2_start, n_neg, n_zero, n_pos, min_abs_eig)`` from ``ldl`` ``D``."""
    n = int(d_mat.shape[0])
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.complex128),
            np.empty(0, dtype=bool),
            0,
            0,
            0,
            math.inf,
        )
    diag = np.real(np.diag(d_mat)).astype(np.float64, copy=True)
    sub = np.diag(d_mat, -1).astype(np.complex128, copy=True) if n > 1 else np.empty(0, dtype=np.complex128)
    is_2x2_start = np.zeros(n, dtype=bool)
    n_neg = 0
    n_zero = 0
    n_pos = 0
    min_abs = math.inf
    i = 0
    while i < n:
        if i + 1 < n and (sub[i].real != 0.0 or sub[i].imag != 0.0):
            is_2x2_start[i] = True
            p = float(diag[i])
            r = float(diag[i + 1])
            q = complex(sub[i])
            if not (math.isfinite(p) and math.isfinite(r) and math.isfinite(q.real) and math.isfinite(q.imag)):
                return diag, sub, is_2x2_start, n_neg, n_zero + 2, n_pos, 0.0
            tr = p + r
            disc = math.sqrt(max(0.0, (p - r) * (p - r) + 4.0 * (q.real * q.real + q.imag * q.imag)))
            ev1 = 0.5 * (tr - disc)
            ev2 = 0.5 * (tr + disc)
            for ev in (ev1, ev2):
                aev = abs(ev)
                if aev < min_abs:
                    min_abs = aev
                if aev <= zero_tol:
                    n_zero += 1
                elif ev < 0.0:
                    n_neg += 1
                else:
                    n_pos += 1
            i += 2
        else:
            v = float(diag[i])
            if not math.isfinite(v):
                return diag, sub, is_2x2_start, n_neg, n_zero + 1, n_pos, 0.0
            av = abs(v)
            if av < min_abs:
                min_abs = av
            if av <= zero_tol:
                n_zero += 1
            elif v < 0.0:
                n_neg += 1
            else:
                n_pos += 1
            i += 1
    return diag, sub, is_2x2_start, n_neg, n_zero, n_pos, min_abs


def _solve_compact_bunch_kaufman_d(
    diag: np.ndarray,
    sub: np.ndarray,
    is_2x2_start: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:
    """Solve ``D_ldl W = Y`` for ``1x1`` and ``2x2`` Hermitian Bunch-Kaufman blocks."""
    n = int(diag.shape[0])
    if n == 0:
        return np.empty_like(Y)
    vec1d = Y.ndim == 1
    Y2 = Y[:, None] if vec1d else Y
    W = np.empty_like(Y2)
    idx2 = np.flatnonzero(is_2x2_start)
    mask_1x1 = np.ones(n, dtype=bool)
    if idx2.size > 0:
        mask_1x1[idx2] = False
        mask_1x1[idx2 + 1] = False
        p = diag[idx2][:, None]
        r = diag[idx2 + 1][:, None]
        q = sub[idx2][:, None]  # lower entry D[i+1, i]
        det = p * r - (q.real * q.real + q.imag * q.imag)
        y0 = Y2[idx2, :]
        y1 = Y2[idx2 + 1, :]
        # [[p, conj(q)], [q, r]]^{-1} = [[r, -conj(q)], [-q, p]] / det
        W[idx2, :] = (r * y0 - np.conj(q) * y1) / det
        W[idx2 + 1, :] = (-q * y0 + p * y1) / det
    if np.any(mask_1x1):
        W[mask_1x1, :] = Y2[mask_1x1, :] / diag[mask_1x1][:, None]
    return W[:, 0] if vec1d else W


def _hager_hermitian_rcond(
    solve_vec_fn: Callable[[np.ndarray], np.ndarray],
    n: int,
    norm1_A: float,
    *,
    max_iter: int = 5,
    batch_solve_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    n_random_starts: int = 4,
) -> float:
    """Hager (1984) / LAPACK ``zhecon`` 1-norm reciprocal condition number estimator for Hermitian ``A``."""
    if n == 0:
        return 1.0
    if not (math.isfinite(norm1_A) and norm1_A >= 0.0):
        return 0.0
    if norm1_A == 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    osc_unit = np.exp(1j * idx * 2.39996322972865332)
    starts = [np.full(n, 1.0 / float(n), dtype=np.complex128)]
    if n > 1:
        osc_raw = (1.0 + 0.37 * np.cos(idx * 1.618033988749895)) * osc_unit
        starts.append(osc_raw / float(np.sum(np.abs(osc_raw))))
    if n > 2 and n_random_starts > 0:
        prng = np.random.default_rng(0x5F3759DF)
        for _ in range(int(n_random_starts)):
            g_raw = prng.standard_normal(n) + 1j * prng.standard_normal(n)
            g_norm = float(np.sum(np.abs(g_raw)))
            if g_norm > 0.0:
                starts.append(g_raw / g_norm)

    est_best = 0.0
    if batch_solve_fn is not None and len(starts) > 1:
        X = np.column_stack(starts)
        n_s = X.shape[1]
        active = np.ones(n_s, dtype=bool)
        j_prev_arr = np.full(n_s, -1, dtype=np.int64)
        for it in range(max_iter):
            act_idx = np.flatnonzero(active)
            if act_idx.size == 0:
                break
            X_act = X[:, act_idx]
            Y_act = np.asarray(batch_solve_fn(X_act), dtype=np.complex128)
            if not np.all(np.isfinite(Y_act)):
                return 0.0
            abs_Y = np.abs(Y_act)
            ests = np.sum(abs_Y, axis=0)
            est_best = max(est_best, float(np.max(ests)))
            Xi_act = np.where(abs_Y > 0.0, Y_act / np.where(abs_Y > 0.0, abs_Y, 1.0), osc_unit[:, None])
            Z_act = np.asarray(batch_solve_fn(Xi_act), dtype=np.complex128)
            if not np.all(np.isfinite(Z_act)):
                return 0.0
            abs_Z = np.abs(Z_act)
            j_max_arr = np.argmax(abs_Z, axis=0)
            z_max_arr = abs_Z[j_max_arr, np.arange(act_idx.size)]
            ztx_arr = np.real(np.sum(X_act.conj() * Z_act, axis=0))
            for loc_i, glob_i in enumerate(act_idx.tolist()):
                jm = int(j_max_arr[loc_i])
                zm = float(z_max_arr[loc_i])
                ztx = float(ztx_arr[loc_i])
                if it >= 1 and (jm == int(j_prev_arr[glob_i]) or zm <= ztx + 1e-14 * max(zm, 1.0)):
                    active[glob_i] = False
                else:
                    j_prev_arr[glob_i] = jm
                    X[:, glob_i] = 0.0
                    X[jm, glob_i] = 1.0 + 0.0j
        if not (math.isfinite(est_best) and est_best > 0.0):
            return 0.0
        rc = 1.0 / (norm1_A * est_best)
        return float(min(1.0, max(0.0, rc)))

    for x0 in starts:
        x = x0
        j_prev = -1
        for it in range(max_iter):
            y = solve_vec_fn(x)
            if not np.all(np.isfinite(y)):
                return 0.0
            abs_y = np.abs(y)
            est = float(np.sum(abs_y))
            if est > est_best:
                est_best = est
            xi = np.where(abs_y > 0.0, y / np.where(abs_y > 0.0, abs_y, 1.0), osc_unit)
            z = solve_vec_fn(xi)
            if not np.all(np.isfinite(z)):
                return 0.0
            abs_z = np.abs(z)
            j_max = int(np.argmax(abs_z))
            z_max = float(abs_z[j_max])
            ztx = float(np.real(np.vdot(x, z)))
            if it >= 1 and (j_max == j_prev or z_max <= ztx + 1e-14 * max(z_max, 1.0)):
                break
            j_prev = j_max
            x = np.zeros(n, dtype=np.complex128)
            x[j_max] = 1.0 + 0.0j
    if not (math.isfinite(est_best) and est_best > 0.0):
        return 0.0
    rc = 1.0 / (norm1_A * est_best)
    return float(rc) if math.isfinite(rc) else 0.0


def _zhetrf_inertia_lower(lu: np.ndarray, ipiv: np.ndarray) -> Tuple[int, int, float]:
    """Extract exact Bunch-Kaufman inertia ``(n_neg, n_zero, min_piv)`` directly from LAPACK ``zhetrf(lower=1)``."""
    n = int(lu.shape[0])
    n_neg = 0
    n_zero = 0
    min_piv = math.inf
    i = 0
    while i < n:
        if int(ipiv[i]) > 0:
            d = float(np.real(lu[i, i]))
            if d < 0.0:
                n_neg += 1
            elif d == 0.0:
                n_zero += 1
            ad = abs(d)
            if ad < min_piv:
                min_piv = ad
            i += 1
        else:
            a = float(np.real(lu[i, i]))
            c = float(np.real(lu[i + 1, i + 1]))
            b = complex(lu[i + 1, i])
            tr = a + c
            rad = math.hypot(a - c, 2.0 * abs(b))
            for lam in (0.5 * (tr - rad), 0.5 * (tr + rad)):
                if lam < 0.0:
                    n_neg += 1
                elif lam == 0.0:
                    n_zero += 1
                al = abs(lam)
                if al < min_piv:
                    min_piv = al
            i += 2
    return n_neg, n_zero, float(min_piv)


def factor_hermitian_dense_ldl(
    matrix: np.ndarray,
    *,
    rcond_min: float = DEFAULT_RCOND_MIN,
    hermitian_tol: float = 1e-9,
    shift_eV: Optional[float] = None,
    stage: str = "schur",
) -> Tuple[int, float, Callable[[np.ndarray], np.ndarray]]:
    """Factor a small dense Hermitian block (e.g. ``|B| x |B|`` Schur matrix) via ``scipy.linalg.ldl``.

    Returns ``(n_neg, rcond, solve_fn)`` and raises ``ShiftRefusedError`` when singular or ``rcond < rcond_min``.
    """
    A = np.asarray(matrix, dtype=np.complex128)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Expected square 2D Hermitian matrix, got shape {A.shape}.")
    n = int(A.shape[0])
    if n == 0:
        def _solve_empty(rhs: np.ndarray) -> np.ndarray:
            arr = np.asarray(rhs, dtype=np.complex128)
            return np.empty_like(arr)

        return 0, 1.0, _solve_empty

    herm_err = float(np.max(np.abs(A - A.conj().T)))
    if not math.isfinite(herm_err) or herm_err > float(hermitian_tol):
        raise ValueError(f"Non-Hermitian matrix in {stage} LDL^H: max |A - A^H| = {herm_err:.3e} > {hermitian_tol:.1e}.")

    A_sym = np.asfortranarray(0.5 * (A + A.conj().T))
    norm1_A = float(np.max(np.sum(np.abs(A_sym), axis=0)))
    lu_z: Optional[np.ndarray] = None
    ipiv_z: Optional[np.ndarray] = None
    zhecon_rc = math.inf
    _zhecon = getattr(linalg.lapack, "zhecon", None)
    if n > 1:
        lu_z, ipiv_z, zinfo_s = linalg.lapack.zhetrf(A_sym, lower=1, overwrite_a=0)
        if int(zinfo_s) != 0:
            raise ShiftRefusedError(
                f"Singular LAPACK zhetrf pivot (info={int(zinfo_s)}) in {stage} LDL^H at shift={shift_eV}.",
                shift_eV=shift_eV,
                rcond=0.0,
                stage=stage,
            )
        if _zhecon is not None and norm1_A > 0.0:
            rc_c, info_c = _zhecon(lu_z, ipiv_z, norm1_A, lower=1)
            if int(info_c) == 0 and math.isfinite(float(rc_c)):
                zhecon_rc = float(rc_c)

    need_eig_check = (n <= 64) or (not math.isfinite(zhecon_rc)) or (zhecon_rc < max(1e-6, 1e4 * float(rcond_min)))
    if need_eig_check:
        ev_all = linalg.eigvalsh(A_sym, overwrite_a=False, check_finite=False)
        if not np.all(np.isfinite(ev_all)):
            eig_rc = 0.0
            eig_neg = -1
        else:
            eig_rc = float(np.min(np.abs(ev_all))) / max(norm1_A, 1e-300)
            eig_neg = int(np.sum(ev_all < 0.0))
    else:
        eig_rc = zhecon_rc
        eig_neg = -1

    _zhetrs = getattr(linalg.lapack, "zhetrs", None)
    if n > 1 and _zhetrs is not None and lu_z is not None and ipiv_z is not None:
        n_neg, n_zero, min_piv = _zhetrf_inertia_lower(lu_z, ipiv_z)
        if n_zero > 0 or min_piv <= 0.0 or not math.isfinite(min_piv) or eig_rc <= 0.0:
            raise ShiftRefusedError(
                f"Singular Bunch-Kaufman pivot in {stage} LDL^H at shift={shift_eV}.",
                shift_eV=shift_eV,
                rcond=0.0,
                stage=stage,
            )

        def _solve(rhs: np.ndarray) -> np.ndarray:
            arr = np.asarray(rhs, dtype=np.complex128)
            vec1d = arr.ndim == 1
            B2 = arr[:, None] if vec1d else arr
            sol_z, info_z = _zhetrs(
                lu_z,
                ipiv_z,
                np.array(B2, dtype=np.complex128, order="F", copy=True),
                lower=1,
                overwrite_b=1,
            )
            if int(info_z) != 0:
                raise RuntimeError(f"LAPACK zhetrs failed with info={int(info_z)}")
            return sol_z[:, 0] if vec1d else sol_z
    else:
        lu, d_mat, perm = linalg.ldl(A_sym, lower=True, hermitian=True, overwrite_a=True, check_finite=False)
        L_unit = np.asfortranarray(lu[perm, :])
        d_diag, d_sub, d_is2, n_neg, n_zero, _, min_piv = _extract_compact_bunch_kaufman_d(d_mat)
        if n_zero > 0 or min_piv <= 0.0 or not math.isfinite(min_piv) or eig_rc <= 0.0:
            raise ShiftRefusedError(
                f"Singular Bunch-Kaufman pivot in {stage} LDL^H at shift={shift_eV}.",
                shift_eV=shift_eV,
                rcond=0.0,
                stage=stage,
            )

        def _solve(rhs: np.ndarray) -> np.ndarray:
            arr = np.asarray(rhs, dtype=np.complex128)
            vec1d = arr.ndim == 1
            B2 = arr[:, None] if vec1d else arr
            Y = linalg.solve_triangular(L_unit, B2[perm, :], lower=True, unit_diagonal=True, check_finite=False)
            W = _solve_compact_bunch_kaufman_d(d_diag, d_sub, d_is2, Y)
            Xp = linalg.solve_triangular(L_unit, W, lower=True, unit_diagonal=True, trans="C", check_finite=False)
            X = np.empty_like(B2)
            X[perm, :] = Xp
            return X[:, 0] if vec1d else X

    hager_rc = zhecon_rc if (not need_eig_check and math.isfinite(zhecon_rc)) else _hager_hermitian_rcond(_solve, n, norm1_A, batch_solve_fn=_solve)
    piv_rc = float(min_piv) / max(norm1_A, 1e-300)
    rc = min(float(hager_rc), float(piv_rc), float(eig_rc))
    if not math.isfinite(rc) or rc < float(rcond_min) or (need_eig_check and eig_neg != n_neg):
        raise ShiftRefusedError(
            f"Unsafe pole in {stage} LDL^H at shift={shift_eV}: rcond={rc:.3e} < {rcond_min:.1e}.",
            shift_eV=shift_eV,
            rcond=0.0 if (not math.isfinite(rc) or (need_eig_check and eig_neg != n_neg)) else rc,
            stage=stage,
        )
    return n_neg, rc, _solve


# ---------------------------------------------------------------------------
# 2. Geometric / Algebraic Nested-Dissection Tree & Minimum Vertex Separators
# ---------------------------------------------------------------------------


def _min_vertex_cover_bipartite(
    u_nodes: Sequence[int],
    w_nodes: Sequence[int],
    edges_uw: Mapping[int, Sequence[int]],
) -> List[int]:
    """Exact minimum vertex cover on a bipartite cut graph via Konig's theorem."""
    match_u: Dict[int, int] = {}
    match_w: Dict[int, int] = {}

    for u in u_nodes:
        for w in edges_uw[u]:
            if w not in match_w:
                match_u[u] = w
                match_w[w] = u
                break

    for u in u_nodes:
        if u in match_u:
            continue
        visited: set[int] = set()
        stack: List[Tuple[int, Any]] = [(u, iter(edges_uw[u]))]
        parent: Dict[int, int] = {}
        found_w: Optional[int] = None
        while stack and found_w is None:
            curr_u, it = stack[-1]
            for w in it:
                if w in visited:
                    continue
                visited.add(w)
                parent[w] = curr_u
                if w not in match_w:
                    found_w = w
                    break
                next_u = match_w[w]
                stack.append((next_u, iter(edges_uw[next_u])))
                break
            else:
                stack.pop()
        if found_w is not None:
            w = found_w
            while True:
                pu = parent[w]
                prev_w = match_u.get(pu)
                match_u[pu] = w
                match_w[w] = pu
                if prev_w is None:
                    break
                w = prev_w

    vis_u: set[int] = set()
    vis_w: set[int] = set()
    queue: List[int] = [u for u in u_nodes if u not in match_u]
    vis_u.update(queue)
    while queue:
        u = queue.pop()
        for w in edges_uw[u]:
            if w not in vis_w and match_u.get(u) != w:
                vis_w.add(w)
                mu = match_w.get(w)
                if mu is not None and mu not in vis_u:
                    vis_u.add(mu)
                    queue.append(mu)

    w_in_cover = vis_w
    return [u for u in u_nodes if u not in vis_u] + [w for w in w_nodes if w in w_in_cover]


def _extract_separator_from_halves(
    adj: Sequence[Sequence[int]],
    L0: set[int],
    R0: set[int],
) -> Tuple[List[int], List[int], List[int]]:
    """Given disjoint ``(L0, R0)``, compute exact Konig vertex separator ``S`` so ``L`` and ``R`` have zero edges."""
    edges_uw: Dict[int, List[int]] = {}
    w_set: set[int] = set()
    for u in L0:
        nbrs = [v for v in adj[u] if v in R0]
        if nbrs:
            edges_uw[u] = nbrs
            w_set.update(nbrs)
    if not edges_uw:
        S: List[int] = []
    else:
        S = _min_vertex_cover_bipartite(sorted(edges_uw.keys()), sorted(w_set), edges_uw)
    S_set = set(S)
    L = sorted(u for u in L0 if u not in S_set)
    R = sorted(v for v in R0 if v not in S_set)
    return sorted(S), L, R


def _bfs_pseudo_peripheral_bisection(
    adj: Sequence[Sequence[int]],
    nodes: Sequence[int],
) -> Optional[Tuple[List[int], List[int], List[int]]]:
    """2-sweep George-Liu pseudo-peripheral BFS level bisection when 3D coordinates are absent."""
    node_set = set(nodes)
    n_tot = len(nodes)
    if n_tot < 4:
        return None

    # Partition connected components inside `node_set` cleanly in balanced halves
    # so disconnected graphs (e.g. multi-dot interiors or diagonal matrices) have O(log n) tree depth.
    components: List[List[int]] = []
    seen_all: set[int] = set()
    for root in nodes:
        if root in seen_all:
            continue
        comp: List[int] = []
        q: deque[int] = deque([root])
        seen_all.add(root)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v in node_set and v not in seen_all:
                    seen_all.add(v)
                    q.append(v)
        components.append(comp)

    if len(components) > 1:
        # Graph is already disconnected -> zero-size separator with balanced bin-packing!
        components.sort(key=len, reverse=True)
        left_c: List[int] = []
        right_c: List[int] = []
        for comp in components:
            if len(left_c) <= len(right_c):
                left_c.extend(comp)
            else:
                right_c.extend(comp)
        return [], sorted(left_c), sorted(right_c)

    # Sweep 1 & 2 to locate pseudo-peripheral root
    start = nodes[0]
    last_node = start
    for _ in range(2):
        q = deque([start])
        vis = {start}
        while q:
            last_node = q.popleft()
            for v in adj[last_node]:
                if v in node_set and v not in vis:
                    vis.add(v)
                    q.append(v)
        start = last_node

    # BFS order from pseudo-peripheral `start`
    order: List[int] = []
    q = deque([start])
    vis = {start}
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            if v in node_set and v not in vis:
                vis.add(v)
                q.append(v)

    mid = n_tot // 2
    L0 = set(order[:mid])
    R0 = set(order[mid:])
    S, L, R = _extract_separator_from_halves(adj, L0, R0)
    if len(L) == 0 or len(R) == 0:
        return None
    return S, L, R


def _find_connected_components_in_subgraph(
    adj: Sequence[Sequence[int]],
    nodes: Sequence[int],
) -> List[List[int]]:
    node_set = set(nodes)
    components: List[List[int]] = []
    seen_all: set[int] = set()
    for root in nodes:
        if root in seen_all:
            continue
        comp: List[int] = []
        q: deque[int] = deque([root])
        seen_all.add(root)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v in node_set and v not in seen_all:
                    seen_all.add(v)
                    q.append(v)
        components.append(comp)
    return components


def _geometric_or_bfs_nd_tree(
    adj: Sequence[Sequence[int]],
    coords: Optional[np.ndarray],
    nodes: Sequence[int],
    block_size: int,
    leaf_max_dofs: int,
) -> Tuple[str, np.ndarray, Any, Any]:
    """Recursively bisect block graph into ``('sep', S_blocks, left_tree, right_tree)`` or ``('leaf', blocks, None, None)``."""
    n_nodes = len(nodes)
    if n_nodes <= 1:
        return ("leaf", np.asarray(sorted(nodes), dtype=np.int32), None, None)

    # Always split disconnected components first (even below leaf_max_dofs), so diagonal / block-diagonal
    # interiors factor as tiny block_size x block_size leaves rather than a single dense leaf_max_dofs front.
    components = _find_connected_components_in_subgraph(adj, nodes)
    if len(components) > 1:
        components.sort(key=len, reverse=True)
        left_c: List[int] = []
        right_c: List[int] = []
        for comp in components:
            if len(left_c) <= len(right_c):
                left_c.extend(comp)
            else:
                right_c.extend(comp)
        left_tree = _geometric_or_bfs_nd_tree(adj, coords, sorted(left_c), block_size, leaf_max_dofs)
        right_tree = _geometric_or_bfs_nd_tree(adj, coords, sorted(right_c), block_size, leaf_max_dofs)
        return ("sep", np.empty(0, dtype=np.int32), left_tree, right_tree)

    if n_nodes * block_size <= leaf_max_dofs or n_nodes <= 4:
        return ("leaf", np.asarray(sorted(nodes), dtype=np.int32), None, None)

    best: Optional[Tuple[Tuple[int, int], List[int], List[int], List[int]]] = None
    if coords is not None:
        node_arr = np.asarray(nodes, dtype=np.int32)
        pts = coords[node_arr]
        spans = np.max(pts, axis=0) - np.min(pts, axis=0)
        for ax in np.argsort(-spans).tolist():
            if float(spans[ax]) <= 1e-12:
                continue
            vals = np.round(pts[:, ax], 5)
            uvals = np.unique(vals)
            if uvals.size >= 2:
                med_val = float(np.median(vals))
                mids = 0.5 * (uvals[:-1] + uvals[1:])
                cand_cuts = mids[np.argsort(np.abs(mids - med_val))[:3]]
                for xc in cand_cuts.tolist():
                    l_mask = vals < float(xc)
                    nl = int(np.sum(l_mask))
                    nr = n_nodes - nl
                    if min(nl, nr) < max(1, int(0.22 * n_nodes)):
                        continue
                    L0 = set(node_arr[l_mask].tolist())
                    R0 = set(node_arr[~l_mask].tolist())
                    S, L, R = _extract_separator_from_halves(adj, L0, R0)
                    if len(L) == 0 or len(R) == 0:
                        continue
                    score = (len(S), abs(len(L) - len(R)))
                    if best is None or score < best[0]:
                        best = (score, S, L, R)
            # Fallback median rank split along `ax` if discrete planes were degenerate
            if best is None:
                order = np.argsort(pts[:, ax], kind="mergesort")
                mid = n_nodes // 2
                L0 = set(node_arr[order[:mid]].tolist())
                R0 = set(node_arr[order[mid:]].tolist())
                S, L, R = _extract_separator_from_halves(adj, L0, R0)
                if len(L) > 0 and len(R) > 0:
                    score = (len(S), abs(len(L) - len(R)))
                    best = (score, S, L, R)

    if best is None:
        bfs_split = _bfs_pseudo_peripheral_bisection(adj, nodes)
        if bfs_split is not None:
            S, L, R = bfs_split
            best = ((len(S), abs(len(L) - len(R))), S, L, R)

    if best is None:
        return ("leaf", np.asarray(sorted(nodes), dtype=np.int32), None, None)

    _, S_best, L_best, R_best = best
    left_tree = _geometric_or_bfs_nd_tree(adj, coords, L_best, block_size, leaf_max_dofs)
    right_tree = _geometric_or_bfs_nd_tree(adj, coords, R_best, block_size, leaf_max_dofs)
    return ("sep", np.asarray(S_best, dtype=np.int32), left_tree, right_tree)


@dataclass(frozen=True)
class NestedDissectionSymbolic:
    """Reusable symbolic elimination tree and ancestor maps for sparse nested-dissection ``LDL^H``."""

    dimension: int
    block_size: int
    n_blocks: int
    nodes_post: Tuple[Tuple[np.ndarray, int, int], ...]
    owner_node: np.ndarray
    local_e_pos: np.ndarray
    anc_blks: Tuple[np.ndarray, ...]
    max_front_dofs: int

    @classmethod
    def build(
        cls,
        sparsity_matrix: sp.spmatrix,
        *,
        coords: Optional[np.ndarray] = None,
        block_size: Optional[int] = None,
        leaf_max_dofs: int = 960,
        max_front_dofs_limit: int = 12288,
    ) -> "NestedDissectionSymbolic":
        if not sp.issparse(sparsity_matrix):
            raise TypeError("NestedDissectionSymbolic requires a SciPy sparse matrix (never dense ndarray).")
        if sparsity_matrix.ndim != 2 or sparsity_matrix.shape[0] != sparsity_matrix.shape[1]:
            raise ValueError(f"Expected square sparse matrix, got shape {sparsity_matrix.shape}.")
        n_dofs = int(sparsity_matrix.shape[0])
        if n_dofs == 0:
            return cls(
                dimension=0,
                block_size=1,
                n_blocks=0,
                nodes_post=(),
                owner_node=np.empty(0, dtype=np.int32),
                local_e_pos=np.empty(0, dtype=np.int32),
                anc_blks=(),
                max_front_dofs=0,
            )

        coords_arr: Optional[np.ndarray] = None
        if coords is not None:
            coords_arr = np.asarray(coords, dtype=np.float64)
            if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
                raise ValueError(f"coords must have shape (n_blocks, 3), got {coords_arr.shape}.")
            if coords_arr.shape[0] <= 0 or (n_dofs % int(coords_arr.shape[0])) != 0:
                raise ValueError(
                    f"Matrix dimension {n_dofs} is not divisible by coords.shape[0]={coords_arr.shape[0]}."
                )
            inferred_bs = n_dofs // int(coords_arr.shape[0])
            if block_size is not None and int(block_size) != inferred_bs:
                raise ValueError(
                    f"Explicit block_size={block_size} disagrees with dimension/coords={inferred_bs}."
                )
            bs = inferred_bs
        else:
            bs = 1 if block_size is None else int(block_size)
            if bs <= 0 or (n_dofs % bs) != 0:
                raise ValueError(f"Matrix dimension {n_dofs} is not divisible by block_size={bs}.")

        n_blk = n_dofs // bs
        clean_sp = sparsity_matrix.tocsr().copy()
        clean_sp.sum_duplicates()
        clean_sp.eliminate_zeros()
        coo = clean_sp.tocoo()
        nz_mask = np.abs(coo.data) > 0.0
        rb = (coo.row[nz_mask] // bs).astype(np.int32, copy=False)
        cb = (coo.col[nz_mask] // bs).astype(np.int32, copy=False)
        off_mask = rb != cb
        rb_off = rb[off_mask]
        cb_off = cb[off_mask]

        adj_sets: List[set[int]] = [set() for _ in range(n_blk)]
        for u, v in zip(rb_off.tolist(), cb_off.tolist()):
            adj_sets[u].add(v)
            adj_sets[v].add(u)
        adj: List[Tuple[int, ...]] = [tuple(sorted(s)) for s in adj_sets]

        leaf_cap = max(bs * 4, int(leaf_max_dofs))
        tree = _geometric_or_bfs_nd_tree(adj, coords_arr, list(range(n_blk)), bs, leaf_cap)

        nodes_post_list: List[Tuple[np.ndarray, int, int]] = []

        def _collect(node: Tuple[str, np.ndarray, Any, Any]) -> int:
            kind, blks, left, right = node
            if kind == "sep":
                li = _collect(left)
                ri = _collect(right)
                idx_here = len(nodes_post_list)
                nodes_post_list.append((blks, li, ri))
                return idx_here
            idx_here = len(nodes_post_list)
            nodes_post_list.append((blks, -1, -1))
            return idx_here

        _collect(tree)
        n_nodes = len(nodes_post_list)

        owner = np.full(n_blk, -1, dtype=np.int32)
        lpos = np.zeros(n_blk, dtype=np.int32)
        for idx, (blks, _, _) in enumerate(nodes_post_list):
            owner[blks] = idx
            for k_b, b_id in enumerate(blks.tolist()):
                lpos[b_id] = k_b
        if np.any(owner < 0):
            raise RuntimeError("Internal nested-dissection error: unowned block detected.")

        anc_list: List[np.ndarray] = []
        max_front = 0
        for idx, (blks, li, ri) in enumerate(nodes_post_list):
            s_own = set(blks.tolist())
            anc: set[int] = set()
            for u in blks.tolist():
                for v in adj[u]:
                    if int(owner[v]) > idx:
                        anc.add(v)
            if li >= 0:
                anc.update(int(v) for v in anc_list[li].tolist() if int(v) not in s_own)
            if ri >= 0:
                anc.update(int(v) for v in anc_list[ri].tolist() if int(v) not in s_own)
            anc_arr = np.asarray(sorted(anc, key=lambda b: (int(owner[b]), b)), dtype=np.int32)
            anc_list.append(anc_arr)
            front_here = (int(blks.size) + int(anc_arr.size)) * bs
            if max_front_dofs_limit > 0 and front_here > int(max_front_dofs_limit):
                raise ValueError(
                    f"Nested-dissection frontal block size ({front_here} DOFs) exceeds "
                    f"max_front_dofs_limit={max_front_dofs_limit}; refusing unbounded dense allocation."
                )
            max_front = max(max_front, front_here)

        return cls(
            dimension=n_dofs,
            block_size=bs,
            n_blocks=n_blk,
            nodes_post=tuple(nodes_post_list),
            owner_node=owner,
            local_e_pos=lpos,
            anc_blks=tuple(anc_list),
            max_front_dofs=max_front,
        )


# ---------------------------------------------------------------------------
# 3. SparseHermitianLDL — Multifrontal Bunch-Kaufman Hermitian LDL^H
# ---------------------------------------------------------------------------


class SparseHermitianLDL:
    """Sparse nested-dissection multifrontal Hermitian ``LDL^H`` factorizer.

    Never materializes a dense ``|I| x |I|`` matrix. Factors ``D - shift * I`` on
    leaf and separator fronts via ``scipy.linalg.ldl(..., lower=True, hermitian=True)``,
    computing exact Sylvester inertia ``n_-(D - shift * I)``, reciprocal condition
    estimates ``rcond`` (raising ``ShiftRefusedError`` when ``rcond < rcond_min``),
    optional streaming boundary Schur quadratic form ``V = R^H (D - shift * I)^{-1} R``,
    and exact multi-RHS solves ``Z = (D - shift * I)^{-1} B``.
    """

    def __init__(
        self,
        matrix: sp.spmatrix,
        *,
        shift_eV: float = 0.0,
        coords: Optional[np.ndarray] = None,
        block_size: Optional[int] = None,
        symbolic: Optional[NestedDissectionSymbolic] = None,
        leaf_max_dofs: int = 960,
        max_front_dofs_limit: int = 12288,
        rcond_min: float = DEFAULT_RCOND_MIN,
        hermitian_tol: float = 1e-9,
        coupling_R: Optional[sp.spmatrix] = None,
        keep_factors: bool = True,
    ) -> None:
        if not sp.issparse(matrix):
            raise TypeError(
                "SparseHermitianLDL requires a SciPy sparse matrix; dense ndarray input is prohibited."
            )
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"SparseHermitianLDL requires a square sparse matrix, got {matrix.shape}.")

        t0 = time.perf_counter()
        n_dofs = int(matrix.shape[0])
        shift_val = float(shift_eV)
        if not math.isfinite(shift_val):
            raise ValueError(f"shift_eV must be finite, got {shift_eV!r}.")

        A_csr = matrix.tocsr().astype(np.complex128, copy=True)
        if shift_val != 0.0 and n_dofs > 0:
            A_csr = (A_csr - shift_val * sp.eye(n_dofs, format="csr", dtype=np.complex128)).tocsr()
        A_csr.sum_duplicates()
        A_csr.eliminate_zeros()
        A_csr.sort_indices()

        # Sparse Hermiticity check without dense conversion
        if n_dofs > 0:
            diff_h = A_csr - A_csr.conj().T
            herm_err = float(np.max(np.abs(diff_h.data))) if diff_h.nnz > 0 else 0.0
            if not math.isfinite(herm_err) or herm_err > float(hermitian_tol):
                raise ValueError(
                    f"Non-Hermitian sparse matrix in SparseHermitianLDL: ||A - A^H||_max = {herm_err:.3e} > {hermitian_tol:.1e}."
                )
            if herm_err > 0.0:
                A_csr = (0.5 * (A_csr + A_csr.conj().T)).tocsr()
                A_csr.sum_duplicates()
                A_csr.eliminate_zeros()
                A_csr.sort_indices()
            norm1_A = float(np.max(np.asarray(np.abs(A_csr).sum(axis=0)).ravel()))
        else:
            norm1_A = 0.0

        sym = (
            symbolic
            if symbolic is not None
            else NestedDissectionSymbolic.build(
                A_csr,
                coords=coords,
                block_size=block_size,
                leaf_max_dofs=leaf_max_dofs,
                max_front_dofs_limit=max_front_dofs_limit,
            )
        )
        if sym.dimension != n_dofs:
            raise ValueError(f"Symbolic dimension {sym.dimension} != matrix dimension {n_dofs}.")
        if max_front_dofs_limit > 0 and sym.max_front_dofs > int(max_front_dofs_limit):
            raise ValueError(
                f"Symbolic max_front_dofs={sym.max_front_dofs} exceeds max_front_dofs_limit={max_front_dofs_limit}; "
                "refusing unbounded dense front allocation."
            )

        self.dimension: int = n_dofs
        self.shift_eV: float = shift_val
        self.symbolic: NestedDissectionSymbolic = sym
        self.block_size: int = sym.block_size
        self.max_front_dofs: int = sym.max_front_dofs
        self.keep_factors: bool = bool(keep_factors)
        self.norm1: float = norm1_A

        has_R = coupling_R is not None
        if has_R:
            assert coupling_R is not None
            if not sp.issparse(coupling_R):
                R_csr_c = sp.csr_matrix(np.asarray(coupling_R, dtype=np.complex128))
            else:
                R_csr_c = coupling_R.tocsr().astype(np.complex128, copy=False)
            if R_csr_c.shape[0] != n_dofs:
                raise ValueError(f"coupling_R row count {R_csr_c.shape[0]} != dimension {n_dofs}.")
            nB = int(R_csr_c.shape[1])
            V_out: Optional[np.ndarray] = np.zeros((nB, nB), dtype=np.complex128)
        else:
            R_csr_c = None
            nB = 0
            V_out = None

        if n_dofs == 0:
            self.n_neg: int = 0
            self.n_zero: int = 0
            self.n_pos: int = 0
            self.min_pivot_abs: float = math.inf
            self.rcond: float = 1.0
            self.schur_V: Optional[np.ndarray] = V_out
            self._factors: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = (
                [] if keep_factors else None
            )
            self.factor_wall_s: float = time.perf_counter() - t0
            self.peak_rss_mib: float = _current_peak_rss_mib()
            return

        bs = sym.block_size
        n_blk = sym.n_blocks
        n_nodes = len(sym.nodes_post)
        owner = sym.owner_node
        lpos = sym.local_e_pos
        anc_blks = sym.anc_blks
        amaps = [{int(b_id): k_b for k_b, b_id in enumerate(anc_blks[idx].tolist())} for idx in range(n_nodes)]

        # Bucket sparse entries into owner fronts once in O(nnz) without dense matrix creation
        ndiag: List[List[Tuple[int, int, Any]]] = [[] for _ in range(n_nodes)]
        nanc: List[List[Tuple[int, int, Any]]] = [[] for _ in range(n_nodes)]
        if bs > 1:
            A_bsr = A_csr.tobsr(blocksize=(bs, bs))
            indptr, indices, bdata = A_bsr.indptr, A_bsr.indices, A_bsr.data
            for u in range(n_blk):
                nu = int(owner[u])
                lu_p = int(lpos[u])
                am = amaps[nu]
                for p in range(indptr[u], indptr[u + 1]):
                    v = int(indices[p])
                    nv = int(owner[v])
                    if nv == nu:
                        ndiag[nu].append((lu_p, int(lpos[v]), bdata[p]))
                    elif nv > nu:
                        nanc[nu].append((lu_p, am[v], bdata[p]))
            del A_bsr
        else:
            indptr, indices, sdata = A_csr.indptr, A_csr.indices, A_csr.data
            for u in range(n_dofs):
                nu = int(owner[u])
                lu_p = int(lpos[u])
                am = amaps[nu]
                for p in range(indptr[u], indptr[u + 1]):
                    v = int(indices[p])
                    nv = int(owner[v])
                    if nv == nu:
                        ndiag[nu].append((lu_p, int(lpos[v]), complex(sdata[p])))
                    elif nv > nu:
                        nanc[nu].append((lu_p, am[v], complex(sdata[p])))

        contrib: List[Optional[np.ndarray]] = [None] * n_nodes
        rhs_contrib: Optional[List[Optional[Tuple[np.ndarray, np.ndarray]]]] = (
            [None] * n_nodes if (has_R and nB > 0) else None
        )
        # Retain compact front factors during initialization so global Hager 1-norm inverse
        # conditioning is enforced identically at streaming endpoints (keep_factors=False)
        # and retained pivots (keep_factors=True); discarded after Hager check if not keep_factors.
        factors: List[Any] = [None] * n_nodes

        total_neg = 0
        total_zero = 0
        total_pos = 0
        min_piv = math.inf
        min_front_rcond = 1.0

        for idx, (blks, li, ri) in enumerate(sym.nodes_post):
            nE_blk = int(blks.size)
            A_b = anc_blks[idx]
            nA_blk = int(A_b.size)
            nE = nE_blk * bs
            nA = nA_blk * bs
            E_dofs = (
                (blks[:, None] * bs + np.arange(bs, dtype=np.int32)[None, :]).ravel()
                if bs > 1
                else blks.copy()
            )

            F_EE = np.zeros((nE, nE), dtype=np.complex128)
            if bs > 1:
                for lu_p, lv_p, bv in ndiag[idx]:
                    F_EE[lu_p * bs : (lu_p + 1) * bs, lv_p * bs : (lv_p + 1) * bs] = bv
            else:
                for lu_p, lv_p, sv in ndiag[idx]:
                    F_EE[lu_p, lv_p] = sv
            ndiag[idx] = []

            F_EA = np.zeros((nE, nA), dtype=np.complex128)
            if nA > 0:
                if bs > 1:
                    for lu_p, av_p, bv in nanc[idx]:
                        F_EA[lu_p * bs : (lu_p + 1) * bs, av_p * bs : (av_p + 1) * bs] = bv
                else:
                    for lu_p, av_p, sv in nanc[idx]:
                        F_EA[lu_p, av_p] = sv
            nanc[idx] = []
            F_AA = np.zeros((nA, nA), dtype=np.complex128)

            B_E: Optional[np.ndarray] = None
            B_A: Optional[np.ndarray] = None
            active_cols: Optional[np.ndarray] = None
            if rhs_contrib is not None:
                assert R_csr_c is not None
                R_sub = R_csr_c[E_dofs, :]
                col_set: set[int] = set(np.unique(R_sub.indices).tolist()) if R_sub.nnz > 0 else set()
                for ci in (li, ri):
                    if ci >= 0 and rhs_contrib[ci] is not None:
                        c_cols_prev, _ = rhs_contrib[ci]  # type: ignore[misc]
                        col_set.update(c_cols_prev.tolist())
                if col_set:
                    active_cols = np.asarray(sorted(col_set), dtype=np.int32)
                    nc_loc = int(active_cols.size)
                    B_E = (
                        R_sub[:, active_cols].toarray()
                        if R_sub.nnz > 0
                        else np.zeros((nE, nc_loc), dtype=np.complex128)
                    )
                    B_A = np.zeros((nA, nc_loc), dtype=np.complex128)

            if li >= 0 or ri >= 0:
                pmap = {int(b_id): k_b for k_b, b_id in enumerate(blks.tolist())}
                for k_b, b_id in enumerate(A_b.tolist()):
                    pmap[int(b_id)] = nE_blk + k_b
                for ci in (li, ri):
                    if ci < 0:
                        continue
                    c_blks = anc_blks[ci]
                    U_c = contrib[ci]
                    contrib[ci] = None
                    if int(c_blks.size) > 0:
                        if bs > 1:
                            c_idx = np.concatenate(
                                [
                                    np.arange(pmap[int(b_id)] * bs, (pmap[int(b_id)] + 1) * bs, dtype=np.int32)
                                    for b_id in c_blks.tolist()
                                ]
                            )
                        else:
                            c_idx = np.asarray([pmap[int(b_id)] for b_id in c_blks.tolist()], dtype=np.int32)
                    else:
                        c_idx = np.empty(0, dtype=np.int32)
                    e_m = c_idx < nE
                    a_m = ~e_m
                    if U_c is not None and c_idx.size > 0:
                        if np.any(e_m):
                            ei = c_idx[e_m]
                            F_EE[np.ix_(ei, ei)] += U_c[np.ix_(e_m, e_m)]
                            if np.any(a_m):
                                ai = c_idx[a_m] - nE
                                F_EA[np.ix_(ei, ai)] += U_c[np.ix_(e_m, a_m)]
                        if np.any(a_m):
                            ai = c_idx[a_m] - nE
                            F_AA[np.ix_(ai, ai)] += U_c[np.ix_(a_m, a_m)]
                        del U_c
                    if rhs_contrib is not None and rhs_contrib[ci] is not None:
                        assert active_cols is not None and B_E is not None and B_A is not None
                        c_cols, c_BA = rhs_contrib[ci]  # type: ignore[misc]
                        rhs_contrib[ci] = None
                        col_pos = np.searchsorted(active_cols, c_cols)
                        if np.any(e_m):
                            B_E[np.ix_(c_idx[e_m], col_pos)] += c_BA[e_m, :]
                        if np.any(a_m):
                            B_A[np.ix_(c_idx[a_m] - nE, col_pos)] += c_BA[a_m, :]
                        del c_BA

            if nE == 0:
                if nA > 0:
                    contrib[idx] = 0.5 * (F_AA + F_AA.conj().T)
                del F_EE, F_EA, F_AA
                if rhs_contrib is not None and active_cols is not None:
                    assert B_E is not None and B_A is not None
                    del B_E
                    if nA > 0:
                        rhs_contrib[idx] = (active_cols, B_A)
                    else:
                        del B_A
                factors[idx] = (
                    np.empty(0, dtype=np.int32),
                    np.empty(0, dtype=np.int32),
                    np.empty((0, 0), dtype=np.complex128),
                    np.empty(0, dtype=np.float64),
                    np.empty(0, dtype=np.complex128),
                    np.empty(0, dtype=bool),
                    np.empty(0, dtype=np.intp),
                    np.empty((0, 0), dtype=np.complex128),
                    np.empty((0, 0), dtype=np.complex128),
                )
                continue

            F_EE = np.asfortranarray(0.5 * (F_EE + F_EE.conj().T))
            front_norm1 = float(np.max(np.sum(np.abs(F_EE), axis=0))) if nE > 0 else 0.0
            front_eig_rc = math.inf
            front_zhecon_rc = math.inf
            need_front_eig = True
            _zhecon_f = getattr(linalg.lapack, "zhecon", None)
            if nE > 1:
                lu_fz, ipiv_fz, zinfo = linalg.lapack.zhetrf(F_EE, lower=1, overwrite_a=0)
                if int(zinfo) != 0:
                    del F_EE
                    raise ShiftRefusedError(
                        f"Singular LAPACK zhetrf pivot (info={int(zinfo)}) in SparseHermitianLDL (node={idx}, shift={shift_val}).",
                        shift_eV=shift_val,
                        rcond=0.0,
                        stage="interior",
                    )
                if _zhecon_f is not None and front_norm1 > 0.0:
                    rc_fc, info_fc = _zhecon_f(lu_fz, ipiv_fz, front_norm1, lower=1)
                    if int(info_fc) == 0 and math.isfinite(float(rc_fc)):
                        front_zhecon_rc = float(rc_fc) * (front_norm1 / max(front_norm1, norm1_A, 1e-300))
                need_front_eig = (
                    (nE <= 64)
                    or (not math.isfinite(front_zhecon_rc))
                    or (front_zhecon_rc < max(1e-6, 1e4 * float(rcond_min)))
                )
                if need_front_eig:
                    ev_front = linalg.eigvalsh(F_EE, overwrite_a=False, check_finite=False)
                    if not np.all(np.isfinite(ev_front)):
                        del F_EE
                        raise ShiftRefusedError(
                            f"Non-finite front spectrum in SparseHermitianLDL (node={idx}, shift={shift_val}).",
                            shift_eV=shift_val,
                            rcond=0.0,
                            stage="interior",
                        )
                    min_ev_front = float(np.min(np.abs(ev_front)))
                    if min_ev_front <= 0.0:
                        del F_EE
                        raise ShiftRefusedError(
                            f"Exact zero front eigenvalue in SparseHermitianLDL (node={idx}, shift={shift_val}).",
                            shift_eV=shift_val,
                            rcond=0.0,
                            stage="interior",
                        )
                    eig_neg_front = int(np.sum(ev_front < 0.0))
                    front_eig_rc = min_ev_front / max(front_norm1, norm1_A, 1e-300)
                else:
                    eig_neg_front = -1
                    front_eig_rc = front_zhecon_rc
            else:
                eig_neg_front = -1

            lu, d_mat, perm = linalg.ldl(F_EE, lower=True, hermitian=True, overwrite_a=False, check_finite=False)
            L_E = np.asfortranarray(lu[perm, :])
            del lu
            d_diag, d_sub, d_is2, neg_i, zero_i, pos_i, min_i = _extract_compact_bunch_kaufman_d(d_mat)
            del d_mat

            if zero_i > 0 or min_i <= 0.0 or not math.isfinite(min_i) or (nE > 1 and need_front_eig and eig_neg_front != neg_i):
                del F_EE
                raise ShiftRefusedError(
                    f"Singular or inconsistent Bunch-Kaufman front pivot in SparseHermitianLDL (node={idx}, shift={shift_val}).",
                    shift_eV=shift_val,
                    rcond=0.0,
                    stage="interior",
                )

            def _front_solve_vec(v_in: np.ndarray) -> np.ndarray:
                y_f = linalg.solve_triangular(L_E, v_in[perm], lower=True, unit_diagonal=True, check_finite=False)
                w_f = _solve_compact_bunch_kaufman_d(d_diag, d_sub, d_is2, y_f)
                xp_f = linalg.solve_triangular(L_E, w_f, lower=True, unit_diagonal=True, trans="C", check_finite=False)
                out_f = np.empty_like(v_in)
                out_f[perm] = xp_f
                return out_f

            # Guard against LAPACK blocked zlahef silent zero-pivot early panel abort (nE >= 64)
            # using both front-local normwise and Skeel componentwise backward residuals.
            n_pr = min(nE, 4)
            pr_rng = np.random.default_rng(0x9E3779B9 + idx)
            b_pr = pr_rng.standard_normal((nE, n_pr)) + 1j * pr_rng.standard_normal((nE, n_pr))
            y_pr = linalg.solve_triangular(L_E, b_pr[perm, :], lower=True, unit_diagonal=True, check_finite=False)
            w_pr = _solve_compact_bunch_kaufman_d(d_diag, d_sub, d_is2, y_pr)
            xp_pr = linalg.solve_triangular(L_E, w_pr, lower=True, unit_diagonal=True, trans="C", check_finite=False)
            x_pr = np.empty_like(b_pr)
            x_pr[perm, :] = xp_pr
            if not np.all(np.isfinite(x_pr)):
                del F_EE
                raise ShiftRefusedError(
                    f"Non-finite front solve in SparseHermitianLDL front {idx} at shift={shift_val}.",
                    shift_eV=shift_val,
                    rcond=0.0,
                    stage="interior",
                )
            res_pr = F_EE @ x_pr - b_pr
            comp_denom = np.maximum(np.abs(F_EE) @ np.abs(x_pr) + np.abs(b_pr), 1e-300)
            comp_bw = float(np.max(np.abs(res_pr) / comp_denom))
            del F_EE
            x_norm1 = float(np.max(np.sum(np.abs(x_pr), axis=0)))
            res_norm1 = float(np.max(np.sum(np.abs(res_pr), axis=0)))
            bw_denom = max(front_norm1, 1e-300) * max(x_norm1, 1e-300)
            if not math.isfinite(res_norm1) or not math.isfinite(comp_bw) or (res_norm1 / bw_denom) > 1e-8 or comp_bw > 1e-8:
                raise ShiftRefusedError(
                    f"Backward-unstable front LDL^H in SparseHermitianLDL front {idx} at shift={shift_val}.",
                    shift_eV=shift_val,
                    rcond=0.0,
                    stage="interior",
                )

            front_piv_rc = float(min_i) / max(front_norm1, norm1_A, 1e-300)
            front_hager_rc = (
                front_zhecon_rc
                if (not need_front_eig and math.isfinite(front_zhecon_rc))
                else _hager_hermitian_rcond(_front_solve_vec, nE, max(front_norm1, norm1_A))
            )
            rc_front = min(
                front_hager_rc,
                front_piv_rc,
                front_eig_rc,
            )
            if rc_front < min_front_rcond:
                min_front_rcond = rc_front
            if rc_front < float(rcond_min):
                raise ShiftRefusedError(
                    f"Unsafe interior pole in SparseHermitianLDL front {idx} at shift={shift_val}: "
                    f"rcond={rc_front:.3e} < {rcond_min:.1e}.",
                    shift_eV=shift_val,
                    rcond=rc_front,
                    stage="interior",
                )

            total_neg += neg_i
            total_zero += zero_i
            total_pos += pos_i
            if min_i < min_piv:
                min_piv = min_i

            W_p = np.empty((nE, 0), dtype=np.complex128)
            if nA > 0:
                W_p = linalg.solve_triangular(L_E, F_EA[perm, :], lower=True, unit_diagonal=True, check_finite=False)
                del F_EA
                V_p = _solve_compact_bunch_kaufman_d(d_diag, d_sub, d_is2, W_p)
                U_p = F_AA - W_p.conj().T @ V_p
                del F_AA, V_p
                contrib[idx] = 0.5 * (U_p + U_p.conj().T)
                del U_p
            else:
                del F_EA, F_AA

            if rhs_contrib is not None and active_cols is not None:
                assert B_E is not None and B_A is not None and V_out is not None
                Y_E = linalg.solve_triangular(L_E, B_E[perm, :], lower=True, unit_diagonal=True, check_finite=False)
                del B_E
                Z_E = _solve_compact_bunch_kaufman_d(d_diag, d_sub, d_is2, Y_E)
                V_out[np.ix_(active_cols, active_cols)] += Y_E.conj().T @ Z_E
                del Y_E
                if nA > 0:
                    B_A -= W_p.conj().T @ Z_E
                    rhs_contrib[idx] = (active_cols, B_A)
                else:
                    del B_A
                del Z_E

            if nA > 0:
                A_dofs = (
                    (A_b[:, None] * bs + np.arange(bs, dtype=np.int32)[None, :]).ravel()
                    if bs > 1
                    else A_b.copy()
                )
            else:
                A_dofs = np.empty(0, dtype=np.int32)
            W_p_H = np.ascontiguousarray(W_p.conj().T) if W_p is not None else None
            factors[idx] = (E_dofs, A_dofs, L_E, d_diag, d_sub, d_is2, perm, W_p, W_p_H)

        if V_out is not None:
            V_out = 0.5 * (V_out + V_out.conj().T)

        self.n_neg = total_neg
        self.n_zero = total_zero
        self.n_pos = total_pos
        self.min_pivot_abs = min_piv
        self.schur_V = V_out
        self._factors = factors
        self._splu_fast: Any = None
        self._splu_checked: bool = False
        self._solve_calls: int = 0
        self._enable_splu_accel: bool = False
        self._shifted_csc: Optional[sp.csc_matrix] = None

        global_rc = _hager_hermitian_rcond(self.solve, n_dofs, norm1_A, batch_solve_fn=self.solve)
        piv_rc = min_piv / max(norm1_A, 1e-300)
        self.rcond = min(global_rc, min_front_rcond, piv_rc)

        if not keep_factors:
            self._factors = None
            del factors
        elif 64 <= n_dofs <= 16000:
            self._shifted_csc = A_csr.tocsc()

        if self.rcond < float(rcond_min):
            raise ShiftRefusedError(
                f"Unsafe global interior pole in SparseHermitianLDL at shift={shift_val}: "
                f"rcond={self.rcond:.3e} < {rcond_min:.1e}.",
                shift_eV=shift_val,
                rcond=self.rcond,
                stage="interior",
            )

        self.factor_wall_s = time.perf_counter() - t0
        self.peak_rss_mib = _current_peak_rss_mib()

    def solve(self, rhs: Union[np.ndarray, sp.spmatrix]) -> np.ndarray:
        """Solve ``(D - shift_eV * I) X = rhs`` via bottom-up forward and top-down backward block-``LDL^H`` sweeps."""
        if self._factors is None:
            raise RuntimeError(
                "SparseHermitianLDL was constructed with keep_factors=False (streaming inertia mode); "
                "re-factor with keep_factors=True to perform linear solves."
            )
        if sp.issparse(rhs):
            arr = rhs.toarray().astype(np.complex128, copy=True)
            vec1d = False
        else:
            raw = np.asarray(rhs, dtype=np.complex128)
            vec1d = raw.ndim == 1
            arr = np.array(raw[:, None] if vec1d else raw, dtype=np.complex128, copy=True)

        if arr.shape[0] != self.dimension:
            raise ValueError(f"RHS row count {arr.shape[0]} != factor dimension {self.dimension}.")
        if self.dimension == 0 or arr.shape[1] == 0:
            return arr[:, 0] if vec1d else arr

        self._solve_calls = getattr(self, "_solve_calls", 0) + 1
        if (
            getattr(self, "_enable_splu_accel", False)
            and getattr(self, "_shifted_csc", None) is not None
            and arr.shape[1] <= 16
        ):
            if not getattr(self, "_splu_checked", True):
                self._splu_checked = True
                try:
                    import scipy.sparse.linalg as _spla

                    self._splu_fast = _spla.splu(self._shifted_csc, diag_pivot_thresh=0.1)
                except Exception:
                    self._splu_fast = None
            if self._splu_fast is not None:
                try:
                    sol = np.asarray(self._splu_fast.solve(arr), dtype=np.complex128)
                    if np.all(np.isfinite(sol)):
                        return sol[:, 0] if vec1d else sol
                except Exception:
                    pass

        n_nodes = len(self._factors)
        Y_store: List[Optional[np.ndarray]] = [None] * n_nodes
        for idx, (E_dofs, A_dofs, L_E, d_diag, d_sub, d_is2, perm, W_p, W_p_H) in enumerate(self._factors):
            if E_dofs.size == 0:
                continue
            Y_E = linalg.solve_triangular(
                L_E,
                arr[E_dofs[perm], :],
                lower=True,
                unit_diagonal=True,
                check_finite=False,
            )
            Y_store[idx] = Y_E
            if A_dofs.size > 0:
                Z_E = _solve_compact_bunch_kaufman_d(d_diag, d_sub, d_is2, Y_E)
                arr[A_dofs, :] -= W_p_H @ Z_E

        X = np.empty_like(arr)
        for idx in range(n_nodes - 1, -1, -1):
            E_dofs, A_dofs, L_E, d_diag, d_sub, d_is2, perm, W_p, _W_p_H = self._factors[idx]
            if E_dofs.size == 0:
                continue
            Y_E = Y_store[idx]
            Y_store[idx] = None
            assert Y_E is not None
            if A_dofs.size > 0:
                rhs_b = _solve_compact_bunch_kaufman_d(d_diag, d_sub, d_is2, Y_E - W_p @ X[A_dofs, :])
            else:
                rhs_b = _solve_compact_bunch_kaufman_d(d_diag, d_sub, d_is2, Y_E)
            X_p = linalg.solve_triangular(
                L_E,
                rhs_b,
                lower=True,
                unit_diagonal=True,
                trans="C",
                check_finite=False,
            )
            X[E_dofs[perm], :] = X_p

        return X[:, 0] if vec1d else X


# ---------------------------------------------------------------------------
# 4. ContactBlockSystem — Gauge-Verified Partitioned Bloch Hamiltonian
# ---------------------------------------------------------------------------


def _reconstruct_interior_coords_from_table(
    table: Any,
    interior_atom_ids: np.ndarray,
) -> Optional[np.ndarray]:
    """Reconstruct relative 3D coordinates of interior atoms directly from non-crossing bond vectors."""
    n_act = int(table.n_active_atoms)
    if n_act == 0 or interior_atom_ids.size == 0:
        return np.zeros((int(interior_atom_ids.size), 3), dtype=np.float64)
    adj_b: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(n_act)]
    if table.src_atoms.size > 0:
        non_cross = ~np.any(table.cell_shifts != 0, axis=1)
        for b_idx in np.flatnonzero(non_cross).tolist():
            ia = int(table.src_atoms[b_idx])
            ja = int(table.dst_atoms[b_idx])
            dr = np.asarray(table.bond_vectors_A[b_idx], dtype=np.float64)
            adj_b[ia].append((ja, dr))
            adj_b[ja].append((ia, -dr))
    coords_all = np.zeros((n_act, 3), dtype=np.float64)
    visited = np.zeros(n_act, dtype=bool)
    comp_offset = 0.0
    for start in range(n_act):
        if visited[start]:
            continue
        visited[start] = True
        coords_all[start] = np.array([comp_offset, 0.0, 0.0], dtype=np.float64)
        q: deque[int] = deque([start])
        max_x = comp_offset
        while q:
            u = q.popleft()
            for v, dr in adj_b[u]:
                if not visited[v]:
                    visited[v] = True
                    coords_all[v] = coords_all[u] + dr
                    if coords_all[v, 0] > max_x:
                        max_x = float(coords_all[v, 0])
                    q.append(v)
        comp_offset = max_x + 20.0
    return coords_all[interior_atom_ids]


@dataclass
class ContactBlockSystem:
    """Contact-gauge ``(B, I)`` partitioned periodic Hamiltonian ready for Contact Block Reduction."""

    dimension: int
    local_dim: int
    B_indices: np.ndarray
    I_indices: np.ndarray
    D_csr: sp.csr_matrix
    R_csr: sp.csr_matrix
    R_H_csr: sp.csr_matrix
    assemble_H_BB: Callable[[Sequence[float]], np.ndarray]
    coords_I: Optional[np.ndarray] = None
    symbolic_I: Optional[NestedDissectionSymbolic] = None
    n_occ: Optional[int] = None
    leaf_max_dofs: int = 960
    mask_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        d_clean = self.D_csr.tocsr().copy()
        d_clean.sum_duplicates()
        d_clean.eliminate_zeros()
        d_clean.sort_indices()
        self.D_csr = d_clean
        r_clean = self.R_csr.tocsr().copy()
        r_clean.sum_duplicates()
        r_clean.eliminate_zeros()
        r_clean.sort_indices()
        self.R_csr = r_clean
        self.R_H_csr = r_clean.conj().T.tocsr()

    @property
    def contact_dim(self) -> int:
        return int(self.B_indices.size)

    @property
    def interior_dim(self) -> int:
        return int(self.I_indices.size)

    def get_symbolic(self) -> NestedDissectionSymbolic:
        if self.symbolic_I is None:
            D_clean = self.D_csr.tocsr().copy()
            D_clean.sum_duplicates()
            D_clean.eliminate_zeros()
            D_clean.sort_indices()
            self.D_csr = D_clean
            R_clean = self.R_csr.tocsr().copy()
            R_clean.sum_duplicates()
            R_clean.eliminate_zeros()
            R_clean.sort_indices()
            self.R_csr = R_clean
            self.R_H_csr = R_clean.conj().T.tocsr()

            bs = 1
            if self.coords_I is not None and self.coords_I.shape[0] * self.local_dim == self.interior_dim:
                bs = self.local_dim
            elif self.local_dim > 1 and (self.interior_dim % self.local_dim == 0) and self.interior_dim > 0:
                coo_d = D_clean.tocoo()
                nz_d = np.abs(coo_d.data) > 0.0
                r_d = coo_d.row[nz_d]
                c_d = coo_d.col[nz_d]
                has_intrablock = bool(np.any((r_d != c_d) & ((r_d // self.local_dim) == (c_d // self.local_dim))))
                if has_intrablock:
                    bs = self.local_dim
            self.symbolic_I = NestedDissectionSymbolic.build(
                self.D_csr,
                coords=self.coords_I,
                block_size=bs,
                leaf_max_dofs=self.leaf_max_dofs,
            )
        return self.symbolic_I

    def apply_H_contact(self, k_frac: Sequence[float], X: np.ndarray) -> np.ndarray:
        """Evaluate exact full-space ``H_contact(k) @ X`` in ``O(nnz(D) + nnz(R) + |B|^2)`` without full assembly."""
        arr = np.asarray(X, dtype=np.complex128)
        vec1d = arr.ndim == 1
        U = arr[:, None] if vec1d else arr
        if U.shape[0] != self.dimension:
            raise ValueError(f"Vector dimension {U.shape[0]} != system dimension {self.dimension}.")
        out = np.empty_like(U)
        B = self.B_indices
        I = self.I_indices
        U_I = U[I, :]
        if B.size > 0:
            H_bb = self.assemble_H_BB(k_frac)
            U_B = U[B, :]
            out[B, :] = H_bb @ U_B + (self.R_H_csr @ U_I)
            out[I, :] = (self.R_csr @ U_B) + (self.D_csr @ U_I)
        else:
            out[I, :] = self.D_csr @ U_I
        return out[:, 0] if vec1d else out

    @classmethod
    def from_table_and_certificate(
        cls,
        table: Any,
        certificate: Any,
        *,
        mask: Any = None,
        n_occ: Optional[int] = None,
        leaf_max_dofs: int = 960,
        verify_gauge: bool = True,
    ) -> "ContactBlockSystem":
        """Build a ``ContactBlockSystem`` from a ``CanonicalHoppingTable`` and ``HoppingGraphCertificate``."""
        if int(table.dimension) != int(certificate.active_spin_orbitals):
            raise ValueError(
                f"Table dimension {table.dimension} != certificate.active_spin_orbitals {certificate.active_spin_orbitals}."
            )
        if mask is not None:
            from kane3d.schema.crystal_contract import compute_mask_sha256

            m_sha = compute_mask_sha256(mask)
            if m_sha != str(certificate.mask_sha256):
                raise ValueError(
                    f"Certificate mask_sha256 {certificate.mask_sha256!r} != compute_mask_sha256(mask) {m_sha!r}."
                )

        B_idx = np.asarray(certificate.contact_orbital_indices_B, dtype=np.int64)
        I_idx = np.asarray(certificate.interior_orbital_indices_I, dtype=np.int64)
        D_csr, R_csr, H_BB_fn = table.extract_contact_partition_blocks(B_idx, I_idx)
        ldim = int(table.local_dim)

        if verify_gauge and I_idx.size > 0:
            k_probe = (0.173, 0.293, 0.413)
            Hc_0 = table.assemble_contact_gauge_csr((0.0, 0.0, 0.0))
            Hc_p = table.assemble_contact_gauge_csr(k_probe)
            diff_I = Hc_p[I_idx, :] - Hc_0[I_idx, :]
            err_I = float(np.max(np.abs(diff_I.data))) if diff_I.nnz > 0 else 0.0
            if err_I > 1e-12:
                raise ValueError(
                    f"Contact-gauge interior k-invariance violated: ||H_c(k)[I,:] - H_c(0)[I,:]||_max = {err_I:.3e}."
                )
            if B_idx.size > 0:
                err_B = float(np.max(np.abs(Hc_p[B_idx, :][:, B_idx].toarray() - H_BB_fn(k_probe))))
                if err_B > 1e-12:
                    raise ValueError(f"Boundary block H_BB(k) parity error {err_B:.3e} > 1e-12.")

        coords_I: Optional[np.ndarray] = None
        if I_idx.size > 0 and (I_idx.size % ldim == 0):
            int_atoms = (I_idx[::ldim] // ldim).astype(np.int64)
            # Check atom-aligned partition
            expected_orbs = (int_atoms[:, None] * ldim + np.arange(ldim, dtype=np.int64)[None, :]).ravel()
            if np.array_equal(expected_orbs, I_idx):
                if mask is not None:
                    from kane3d.gpu_tb.qd_geometries import atom_positions_A
                    from kane3d.gpu_tb.stencil_cuda import unpack_2bit

                    codes = np.stack(
                        [unpack_2bit(mask.anion_codes, mask.n_prim), unpack_2bit(mask.cation_codes, mask.n_prim)],
                        axis=-1,
                    ).reshape(-1)
                    act_ids = np.flatnonzero(codes > 0)
                    box = np.asarray(mask.repeat, dtype=np.float64) * float(mask.a_ref_A)
                    xyz = atom_positions_A(mask.repeat, mask.a_ref_A, mask.lattice).reshape(-1, 3)[act_ids] % box
                    coords_I = xyz[int_atoms]
                else:
                    coords_I = _reconstruct_interior_coords_from_table(table, int_atoms)

        return cls(
            dimension=int(table.dimension),
            local_dim=ldim,
            B_indices=B_idx,
            I_indices=I_idx,
            D_csr=D_csr,
            R_csr=R_csr,
            R_H_csr=R_csr.conj().T.tocsr(),
            assemble_H_BB=H_BB_fn,
            coords_I=coords_I,
            n_occ=n_occ,
            leaf_max_dofs=int(leaf_max_dofs),
            mask_sha256=str(certificate.mask_sha256),
        )

    @classmethod
    def from_callable(
        cls,
        H_contact_fn: Callable[[Sequence[float]], sp.spmatrix],
        contact_orbital_indices_B: Sequence[int],
        interior_orbital_indices_I: Sequence[int],
        *,
        coords_I: Optional[np.ndarray] = None,
        local_dim: int = 20,
        n_occ: Optional[int] = None,
        leaf_max_dofs: int = 960,
        verify_k_probe: Optional[Sequence[float]] = (0.173, 0.293, 0.0),
    ) -> "ContactBlockSystem":
        """Build a ``ContactBlockSystem`` from any contact-gauge sparse CSR callable ``H(k)`` (e.g. Gate 0)."""
        H0 = H_contact_fn((0.0, 0.0, 0.0)).tocsr().astype(np.complex128, copy=False)
        N = int(H0.shape[0])
        B_idx = np.asarray(contact_orbital_indices_B, dtype=np.int64).ravel()
        I_idx = np.asarray(interior_orbital_indices_I, dtype=np.int64).ravel()
        if B_idx.size + I_idx.size != N:
            raise ValueError(f"Partition (|B|={B_idx.size}, |I|={I_idx.size}) != N={N}.")
        seen = np.zeros(N, dtype=np.int8)
        if B_idx.size > 0:
            if np.any(B_idx < 0) or np.any(B_idx >= N):
                raise ValueError("contact_orbital_indices_B out of bounds [0, N).")
            seen[B_idx] += 1
        if I_idx.size > 0:
            if np.any(I_idx < 0) or np.any(I_idx >= N):
                raise ValueError("interior_orbital_indices_I out of bounds [0, N).")
            seen[I_idx] += 1
        if not np.all(seen == 1):
            raise ValueError("B and I must form a disjoint partition of [0, N).")

        if verify_k_probe is not None and I_idx.size > 0:
            Hp = H_contact_fn(verify_k_probe).tocsr()
            diff_I = Hp[I_idx, :] - H0[I_idx, :]
            err_I = float(np.max(np.abs(diff_I.data))) if diff_I.nnz > 0 else 0.0
            if err_I > 1e-11:
                raise ValueError(
                    f"Callable H(k) is not in contact gauge: ||H(k)[I,:] - H(0)[I,:]||_max = {err_I:.3e} > 1e-11."
                )

        D_csr = H0[I_idx, :][:, I_idx].tocsr().copy()
        D_csr.sum_duplicates()
        D_csr.eliminate_zeros()
        D_csr.sort_indices()
        R_csr = H0[I_idx, :][:, B_idx].tocsr().copy()
        R_csr.sum_duplicates()
        R_csr.eliminate_zeros()
        R_csr.sort_indices()

        def _hbb_callable(k_frac: Sequence[float]) -> np.ndarray:
            if B_idx.size == 0:
                return np.empty((0, 0), dtype=np.complex128)
            Hk = H_contact_fn(k_frac).tocsr()
            blk = Hk[B_idx, :][:, B_idx].toarray().astype(np.complex128, copy=False)
            return 0.5 * (blk + blk.conj().T)

        eff_ldim = int(local_dim) if (I_idx.size % int(local_dim) == 0) else 1
        return cls(
            dimension=N,
            local_dim=eff_ldim,
            B_indices=B_idx,
            I_indices=I_idx,
            D_csr=D_csr,
            R_csr=R_csr,
            R_H_csr=R_csr.conj().T.tocsr(),
            assemble_H_BB=_hbb_callable,
            coords_I=None if coords_I is None else np.asarray(coords_I, dtype=np.float64),
            n_occ=n_occ,
            leaf_max_dofs=int(leaf_max_dofs),
        )


# ---------------------------------------------------------------------------
# 5. Sylvester Inertia Counting & Adaptive Contact-Reduced Window Eigensolver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShiftInertiaSlice:
    """Certified Sylvester inertia count ``N_k(t) = n_-(D - t I) + n_-(S_k(t))`` across all ``k``-points."""

    shift_eV: float
    raw_shift_eV: float
    inner_neg: int
    inner_rcond: float
    boundary_neg_per_k: Tuple[int, ...]
    total_below_per_k: Tuple[int, ...]
    schur_rcond_per_k: Tuple[float, ...]
    peak_rss_mib: float
    wall_s: float
    ldl_factorizations: int = 1


@dataclass
class ContactSlicingKResult:
    """Window eigenpairs and certificate at one ``k``-point."""

    k_frac: Tuple[float, float, float]
    eigenvalues_eV: np.ndarray            # (found_count,) float64 sorted ascending inside (a, b)
    eigenvectors: np.ndarray              # (dimension, found_count) complex128 orthonormal in full space
    residuals_eV: np.ndarray              # (found_count,) float64 ||H(k) psi_j - E_j psi_j||_2
    orthogonality_defect: float
    certificate: WindowCountCertificate
    edge_eigenvalues_eV: Optional[Tuple[float, float]] = None  # (vbm_at_k, cbm_at_k) straddling sigma / n_occ
    edge_eigenvectors: Optional[np.ndarray] = None             # (dimension, 2)
    solve_defect: float = 0.0
    subspace_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ContactSlicingResult:
    """Aggregate multi-``k`` result from ``solve_contact_slicing``."""

    window_eV: Tuple[float, float]
    shift_sigma_eV: float
    solver_path: str
    interior_dim_I: int
    contact_dim_B: int
    k_results: List[ContactSlicingKResult]
    slice_a: Optional[ShiftInertiaSlice]
    slice_b: Optional[ShiftInertiaSlice]
    slice_sigma: Optional[ShiftInertiaSlice]
    setup_wall_s: float
    solve_wall_s: float
    peak_rss_mib: float
    interior_ldl_factorizations: int = 0

    @property
    def certificates(self) -> List[WindowCountCertificate]:
        return [kr.certificate for kr in self.k_results]

    @property
    def all_counts_match(self) -> bool:
        return all(kr.certificate.count_match for kr in self.k_results)

    @property
    def max_residual_eV(self) -> float:
        return max((kr.certificate.max_residual_eV for kr in self.k_results), default=0.0)

    @property
    def max_orthogonality_defect(self) -> float:
        return max((kr.certificate.max_orthogonality_defect for kr in self.k_results), default=0.0)


def _as_k3(kp: Sequence[float]) -> Tuple[float, float, float]:
    arr = np.asarray(kp, dtype=np.float64).ravel()
    if arr.size != 3:
        raise ValueError(f"Each k-point must have length 3, got {arr.shape}.")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _estimate_full_shifted_system_rcond(
    system: ContactBlockSystem,
    ldl_D: SparseHermitianLDL,
    ssol: Callable[[np.ndarray], np.ndarray],
    H_BB_shifted: np.ndarray,
    S_kt: np.ndarray,
    s_rc_local: float,
    *,
    shift_eV: float,
    rcond_min: float,
    Z_cached: Optional[np.ndarray] = None,
) -> float:
    """Enforce global 1-norm reciprocal conditioning on the full coupled shifted matrix ``H(k) - t I``.

    Checking ``rcond(D - t I)`` and ``rcond(S_k(t))`` separately misses global near-singularity
    when Schur cancellation drives ``||S_k(t)||_1 << ||H(k) - t I||_1`` (for example a ``1x1``
    Schur complement ``s ~ 1e-17`` whose self-normalized ``rcond([s])`` is ``1.0`` while
    ``||(H(k) - t I)^{-1}||_1 >= ||S_k(t)^{-1}||_1 = 1/|s|``). This helper evaluates the exact
    sparse column 1-norm ``||H(k) - t I||_1``, bounds ``rcond <= (rcond(S_k) * ||S_k||_1) / ||H(k) - t I||_1``,
    and runs Hager's 1-norm estimator directly on the coupled Woodbury inverse ``(H(k) - t I)^{-1}``.
    """
    nI = system.interior_dim
    nB = system.contact_dim
    N = system.dimension
    if N == 0:
        return 1.0
    if nB == 0:
        return float(ldl_D.rcond)

    if nI > 0:
        D_sh = (system.D_csr - float(shift_eV) * sp.eye(nI, format="csr", dtype=np.complex128)).tocsr()
        col_I = np.asarray(np.abs(D_sh).sum(axis=0)).ravel() + np.asarray(np.abs(system.R_csr).sum(axis=1)).ravel()
        max_col_I = float(np.max(col_I)) if col_I.size > 0 else 0.0
        r_col_B = np.asarray(np.abs(system.R_csr).sum(axis=0)).ravel()
    else:
        max_col_I = 0.0
        r_col_B = np.zeros(nB, dtype=np.float64)

    col_B = r_col_B + np.sum(np.abs(H_BB_shifted), axis=0)
    max_col_B = float(np.max(col_B)) if col_B.size > 0 else 0.0
    norm1_Hk = max(max_col_I, max_col_B)
    if norm1_Hk <= 0.0 or not math.isfinite(norm1_Hk):
        raise ShiftRefusedError(
            f"Zero or non-finite shifted Hamiltonian norm at shift={shift_eV}.",
            shift_eV=shift_eV,
            rcond=0.0,
            stage="full_woodbury",
        )

    norm1_S = float(np.max(np.sum(np.abs(S_kt), axis=0))) if nB > 0 else 0.0
    rc_schur_full = (float(s_rc_local) * norm1_S) / norm1_Hk
    rc_piv_D_full = (
        float(ldl_D.min_pivot_abs) / norm1_Hk
        if (nI > 0 and math.isfinite(ldl_D.min_pivot_abs))
        else 1.0
    )

    B_idx = system.B_indices
    I_idx = system.I_indices

    def _woodbury_solve_vec(v_full: np.ndarray) -> np.ndarray:
        arr = np.asarray(v_full, dtype=np.complex128)
        out_v = np.empty_like(arr)
        v_B = arr[B_idx]
        if nI > 0:
            v_I = arr[I_idx]
            u_I = ldl_D.solve(v_I)
            rhs_B = v_B - (system.R_H_csr @ u_I)
            x_B = ssol(rhs_B)
            x_I = u_I - (Z_cached @ x_B if Z_cached is not None else ldl_D.solve(system.R_csr @ x_B))
            out_v[I_idx] = x_I
            out_v[B_idx] = x_B
        else:
            out_v[B_idx] = ssol(v_B)
        return out_v

    prelim_rc = min(float(ldl_D.rcond), float(s_rc_local), float(rc_schur_full), float(rc_piv_D_full))
    if prelim_rc >= max(1e-4, 1e6 * float(rcond_min)) and N > 256:
        rc_hager_full = _hager_hermitian_rcond(
            _woodbury_solve_vec,
            N,
            norm1_Hk,
            max_iter=1,
            batch_solve_fn=_woodbury_solve_vec,
            n_random_starts=0,
        )
    elif prelim_rc >= max(1e-5, 1e5 * float(rcond_min)) and N > 256:
        rc_hager_full = _hager_hermitian_rcond(
            _woodbury_solve_vec,
            N,
            norm1_Hk,
            max_iter=2,
            batch_solve_fn=_woodbury_solve_vec,
            n_random_starts=0,
        )
    else:
        rc_hager_full = _hager_hermitian_rcond(_woodbury_solve_vec, N, norm1_Hk, batch_solve_fn=_woodbury_solve_vec)
    full_rc = min(
        float(ldl_D.rcond),
        float(s_rc_local),
        float(rc_schur_full),
        float(rc_piv_D_full),
        float(rc_hager_full),
    )
    if not math.isfinite(full_rc) or full_rc < float(rcond_min):
        raise ShiftRefusedError(
            f"Unsafe coupled (I, B) shifted pole at shift={shift_eV}: full rcond={full_rc:.3e} < {rcond_min:.1e}.",
            shift_eV=shift_eV,
            rcond=0.0 if not math.isfinite(full_rc) else full_rc,
            stage="full_woodbury",
        )
    return full_rc


def count_eigenvalues_below_shift_cbr(
    system: ContactBlockSystem,
    k_points: Sequence[Sequence[float]],
    shift_eV: float,
    *,
    rcond_min: float = DEFAULT_RCOND_MIN,
    allow_shift_nudge: bool = False,
    nudge_direction: float = 1.0,
    nudge_step_eV: float = 1.37e-5,
    max_nudges: int = 8,
    keep_factors: bool = False,
) -> Tuple[ShiftInertiaSlice, Optional[SparseHermitianLDL]]:
    """Compute exact Sylvester inertia ``N_k(t) = n_-(D - t I) + n_-(S_k(t))`` across all ``k_points``."""
    k_list: List[Tuple[float, float, float]] = [_as_k3(kp) for kp in k_points]

    raw_t = float(shift_eV)
    sym = system.get_symbolic()
    nB = system.contact_dim
    eye_B = np.eye(nB, dtype=np.complex128) if nB > 0 else np.empty((0, 0), dtype=np.complex128)

    last_err: Optional[ShiftRefusedError] = None
    max_tries = (int(max_nudges) + 1) if allow_shift_nudge else 1
    sgn = -1.0 if float(nudge_direction) < 0.0 else 1.0
    ldl_calls = 0

    for attempt in range(max_tries):
        t_try = raw_t if attempt == 0 else (raw_t + sgn * float(attempt) * (2.0 ** max(0, attempt - 1)) * float(nudge_step_eV))
        t0 = time.perf_counter()
        try:
            ldl_calls += 1
            ldl_D = SparseHermitianLDL(
                system.D_csr,
                shift_eV=t_try,
                symbolic=sym,
                rcond_min=rcond_min,
                coupling_R=system.R_csr if nB > 0 else None,
                keep_factors=True,
            )
            V_t = ldl_D.schur_V
            b_negs: List[int] = []
            tot_negs: List[int] = []
            s_rconds: List[float] = []
            for kp in k_list:
                if nB > 0:
                    assert V_t is not None
                    H_BB_sh = system.assemble_H_BB(kp) - t_try * eye_B
                    S_kt = H_BB_sh - V_t
                    s_neg, s_rc, s_sol = factor_hermitian_dense_ldl(
                        S_kt,
                        rcond_min=rcond_min,
                        shift_eV=t_try,
                        stage="schur",
                    )
                    full_rc = _estimate_full_shifted_system_rcond(
                        system,
                        ldl_D,
                        s_sol,
                        H_BB_sh,
                        S_kt,
                        s_rc,
                        shift_eV=t_try,
                        rcond_min=rcond_min,
                    )
                else:
                    s_neg, full_rc = 0, float(ldl_D.rcond)
                b_negs.append(int(s_neg))
                tot_negs.append(int(ldl_D.n_neg + s_neg))
                s_rconds.append(float(full_rc))

            if not keep_factors:
                ldl_D._factors = None
            dt = time.perf_counter() - t0
            sl = ShiftInertiaSlice(
                shift_eV=t_try,
                raw_shift_eV=raw_t,
                inner_neg=int(ldl_D.n_neg),
                inner_rcond=float(ldl_D.rcond),
                boundary_neg_per_k=tuple(b_negs),
                total_below_per_k=tuple(tot_negs),
                schur_rcond_per_k=tuple(s_rconds),
                peak_rss_mib=_current_peak_rss_mib(),
                wall_s=dt,
                ldl_factorizations=ldl_calls,
            )
            return sl, (ldl_D if keep_factors else None)
        except ShiftRefusedError as exc:
            last_err = exc
            setattr(exc, "ldl_factorizations", ldl_calls)
            if not allow_shift_nudge:
                raise

    assert last_err is not None
    setattr(last_err, "ldl_factorizations", ldl_calls)
    raise last_err


def _twice_reorthogonalize_qr(
    q_cand: np.ndarray,
    Q_existing: np.ndarray,
    *,
    rng: np.random.Generator,
    rank_tol: float = 1e-12,
) -> np.ndarray:
    """Twice-is-enough block Gram-Schmidt against ``Q_existing`` + economic QR with rank-deficiency rescue."""
    q = np.array(q_cand, dtype=np.complex128, copy=True)
    if Q_existing.shape[1] > 0:
        for _ in range(2):
            q = q - Q_existing @ (Q_existing.conj().T @ q)
    q_orth, r_mat = np.linalg.qr(q, mode="reduced")
    # Rescue any collapsed columns (e.g. invariant subspace hit before all degenerate branches entered)
    diag_r = np.abs(np.diag(r_mat)) if r_mat.size > 0 else np.empty(0, dtype=np.float64)
    bad = np.flatnonzero(diag_r < rank_tol)
    if bad.size > 0:
        rand_cols = rng.standard_normal((q.shape[0], int(bad.size))) + 1j * rng.standard_normal(
            (q.shape[0], int(bad.size))
        )
        q_orth[:, bad] = rand_cols
        if Q_existing.shape[1] > 0:
            for _ in range(2):
                q_orth = q_orth - Q_existing @ (Q_existing.conj().T @ q_orth)
        q_orth, _ = np.linalg.qr(q_orth, mode="reduced")
        if Q_existing.shape[1] > 0:
            q_orth = q_orth - Q_existing @ (Q_existing.conj().T @ q_orth)
            q_orth, _ = np.linalg.qr(q_orth, mode="reduced")
    return q_orth


def _thick_restart_lanczos_lm(
    matvec: Callable[[np.ndarray], np.ndarray],
    n: int,
    k: int,
    v0: np.ndarray,
    *,
    tol: float = 1e-7,
    max_restarts: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Thread-safe pure-NumPy/LAPACK Thick-Restart Hermitian Lanczos (Wu & Simon 2000) for ``k`` LM eigenpairs."""
    m = min(n, max(2 * k + 12, int(math.ceil(2.4 * k))))
    V = np.empty((n, m + 1), dtype=np.complex128)
    q = np.asarray(v0, dtype=np.complex128).copy()
    q /= max(float(np.linalg.norm(q)), 1e-30)
    V[:, 0] = q
    H_tr = np.zeros((m, m), dtype=np.complex128)
    k_keep = 0
    ritz_vals = np.empty(0, dtype=np.float64)
    evecs = np.empty((m, 0), dtype=np.complex128)
    sel = np.empty(0, dtype=np.int64)
    for restart in range(max_restarts):
        beta = 0.0
        for j in range(k_keep, m):
            w = matvec(V[:, j])
            if j == k_keep and k_keep > 0:
                w = w - V[:, :k_keep] @ H_tr[:k_keep, j]
                alpha = np.vdot(V[:, j], w)
                H_tr[j, j] = np.real(alpha)
                w = w - alpha * V[:, j]
                c_re = V[:, :j + 1].conj().T @ w
                w = w - V[:, :j + 1] @ c_re
                H_tr[j, j] += np.real(c_re[j])
                c_re2 = V[:, :j + 1].conj().T @ w
                w = w - V[:, :j + 1] @ c_re2
            else:
                alpha = np.vdot(V[:, j], w)
                H_tr[j, j] = np.real(alpha)
                if j > 0:
                    w = w - alpha * V[:, j] - H_tr[j, j - 1] * V[:, j - 1]
                else:
                    w = w - alpha * V[:, j]
                c_re = V[:, :j + 1].conj().T @ w
                w = w - V[:, :j + 1] @ c_re
                H_tr[j, j] += np.real(c_re[j])
                if j > 0:
                    c_re2 = V[:, :j + 1].conj().T @ w
                    w = w - V[:, :j + 1] @ c_re2
            beta = float(np.linalg.norm(w))
            if beta < 1e-14:
                rng_loc = np.random.default_rng(1337 + restart * 997 + j)
                w = rng_loc.standard_normal(n) + 1j * rng_loc.standard_normal(n)
                w -= V[:, :j + 1] @ (V[:, :j + 1].conj().T @ w)
                w -= V[:, :j + 1] @ (V[:, :j + 1].conj().T @ w)
                beta = float(np.linalg.norm(w))
                V[:, j + 1] = w / max(beta, 1e-30)
                if j + 1 < m:
                    H_tr[j + 1, j] = 0.0
                    H_tr[j, j + 1] = 0.0
            else:
                V[:, j + 1] = w / beta
                if j + 1 < m:
                    H_tr[j + 1, j] = beta
                    H_tr[j, j + 1] = beta
        Hm = 0.5 * (H_tr[:m, :m] + H_tr[:m, :m].conj().T)
        evals, evecs = linalg.eigh(Hm, check_finite=False)
        order = np.argsort(np.abs(evals))[::-1]
        sel = order[:k]
        ritz_vals = evals[sel]
        ritz_res = beta * np.abs(evecs[m - 1, sel])
        scale = np.maximum(np.abs(ritz_vals), 1e-12)
        if float(np.max(ritz_res / scale)) < tol or m == n or restart == max_restarts - 1:
            return ritz_vals, V[:, :m] @ evecs[:, sel]
        k_keep = min(m - 2, max(k + 4, int(math.ceil(1.25 * k))))
        keep_idx = order[:k_keep]
        V[:, :k_keep] = V[:, :m] @ evecs[:, keep_idx]
        V[:, k_keep] = V[:, m]
        H_tr[:, :] = 0.0
        for ii_k in range(k_keep):
            H_tr[ii_k, ii_k] = evals[keep_idx[ii_k]]
            b_i = beta * evecs[m - 1, keep_idx[ii_k]]
            H_tr[k_keep, ii_k] = b_i
            H_tr[ii_k, k_keep] = np.conj(b_i)
    return ritz_vals, V[:, :m] @ evecs[:, sel]


def _ofrr_polish_c128(
    apply_H_fn: Callable[[np.ndarray], np.ndarray],
    U_raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Complex128 twice-is-enough MGS2 orthonormalization + Rayleigh-Ritz polish (``OF-RR``).

    Returns ``(evals_sorted, U_polished, residuals_eV, orth_defect)``.
    """
    if U_raw.shape[1] == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((U_raw.shape[0], 0), dtype=np.complex128),
            np.empty(0, dtype=np.float64),
            0.0,
        )
    # Twice-is-enough QR orthonormalization in complex128
    Q, _ = np.linalg.qr(np.asarray(U_raw, dtype=np.complex128), mode="reduced")
    # Second pass Cholesky polish Q_new = Q L^{-H} (G_ov = L L^H) for < 1e-15 complex orthogonality
    G_ov = Q.conj().T @ Q
    G_ov = 0.5 * (G_ov + G_ov.conj().T)
    L_chol = linalg.cholesky(G_ov, lower=True, check_finite=False)
    Q = linalg.solve_triangular(L_chol, Q.conj().T, lower=True, check_finite=False).conj().T

    HQ = apply_H_fn(Q)
    H_sub = Q.conj().T @ HQ
    H_sub = 0.5 * (H_sub + H_sub.conj().T)
    evals, V_sub = linalg.eigh(H_sub, check_finite=False)
    U_pol = Q @ V_sub
    HU_pol = HQ @ V_sub
    res = np.linalg.norm(HU_pol - U_pol * evals[None, :], axis=0)
    gram_err = U_pol.conj().T @ U_pol - np.eye(U_pol.shape[1], dtype=np.complex128)
    orth_def = max(float(np.linalg.norm(gram_err, ord=2)), float(np.max(np.abs(gram_err))))
    return np.asarray(evals, dtype=np.float64), U_pol, np.asarray(res, dtype=np.float64), orth_def


class _ContactSystemStencilAdapter:
    """Adapts ``ContactBlockSystem`` at fixed ``k_frac`` to ``MatrixFreeStencilProtocol`` for ``solve_chebfd``."""

    def __init__(self, system: ContactBlockSystem, k_frac: Tuple[float, float, float]) -> None:
        self._system = system
        self.dimension = int(system.dimension)
        self.local_dim = max(1, int(system.local_dim))
        self.n_atoms = max(1, self.dimension // self.local_dim)
        self.spin = 2 if (self.local_dim % 2 == 0) else 1
        self.k_frac = k_frac
        self.a_ref_A = 6.10
        nnz_tot = int(system.D_csr.nnz + 2 * system.R_csr.nnz + system.contact_dim * system.contact_dim)
        self.bytes_per_matvec = int(16 * (nnz_tot + 2 * self.dimension))

    def matvec_cpu(self, x: np.ndarray) -> np.ndarray:
        orig_dtype = x.dtype
        y = self._system.apply_H_contact(self.k_frac, np.asarray(x, dtype=np.complex128))
        return y.astype(orig_dtype, copy=False)

    def matvec_batch_cpu(self, X: np.ndarray) -> np.ndarray:
        orig_dtype = X.dtype
        Y = self._system.apply_H_contact(self.k_frac, np.asarray(X, dtype=np.complex128))
        return Y.astype(orig_dtype, copy=False)

    def chebyshev_step_cpu(
        self,
        v_cur: np.ndarray,
        v_old: np.ndarray,
        a_scale: float,
        b_shift: float,
    ) -> np.ndarray:
        orig_dtype = v_cur.dtype
        hv = self._system.apply_H_contact(self.k_frac, np.asarray(v_cur, dtype=np.complex128))
        v_next = (2.0 / float(a_scale)) * (hv - float(b_shift) * np.asarray(v_cur, dtype=np.complex128)) - np.asarray(
            v_old, dtype=np.complex128
        )
        v_old[...] = v_next.astype(orig_dtype, copy=False)
        return v_old


def _solve_chebfd_ofrr_handoff(
    system: ContactBlockSystem,
    k_list: List[Tuple[float, float, float]],
    window_eV: Tuple[float, float],
    *,
    sigma_eV: float,
    subspace_dim: int,
    poly_degree: Optional[int],
    residual_tol_eV: float,
    orthogonality_tol: float,
    strict: bool,
    seed: int,
    independent_expected_counts: Optional[Sequence[int]] = None,
) -> ContactSlicingResult:
    """Automatic matrix-free ``ChebFD`` + ``complex128`` ``OF-RR`` handoff for ``|I| > 10^5``.

    Because Sylvester ``LDL^H`` inertia is skipped above ``large_scale_interior_threshold``,
    polynomial filtering alone cannot prove window root-count completeness (a narrow or
    low-degree filter can miss interior states). Therefore:
    - Without ``independent_expected_counts``, ``strict=True`` refuses to claim certified
      completeness, while ``strict=False`` returns ``expected_count=-1, count_match=False``.
    - When ``independent_expected_counts`` (one exact expected count per ``k``-point from an
      independent count oracle) is provided, ``count_match`` compares ``found_count`` against
      that independent count and fails closed under ``strict=True`` on any mismatch.
    """
    from kane3d.gpu_tb.chebfd_gpu import solve_chebfd

    if independent_expected_counts is not None and len(independent_expected_counts) != len(k_list):
        raise ValueError(
            f"independent_expected_counts length ({len(independent_expected_counts)}) != len(k_points) ({len(k_list)})."
        )
    if strict and independent_expected_counts is None:
        raise RuntimeError(
            f"ChebFD+OF-RR large-scale handoff (|I|={system.interior_dim}) has no Sylvester LDL^H "
            "inertia count and cannot certify window completeness under strict=True; pass strict=False "
            "to accept uncertified window eigenpairs (count_match=False) or supply independent_expected_counts."
        )

    t0 = time.perf_counter()
    a_eV, b_eV = float(window_eV[0]), float(window_eV[1])
    k_results: List[ContactSlicingKResult] = []

    for ik, kp in enumerate(k_list):
        adapter: Any = _ContactSystemStencilAdapter(system, kp)
        cheb_res = solve_chebfd(
            adapter,
            (a_eV, b_eV),
            subspace_dim=max(8, int(subspace_dim)),
            poly_degree=poly_degree,
            tol=float(residual_tol_eV),
            enforce_trim_kramers=False,
            polish_c128=True,
            backend="cpu",
            filter_dtype="c64",
            ritz_dtype="c128",
            seed=int(seed) + ik,
        )
        U_cheb = np.asarray(cheb_res.eigenvectors, dtype=np.complex128)
        if U_cheb.ndim == 2 and U_cheb.shape[0] != system.dimension and U_cheb.shape[1] == system.dimension:
            U_cheb = U_cheb.T

        evals_pol, U_pol, res_pol, _ = _ofrr_polish_c128(
            lambda V, _kp=kp: system.apply_H_contact(_kp, V),
            U_cheb,
        )
        in_win = (evals_pol > a_eV) & (evals_pol < b_eV)
        ev_win = evals_pol[in_win]
        U_win = U_pol[:, in_win]
        res_win = res_pol[in_win]
        if ev_win.size > 1:
            ord_c = np.argsort(ev_win)
            ev_win = ev_win[ord_c]
            U_win = U_win[:, ord_c]
            res_win = res_win[ord_c]
        if U_win.shape[1] > 0:
            gram_w = U_win.conj().T @ U_win - np.eye(U_win.shape[1], dtype=np.complex128)
            orth_w = max(float(np.linalg.norm(gram_w, ord=2)), float(np.max(np.abs(gram_w))))
            max_res_w = float(np.max(res_win))
        else:
            orth_w = 0.0
            max_res_w = 0.0

        fnd = int(ev_win.size)
        res_ok = max_res_w < float(residual_tol_eV)
        orth_ok = orth_w < float(orthogonality_tol)
        flags: List[str] = ["uncertified_chebfd_ofrr_no_ldl_inertia"]
        if not cheb_res.window_certified:
            flags.append("chebfd_subspace_unconverged_or_saturated")
        if not res_ok:
            flags.append("residual_above_tol")
        if not orth_ok:
            flags.append("orthogonality_above_tol")

        if independent_expected_counts is not None:
            exp_cnt = int(independent_expected_counts[ik])
            if exp_cnt < 0:
                raise ValueError(f"independent_expected_counts[{ik}] must be >= 0, got {exp_cnt}.")
            cnt_ok = fnd == exp_cnt
            if not cnt_ok:
                flags.append("independent_count_mismatch")
        else:
            exp_cnt = -1
            cnt_ok = False

        if strict and (not cnt_ok or not res_ok or not orth_ok):
            raise RuntimeError(
                f"ChebFD+OF-RR handoff certification failed at k={kp}: expected={exp_cnt}, found={fnd}, "
                f"max_res={max_res_w:.3e}, orth={orth_w:.3e}."
            )

        cert = WindowCountCertificate(
            window_eV=(a_eV, b_eV),
            k_frac=kp,
            n_below_a=-1,
            n_below_b=-1,
            expected_count=exp_cnt,
            found_count=fnd,
            count_match=bool(cnt_ok and res_ok and orth_ok),
            max_residual_eV=max_res_w,
            max_orthogonality_defect=orth_w,
            min_shift_rcond=0.0,
            solver_path="chebfd_ofrr_handoff",
            peak_rss_mib=_current_peak_rss_mib(),
            shift_sigma_eV=float(sigma_eV),
            n_below_sigma=None,
            interior_dim_I=system.interior_dim,
            contact_dim_B=system.contact_dim,
            suspect_state_flags=tuple(flags),
        )
        k_results.append(
            ContactSlicingKResult(
                k_frac=kp,
                eigenvalues_eV=ev_win,
                eigenvectors=U_win,
                residuals_eV=res_win,
                orthogonality_defect=orth_w,
                certificate=cert,
            )
        )

    dt = time.perf_counter() - t0
    return ContactSlicingResult(
        window_eV=(a_eV, b_eV),
        shift_sigma_eV=float(sigma_eV),
        solver_path="chebfd_ofrr_handoff",
        interior_dim_I=system.interior_dim,
        contact_dim_B=system.contact_dim,
        k_results=k_results,
        slice_a=None,
        slice_b=None,
        slice_sigma=None,
        setup_wall_s=0.0,
        solve_wall_s=dt,
        peak_rss_mib=_current_peak_rss_mib(),
    )


def solve_contact_slicing(
    system: ContactBlockSystem,
    k_points: Sequence[Sequence[float]],
    window_eV: Tuple[float, float],
    *,
    sigma_eV: Optional[float] = None,
    block_width: Optional[int] = None,
    max_blocks: int = 56,
    check_every: int = 4,
    rcond_min: float = DEFAULT_RCOND_MIN,
    residual_tol_eV: float = DEFAULT_RESIDUAL_TOL_EV,
    orthogonality_tol: float = DEFAULT_ORTHOGONALITY_TOL,
    allow_shift_nudge: bool = False,
    nudge_step_eV: float = 1.37e-5,
    require_n_occ_at_sigma: bool = False,
    compute_band_edges: bool = True,
    large_scale_interior_threshold: int = DEFAULT_LARGE_SCALE_INTERIOR_THRESHOLD,
    chebfd_subspace_dim: int = 32,
    chebfd_poly_degree: Optional[int] = None,
    chebfd_independent_expected_counts: Optional[Sequence[int]] = None,
    max_z_cache_bytes: int = DEFAULT_Z_CACHE_MAX_BYTES,
    warm_start_across_k: bool = False,
    strict: bool = True,
    seed: int = 1789,
) -> ContactSlicingResult:
    """Solve all eigenpairs in ``window_eV = (a, b)`` across ``k_points`` with Sylvester-inertia certification.

    For ``|I| <= large_scale_interior_threshold`` (default ``10^5``):
      1. Factors ``D - a I`` and ``D - b I`` in streaming multifrontal ``LDL^H`` mode to certify
         exact eigenvalue counts ``N_k(a)`` and ``N_k(b)`` across all ``k_points``.
      2. Factors ``D - sigma I`` once with ``keep_factors=True``, reusing the factorization and
         boundary Schur operator ``V(sigma) = R^H (D - sigma I)^{-1} R`` across all ``k_points``.
      3. Runs adaptive twice-reorthogonalized block shift-invert Krylov on the exact Woodbury /
         Contact Block Reduction operator ``(H(k) - sigma I)^{-1}``, verifying
         ``found_count == N_k(b) - N_k(a)``, ``max_residual_eV < residual_tol_eV``, and
         ``max_orthogonality_defect < orthogonality_tol``.

    For ``|I| > large_scale_interior_threshold``:
      Automatically hands off to matrix-free ``ChebFD`` + ``complex128`` ``OF-RR``
      (recording ``solver_path='chebfd_ofrr_handoff'``).
    """
    a_raw, b_raw = float(window_eV[0]), float(window_eV[1])
    if not (math.isfinite(a_raw) and math.isfinite(b_raw) and a_raw < b_raw):
        raise ValueError(f"window_eV must satisfy finite a < b, got {window_eV!r}.")

    for _tol_name, _tol_val in (
        ("residual_tol_eV", residual_tol_eV),
        ("orthogonality_tol", orthogonality_tol),
        ("rcond_min", rcond_min),
    ):
        if isinstance(_tol_val, bool) or not isinstance(_tol_val, (int, float, np.number)):
            raise ValueError(f"{_tol_name} must be a positive finite number, got {_tol_val!r}.")
        _tf = float(_tol_val)
        if not (math.isfinite(_tf) and _tf > 0.0):
            raise ValueError(f"{_tol_name} must be finite and strictly positive, got {_tol_val!r}.")

    # V03 Operator Hermiticity guard on interior block D_csr
    if system.D_csr.nnz > 0:
        if not np.all(np.isfinite(system.D_csr.data)):
            raise ValueError("ContactBlockSystem.D_csr contains non-finite entries.")
        _d_scale = max(1.0, float(np.max(np.abs(system.D_csr.data))))
        _d_skew = (system.D_csr - system.D_csr.conj().T).tocsr()
        _d_skew.eliminate_zeros()
        _d_herr = float(np.max(np.abs(_d_skew.data))) if _d_skew.nnz > 0 else 0.0
        if _d_herr > 1e-12 * _d_scale:
            raise ValueError(
                f"ContactBlockSystem.D_csr must be Hermitian: ||D - D^dagger||_max = {_d_herr:.3e} eV."
            )

    k_list: List[Tuple[float, float, float]] = [_as_k3(kp) for kp in k_points]
    if not k_list:
        raise ValueError("k_points must be non-empty.")

    sig_raw = 0.5 * (a_raw + b_raw) if sigma_eV is None else float(sigma_eV)
    if not math.isfinite(sig_raw):
        raise ValueError(f"sigma_eV must be finite, got {sigma_eV!r}.")

    if system.interior_dim > int(large_scale_interior_threshold):
        return _solve_chebfd_ofrr_handoff(
            system,
            k_list,
            (a_raw, b_raw),
            sigma_eV=sig_raw,
            subspace_dim=chebfd_subspace_dim,
            poly_degree=chebfd_poly_degree,
            residual_tol_eV=residual_tol_eV,
            orthogonality_tol=orthogonality_tol,
            strict=strict,
            seed=seed,
            independent_expected_counts=chebfd_independent_expected_counts,
        )

    t_setup0 = time.perf_counter()
    # 1. Certified endpoint counts at t = a and t = b (streaming keep_factors=False!)
    ldl_total_calls = 0
    try:
        if system.dimension >= 1000:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=2) as _ex_ab:
                fut_a = _ex_ab.submit(
                    count_eigenvalues_below_shift_cbr,
                    system,
                    k_list,
                    a_raw,
                    rcond_min=rcond_min,
                    allow_shift_nudge=allow_shift_nudge,
                    nudge_direction=-1.0,
                    nudge_step_eV=nudge_step_eV,
                    keep_factors=False,
                )
                fut_b = _ex_ab.submit(
                    count_eigenvalues_below_shift_cbr,
                    system,
                    k_list,
                    b_raw,
                    rcond_min=rcond_min,
                    allow_shift_nudge=allow_shift_nudge,
                    nudge_direction=+1.0,
                    nudge_step_eV=nudge_step_eV,
                    keep_factors=False,
                )
                slice_a, _ = fut_a.result()
                ldl_total_calls += int(slice_a.ldl_factorizations)
                slice_b, _ = fut_b.result()
                ldl_total_calls += int(slice_b.ldl_factorizations)
        else:
            slice_a, _ = count_eigenvalues_below_shift_cbr(
                system,
                k_list,
                a_raw,
                rcond_min=rcond_min,
                allow_shift_nudge=allow_shift_nudge,
                nudge_direction=-1.0,
                nudge_step_eV=nudge_step_eV,
                keep_factors=False,
            )
            ldl_total_calls += int(slice_a.ldl_factorizations)
            slice_b, _ = count_eigenvalues_below_shift_cbr(
                system,
                k_list,
                b_raw,
                rcond_min=rcond_min,
                allow_shift_nudge=allow_shift_nudge,
                nudge_direction=+1.0,
                nudge_step_eV=nudge_step_eV,
                keep_factors=False,
            )
            ldl_total_calls += int(slice_b.ldl_factorizations)
    except ShiftRefusedError as exc:
        setattr(exc, "ldl_factorizations", ldl_total_calls + int(getattr(exc, "ldl_factorizations", 1)))
        raise
    a_used = slice_a.shift_eV
    b_used = slice_b.shift_eV
    if not (a_used < b_used):
        raise ValueError(f"Invalid effective window ({a_used}, {b_used}) after endpoint evaluation.")

    # 2. Interior pivot factorization D - sigma I ONCE with keep_factors=True!
    sym = system.get_symbolic()
    nB = system.contact_dim
    nI = system.interior_dim
    N = system.dimension
    eye_B = np.eye(nB, dtype=np.complex128) if nB > 0 else np.empty((0, 0), dtype=np.complex128)

    max_sig_tries = 9 if allow_shift_nudge else 1
    ldl_sigma: Optional[SparseHermitianLDL] = None
    schur_solvers: List[Callable[[np.ndarray], np.ndarray]] = []
    schur_negs: List[int] = []
    schur_rconds: List[float] = []
    sig_used = sig_raw
    last_sig_err: Optional[ShiftRefusedError] = None
    sig_ldl_calls = 0

    for attempt in range(max_sig_tries):
        if attempt == 0:
            cand_sig = sig_raw
        else:
            sgn_s = 1.0 if (attempt % 2 == 1) else -1.0
            step_mult = (attempt + 1) // 2
            cand_sig = sig_raw + sgn_s * float(step_mult) * float(nudge_step_eV)
            if a_used < sig_raw < b_used:
                cand_sig = min(max(cand_sig, a_used + 0.05 * (b_used - a_used)), b_used - 0.05 * (b_used - a_used))
        try:
            sig_ldl_calls += 1
            fac_s = SparseHermitianLDL(
                system.D_csr,
                shift_eV=cand_sig,
                symbolic=sym,
                rcond_min=rcond_min,
                coupling_R=system.R_csr if nB > 0 else None,
                keep_factors=True,
            )
            V_sig = fac_s.schur_V
            Z_try: Optional[np.ndarray] = None
            if nB > 0 and nI > 0 and (nI * nB * 16 <= int(max_z_cache_bytes)):
                Z_try = fac_s.solve(system.R_csr)
            s_sols: List[Callable[[np.ndarray], np.ndarray]] = []
            s_negs_try: List[int] = []
            s_rcs_try: List[float] = []
            for kp in k_list:
                if nB > 0:
                    assert V_sig is not None
                    H_BB_sig_sh = system.assemble_H_BB(kp) - cand_sig * eye_B
                    S_k_sig = H_BB_sig_sh - V_sig
                    sn, src, ssol = factor_hermitian_dense_ldl(
                        S_k_sig,
                        rcond_min=rcond_min,
                        shift_eV=cand_sig,
                        stage="schur",
                    )
                    full_sig_rc = _estimate_full_shifted_system_rcond(
                        system,
                        fac_s,
                        ssol,
                        H_BB_sig_sh,
                        S_k_sig,
                        src,
                        shift_eV=cand_sig,
                        rcond_min=rcond_min,
                        Z_cached=Z_try,
                    )
                else:
                    sn, full_sig_rc = 0, float(fac_s.rcond)
                    ssol = lambda rhs: np.empty_like(rhs)
                s_negs_try.append(int(sn))
                s_rcs_try.append(float(full_sig_rc))
                s_sols.append(ssol)
            ldl_sigma = fac_s
            Z_cached = Z_try
            schur_solvers = s_sols
            schur_negs = s_negs_try
            schur_rconds = s_rcs_try
            sig_used = cand_sig
            break
        except ShiftRefusedError as exc:
            last_sig_err = exc
            if not allow_shift_nudge:
                setattr(exc, "ldl_factorizations", ldl_total_calls + sig_ldl_calls)
                raise

    if ldl_sigma is None:
        assert last_sig_err is not None
        setattr(last_sig_err, "ldl_factorizations", ldl_total_calls + sig_ldl_calls)
        raise last_sig_err
    ldl_total_calls += sig_ldl_calls
    ldl_sigma._enable_splu_accel = True

    nudges_recorded: List[Tuple[str, float, float]] = []
    if slice_a.shift_eV != slice_a.raw_shift_eV:
        nudges_recorded.append(("a", slice_a.raw_shift_eV, slice_a.shift_eV))
    if slice_b.shift_eV != slice_b.raw_shift_eV:
        nudges_recorded.append(("b", slice_b.raw_shift_eV, slice_b.shift_eV))
    if sig_used != sig_raw:
        nudges_recorded.append(("sigma", sig_raw, sig_used))

    setup_wall_s = time.perf_counter() - t_setup0
    slice_sigma = ShiftInertiaSlice(
        shift_eV=sig_used,
        raw_shift_eV=sig_raw,
        inner_neg=int(ldl_sigma.n_neg),
        inner_rcond=float(ldl_sigma.rcond),
        boundary_neg_per_k=tuple(schur_negs),
        total_below_per_k=tuple(int(ldl_sigma.n_neg + sn) for sn in schur_negs),
        schur_rcond_per_k=tuple(schur_rconds),
        peak_rss_mib=_current_peak_rss_mib(),
        wall_s=setup_wall_s,
        ldl_factorizations=sig_ldl_calls,
    )

    # 3. Per-k adaptive shift-invert eigensolve reusing ldl_sigma
    t_solve0 = time.perf_counter()
    B_idx = system.B_indices
    I_idx = system.I_indices
    sigma_inside = bool(a_used < sig_used < b_used)
    k_results: List[ContactSlicingKResult] = []
    prev_warm_vecs: Optional[np.ndarray] = None

    # Pre-warm SuperLU accelerator once on main thread before any parallel k-point solves.
    if (
        getattr(ldl_sigma, "_enable_splu_accel", False)
        and getattr(ldl_sigma, "_shifted_csc", None) is not None
        and not getattr(ldl_sigma, "_splu_checked", True)
    ):
        ldl_sigma._splu_checked = True
        try:
            import scipy.sparse.linalg as _spla_pre

            ldl_sigma._splu_fast = _spla_pre.splu(ldl_sigma._shifted_csc, diag_pivot_thresh=0.1)
        except Exception:
            ldl_sigma._splu_fast = None

    def _try_trl_for_k(ik_loc: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, Optional[Tuple[float, float]], Optional[np.ndarray], float, List[Dict[str, Any]]]]:
        kp_loc = k_list[ik_loc]
        n_ba = int(slice_a.total_below_per_k[ik_loc])
        n_bb = int(slice_b.total_below_per_k[ik_loc])
        n_bs = int(slice_sigma.total_below_per_k[ik_loc])
        exp_tot = n_bb - n_ba
        if exp_tot <= 0 or exp_tot >= (N - 4) or N < 128:
            return None
        if require_n_occ_at_sigma and system.n_occ is not None and n_bs != int(system.n_occ):
            return None
        exp_sp: Optional[Tuple[int, int]] = (n_bs - n_ba, n_bb - n_bs) if sigma_inside else None
        if exp_sp is not None and (exp_sp[0] < 0 or exp_sp[1] < 0):
            return None
        ss_loc = schur_solvers[ik_loc]

        def _mv1(v_in: np.ndarray) -> np.ndarray:
            v1 = np.asarray(v_in, dtype=np.complex128)
            out1 = np.empty_like(v1)
            if nB == 0:
                out1[I_idx] = ldl_sigma.solve(v1[I_idx])
                return out1
            q_B1 = v1[B_idx]
            q_I1 = v1[I_idx]
            if nI == 0:
                out1[B_idx] = ss_loc(q_B1)
                return out1
            u_I1 = ldl_sigma.solve(q_I1)
            x_B1 = ss_loc(q_B1 - (system.R_H_csr @ u_I1))
            out1[B_idx] = x_B1
            if Z_cached is not None:
                out1[I_idx] = u_I1 - (Z_cached @ x_B1)
            else:
                out1[I_idx] = ldl_sigma.solve(q_I1 - (system.R_csr @ x_B1))
            return out1

        def _mv2(Q_blk: np.ndarray) -> np.ndarray:
            out2 = np.empty_like(Q_blk)
            if nB == 0:
                out2[I_idx, :] = ldl_sigma.solve(Q_blk[I_idx, :])
                return out2
            q_B2 = Q_blk[B_idx, :]
            q_I2 = Q_blk[I_idx, :]
            if nI == 0:
                out2[B_idx, :] = ss_loc(q_B2)
                return out2
            u_I2 = ldl_sigma.solve(q_I2)
            x_B2 = ss_loc(q_B2 - (system.R_H_csr @ u_I2))
            out2[B_idx, :] = x_B2
            if Z_cached is not None:
                out2[I_idx, :] = u_I2 - (Z_cached @ x_B2)
            else:
                out2[I_idx, :] = ldl_sigma.solve(q_I2 - (system.R_csr @ x_B2))
            return out2

        rng_loc = np.random.default_rng(int(seed) + ik_loc)
        v0_l = rng_loc.standard_normal(N) + 1j * rng_loc.standard_normal(N)
        v0_l /= max(float(np.linalg.norm(v0_l)), 1e-30)
        z0_l = _mv1(v0_l)
        hz0_l = system.apply_H_contact(kp_loc, z0_l[:, None])[:, 0]
        s_def = float(np.linalg.norm(hz0_l - sig_used * z0_l - v0_l) / max(float(np.linalg.norm(v0_l)), 1e-30))
        if strict and s_def >= 1e-9:
            raise RuntimeError(
                f"Shifted-inverse linear solve defect {s_def:.3e} >= 1e-9 at k={kp_loc}, sigma={sig_used}."
            )
        k_req_1 = min(N - 2, max(exp_tot + 6, int(math.ceil(1.45 * exp_tot))))
        k_req_2 = min(N - 2, max(k_req_1 + 10, int(math.ceil(1.90 * exp_tot))))
        for k_req in ([k_req_1] if k_req_2 == k_req_1 else [k_req_1, k_req_2]):
            try:
                nu_l, U_l = _thick_restart_lanczos_lm(_mv1, N, k_req, v0_l, tol=1e-7, max_restarts=16)
            except Exception:
                continue
            safe_nu = np.where(np.abs(nu_l) > 1e-15, nu_l, np.where(nu_l >= 0.0, 1e-15, -1e-15))
            E_l = sig_used + 1.0 / safe_nu
            ii_l = np.flatnonzero((E_l > a_used) & (E_l < b_used) & (np.abs(nu_l) > 1e-15))
            if exp_sp is not None:
                f_sp = (int(np.sum(E_l[ii_l] < sig_used)), int(np.sum(E_l[ii_l] > sig_used)))
                c_ok = f_sp == exp_sp
                rec_c: Any = list(f_sp)
            else:
                c_ok = int(ii_l.size) == exp_tot
                rec_c = int(ii_l.size)
            if not (c_ok and ii_l.size > 0):
                continue
            ev_p, U_p, res_p, orth_p = _ofrr_polish_c128(
                lambda V, _kp=kp_loc: system.apply_H_contact(_kp, V),
                U_l[:, ii_l],
            )
            if float(np.max(res_p)) >= float(residual_tol_eV):
                for _pit in range(2):
                    ev_p, U_p, res_p, orth_p = _ofrr_polish_c128(
                        lambda V, _kp=kp_loc: system.apply_H_contact(_kp, V),
                        _mv2(U_p),
                    )
                    if float(np.max(res_p)) < float(residual_tol_eV):
                        break
            if ev_p.size > 1:
                ord_p = np.argsort(ev_p)
                ev_p, U_p, res_p = ev_p[ord_p], U_p[:, ord_p], res_p[ord_p]
            pol_in = (ev_p > a_used) & (ev_p < b_used)
            if exp_sp is not None:
                p_ok = bool(np.all(pol_in)) and (
                    (int(np.sum(ev_p < sig_used)), int(np.sum(ev_p > sig_used))) == exp_sp
                )
            else:
                p_ok = bool(np.all(pol_in)) and (int(ev_p.size) == exp_tot)
            max_rp = float(np.max(res_p))
            if p_ok and max_rp < float(residual_tol_eV) and orth_p < float(orthogonality_tol):
                b_edges: Optional[Tuple[float, float]] = None
                b_evecs: Optional[np.ndarray] = None
                if compute_band_edges:
                    below_l = np.flatnonzero((E_l < sig_used) & (np.abs(nu_l) > 1e-15))
                    above_l = np.flatnonzero((E_l > sig_used) & (np.abs(nu_l) > 1e-15))
                    sig_fc = (system.n_occ is None) or (n_bs == int(system.n_occ))
                    e_idx = (
                        [int(below_l[int(np.argmax(E_l[below_l]))]), int(above_l[int(np.argmin(E_l[above_l]))])]
                        if (below_l.size > 0 and above_l.size > 0 and sig_fc)
                        else []
                    )
                    if system.n_occ is not None:
                        n_occ_i = int(system.n_occ)
                        if n_ba < n_occ_i < n_bb and ev_p.size >= (n_occ_i - n_ba + 1):
                            iv = n_occ_i - n_ba - 1
                            b_edges = (float(ev_p[iv]), float(ev_p[iv + 1]))
                            b_evecs = U_p[:, [iv, iv + 1]]
                        elif n_bs == n_occ_i and len(e_idx) == 2:
                            ev_e, U_e, _, _ = _ofrr_polish_c128(
                                lambda V, _kp=kp_loc: system.apply_H_contact(_kp, V),
                                U_l[:, e_idx],
                            )
                            oe = np.argsort(ev_e)
                            b_edges = (float(ev_e[oe[0]]), float(ev_e[oe[1]]))
                            b_evecs = U_e[:, oe]
                    elif len(e_idx) == 2:
                        ev_e, U_e, _, _ = _ofrr_polish_c128(
                            lambda V, _kp=kp_loc: system.apply_H_contact(_kp, V),
                            U_l[:, e_idx],
                        )
                        oe = np.argsort(ev_e)
                        b_edges = (float(ev_e[oe[0]]), float(ev_e[oe[1]]))
                        b_evecs = U_e[:, oe]
                return (
                    ev_p,
                    U_p,
                    res_p,
                    orth_p,
                    b_edges,
                    b_evecs,
                    s_def,
                    [{"m": int(k_req), "counts": rec_c, "residual": max_rp, "gram": orth_p, "passed": True}],
                )
        return None

    trl_prefetched: Dict[int, Optional[Tuple[Any, ...]]] = {}
    if len(k_list) >= 3 and N >= 128:
        import os as _os
        from concurrent.futures import ThreadPoolExecutor

        n_thr = min(len(k_list), max(1, min(6, _os.cpu_count() or 4)))
        with ThreadPoolExecutor(max_workers=n_thr) as _ex_k:
            trl_list = list(_ex_k.map(_try_trl_for_k, range(len(k_list))))
        for ik_p, res_p in enumerate(trl_list):
            trl_prefetched[ik_p] = res_p
    elif len(k_list) >= 1 and N >= 128:
        for ik_p in range(len(k_list)):
            trl_prefetched[ik_p] = _try_trl_for_k(ik_p)

    for ik, kp in enumerate(k_list):
        n_below_a = int(slice_a.total_below_per_k[ik])
        n_below_b = int(slice_b.total_below_per_k[ik])
        n_below_sig = int(slice_sigma.total_below_per_k[ik])
        expected_total = n_below_b - n_below_a
        if expected_total < 0:
            raise RuntimeError(
                f"Monotonicity violation in Sylvester inertia at k={kp}: N(b={b_used})={n_below_b} < N(a={a_used})={n_below_a}."
            )
        if require_n_occ_at_sigma and system.n_occ is not None and n_below_sig != int(system.n_occ):
            raise ValueError(
                f"Occupation mismatch at sigma={sig_used} for k={kp}: N_k(sigma)={n_below_sig} != n_occ={system.n_occ}."
            )

        expected_split: Optional[Tuple[int, int]] = None
        if sigma_inside:
            n_left = n_below_sig - n_below_a
            n_right = n_below_b - n_below_sig
            if n_left < 0 or n_right < 0:
                raise RuntimeError(
                    f"Monotonicity violation at sigma={sig_used}, k={kp}: N(a)={n_below_a}, N(sigma)={n_below_sig}, N(b)={n_below_b}."
                )
            expected_split = (n_left, n_right)

        min_rc_k = min(
            slice_a.inner_rcond,
            slice_a.schur_rcond_per_k[ik],
            slice_b.inner_rcond,
            slice_b.schur_rcond_per_k[ik],
            slice_sigma.inner_rcond,
            slice_sigma.schur_rcond_per_k[ik],
        )

        if expected_total == 0 and not compute_band_edges:
            # Empty effective window (a_used, b_used) containing (a_raw, b_raw) is trivially sliver-root-free.
            sliver_empty_ok = (a_used <= a_raw) and (b_used >= b_raw)
            flags_empty: Tuple[str, ...] = () if sliver_empty_ok else ("effective_window_shrunk_inside_requested",)
            cert0 = WindowCountCertificate(
                window_eV=(a_raw, b_raw),
                k_frac=kp,
                n_below_a=n_below_a,
                n_below_b=n_below_b,
                expected_count=0,
                found_count=0,
                count_match=sliver_empty_ok,
                max_residual_eV=0.0,
                max_orthogonality_defect=0.0,
                min_shift_rcond=min_rc_k,
                solver_path="sparse_nd_ldlh_cbr",
                peak_rss_mib=_current_peak_rss_mib(),
                shift_sigma_eV=sig_used,
                n_below_sigma=n_below_sig,
                interior_dim_I=nI,
                contact_dim_B=nB,
                nudged_shifts=tuple(nudges_recorded),
                suspect_state_flags=flags_empty,
                requested_window_eV=(a_raw, b_raw),
                effective_window_eV=(a_used, b_used),
                sliver_root_free_certified=sliver_empty_ok,
                requested_count_certified=sliver_empty_ok,
            )
            k_results.append(
                ContactSlicingKResult(
                    k_frac=kp,
                    eigenvalues_eV=np.empty(0, dtype=np.float64),
                    eigenvectors=np.empty((N, 0), dtype=np.complex128),
                    residuals_eV=np.empty(0, dtype=np.float64),
                    orthogonality_defect=0.0,
                    certificate=cert0,
                )
            )
            continue

        solve_S = schur_solvers[ik]

        def _apply_shifted_inverse(Q_blk: np.ndarray) -> np.ndarray:
            """Exact Woodbury / Contact Block Reduction solve ``(H_contact(k) - sigma I)^{-1} Q_blk``."""
            out = np.empty_like(Q_blk)
            if nB == 0:
                out[I_idx, :] = ldl_sigma.solve(Q_blk[I_idx, :])
                return out
            q_B = Q_blk[B_idx, :]
            q_I = Q_blk[I_idx, :]
            if nI == 0:
                out[B_idx, :] = solve_S(q_B)
                return out
            u_I = ldl_sigma.solve(q_I)
            rhs_B = q_B - (system.R_H_csr @ u_I)
            x_B = solve_S(rhs_B)
            out[B_idx, :] = x_B
            if Z_cached is not None:
                out[I_idx, :] = u_I - (Z_cached @ x_B)
            else:
                out[I_idx, :] = ldl_sigma.solve(q_I - (system.R_csr @ x_B))
            return out

        if block_width is not None:
            b_w = min(N, max(1, int(block_width)))
        else:
            b_w = min(N, max(8, min(16, max(8, (expected_total + 1) // 2))))

        rng = np.random.default_rng(int(seed))
        Q_basis = np.empty((N, 0), dtype=np.complex128)
        W_basis = np.empty((N, 0), dtype=np.complex128)
        if warm_start_across_k and prev_warm_vecs is not None and prev_warm_vecs.shape[1] > 0:
            # Build a width-b_w starting block mixing previous k-point's converged subspace with random Gaussian
            # perturbation while keeping Q_basis empty so full-degree block Krylov K_m(A, Q_0) is preserved.
            rand_blk = rng.standard_normal((N, b_w)) + 1j * rng.standard_normal((N, b_w))
            n_keep = min(b_w // 2, prev_warm_vecs.shape[1])
            q_next = rand_blk.copy()
            if n_keep > 0:
                q_next[:, :n_keep] = prev_warm_vecs[:, :n_keep] + 0.05 * rand_blk[:, :n_keep]
        else:
            q_next = rng.standard_normal((N, b_w)) + 1j * rng.standard_normal((N, b_w))
        history: List[Dict[str, Any]] = []
        solve_defect = 0.0

        best_ev_win = np.empty(0, dtype=np.float64)
        best_U_win = np.empty((N, 0), dtype=np.complex128)
        best_res_win = np.empty(0, dtype=np.float64)
        best_orth_win = math.inf
        best_edges: Optional[Tuple[float, float]] = None
        best_edge_vecs: Optional[np.ndarray] = None
        passed_k = False

        max_reps = max(int(check_every), min(int(max_blocks), max(1, (N + b_w - 1) // b_w)))
        chk_step = max(1, int(check_every))
        counts_ever_ok = False

        # Use prefetched thread-safe Thick-Restart Lanczos result if already verified, otherwise fall through
        # cleanly to the full block-Krylov solver.
        pref_k = trl_prefetched.get(ik)
        if pref_k is not None:
            best_ev_win, best_U_win, best_res_win, best_orth_win, best_edges, best_edge_vecs, solve_defect, history = pref_k
            counts_ever_ok = True
            passed_k = True

        # Up to 2 passes: pass 0 grows pure block Krylov (H - sigma I)^{-m} Q_0 uninterrupted;
        # pass 1 injects a fresh b_w random block if pass 0 did not yet pass both count and residual gates.
        for restart_pass in range(2):
            if passed_k or Q_basis.shape[1] >= N:
                break
            if restart_pass > 0:
                q_next = rng.standard_normal((N, b_w)) + 1j * rng.standard_normal((N, b_w))
            reps_this_pass = max_reps if restart_pass == 0 else max(chk_step, max_reps // 2)

            for rep in range(1, reps_this_pass + 1):
                if Q_basis.shape[1] >= N:
                    break
                cur_bw = min(b_w, N - Q_basis.shape[1])
                if q_next.shape[1] != cur_bw:
                    q_next = q_next[:, :cur_bw]
                q_orth = _twice_reorthogonalize_qr(q_next, Q_basis, rng=rng)
                z_blk = _apply_shifted_inverse(q_orth)

                if restart_pass == 0 and rep == 1:
                    hz = system.apply_H_contact(kp, z_blk)
                    solve_defect = float(
                        np.linalg.norm(hz - sig_used * z_blk - q_orth) / max(np.linalg.norm(q_orth), 1e-30)
                    )
                    if strict and solve_defect >= 1e-9:
                        raise RuntimeError(
                            f"Shifted-inverse linear solve defect {solve_defect:.3e} >= 1e-9 at k={kp}, sigma={sig_used}."
                        )

                Q_basis = np.hstack([Q_basis, q_orth])
                W_basis = np.hstack([W_basis, z_blk])
                q_next = z_blk

                if (rep % chk_step != 0) and (Q_basis.shape[1] < N) and (rep < reps_this_pass):
                    continue

                G_proj = Q_basis.conj().T @ W_basis
                G_proj = 0.5 * (G_proj + G_proj.conj().T)
                nu_vals, C0 = linalg.eigh(G_proj, check_finite=False)
                safe_nu = np.where(np.abs(nu_vals) > 1e-15, nu_vals, np.where(nu_vals >= 0.0, 1e-15, -1e-15))
                E_harm = sig_used + 1.0 / safe_nu

                in_mask = (E_harm > a_used) & (E_harm < b_used) & (np.abs(nu_vals) > 1e-15)
                ii = np.flatnonzero(in_mask)

                edge_idx_list: List[int] = []
                below_all = np.flatnonzero((E_harm < sig_used) & (np.abs(nu_vals) > 1e-15))
                above_all = np.flatnonzero((E_harm > sig_used) & (np.abs(nu_vals) > 1e-15))
                has_both_edges = bool(below_all.size > 0 and above_all.size > 0)
                sigma_is_fermi_cut = (system.n_occ is None) or (
                    n_below_sig is not None and int(n_below_sig) == int(system.n_occ)
                )
                if compute_band_edges and has_both_edges and sigma_is_fermi_cut:
                    i_vbm = int(below_all[int(np.argmax(E_harm[below_all]))])
                    i_cbm = int(above_all[int(np.argmin(E_harm[above_all]))])
                    edge_idx_list = [i_vbm, i_cbm]

                sel_all = np.unique(np.concatenate([ii, np.asarray(edge_idx_list, dtype=np.int64)]))
                if sel_all.size > 0:
                    U_sel = Q_basis @ C0[:, sel_all]
                    E_sel = E_harm[sel_all]
                    HU_sel = system.apply_H_contact(kp, U_sel)
                    res_sel = np.linalg.norm(HU_sel - U_sel * E_sel[None, :], axis=0)
                    gram_mat = U_sel.conj().T @ U_sel - np.eye(sel_all.size, dtype=np.complex128)
                    orth_sel = max(float(np.linalg.norm(gram_mat, ord=2)), float(np.max(np.abs(gram_mat))))
                    max_res_sel = float(np.max(res_sel))
                else:
                    U_sel = np.empty((N, 0), dtype=np.complex128)
                    E_sel = np.empty(0, dtype=np.float64)
                    res_sel = np.empty(0, dtype=np.float64)
                    orth_sel = 0.0
                    max_res_sel = 0.0

                if expected_split is not None:
                    found_split = (int(np.sum(E_harm[ii] < sig_used)), int(np.sum(E_harm[ii] > sig_used)))
                    counts_ok = found_split == expected_split
                    rec_counts: Any = list(found_split)
                else:
                    counts_ok = int(ii.size) == expected_total
                    rec_counts = int(ii.size)
                if counts_ok:
                    counts_ever_ok = True

                step_ok = bool(
                    counts_ok
                    and (max_res_sel < float(residual_tol_eV))
                    and (orth_sel < float(orthogonality_tol))
                )
                history.append(
                    {
                        "m": int(Q_basis.shape[1]),
                        "counts": rec_counts,
                        "residual": max_res_sel,
                        "gram": orth_sel,
                        "passed": step_ok,
                    }
                )

                # Extract sorted strict-window subset
                if ii.size > 0:
                    pos_in_sel = np.searchsorted(sel_all, ii)
                    ev_w_raw = E_sel[pos_in_sel]
                    U_w_raw = U_sel[:, pos_in_sel]
                    res_w_raw = res_sel[pos_in_sel]
                    ord_w = np.argsort(ev_w_raw)
                    best_ev_win = ev_w_raw[ord_w]
                    best_U_win = U_w_raw[:, ord_w]
                    best_res_win = res_w_raw[ord_w]
                    if best_U_win.shape[1] > 0:
                        gw = best_U_win.conj().T @ best_U_win - np.eye(best_U_win.shape[1], dtype=np.complex128)
                        best_orth_win = max(float(np.linalg.norm(gw, ord=2)), float(np.max(np.abs(gw))))
                    else:
                        best_orth_win = 0.0
                else:
                    best_ev_win = np.empty(0, dtype=np.float64)
                    best_U_win = np.empty((N, 0), dtype=np.complex128)
                    best_res_win = np.empty(0, dtype=np.float64)
                    best_orth_win = 0.0

                if compute_band_edges and len(edge_idx_list) == 2:
                    pe = np.searchsorted(sel_all, np.asarray(edge_idx_list, dtype=np.int64))
                    ev_e = E_sel[pe]
                    ord_e = np.argsort(ev_e)
                    best_edges = (float(ev_e[ord_e[0]]), float(ev_e[ord_e[1]]))
                    best_edge_vecs = U_sel[:, pe][:, ord_e]

                if step_ok:
                    if best_U_win.shape[1] > 0:
                        ev_pol, U_pol, res_pol, orth_pol = _ofrr_polish_c128(
                            lambda V, _kp=kp: system.apply_H_contact(_kp, V),
                            best_U_win,
                        )
                        if ev_pol.size > 1:
                            ord_pol = np.argsort(ev_pol)
                            ev_pol = ev_pol[ord_pol]
                            U_pol = U_pol[:, ord_pol]
                            res_pol = res_pol[ord_pol]
                        pol_in = (ev_pol > a_used) & (ev_pol < b_used)
                        if expected_split is not None:
                            pol_split = (int(np.sum(ev_pol < sig_used)), int(np.sum(ev_pol > sig_used)))
                            pol_count_ok = bool(np.all(pol_in)) and (pol_split == expected_split)
                        else:
                            pol_count_ok = bool(np.all(pol_in)) and (int(ev_pol.size) == expected_total)
                        if (
                            pol_count_ok
                            and float(np.max(res_pol)) <= max(float(np.max(best_res_win)), 1e-13)
                            and orth_pol < float(orthogonality_tol)
                        ):
                            best_ev_win = ev_pol
                            best_U_win = U_pol
                            best_res_win = res_pol
                            best_orth_win = orth_pol

                    if compute_band_edges:
                        if system.n_occ is not None:
                            n_occ_i = int(system.n_occ)
                            if n_below_a < n_occ_i < n_below_b and best_ev_win.size >= (n_occ_i - n_below_a + 1):
                                idx_v = n_occ_i - n_below_a - 1
                                idx_c = idx_v + 1
                                best_edges = (float(best_ev_win[idx_v]), float(best_ev_win[idx_c]))
                                best_edge_vecs = best_U_win[:, [idx_v, idx_c]]
                            elif n_below_sig == n_occ_i and best_edge_vecs is not None and best_edge_vecs.shape[1] == 2:
                                ev_ep, U_ep, res_ep, orth_ep = _ofrr_polish_c128(
                                    lambda V, _kp=kp: system.apply_H_contact(_kp, V),
                                    best_edge_vecs,
                                )
                                ord_ep = np.argsort(ev_ep)
                                ev_ep = ev_ep[ord_ep]
                                U_ep = U_ep[:, ord_ep]
                                res_ep = res_ep[ord_ep]
                                if (
                                    ev_ep.size == 2
                                    and ev_ep[0] < sig_used < ev_ep[1]
                                    and float(np.max(res_ep)) < float(residual_tol_eV)
                                    and orth_ep < float(orthogonality_tol)
                                ):
                                    best_edges = (float(ev_ep[0]), float(ev_ep[1]))
                                    best_edge_vecs = U_ep
                                else:
                                    best_edges = None
                                    best_edge_vecs = None
                            else:
                                best_edges = None
                                best_edge_vecs = None
                        else:
                            if best_ev_win.size >= 2:
                                lo_p = np.flatnonzero(best_ev_win < sig_used)
                                hi_p = np.flatnonzero(best_ev_win > sig_used)
                                if lo_p.size > 0 and hi_p.size > 0:
                                    idx_v = int(lo_p[-1])
                                    idx_c = int(hi_p[0])
                                    best_edges = (float(best_ev_win[idx_v]), float(best_ev_win[idx_c]))
                                    best_edge_vecs = best_U_win[:, [idx_v, idx_c]]
                    passed_k = True
                    break

        found_cnt = int(best_ev_win.size)
        if expected_split is not None:
            final_split = (int(np.sum(best_ev_win < sig_used)), int(np.sum(best_ev_win > sig_used)))
            eff_count_match = (found_cnt == expected_total) and (final_split == expected_split)
        else:
            eff_count_match = found_cnt == expected_total

        final_max_res = float(np.max(best_res_win)) if found_cnt > 0 else 0.0
        final_orth = 0.0 if found_cnt == 0 else float(best_orth_win)

        # V01 Requested-vs-Effective Window Sliver Proof:
        # When endpoint shifts were nudged (a_used != a_raw or b_used != b_raw),
        # certify that the nudged slivers [a_used, a_raw] and [b_raw, b_used]
        # are provably root-free via per-eigenvalue Bauer-Fike residual bounds
        # before promoting count_match=True for the requested open interval (a_raw, b_raw).
        endpoints_nudged = (a_used != a_raw) or (b_used != b_raw)
        sliver_root_free = True
        endpoint_ambiguous = False
        sliver_contaminated = False
        if endpoints_nudged:
            if a_used > a_raw or b_used < b_raw:
                # Effective window shrank inside requested window -> cannot certify requested coverage
                sliver_root_free = False
                sliver_contaminated = True
            elif found_cnt > 0:
                eps_m = float(np.finfo(np.float64).eps)
                for ev_j, res_j in zip(best_ev_win.tolist(), best_res_win.tolist()):
                    scale_j = max(1.0, abs(float(ev_j)), abs(a_raw), abs(b_raw))
                    delta_j = max(float(res_j), 64.0 * eps_m * scale_j)
                    # Strictly inside requested open interval (a_raw, b_raw) with residual margin?
                    if (float(ev_j) - delta_j <= a_raw) or (float(ev_j) + delta_j >= b_raw):
                        sliver_root_free = False
                        if abs(float(ev_j) - a_raw) <= delta_j or abs(float(ev_j) - b_raw) <= delta_j:
                            endpoint_ambiguous = True
                        else:
                            sliver_contaminated = True

        final_count_match = bool(eff_count_match and sliver_root_free)

        flags_k: List[str] = []
        if not eff_count_match:
            flags_k.append("count_mismatch")
        if endpoints_nudged and not sliver_root_free:
            if sliver_contaminated:
                flags_k.append("sliver_root_contamination")
            if endpoint_ambiguous:
                flags_k.append("unresolved_requested_window_endpoint")
            if "sliver_root_contamination" not in flags_k and "unresolved_requested_window_endpoint" not in flags_k:
                flags_k.append("unresolved_requested_window")
        if compute_band_edges and system.n_occ is not None and best_edges is None:
            flags_k.append("occupation_edges_outside_window_and_pivot")
        if final_max_res >= float(residual_tol_eV):
            flags_k.append("residual_above_tol")
        if final_orth >= float(orthogonality_tol):
            flags_k.append("orthogonality_above_tol")
        if found_cnt > 0:
            min_margin = float(min(np.min(best_ev_win - a_used), np.min(b_used - best_ev_win)))
            if min_margin < 1e-7:
                flags_k.append("near_window_boundary")

        # Note: if effective window converged cleanly (eff_count_match and tolerances met)
        # under allow_shift_nudge=True but the requested open interval is unresolved due to
        # sliver/endpoint roots, return an explicit unresolved certificate (count_match=False,
        # sliver_root_free_certified=False) rather than crashing so callers inspect the unresolved state.
        if strict and (not passed_k or not eff_count_match or final_max_res >= float(residual_tol_eV) or final_orth >= float(orthogonality_tol)):
            raise RuntimeError(
                f"Contact-slicing certification failed at k={kp}: expected={expected_total} (split={expected_split}), "
                f"found={found_cnt}, max_res={final_max_res:.3e} eV, orth={final_orth:.3e}."
            )

        cert_k = WindowCountCertificate(
            window_eV=(a_raw, b_raw),
            k_frac=kp,
            n_below_a=n_below_a,
            n_below_b=n_below_b,
            expected_count=expected_total,
            found_count=found_cnt,
            count_match=final_count_match,
            max_residual_eV=final_max_res,
            max_orthogonality_defect=final_orth,
            min_shift_rcond=min_rc_k,
            solver_path="sparse_nd_ldlh_cbr",
            peak_rss_mib=_current_peak_rss_mib(),
            shift_sigma_eV=sig_used,
            n_below_sigma=n_below_sig,
            interior_dim_I=nI,
            contact_dim_B=nB,
            nudged_shifts=tuple(nudges_recorded),
            suspect_state_flags=tuple(flags_k),
            requested_window_eV=(a_raw, b_raw),
            effective_window_eV=(a_used, b_used),
            sliver_root_free_certified=sliver_root_free,
            requested_count_certified=final_count_match,
        )
        if warm_start_across_k:
            warm_parts: List[np.ndarray] = []
            if best_U_win.shape[1] > 0:
                warm_parts.append(best_U_win)
            if best_edge_vecs is not None and best_edge_vecs.shape[1] > 0:
                warm_parts.append(best_edge_vecs)
            prev_warm_vecs = np.hstack(warm_parts) if warm_parts else None

        k_results.append(
            ContactSlicingKResult(
                k_frac=kp,
                eigenvalues_eV=best_ev_win,
                eigenvectors=best_U_win,
                residuals_eV=best_res_win,
                orthogonality_defect=final_orth,
                certificate=cert_k,
                edge_eigenvalues_eV=best_edges,
                edge_eigenvectors=best_edge_vecs,
                solve_defect=solve_defect,
                subspace_history=history,
            )
        )

    solve_wall_s = time.perf_counter() - t_solve0
    return ContactSlicingResult(
        window_eV=(a_used, b_used),
        shift_sigma_eV=sig_used,
        solver_path="sparse_nd_ldlh_cbr",
        interior_dim_I=nI,
        contact_dim_B=nB,
        k_results=k_results,
        slice_a=slice_a,
        slice_b=slice_b,
        slice_sigma=slice_sigma,
        setup_wall_s=setup_wall_s,
        solve_wall_s=solve_wall_s,
        peak_rss_mib=_current_peak_rss_mib(),
        interior_ldl_factorizations=ldl_total_calls,
    )


__all__ = [
    "DEFAULT_LARGE_SCALE_INTERIOR_THRESHOLD",
    "DEFAULT_ORTHOGONALITY_TOL",
    "DEFAULT_RCOND_MIN",
    "DEFAULT_RESIDUAL_TOL_EV",
    "ShiftRefusedError",
    "WindowCountCertificate",
    "NestedDissectionSymbolic",
    "SparseHermitianLDL",
    "factor_hermitian_dense_ldl",
    "ContactBlockSystem",
    "ShiftInertiaSlice",
    "ContactSlicingKResult",
    "ContactSlicingResult",
    "count_eigenvalues_below_shift_cbr",
    "solve_contact_slicing",
]
