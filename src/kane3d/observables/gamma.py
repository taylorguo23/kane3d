"""Optical and band-slope checks on projected HgTe zone-centre matrices.

No eigensystem of the full supercell is built here. The bundled 6 by 6
matrices are projections of physical hopping derivatives onto the top
occupied quartet and the bottom empty doublet, in that order.
"""
from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
from importlib.resources import files
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from kane3d import __version__

NECKS_NM = (2.2, 2.4, 2.5, 2.8, 3.0, 3.2)
DATA_SHA256 = "abd2b17f177d6b009e5379dce25039d1f36a6da0303275e713a0133de797f166"


@lru_cache(maxsize=1)
def _fixture():
    raw = files("kane3d.observables").joinpath("hgte_gamma.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError("HgTe projection checksum mismatch")
    return json.loads(raw)


def _unit(x):
    v = np.asarray(x, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or not np.any(v):
        raise ValueError("A direction must have three finite components and nonzero length")
    v = v / np.max(np.abs(v))
    return v / np.linalg.norm(v)


def _from_projection(h, direction):
    n = _unit(direction)
    off = np.outer(n, n)
    np.fill_diagonal(off, 0.)
    p = float(np.sqrt(1.5) * np.linalg.norm(off))
    projection = np.einsum("a,aij->ij", n, h)
    ev, vectors = np.linalg.eigh(projection[:4, :4])
    ec = np.linalg.eigvalsh(projection[4:, 4:])
    alpha = float(np.linalg.norm(h[0, :4, :4]) / 2.)
    # On a coordinate axis the top slope is a doublet. Its equally
    # populated response is well defined, an individual line is not.
    rank = 2 if np.count_nonzero(n) == 1 else 1
    if rank == 1 and (p == 0. or ev[-1]-ev[-2] <= 1.e-7*alpha):
        raise ValueError("The top slope is unresolved near this coordinate axis")
    dipoles = h[:, 4:, :4] @ vectors[:, -rank:]
    optical = np.einsum("aik,bik->ab", dipoles.conj(), dipoles).real / rank
    trace = float(np.trace(optical))
    if trace <= 0.:
        raise ArithmeticError("Vanishing transition strength")
    tensor = optical / trace
    prediction = np.eye(3) / 3.
    if rank == 1:
        prediction -= off / (2.*p)
    measured = float(ec[0] - ev[-1])
    slope = -alpha * np.sqrt(1. + p)
    difference = float(np.max(np.abs(tensor - prediction)))
    relative = float(abs(measured / slope - 1.))
    return dict(direction=n.tolist(), p=p, initial_rank=rank, alpha_eV=alpha,
                occupied_slopes_eV=ev.tolist(), empty_slopes_eV=ec.tolist(),
                gap_slope_eV=measured, predicted_gap_slope_eV=float(slope),
                slope_relative_error=relative, transition_trace_eV2=trace,
                normalized_tensor=tensor.tolist(), predicted_tensor=prediction.tolist(),
                max_tensor_error=difference, passed=bool(difference < 1.e-5 and relative < 1.e-5))


def gamma_response(neck_nm: float = 2.5, direction: Sequence[float] = (1., 1., 1.)) -> dict:
    """Compare a projected direct-gap derivative and linear polarization tensor.

    The direction is in cubic reciprocal-cell coordinates. The slope has
    units of eV per unit dimensionless radius. For real unit polarization e,
    e.T @ normalized_tensor @ e is the fraction of the three-axis strength.
    The width must be one of the six actual masks. No interpolation is used.
    """
    if neck_nm not in NECKS_NM:
        raise ValueError(f"Select one of these neck diameters in nm: {NECKS_NM}")
    source = _fixture()
    m = source["masks"][f"neck{round(neck_nm*10)}"]
    d = m["derivative"]
    h = np.asarray(d["real"]) + 1j*np.asarray(d["imag"])
    result = _from_projection(h, direction)
    result.update(schema="kane3d.gamma-response.v1", version=__version__, neck_nm=m["neck_nm"],
                  basis_dimension=m["dimension"], occupancy=m["occupancy"],
                  gap_gamma_eV=m["levels_eV"][1]-m["levels_eV"][0],
                  fixture_sha256=DATA_SHA256, source_record=m["source"],
                  source_wheel=source["source_wheel"], position=source["conventions"]["position"],
                  scope="Projected directional limit at Gamma. Linear polarization, final pair summed. "
                        "No finite-radius gap, absorption magnitude or bulk topology inferred.")
    return result


def _meridian(neck_nm):
    angles = np.unique(np.r_[np.linspace(0., 90., 181), np.degrees(np.arctan(np.sqrt(2.)))])
    a, b = _unit([1., 1., 1.]), _unit([0., 1., -1.])
    for deg in angles:
        theta = np.radians(deg)
        y = np.sin(theta) / np.sqrt(2.)
        report = gamma_response(neck_nm, [np.cos(theta), y, y])
        r = np.array(report["normalized_tensor"])
        yield dict(angle_deg=float(deg), initial_rank=report["initial_rank"],
                   gap_slope_meV=1000.*report["gap_slope_eV"],
                   predicted_slope_meV=1000.*report["predicted_gap_slope_eV"],
                   along_111=float(a @ r @ a), along_01bar1=float(b @ r @ b),
                   tensor_error=report["max_tensor_error"], passed=report["passed"])


def save_gamma_example(result: dict, folder: Path) -> None:
    """Write the requested ray and a fixed, separate meridian scan to a fresh folder."""
    from matplotlib.figure import Figure

    folder = Path(folder)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError("Select a new or empty output directory")
    rows = list(_meridian(result["neck_nm"]))
    if not all(r["passed"] for r in rows):
        raise ArithmeticError("Projection check failed on the example path")
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"ray.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    with (folder/"meridian.csv").open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    f = Figure(figsize=(7.4, 5.2))
    ax, bx = f.subplots(2, 1, sharex=True)
    f.subplots_adjust(left=.14, right=.96, bottom=.13, top=.84, hspace=.16)
    blue, rust, ink = "#15568c", "#b04414", "#16334a"
    theta = np.degrees(np.arctan(np.sqrt(2.)))
    f.text(.14, .939, f"HgTe array with a {result['neck_nm']:.1f} nm neck", size=14,
           color=ink, weight="bold")
    f.text(.14, .892, "Directional limit at Γ    /    [100] → [111] → [011]", color=ink, size=10)
    for axis in (ax, bx):
        axis.spines[["right","top"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dce5ed", lw=.6)
        axis.axvline(theta, color="#687f90", ls=":", lw=1.)
        axis.tick_params(labelsize=9, colors=ink)
        axis.set_xlim(-2., 92.)
    def column(k):
        return np.array([q[k] for q in rows])
    x = column("angle_deg")
    ax.plot(x, column("predicted_slope_meV"), lw=2.3, color=blue, label="Symmetry prediction")
    ax.plot(x[::10], column("gap_slope_meV")[::10], "o", color=rust, ms=4.,
            mfc="white", label="Projected matrices")
    ax.set_ylabel("Gap slope\n(meV / r.l.u.)", color=ink)
    ax.set_ylim(bottom=np.min(column("gap_slope_meV"))*1.04)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.text(theta-1.2, .94, "[111]", transform=ax.get_xaxis_transform(), color="#506577",
            ha="right", va="top", size=8.5)
    for key,tag,color in [("along_111","[111]",blue),("along_01bar1","[0 1 −1]",rust)]:
        bx.plot(x[1:], column(key)[1:], lw=2.2, color=color, label=tag)
    bx.scatter([0.],[1./3.],color=ink,marker="D",s=24,label="Doublet average",zorder=5)
    bx.set_ylim(-.025, .68)
    bx.set_ylabel("Polarization fraction", color=ink)
    bx.legend(loc="upper left", ncol=3, columnspacing=1., frameon=False, fontsize=8.5)
    bx.set_xticks([0.,15.,30.,45.,60.,75.,90.])
    bx.set_xlabel("Angle from [100] in the plane y = z (degrees)", color=ink)
    f.savefig(folder/"meridian.png",dpi=190)
    f.savefig(folder/"meridian.pdf",metadata={"CreationDate":None,"ModDate":None})
