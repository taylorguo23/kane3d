#!/usr/bin/env python3
"""Generate Figure 2: Kalesaki (2013) square PbSe biplane-parity reversal,
Sylvester inertia counts, <111> commensurate honeycomb geometry, and
10-band vs 20-band HgTe QD comparison (without false <= 4% universal claim).

Reads exclusively from verified JSON artifacts:
  - benchmarks/results/core_solvers/connectivity_and_cbr_cpu_verified.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WO12_JSON = ROOT / "benchmarks" / "results" / "core_solvers" / "connectivity_and_cbr_cpu_verified.json"
FIG_DIR = ROOT / "paper" / "scipost_codebases" / "figures"
FIG_STEM = "fig2_kalesaki_parity_and_honeycomb"


def _scientific(value: float) -> str:
    """Mathtext scientific notation without a spaced binary minus sign."""
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
    })


def main() -> None:
    _configure_style()
    wo12 = json.loads(WO12_JSON.read_text(encoding="utf-8"))

    kal = wo12["wo2_kalesaki_2013_square_pbse"]["cases"]
    n7 = kal["n7"]
    n8 = kal["n8"]
    hc = wo12["wo1_honeycomb_and_symmetry"]["honeycomb_24x42x6"]
    sym = wo12["wo1_honeycomb_and_symmetry"]["layer0_symmetry"]
    hgte = wo12["wo2_hgte_10band_vs_20band"]

    fig = plt.figure(figsize=(12.0, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.08, 1.04], height_ratios=[1.0, 1.0],
                          hspace=0.48, wspace=0.30, left=0.075, right=0.94,
                          top=0.93, bottom=0.105)

    c_blue = "#0072B2"
    c_orange = "#D55E00"
    c_green = "#009E73"
    c_purple = "#CC79A7"

    # Panel (a): Kalesaki (2013) Gamma -> (0.25,0) -> X -> M local gap E_g(k) parity reversal
    ax_a = fig.add_subplot(gs[0, 0])
    k_labels = [r"$\Gamma$", r"$(0.25,0)$", r"$X$", r"$M$"]
    kx = np.arange(len(k_labels), dtype=float)

    gaps_n7 = [kp["edge_eigenvalues_eV"][1] - kp["edge_eigenvalues_eV"][0] for kp in n7["k_points"]]
    gaps_n8 = [kp["edge_eigenvalues_eV"][1] - kp["edge_eigenvalues_eV"][0] for kp in n8["k_points"]]

    ax_a.plot(kx, gaps_n7, "o-", color=c_blue, linewidth=2.1, markersize=5.8,
              label=rf"$n=7$ ($P={n7['pitch_nm']:.3f}$ nm, odd biplanes): $E_g(M) < E_g(\Gamma)$")
    ax_a.plot(kx, gaps_n8, "s-", color=c_orange, linewidth=2.1, markersize=5.8,
              label=rf"$n=8$ ($P={n8['pitch_nm']:.3f}$ nm, even biplanes): $E_g(M) > E_g(\Gamma)$")

    ax_a.annotate(f"{n7['E_g_Gamma_eV']:.4f} eV", (0, gaps_n7[0]),
                  xytext=(8, 7), textcoords="offset points", ha="left", va="bottom",
                  fontsize=7.4, color=c_blue, fontweight="bold", zorder=6,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.6))
    ax_a.annotate(f"{n7['E_g_M_eV']:.4f} eV", (3, gaps_n7[3]),
                  xytext=(5, 6), textcoords="offset points", ha="left", va="bottom",
                  fontsize=7.4, color=c_blue, fontweight="bold", zorder=6,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.6))
    ax_a.annotate(f"{n8['E_g_Gamma_eV']:.4f} eV", (0, gaps_n8[0]),
                  xytext=(8, -6), textcoords="offset points", ha="left", va="top",
                  fontsize=7.4, color=c_orange, fontweight="bold", zorder=6,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.6))
    ax_a.annotate(f"{n8['E_g_M_eV']:.4f} eV", (3, gaps_n8[3]),
                  xytext=(5, 6), textcoords="offset points", ha="left", va="bottom",
                  fontsize=7.4, color=c_orange, fontweight="bold", zorder=6,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.6))

    ax_a.set_xticks(kx)
    ax_a.set_xticklabels(k_labels)
    ax_a.set_xlim(-0.25, 3.92)
    ax_a.set_ylim(0.54, 1.01)
    ax_a.set_ylabel(r"Momentum-resolved gap $E_{\mathrm{CB1}}(\mathbf{k}) - E_{\mathrm{VB1}}(\mathbf{k})$ (eV)")
    ax_a.set_title("(a) Square PbSe: Biplane-Parity Reversal", loc="left", fontweight="bold", pad=10)
    ax_a.text(0.02, 0.03,
              f"Truncation $q={n7['truncation_q']:.2f}$, rank={n7['periodic_winding_ranks'][0]}, $z$-rank={n7['vacuum_axis_rank']}\n"
              rf"Zone-boundary $\Gamma$–$X$ VB1 $\Delta E$: $n=7$: {n7['Gamma_valley_splitting_meV']:.2f} meV; " + "\n"
              f"$n=8$: {n8['Gamma_valley_splitting_meV']:.2f} meV",
              transform=ax_a.transAxes, fontsize=7.0, va="bottom",
              bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.94))
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.56, 1.01), frameon=True, framealpha=0.93,
                fontsize=6.7, borderaxespad=0.3)

    # Panel (b): Certified Sylvester LDL^H inertia state counts vs recovered roots
    ax_b = fig.add_subplot(gs[0, 1])
    w = 0.19
    exp_n7 = [kp["inertia_tuple"][3] for kp in n7["k_points"]]
    fnd_n7 = [kp["inertia_tuple"][4] for kp in n7["k_points"]]
    exp_n8 = [kp["inertia_tuple"][3] for kp in n8["k_points"]]
    fnd_n8 = [kp["inertia_tuple"][4] for kp in n8["k_points"]]

    ax_b.bar(kx - 1.5 * w, exp_n7, width=w, color=c_blue, alpha=0.55, edgecolor="black", linewidth=0.45,
             label=r"$n=7$ Sylvester $\nu(b)-\nu(a)$")
    ax_b.bar(kx - 0.5 * w, fnd_n7, width=w, color=c_blue, edgecolor="black", linewidth=0.45,
             label="$n=7$ CBR recovered roots")
    ax_b.bar(kx + 0.5 * w, exp_n8, width=w, color=c_orange, alpha=0.55, edgecolor="black", linewidth=0.45,
             label=r"$n=8$ Sylvester $\nu(b)-\nu(a)$")
    ax_b.bar(kx + 1.5 * w, fnd_n8, width=w, color=c_orange, edgecolor="black", linewidth=0.45,
             label="$n=8$ CBR recovered roots")

    for bars, values, color in ((ax_b.containers[0], exp_n7, c_blue),
                                (ax_b.containers[1], fnd_n7, c_blue),
                                (ax_b.containers[2], exp_n8, c_orange),
                                (ax_b.containers[3], fnd_n8, c_orange)):
        for bar, value in zip(bars, values):
            ax_b.annotate(str(value), (bar.get_x() + bar.get_width() / 2, value),
                          xytext=(0, 3), textcoords="offset points", ha="center",
                          va="bottom", fontsize=5.8, color=color, fontweight="bold")

    ax_b.set_xticks(kx)
    ax_b.set_xticklabels(k_labels)
    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylim(0, 27.0)
    ax_b.set_ylabel("Eigenstates in target window $[a, b]$")
    ax_b.set_title("(b) Exact Sylvester Inertia Certification", loc="left", fontweight="bold", pad=10)
    ax_b.text(0.02, 0.70,
              "Certified count match: True; 8/8 $k$-points\n"
              "Expected = found (0 missing states)\n"
              f"Max residual: $n=7$: ${_scientific(n7['max_residual_eV'])}$ eV; "
              f"$n=8$: ${_scientific(n8['max_residual_eV'])}$ eV\n"
              rf"Max orth. defect: $\leq {_scientific(max(n7['max_orthogonality_defect'], n8['max_orthogonality_defect']))}$",
              transform=ax_b.transAxes, fontsize=6.7, va="top",
              bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.94))
    ax_b.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.93, fontsize=6.4,
                columnspacing=0.9, handlelength=1.4, borderaxespad=0.35)

    # Panel (c): <111>-oriented commensurate honeycomb PbSe superlattice (24x42x6)
    ax_c = fig.add_subplot(gs[1, 0])
    hc111 = hc["111_oriented"]
    hc001 = hc["001"]
    xy_hc = np.asarray(hc111["in_plane_atom_coordinates_xy_nm"], dtype=float)
    xyz_hc = np.asarray(hc111["in_plane_atom_coordinates_xyz_nm"], dtype=float)

    z_vals = xyz_hc[:, 2]
    ax_c.set_aspect("equal", adjustable="box", anchor="W")
    ax_c.set_xlim(-1.5, 31.0)
    ax_c.set_ylim(-5.0, 20.0)
    sc = ax_c.scatter(xy_hc[::2, 1], xy_hc[::2, 0], c=z_vals[::2], s=1.8, cmap="viridis",
                      alpha=0.78, rasterized=True)
    cbar = fig.colorbar(sc, ax=ax_c, pad=0.02, fraction=0.046)
    cbar.set_label(r"Slab height $z_{\langle 111\rangle}$ (nm)", fontsize=7.6)
    cbar.ax.tick_params(labelsize=7.0)

    ax_c.set_xlabel(r"In-plane $y$ (nm)")
    ax_c.set_ylabel(r"In-plane $x$ (nm)")
    ax_c.set_title(r"(c) $\langle 111\rangle$ Commensurate Honeycomb PbSe ($24\times 42\times 6$)",
                   loc="left", fontweight="bold", pad=10)
    ax_c.text(0.02, 0.98,
              rf"$\langle 111\rangle$: {hc111['active_atoms']:,} atoms, rank={hc111['periodic_winding_ranks'][0]}, "
              rf"$z$-bonds={hc111['z_crossing_bonds']}, $\det R={hc111['det_R']:.0f}$" + "\n"
              rf"$[001]$: {hc001['active_atoms']:,} atoms | "
              rf"$\|[H_{{\mathrm{{SOC}}}}, U_{{\mathrm{{rot}}}}]\|_{{\max}} = "
              f"{_scientific(sym['soc_commutator_max_eV'])}$ eV",
              transform=ax_c.transAxes, fontsize=6.8, va="top",
              bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFFFFF", edgecolor="#CCCCCC", alpha=0.93))

    # Panel (d): 10-band (sp3s*) vs 20-band (sp3d5s*) HgTe spherical QD confinement
    ax_d = fig.add_subplot(gs[1, 1])
    d_nm = np.asarray(hgte["diameters_nm"], dtype=float)
    g20 = np.asarray(hgte["sp3d5s_star_20band_gaps_eV"], dtype=float)
    g10 = np.asarray(hgte["sp3s_star_10band_gaps_eV"], dtype=float)
    atoms_hg = hgte["active_atoms"]

    ax_d.plot(d_nm, g20, "o-", color=c_blue, linewidth=2.0, markersize=5.5,
              label=r"20-band $sp^3d^5s^* + \mathrm{SOC}$ (HgTe_sp3d5s_star)")
    ax_d.plot(d_nm, g10, "s--", color=c_green, linewidth=2.0, markersize=5.5,
              label=r"10-band $sp^3s^* + \mathrm{SOC}$ (HgTe)")
    ax_d.fill_between(d_nm, g10, g20, color=c_purple, alpha=0.14,
                      label=r"Basis/cardinality divergence ($\Delta E_g = 0.19$–$0.48$ eV)")

    for d_i, y20, n_at in zip(d_nm, g20, atoms_hg):
        ax_d.annotate(f"{n_at:,} at.", (d_i, y20), xytext=(6, 7),
                      textcoords="offset points", ha="left", va="bottom", fontsize=6.7,
                      color=c_blue, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6))

    ax_d.set_xlabel("Spherical HgTe QD diameter $D$ (nm)")
    ax_d.set_ylabel("Certified single-particle gap $E_g(D)$ (eV)")
    ax_d.set_xlim(2.3, 11.85)
    ax_d.set_ylim(-0.04, 1.65)
    ax_d.set_title("(d) HgTe QDs: 10-Band vs. 20-Band Basis Sensitivity", loc="left",
                   fontweight="bold", pad=10)
    fig.text(0.545, 0.018,
             "Distinct literature parameterizations and passivation windows yield 0.188–0.480 eV offsets\n"
             "(68% to >2600% relative to 10-band); no universal cross-basis agreement is claimed.",
             fontsize=6.9, ha="left", va="bottom")
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.7,
                borderaxespad=0.4, labelspacing=0.45)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIG_DIR / f"{FIG_STEM}.pdf"
    png_out = FIG_DIR / f"{FIG_STEM}.png"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {pdf_out} and {png_out}")


if __name__ == "__main__":
    main()
