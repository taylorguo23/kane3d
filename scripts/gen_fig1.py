#!/usr/bin/env python3
"""Generate Figure 1: Atomistic neck connectivity, static truncation breakdown,
and exact Contact Block Reduction + Multi-Pivot Schur restoration.

Reads exclusively from verified JSON artifacts:
  - benchmarks/results/core_solvers/connectivity_and_cbr_cpu_verified.json
  - benchmarks/results/core_solvers/multiscale_3d_defect_breakeven.json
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
WO4_JSON = ROOT / "benchmarks" / "results" / "core_solvers" / "multiscale_3d_defect_breakeven.json"
FIG_DIR = ROOT / "paper" / "scipost_codebases" / "figures"
FIG_STEM = "fig1_neck_connectivity_and_gate0"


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


def _sci_math(value: float, digits: int = 2) -> str:
    """Render a finite float as mathtext scientific notation, never raw e notation."""
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def main() -> None:
    _configure_style()
    wo12 = json.loads(WO12_JSON.read_text(encoding="utf-8"))
    wo4 = json.loads(WO4_JSON.read_text(encoding="utf-8"))

    pbse_off = wo12["wo1_pbse_4x4x4_neck_control"]["neck_off"]
    pbse_on = wo12["wo1_pbse_4x4x4_neck_control"]["neck_on"]
    hgte9 = wo12["wo1_hgte_9cell"]
    sweep = wo12["wo2_gate0_sweep_and_78_roots"]["coupling_sweep"]
    g78 = wo12["wo2_gate0_sweep_and_78_roots"]["gate0_78_roots"]["summary"]
    wo4_ctrl = wo4["strong_necking_gate0_control"]

    fig = plt.figure(figsize=(13.6, 7.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.18], height_ratios=[1.0, 1.04],
                          hspace=0.42, wspace=0.92)

    c_blue = "#0072B2"
    c_orange = "#D55E00"
    c_green = "#009E73"
    c_purple = "#CC79A7"
    c_grey = "#555555"

    # Panel (a): Realized 2D periodic hopping graph (PbSe 4x4x4 neck-off vs neck-on)
    ax_a = fig.add_subplot(gs[0, 0])
    xy_off = np.asarray(pbse_off["plot_data"]["atom_coordinates_xy_nm"], dtype=float)
    xy_on = np.asarray(pbse_on["plot_data"]["atom_coordinates_xy_nm"], dtype=float)
    box_x, box_y, _ = pbse_on["plot_data"]["box_lengths_nm"]

    off_set = {tuple(np.round(pt, 5)) for pt in xy_off}
    core_pts = np.array([pt for pt in xy_on if tuple(np.round(pt, 5)) in off_set])
    neck_pts = np.array([pt for pt in xy_on if tuple(np.round(pt, 5)) not in off_set])

    ax_a.add_patch(plt.Rectangle((0.0, 0.0), box_x, box_y, fill=False,
                                 linestyle="--", linewidth=0.9, edgecolor=c_grey))
    if len(core_pts):
        ax_a.scatter(core_pts[:, 0], core_pts[:, 1], s=22, color=c_blue, alpha=0.82,
                     edgecolors="none",
                     label=f"Core atoms ({pbse_off['active_atoms']} neck-off, rank {pbse_off['periodic_winding_ranks'][0]})")
    if len(neck_pts):
        ax_a.scatter(neck_pts[:, 0], neck_pts[:, 1], s=38, marker="D", color=c_orange,
                     edgecolors="black", linewidths=0.45, zorder=4,
                     label=f"Added neck atoms (+{pbse_on['active_atoms'] - pbse_off['active_atoms']} $\\to$ {pbse_on['active_atoms']}, rank {pbse_on['periodic_winding_ranks'][0]})")

    drawn_cb = False
    for cb in pbse_on["plot_data"]["crossing_bond_endpoints"]:
        p0, p1 = cb["endpoints_nm"]
        shift = cb["cell_shift"]
        q1 = [p0[0] + shift[0] * 0.305, p0[1] + shift[1] * 0.305]
        ax_a.plot([p0[0], q1[0]], [p0[1], q1[1]], color=c_orange, linewidth=1.3, alpha=0.82,
                  label=(f"Boundary-crossing bonds ({pbse_on['crossing_bond_count']})" if not drawn_cb else None))
        drawn_cb = True

    hgte_str = ", ".join(f"{d:.1f} nm:r={r}" for d, r in zip(hgte9["neck_diameters_nm"], hgte9["periodic_winding_ranks"]))
    ax_a.text(0.02, 0.025,
              "3D HgTe 9-cell check (diameter:rank):\n"
              f"{hgte_str}\n"
              f"Partition: B={pbse_on['contact_dim_B']} contact,\n"
              f"I={pbse_on['interior_dim_I']} interior spin-orbitals",
              transform=ax_a.transAxes, fontsize=7.0, linespacing=1.15,
              bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.94))
    ax_a.set_xlim(-0.25, box_x + 0.38)
    ax_a.set_ylim(-1.65, box_y + 1.38)
    ax_a.set_xlabel(r"$x$ (nm)")
    ax_a.set_ylabel(r"$y$ (nm)")
    ax_a.set_title(r"(a) Realized Hopping Graph: PbSe $4\times 4\times 4$ Neck Control", loc="left", fontweight="bold")
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.93)

    # Panel (b): Miniband dispersion neck-off (<1e-9 meV) vs neck-on (96.02 / 113.35 meV)
    ax_b = fig.add_subplot(gs[0, 1])
    dek = pbse_on["dense_Ek"]
    win_lists = dek["window_eigenvalues_eV"]
    x_idx = np.arange(len(win_lists), dtype=float)
    kx_vb, ey_vb, kx_cb, ey_cb = [], [], [], []
    for ki, row_e in enumerate(win_lists):
        for ev in row_e:
            if ev < 0.2:
                kx_vb.append(float(ki))
                ey_vb.append(float(ev))
            else:
                kx_cb.append(float(ki))
                ey_cb.append(float(ev))
    ax_b.scatter(kx_vb, ey_vb, s=6.5, color=c_blue, alpha=0.42, edgecolors="none")
    ax_b.scatter(kx_cb, ey_cb, s=6.5, color=c_orange, alpha=0.42, edgecolors="none")

    vbm_curve = np.asarray(dek["vbm_eV"], dtype=float)
    cbm_curve = np.asarray(dek["cbm_eV"], dtype=float)
    ax_b.plot(x_idx, vbm_curve, color=c_blue, linewidth=2.1,
              label=f"Neck-on VB1 ($W_v = {pbse_on['vb_span_meV']:.2f}$ meV)")
    ax_b.plot(x_idx, cbm_curve, color=c_orange, linewidth=2.1,
              label=f"Neck-on CB1 ($W_c = {pbse_on['cb_span_meV']:.2f}$ meV)")

    off_edges = pbse_off["band_edges_eV_Gamma_X_M_Gamma"]
    ax_b.axhline(off_edges[0]["vbm_eV"], color=c_grey, linestyle="--", linewidth=1.3,
                 label=r"Neck-off VB1/CB1 (span $< 10^{-9}$ meV)")
    ax_b.axhline(off_edges[0]["cbm_eV"], color=c_grey, linestyle="--", linewidth=1.3)

    seg = int(dek["segment_points"])
    ticks = [0, seg, 2 * seg, 3 * seg]
    for t in ticks[1:-1]:
        ax_b.axvline(t, color="#DDDDDD", linewidth=0.8, zorder=0)
    ax_b.set_xticks(ticks)
    ax_b.set_xticklabels([r"$\Gamma$", r"$X$", r"$M$", r"$\Gamma$"])
    ax_b.set_xlim(0, ticks[-1])
    # Reserve headroom above CB1 so the upper-left legend cannot cover the band.
    ax_b.set_ylim(-0.68, 1.55)
    ax_b.set_ylabel("Energy $E$ (eV)")
    ax_b.set_title("(b) Neck-Induced Miniband Dispersion & Certified Window", loc="left", fontweight="bold")
    ax_b.text(0.025, 0.43,
              f"Neck-off spans: CB {_sci_math(pbse_off['cb_span_meV'])} meV, VB {_sci_math(pbse_off['vb_span_meV'])} meV\n"
              rf"Neck-on gap $E_g(\Gamma) = {pbse_on['energy_diagram']['direct_gap_eV']:.4f}$ eV (13/13 $k$ counts match)",
              transform=ax_b.transAxes, fontsize=7.1,
              bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.94))
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.93)

    # Panel (c): Gate-0 coupling sweep lambda in [0.1, 1.0]
    ax_c = fig.add_subplot(gs[1, 0])
    lam = np.asarray(sweep["lambda_values"], dtype=float)
    err_m16 = np.asarray(sweep["m16_trend_meV"], dtype=float)
    err_m240 = np.asarray(sweep["m240_trend_meV"], dtype=float)
    err_p1_meV = np.asarray(sweep["p1_ordered_error_eV"], dtype=float) * 1e3
    leak_pct = np.asarray(sweep["m16_leakage_fraction"], dtype=float) * 100.0

    ax_c.semilogy(lam, err_m16, "o-", color=c_orange, linewidth=1.9, markersize=4.8,
                  label=rf"Static $m=16$ projection ({err_m16[0]:.2f} $\to$ {err_m16[-1]:.2f} meV)")
    ax_c.semilogy(lam, err_m240, "s--", color=c_purple, linewidth=1.4, markersize=4.2,
                  label=rf"Static $m=240$ projection ({err_m240[-1]:.2f} meV at $\lambda=1$)")
    ax_c.semilogy(lam, err_p1_meV, "^-", color=c_green, linewidth=1.9, markersize=4.8,
                  label=rf"Path P1 CBR + Sylvester ($\leq$ {_sci_math(np.max(err_p1_meV))} meV)")

    ax_c.axhline(1.0, color=c_grey, linestyle=":", linewidth=1.0, label="1.0 meV accuracy gate")
    ax_c.set_xlabel(r"Inter-dot neck coupling scale $\lambda$")
    ax_c.set_ylabel("Worst band-edge / ordered error (meV)")
    # Include the full P1 curve (minimum 8.77e-12 meV) and the static error bars.
    ax_c.set_ylim(1e-12, 3e2)
    ax_c.set_title(r"(c) Gate-0 Coupling Sweep ($\lambda \in [0.1, 1.0]$)", loc="left", fontweight="bold")

    ax_c2 = ax_c.twinx()
    ax_c2.plot(lam, leak_pct, "d:", color=c_blue, linewidth=1.3, markersize=3.8, alpha=0.85)
    ax_c2.set_ylabel(r"Leaked norm $1 - \|P_{16}\psi\|^2$ (%)", color=c_blue, labelpad=12)
    ax_c2.tick_params(axis="y", labelcolor=c_blue, pad=5)
    ax_c2.set_ylim(0.0, 12.0)

    ax_c.text(0.03, 0.43,
              rf"At $\lambda=1.0$: leaked norm = {leak_pct[-1]:.1f}%" + "\n"
              f"Gate-0 corpus: {g78['matched_roots']}/{g78['total_roots']} roots matched\n"
              # benchmarks/export_connectivity_and_cbr.py:498,581 uses <1e-12 eV.
              f"Max error = {_sci_math(g78['max_ordered_error_eV'])} eV (< $10^{{-12}}$ eV)",
              transform=ax_c.transAxes, fontsize=7.0,
              bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.94))
    # Keep the legend below the axes: P1 occupies the lowest visible decade.
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2,
                frameon=True, framealpha=0.93, fontsize=6.6,
                columnspacing=1.0, handlelength=2.2)

    # Panel (d): Negative controls vs exact certified solvers at strong necking (lambda = 1.0)
    ax_d = fig.add_subplot(gs[1, 1])
    sp_err = float(wo4_ctrl["single_pivot_valence_control"]["opposite_conduction_edge_err_meV"])
    mp_err = float(wo4_ctrl["multi_pivot_bordered_schur"]["max_ordered_error_meV"])
    g0_err_meV = float(g78["max_ordered_error_eV"]) * 1e3

    labels = [
        "Single-pivot Schur\n(opposite edge, neg. ctrl)",
        "Static $m=16$\ntruncated basis",
        "Static $m=240$\nenlarged basis",
        "Multi-pivot bordered\nSchur (6 pivots, $k=3$)",
        "Path P1 Sparse CBR\n+ Sylvester (78/78)",
    ]
    vals = [sp_err, err_m16[-1], err_m240[-1], mp_err, g0_err_meV]
    colors = ["#B22222", c_orange, c_purple, c_blue, c_green]

    y_pos = np.arange(len(labels))
    bars = ax_d.barh(y_pos, vals, color=colors, height=0.58, edgecolor="black", linewidth=0.5)
    ax_d.set_xscale("log")
    ax_d.axvline(1.0, color=c_grey, linestyle=":", linewidth=1.1)
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(labels, fontsize=7.6)
    ax_d.invert_yaxis()
    # Leave generous logarithmic headroom for every numeric label beyond bar ends.
    ax_d.set_xlim(1e-13, 5e6)
    ax_d.set_xlabel("Maximum ordered / opposite-edge error at strong necking (meV)")
    ax_d.set_title("(d) Negative Controls vs. Certified Exact Restorations", loc="left", fontweight="bold")

    for bar, val in zip(bars, vals):
        txt = f"{val:.2f} meV" if val >= 1.0 else f"{_sci_math(val)} meV"
        # Keep every value outside its bar in dark text, clear of the 1 meV gate.
        label_x = val * 1.12 if val >= 1.0 else val * 1.35
        ax_d.annotate(txt, xy=(label_x, bar.get_y() + bar.get_height() / 2.0),
                      xytext=(5, 0), textcoords="offset points",
                      va="center", ha="left", fontsize=7.3, fontweight="bold",
                      color=c_grey, annotation_clip=False)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIG_DIR / f"{FIG_STEM}.pdf"
    png_out = FIG_DIR / f"{FIG_STEM}.png"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {pdf_out} and {png_out}")


if __name__ == "__main__":
    main()
