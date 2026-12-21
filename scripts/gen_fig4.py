#!/usr/bin/env python3
"""Render Figure 4 from the three locked core-solver benchmark artifacts only."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "benchmarks" / "results" / "core_solvers"
OUT = ROOT / "paper" / "scipost_codebases" / "figures"
STEM = "fig4_solver_pareto_and_multiscale_t0"

# Okabe--Ito colour-blind-safe palette.
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
INK = "#222222"
GREY = "#666666"


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "axes.linewidth": 0.85,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.55,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax, label: str) -> None:
    ax.text(
        -0.105, 1.045, f"({label})", transform=ax.transAxes,
        fontsize=11.0, fontweight="bold", va="bottom", ha="left",
    )


def operation_map(bench: dict) -> dict:
    return {op["name"]: op for op in bench["operations"]}


def panel_a(fig, spec, bench: dict) -> None:
    # Give the memory ledger its own column: overlaying a second axes on the
    # time axes puts memory text on top of the error bars and trial markers.
    sub = spec.subgridspec(
        2, 2, height_ratios=[4.6, 1.0], hspace=0.42,
        width_ratios=[4.3, 2.0], wspace=0.22,
    )
    ax = fig.add_subplot(sub[0, 0])
    guard_ax = fig.add_subplot(sub[1, :])
    mem_ax = fig.add_subplot(sub[0, 1], sharey=ax, frameon=False)
    panel_label(ax, "a")
    ax.set_title("Paired $\\Gamma$-point ($N_k=1$) wall-time and memory ledger", loc="left", pad=23)

    ops = operation_map(bench)
    labels = [
        ("path_p1_contact_slicing_cpu_n4", "P1 Contact Slicing (CPU)"),
        ("sparse_shift_invert_arpack_cpu_n4", "Sparse shift-invert ARPACK (CPU, uncertified)"),
        ("matrix_free_chebfd_ofrr_cpu_n4", "ChebFD OF-RR (CPU)"),
        ("matrix_free_chebfd_ofrr_gpu_n4", "ChebFD OF-RR (NVIDIA L4)"),
        ("path_p2_kpm_pos_kb2_ldos_gpu_n4", "P2 KPM LDOS (L4, $n=4$)"),
        ("kavrik_n10_kpm_pos_kb2_ldos_telemetry", "P2 KPM LDOS (Kavrik, $M=512, R=4$)"),
    ]
    y_positions = np.arange(len(labels))[::-1]
    for y, (name, _) in zip(y_positions, labels):
        op = ops[name]
        paired = op["paired_timings_ms"]
        cold = np.array([p["wall_ms"] for p in paired if p["phase"] == "cold"]) / 1000
        warm = np.array([p["wall_ms"] for p in paired if p["phase"] == "warm"]) / 1000
        # One line per interleaved pair makes the pairing explicit.
        for c, w in zip(cold, warm):
            ax.plot([c, w], [y, y], color="#BBBBBB", lw=0.65, zorder=1)
        offsets = {"cold": -0.12, "warm": 0.12}
        for phase, vals, colour, marker in (
            ("cold", cold, BLUE, "o"), ("warm", warm, ORANGE, "s")
        ):
            med = op[f"{phase}_median_ms"] / 1000
            half_iqr = op[f"{phase}_iqr_ms"] / 2000
            yy = y + offsets[phase]
            ax.errorbar(
                med, yy, xerr=half_iqr, fmt=marker, ms=4.0, color=colour,
                ecolor=colour, elinewidth=1.0, capsize=2.0, zorder=3,
            )
            ax.scatter(
                vals, np.full_like(vals, yy), s=9, facecolors="none",
                edgecolors=colour, linewidths=0.55, alpha=0.8, zorder=2,
            )
        overall = op["median_ms"] / 1000
        ax.scatter(overall, y, marker="D", s=13, color=INK, zorder=4)
        ax.text(
            1.025, y, f"{overall:.2f} s", transform=ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=8.0, color=INK,
        )

    ax.set_yticks(y_positions, [label for _, label in labels])
    ax.set_xscale("log")
    ax.set_xlim(0.75, 36)
    ax.set_xticks([1, 2, 5, 10, 20, 30], ["1", "2", "5", "10", "20", "30"])
    ax.set_xlabel("Wall time per verified result (s, log scale)")
    ax.set_ylim(-0.55, len(labels) - 0.45)
    ax.grid(axis="y", visible=False)
    ax.text(
        1.015, 1.015, "Median", transform=ax.transAxes,
        fontsize=7.8, fontweight="bold", va="bottom",
    )
    mem_ax.text(
        0.02, 1.015, "Peak memory", transform=mem_ax.transAxes,
        fontsize=7.8, fontweight="bold", va="bottom", color=GREY,
    )
    ax.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="o", ls="none", ms=4, label="Cold (5)"),
            Line2D([], [], color=ORANGE, marker="s", ls="none", ms=4, label="Warm (5)"),
            Line2D([], [], color=INK, marker="D", ls="none", ms=4, label="Median (10)"),
        ],
        loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3,
        frameon=False, borderaxespad=0.0, handletextpad=0.35, columnspacing=0.65,
        handlelength=1.1, fontsize=6.9,
    )

    # Memory is a separate ledger column, avoiding a misleading dual time axis.
    mem_ax.set_axis_off()
    mem_ax.set_xlim(0, 1)
    for y, (name, _) in zip(y_positions, labels):
        op = ops[name]
        vram = op["peak_vram_mb"]
        text = f'{op["peak_ram_mb"]:.0f} MiB RAM'
        if vram:
            text += f" + {vram:.0f} MiB VRAM"
        mem_ax.text(
            0.02, y, text, transform=mem_ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=7.6, color=GREY,
        )
    guard = next(op for op in bench["operations"] if op["name"] == "dense_eigh_n320_mem_guard")
    reason = guard["mem_guard_reason"]
    env = bench["environment"]
    fill = bench["nk_breakeven_sweep"]["fill_in_accounting"]["p1_fill_in_ratio"]
    guard_ax.axis("off")
    guard_ax.text(
        # A small negative offset leaves a 4--6 mm gutter before Panel (b).
        -0.03, 0.92,
        f'{guard["gpu_kernel_ms"]}: $n={reason["n_cubic"]}$ dense eigh requires '
        f'{reason["estimated_dense_c128_mb"] * (1024**2) / 1e18:.1f} EB ({reason["estimated_dense_c128_mb"]:.2e} MiB) for '
        f'{guard["active_physical_orbitals"]:.2e} orbitals, versus '
        f'{env["total_vram_mb"] / 1024:.2f} GiB ({env["total_vram_mb"]:.0f} MiB) L4 VRAM.\n'
        f'P1 LDL fill-in ratio: {fill:.2f}$\\times$; sparse factorization is not memory-free.',
        transform=guard_ax.transAxes, va="top", ha="left", fontsize=8.0,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F6F2ED", edgecolor=VERMILLION, lw=0.8),
    )


def panel_b(fig, ax, bench: dict) -> None:
    panel_label(ax, "b")
    ax.set_title("Time to verified result across $N_k$", loc="left", pad=8)
    sweep = bench["nk_breakeven_sweep"]
    nk = np.asarray(sweep["nk_values"], dtype=float)
    series = [
        ("path_p1_contact_slicing_cpu", "P1 Contact Slicing (CPU)", BLUE, "o"),
        ("sparse_shift_invert_arpack_cpu", "Shift-invert ARPACK (CPU, uncertified)", VERMILLION, "s"),
        ("matrix_free_chebfd_ofrr_cpu", "ChebFD OF-RR (CPU)", ORANGE, "^"),
        ("matrix_free_chebfd_ofrr_gpu", "ChebFD OF-RR (L4 GPU)", GREEN, "D"),
    ]
    x_fit = np.linspace(1, 40, 400)
    x_measured = np.linspace(1, 6, 100)
    ax.axvspan(6, 40, color="#F2F2F2", zorder=0)
    ax.text(39.8, 201, "Affine extrapolation", ha="right", va="top", fontsize=7.5, color=GREY,
            bbox=dict(boxstyle="round,pad=0.14", fc="#F2F2F2", ec="none", alpha=0.95))
    for key, label, colour, marker in series:
        measured = np.array([sweep["timings_ms"][key][str(int(n))] for n in nk]) / 1000
        fit = sweep["affine_fits"][key]
        ax.plot(
            x_measured, (fit["setup_intercept_ms"] + fit["per_k_slope_ms"] * x_measured) / 1000,
            color=colour, lw=1.25, zorder=2, label=label,
        )
        ax.plot(
            x_fit, (fit["setup_intercept_ms"] + fit["per_k_slope_ms"] * x_fit) / 1000,
            color=colour, lw=1.1, ls="--", alpha=0.85, zorder=2,
        )
        ax.scatter(nk, measured, s=25, marker=marker, color=colour, edgecolor="white", lw=0.45, zorder=4)
    ax.set_xlim(0, 41)
    ax.set_ylim(0, 210)
    ax.set_xticks([1, 6, 10, 20, 30, 40])
    ax.set_xlabel("Number of $k$ points, $N_k$")
    ax.set_ylabel("Time to verified result (s)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.205, 0.99), frameon=True,
              framealpha=0.95, edgecolor="#DDDDDD", fontsize=7.2)

    cross = sweep["breakeven_analysis"]["p1_cpu_vs_uncertified_arpack_cpu"]["exact_intersection_Nk"]
    p1_fit = sweep["affine_fits"]["path_p1_contact_slicing_cpu"]
    cross_y = (p1_fit["setup_intercept_ms"] + p1_fit["per_k_slope_ms"] * cross) / 1000
    arpack_fit = sweep["affine_fits"]["sparse_shift_invert_arpack_cpu"]
    arpack_y = (arpack_fit["setup_intercept_ms"] + arpack_fit["per_k_slope_ms"] * cross) / 1000
    if not np.isclose(cross_y, arpack_y, rtol=0, atol=1e-10):
        raise ValueError("P1 and ARPACK fitted curves do not meet at the recorded intersection")
    ax.axvline(cross, color=GREY, lw=0.75, ls=":", zorder=1)
    ax.scatter([cross], [cross_y], s=42, marker="o", facecolor="white",
               edgecolor=INK, linewidth=1.1, zorder=6)
    ax.annotate(
        f"P1–ARPACK crossing\n$N_k^*={cross:.2f}$; P1 wins for $N_k\\geq32$",
        xy=(cross, cross_y), xytext=(14.0, 112.0),
        fontsize=7.7, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=GREY, lw=0.7,
                        shrinkA=5, shrinkB=5, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", lw=0.6),
    )
    ax.text(
        0.98, 0.035,
        "P1 CPU beats CPU ChebFD for all $N_k\\geq1$ ($N_k^*=0.13$).\n"
        "L4 GPU ChebFD wins for all $N_k\\geq1$.",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F4FAF7", ec=GREEN, lw=0.7),
    )


def panel_c(fig, ax, wo4: dict) -> None:
    panel_label(ax, "c")
    ax.set_title("WO-4 Gate 0C: holdout accuracy and negative control", loc="left", pad=27)
    comp = wo4["gate0c_multiscale_competition_and_pruning"]
    det = comp["deterministic_multipivot_schur_nsa"]["holdouts"]
    learned = comp["learned_t0_g1_g3_cold_charged"]["holdouts"]
    control = wo4["strong_necking_gate0_control"]
    xlabels = ["S1_ID", "S2_OOD\nSTRONG_NECK", "S3_FOREIGN\nCARD (InAs)", "Strong-neck\nnegative control"]
    det_vals = [det[k]["max_ordered_error_meV"] for k in ("S1_ID", "S2_OOD_STRONG_NECK", "S3_FOREIGN_CARD")]
    learned_vals = [
        learned[k]["full_3d_max_ordered_error_meV"]
        for k in ("S1_ID", "S2_OOD_STRONG_NECK", "S3_FOREIGN_CARD")
    ]
    det_vals.append(control["multi_pivot_bordered_schur"]["max_ordered_error_meV"])
    learned_vals.append(control["single_pivot_valence_control"]["opposite_conduction_edge_err_meV"])
    x = np.arange(4)
    width = 0.34
    for vals, off, colour, label in (
        (det_vals, -width / 2, BLUE, "Deterministic Schur / 6-pivot control"),
        (learned_vals, width / 2, ORANGE, "Learned T0 / 1-pivot control"),
    ):
        ax.bar(x + off, vals, width, color=colour, alpha=0.88, edgecolor="white", lw=0.5, label=label, zorder=3)
        for xx, value in zip(x + off, vals):
            if 1.0 <= value < 5.0:
                ax.text(
                    xx, value * 0.12, f"{value:.2f}",
                    ha="center", va="top", fontsize=6.4, fontweight="bold",
                    rotation=0, color="white", zorder=5,
                )
            else:
                ax.text(
                    xx, value * 1.35, f"{value:.2e}" if value < 1e-3 else f"{value:.2f}",
                    ha="center", va="bottom", fontsize=6.6, rotation=0, color=INK, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92),
                )
    ax.set_yscale("log")
    ax.set_ylim(1e-12, 3e3)
    ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1, 1e3])
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("Maximum ordered band-edge error (meV, log scale)")
    ax.axhline(5.0, color=VERMILLION, ls="--", lw=1.0, zorder=2)
    ax.text(1.92, 6.8, "5.0 meV threshold", color=VERMILLION, fontsize=7.4,
            ha="center", va="bottom", zorder=5,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92))
    ax.axvline(2.5, color=GREY, lw=0.7, ls=":")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=7.0)
    fallback = learned["S3_FOREIGN_CARD"]["foreign_card_fallback_rate"] * 100
    ax.text(
        0.0, 1.012,
        f"S3 foreign-card detection: {fallback:.0f}% Oracle fallback; learned S3 accuracy reflects the deterministic fallback.",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.3, color=GREY,
    )


def panel_d(fig, ax, wo4: dict) -> None:
    panel_label(ax, "d")
    ax.set_title("Gate 0C total-cost break-even ledger", loc="left", pad=8)
    comp = wo4["gate0c_multiscale_competition_and_pruning"]
    be = comp["breakeven_mixed_holdout_workload"]
    q = np.linspace(0, 12, 300)
    det = be["deterministic_per_query_s"] * q
    learned = be["cold_investment_s"] + be["learned_marginal_per_query_s"] * q
    ax.plot(q, det, color=BLUE, lw=1.8, label="Deterministic Multi-Pivot Schur NSA")
    ax.plot(q, learned, color=ORANGE, lw=1.8, label="Cold-charged learned T0-G1/G3")
    n6 = be["workload_queries"]
    ax.scatter([n6, n6], [be["deterministic_total_s"], be["amortized_learned_total_s"]], s=36, color=[BLUE, ORANGE], zorder=4)
    ax.annotate(
        f'{be["deterministic_total_s"]:.2f} s', (n6, be["deterministic_total_s"]),
        xytext=(-8, 8), textcoords="offset points", ha="right", fontsize=8, color=BLUE,
    )
    ax.annotate(
        f'{be["amortized_learned_total_s"]:.2f} s', (n6, be["amortized_learned_total_s"]),
        xytext=(-8, 7), textcoords="offset points", ha="right", fontsize=8, color=ORANGE,
    )
    ax.axvline(n6, color=GREY, ls=":", lw=0.75)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 130)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_xlabel("Number of mixed holdout queries, $N_{\\mathrm{query}}$")
    ax.set_ylabel("Cumulative wall time, $T(N_{\\mathrm{query}})$ (s)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=7.6)
    ax.text(
        0.02, 0.74,
        f'Deterministic: 0 s cold + {be["deterministic_per_query_s"]:.2f} s/query\n'
        f'Learned: {be["cold_investment_s"]:.2f} s cold + {be["learned_marginal_per_query_s"]:.2f} s/query\n'
        f'Savings: {be["per_query_savings_s"]:.2f} s/query; '
        f'$n_{{\\mathrm{{break\\,even}}}}$ = None',
        transform=ax.transAxes, ha="left", va="top", fontsize=7.8, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#BBBBBB", lw=0.7),
    )
    ax.text(
        0.98, 0.98,
        f'{comp["learned_stage_status"]}\nDeterministic router retained as default.',
        transform=ax.transAxes, ha="right", va="top", fontsize=8.1,
        fontweight="bold", color=VERMILLION, linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF5F0", ec=VERMILLION, lw=0.8),
    )


def main() -> None:
    style()
    bench = load("bench_core_solvers_colab_l4.json")
    # Load the telemetry artifact as a required input and check its duplicated
    # operation ledger against the benchmark source before plotting.
    telemetry = load("g3_telemetry.json")
    if telemetry["operations"] != bench["operations"]:
        raise ValueError("Telemetry and benchmark operation ledgers disagree")
    wo4 = load("multiscale_3d_defect_breakeven.json")

    fig = plt.figure(figsize=(16.0, 11.6))
    grid = fig.add_gridspec(
        2, 2, left=0.105, right=0.965, bottom=0.075, top=0.895,
        width_ratios=[1.17, 1.0], hspace=0.36, wspace=0.34,
    )
    panel_a(fig, grid[0, 0], bench)
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])
    panel_b(fig, ax_b, bench)
    panel_c(fig, ax_c, wo4)
    panel_d(fig, ax_d, wo4)

    fig.suptitle(
        "Verified solver trade-offs and multiscale $T_0$ gate outcomes",
        x=0.105, y=0.985, ha="left", va="top", fontsize=14.0, fontweight="bold",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{STEM}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{STEM}.png", metadata={"Software": "gen_fig4.py"})
    plt.close(fig)
    print(f"Wrote {OUT / (STEM + '.pdf')}")
    print(f"Wrote {OUT / (STEM + '.png')}")


if __name__ == "__main__":
    main()
