#!/usr/bin/env python3
"""Generate the locked Kavrik 2022 holdout figure from the two source records."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle


ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_PATH = ROOT / "benchmarks/results/core_solvers/kavrik_2022_holdout.json"
PREREG_PATH = ROOT / "tests/fixtures/kavrik_2022_preregistration.yaml"
OUT_DIR = ROOT / "paper/scipost_codebases/figures"
OUT_PDF = OUT_DIR / "fig3_kavrik_holdout_ldos.pdf"
OUT_PNG = OUT_DIR / "fig3_kavrik_holdout_ldos.png"

# Okabe-Ito colourblind-safe palette.
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
INK = "#20242A"
GRID = "#D8DCE1"
LIGHT = "#F3F5F7"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "backend": "Agg",
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.0,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.compression": 6,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def load_sources() -> tuple[dict, dict]:
    raw_prereg = PREREG_PATH.read_bytes()
    prereg = yaml.safe_load(raw_prereg)
    holdout = json.loads(HOLDOUT_PATH.read_text())
    digest = hashlib.sha256(raw_prereg).hexdigest()
    if digest != holdout["preregistration_sha256"]:
        raise RuntimeError("Preregistration checksum does not match the holdout record")
    if not holdout["zero_post_hoc_retuning"] or not prereg["policy"]["blind_holdout"]:
        raise RuntimeError("The source records no longer certify a zero-retuning blind holdout")
    return holdout, prereg


def truncated_square(center: tuple[float, float], width: float, cut: float) -> Polygon:
    x, y = center
    h = width / 2.0
    c = cut
    points = [
        (x - h + c, y - h),
        (x + h - c, y - h),
        (x + h, y - h + c),
        (x + h, y + h - c),
        (x + h - c, y + h),
        (x - h + c, y + h),
        (x - h, y + h - c),
        (x - h, y - h + c),
    ]
    return Polygon(points, closed=True)


def draw_geometry(ax: plt.Axes, holdout: dict, prereg: dict) -> None:
    cfg = prereg["kavrik_2022_holdout"]
    geom = cfg["geometry_builder"]
    probes = holdout["spatial_probe_diagnostics"]
    cert = holdout["hopping_graph_certificate"]

    pitch = float(holdout["realized_crystal_spec"]["target_pitch_nm"][0])
    dot_d = float(geom["core_diameter_nm"])
    neck_d = float(geom["neck_diameter_nm"])
    q = float(geom["truncation_q"])
    dot_probe = probes["dot_center"]
    neck_probe = probes["neck"]
    overlap = int(probes["overlap_dot_and_neck_atoms"])

    ax.set_aspect("equal")
    # Reserve dedicated bands above, below, and left of the 3x3 array for
    # the legend, metadata, and crystallographic triad respectively.
    ax.set_xlim(-2.45 * pitch, 1.70 * pitch)
    ax.set_ylim(-2.65 * pitch, 1.95 * pitch)
    ax.axis("off")

    centers = [(i * pitch, j * pitch) for j in (-1, 0, 1) for i in (-1, 0, 1)]
    center_set = set(centers)

    # Epitaxial bridges are drawn first, so the truncated dots occlude their ends.
    for j in (-1, 0, 1):
        for i in (-1, 0, 1):
            x, y = i * pitch, j * pitch
            if (i + 1, j) in center_set:
                ax.add_patch(
                    Rectangle(
                        (x + dot_d / 2.0, y - neck_d / 2.0),
                        pitch - dot_d,
                        neck_d,
                        facecolor="#C8CDD3",
                        edgecolor="#6C737C",
                        linewidth=0.55,
                        zorder=1,
                    )
                )
            if (i, j + 1) in center_set:
                ax.add_patch(
                    Rectangle(
                        (x - neck_d / 2.0, y + dot_d / 2.0),
                        neck_d,
                        pitch - dot_d,
                        facecolor="#C8CDD3",
                        edgecolor="#6C737C",
                        linewidth=0.55,
                        zorder=1,
                    )
                )

    for idx, center in enumerate(centers):
        central = center == (0.0, 0.0)
        patch = truncated_square(center, dot_d, q * dot_d)
        patch.set_facecolor("#E8EBEF" if central else "#F3F5F7")
        patch.set_edgecolor(INK if central else "#7C848D")
        patch.set_linewidth(0.85 if central else 0.5)
        patch.set_zorder(2)
        ax.add_patch(patch)

    # Highlight the disjoint central neck slabs in orange.
    slab_half = float(neck_probe["boundary_half_slab_nm"])
    transverse_half = float(neck_probe["transverse_half_width_nm"])
    for vertical in (False, True):
        if vertical:
            rect = Rectangle(
                (-transverse_half, pitch / 2.0 - slab_half),
                2.0 * transverse_half,
                2.0 * slab_half,
            )
        else:
            rect = Rectangle(
                (pitch / 2.0 - slab_half, -transverse_half),
                2.0 * slab_half,
                2.0 * transverse_half,
            )
        rect.set_facecolor(ORANGE)
        rect.set_alpha(0.42)
        rect.set_edgecolor(ORANGE)
        rect.set_linewidth(0.7)
        rect.set_zorder(3)
        ax.add_patch(rect)

    # The dot-centre probe is a sphere in 3D, shown as its projected great circle.
    probe_radius = float(dot_probe["r_probe_nm"])
    probe_circle = Circle((0.0, 0.0), probe_radius, facecolor=BLUE, alpha=0.20,
                          edgecolor=BLUE, linewidth=1.0, zorder=4)
    ax.add_patch(probe_circle)
    ax.plot(0.0, 0.0, marker="+", markersize=5.0, color=BLUE, zorder=5)

    # Keep the complete triad to the left of the middle octagon row, clear of bottom metadata.
    arrow_origin = (-2.30 * pitch, -0.40 * pitch)
    for dx, dy, label in ((0.44 * pitch, 0.0, r"$[100]$"), (0.0, 0.44 * pitch, r"$[010]$")):
        tip = (arrow_origin[0] + dx, arrow_origin[1] + dy)
        ax.add_patch(
            FancyArrowPatch(
                arrow_origin,
                tip,
                arrowstyle="-|>",
                mutation_scale=6,
                linewidth=0.7,
                color=INK,
                zorder=6,
            )
        )
        # Label each crystallographic direction at its own arrow tip.
        if dx:
            offset, alignment = (0.0, -0.08 * pitch), dict(ha="center", va="top")
        else:
            offset, alignment = (0.0, 0.06 * pitch), dict(ha="center", va="bottom")
        ax.text(tip[0] + offset[0], tip[1] + offset[1], label,
                fontsize=5.8, color=INK, **alignment)

    ranks = ", ".join(str(v) for v in cert["periodic_winding_ranks"])
    throat = int(cert["min_neck_cross_section_atoms"])
    atoms = int(cert["active_atoms"])
    orbitals = int(cert["active_spin_orbitals"])
    lines = [
        f"Dots {dot_d:.1f} nm; necks {neck_d:.1f} nm; pitch {pitch:.2f} nm; q = {q:.2f}",
        f"{atoms:,} atoms; {orbitals:,} spin orbitals",
        f"Ranks [{ranks}]; vacuum {cert['vacuum_axis_rank']}; throat {throat} atoms",
        f"Dot r = {probe_radius:.2f} nm: {int(dot_probe['active_atoms'])} atoms "
        f"({int(dot_probe['pb_atoms'])} Pb + {int(dot_probe['se_atoms'])} Se)",
        f"Neck: {int(neck_probe['active_atoms'])} atoms "
        f"({int(neck_probe['pb_atoms'])} Pb + {int(neck_probe['se_atoms'])} Se); overlap {overlap}",
    ]
    ax.text(
        -0.10 * pitch,
        -1.68 * pitch,
        "\n".join(lines),
        ha="center",
        va="top",
        fontsize=5.2,
        linespacing=1.24,
        color=INK,
        clip_on=False,
    )

    legend_handles = [
        Line2D([0], [0], color=BLUE, lw=4, alpha=0.35, label="dot-centre probe"),
        Line2D([0], [0], color=ORANGE, lw=4, alpha=0.45, label="neck probe"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.985),
              ncol=2, frameon=False, handlelength=1.2, columnspacing=1.0,
              borderaxespad=0.0)


def plot_ldos_panel(ax: plt.Axes, holdout: dict) -> None:
    curves = holdout["ldos_curves"]
    onsets = holdout["extracted_onsets_and_gaps"]
    kpm = holdout["kpm_spectral_parameters"]
    e = np.asarray(curves["e_grid_eV"], dtype=float)
    regions = [
        ("neck", "Neck", ORANGE, "-"),
        ("dot_center", "Dot centre", BLUE, "--"),
        ("full", "Full cell", "#6F6F6F", ":"),
    ]
    window = (e >= -1.35) & (e <= 1.55)
    for key, label, color, ls in regions:
        y = np.asarray(curves[f"{key}_ldos_per_atom"], dtype=float)
        se = np.asarray(curves[f"{key}_jackknife_se"], dtype=float)
        ax.fill_between(e[window], (y - se)[window], (y + se)[window],
                        color=color, alpha=0.14, linewidth=0.0, zorder=1)
        ax.plot(e[window], y[window], color=color, linestyle=ls, linewidth=1.05,
                label=label, zorder=3)

    ax.set_xlim(-1.35, 1.55)
    # Leave a curve-free top band for metadata and the legend.
    ax.set_ylim(0.0, 1.40)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25])
    ax.set_xlabel(r"Card-referenced energy $E$ (eV)")
    ax.set_ylabel(r"LDOS (states eV$^{-1}$ atom$^{-1}$)")
    ax.grid(True, color=GRID, linewidth=0.45, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, ncol=1, handlelength=2.0,
              borderaxespad=0.25, labelspacing=0.28)

    # Keep metadata wrapped onto two short lines in upper-left, far from legend.
    ax.text(
        0.015,
        0.975,
        f"Path P2 Pos-KB2:\n$M={int(kpm['n_moments'])}$, "
        rf"$\beta={float(kpm['kernel_beta']):.1f}$, $R={int(kpm['n_probes_R'])}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        color="#4D535B",
        bbox=dict(boxstyle="square,pad=0.14", facecolor="white",
                  edgecolor="none", alpha=0.92),
        zorder=8,
    )

    # Inset around the locked alpha crossings. The ±1 SE bands remain visible.
    # Keep its frame and two-line title inside the parent panel's right spine.
    inset = ax.inset_axes([0.455, 0.32, 0.47, 0.43])
    inset_xlim = (-0.62, 0.70)
    inset_ylim = (0.0, 0.30)
    zoom = (e >= inset_xlim[0]) & (e <= inset_xlim[1])
    for key, label, color, ls in regions:
        y = np.asarray(curves[f"{key}_ldos_per_atom"], dtype=float)
        se = np.asarray(curves[f"{key}_jackknife_se"], dtype=float)
        inset.fill_between(e[zoom], (y - se)[zoom], (y + se)[zoom],
                           color=color, alpha=0.16, linewidth=0.0, zorder=1)
        inset.plot(e[zoom], y[zoom], color=color, linestyle=ls, linewidth=0.85, zorder=3)

    alpha_values = {
        key: float(record["alpha_threshold"])
        for key, record in onsets.items()
        if isinstance(record, dict) and "alpha_threshold" in record
    }
    if len(set(alpha_values.values())) != 1:
        raise RuntimeError("Locked onset records disagree on the alpha threshold")
    alpha = next(iter(alpha_values.values()))

    # The locked criterion is fractional: alpha times each region's own
    # reference peak, separately on the valence and conduction edges.  Every
    # marker below therefore lies on the interpolated LDOS at its onset.
    valence_values = []
    conduction_values = []
    for key, color, marker in (("neck", ORANGE, "o"), ("dot_center", BLUE, "s"),
                               ("full", "#6F6F6F", "x")):
        record = onsets[key]
        if float(record["alpha_threshold"]) != alpha:
            raise RuntimeError(f"Inconsistent alpha threshold for {key}")
        ev = float(record["E_v_onset_eV"])
        ec = float(record["E_c_onset_eV"])
        yv = alpha * float(record["valence_ref_peak_ldos"])
        yc = alpha * float(record["conduction_ref_peak_ldos"])
        y_curve = np.asarray(curves[f"{key}_ldos_per_atom"], dtype=float)
        if not (np.isclose(np.interp(ev, e, y_curve), yv, rtol=0.0, atol=1e-12)
                and np.isclose(np.interp(ec, e, y_curve), yc, rtol=0.0, atol=1e-12)):
            raise RuntimeError(f"Fractional onset is not on the {key} LDOS curve")
        valence_values.append(ev)
        conduction_values.append(ec)
        # Short local guides distinguish the region- and edge-specific levels
        # without a physically incorrect single absolute-LDOS threshold line.
        inset.plot([ev - 0.035, ev + 0.035], [yv, yv], color=color,
                   linewidth=0.8, linestyle=(0, (3, 2)), alpha=0.8, zorder=4)
        inset.plot([ec - 0.035, ec + 0.035], [yc, yc], color=color,
                   linewidth=0.8, linestyle=(0, (3, 2)), alpha=0.8, zorder=4)
        inset.plot([ev], [yv], marker=marker, markersize=3.1, color=color,
                   markeredgecolor="white", markeredgewidth=0.35, zorder=6)
        inset.plot([ec], [yc], marker=marker, markersize=3.1, color=color,
                   markeredgecolor="white", markeredgewidth=0.35, zorder=6)
        inset.axvline(ev, color=color, linewidth=0.5, linestyle=":", alpha=0.75, zorder=2)
        inset.axvline(ec, color=color, linewidth=0.5, linestyle=":", alpha=0.75, zorder=2)

    ev_mean = float(np.mean(valence_values))
    ec_mean = float(np.mean(conduction_values))
    ev_mean_y = alpha * float(np.mean([
        onsets[key]["valence_ref_peak_ldos"] for key in ("neck", "dot_center", "full")
    ]))
    ec_mean_y = alpha * float(np.mean([
        onsets[key]["conduction_ref_peak_ldos"] for key in ("neck", "dot_center", "full")
    ]))
    inset.annotate(r"$E_v$", xy=(ev_mean, ev_mean_y), xytext=(-0.38, 0.165),
                   fontsize=5.9, color=INK, ha="center", va="center",
                   bbox=dict(boxstyle="square,pad=0.12", facecolor="white",
                             edgecolor="none", alpha=0.92),
                   arrowprops=dict(arrowstyle="-", lw=0.55, color=INK),
                   zorder=8)
    inset.annotate(r"$E_c$", xy=(ec_mean, ec_mean_y), xytext=(0.40, 0.165),
                   fontsize=5.9, color=INK, ha="center", va="center",
                   bbox=dict(boxstyle="square,pad=0.12", facecolor="white",
                             edgecolor="none", alpha=0.92),
                   arrowprops=dict(arrowstyle="-", lw=0.55, color=INK),
                   zorder=8)
    # Put the summary box in the empty upper centre, clear of the threshold
    # guides, the edge labels, and the onset markers.
    inset.text(
        0.50,
        0.96,
        f"$E_v={ev_mean:.3f}$ eV\n$E_c={ec_mean:.3f}$ eV",
        transform=inset.transAxes,
        fontsize=5.2,
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
    )
    inset.set_xlim(*inset_xlim)
    inset.set_ylim(*inset_ylim)
    inset.set_xticks([-0.5, 0.0, 0.5])
    inset.set_yticks([0.0, 0.1, 0.2])
    inset.tick_params(labelsize=5.0, pad=1.5, length=2.5, width=0.45)
    inset.grid(True, color=GRID, linewidth=0.35, alpha=0.7)
    inset.set_axisbelow(True)
    for spine in inset.spines.values():
        spine.set_linewidth(0.55)
    inset.set_title("Edge zoom\n" r"$\alpha=0.10$ fractional peak",
                    fontsize=5.3, fontweight="normal", pad=2.0, linespacing=1.05)


def plot_comparison_panel(ax: plt.Axes, holdout: dict) -> None:
    obs = holdout["extracted_onsets_and_gaps"]
    exp = holdout["experimental_comparison_kavrik_2022"]
    citation = exp["citation"].split(", Figs.")[0]

    neck_reps = np.asarray(obs["neck"]["loo_E_gap_replicates_eV"], dtype=float)
    dot_reps = np.asarray(obs["dot_center"]["loo_E_gap_replicates_eV"], dtype=float)
    contrast_reps = neck_reps - dot_reps

    rows = [
        {
            "y": 2.25,
            "label": "Neck gap",
            "mean": float(obs["E_gap_neck_eV"]),
            "se": float(obs["E_gap_neck_jackknife_se_eV"]),
            "reps": neck_reps,
            "experimental": float(exp["exp_E_gap_neck_eV"]),
            "difference": float(exp["model_minus_exp_E_gap_neck_eV"]),
            "color": ORANGE,
        },
        {
            "y": 1.15,
            "label": "Dot-centre gap",
            "mean": float(obs["E_gap_dot_eV"]),
            "se": float(obs["E_gap_dot_jackknife_se_eV"]),
            "reps": dot_reps,
            "experimental": float(exp["exp_E_gap_dot_eV"]),
            "difference": float(exp["model_minus_exp_E_gap_dot_eV"]),
            "color": BLUE,
        },
        {
            "y": 0.05,
            "label": "Neck $-$ dot",
            "mean": float(obs["Delta_E_neck_minus_dot_eV"]),
            "se": float(obs["Delta_E_jackknife_se_eV"]),
            "reps": contrast_reps,
            "experimental": float(exp["exp_Delta_E_neck_minus_dot_eV"]),
            "difference": float(exp["model_minus_exp_Delta_E_contrast_eV"]),
            "color": GREEN,
        },
    ]

    ax.axvline(0.0, color="#9AA0A7", linewidth=0.55, linestyle=":", zorder=0)
    rng = np.random.default_rng(0)
    for row in rows:
        y = row["y"]
        model_y = y + 0.10
        experimental_y = y - 0.10
        mean = row["mean"]
        se = row["se"]
        experimental = row["experimental"]
        color = row["color"]
        jitter = np.linspace(-0.07, 0.07, len(row["reps"]))
        rng.shuffle(jitter)
        ax.scatter(row["reps"], model_y + jitter, s=4.5, color=color, alpha=0.28,
                   linewidths=0.0, zorder=2)
        ax.plot([experimental, mean], [experimental_y, model_y], color="#9AA0A7",
                linewidth=0.75, zorder=2)
        ax.errorbar(mean, model_y, xerr=se, fmt="|", markersize=6.5,
                    markeredgewidth=1.2, color=color,
                    ecolor=color, elinewidth=1.1, capsize=1.6, capthick=0.9,
                    zorder=5)
        ax.scatter([experimental], [experimental_y], marker="D", s=16.0, color=INK,
                   edgecolor="white", linewidth=0.45, zorder=6)

        sign = "+" if row["difference"] >= 0 else "−"
        diff_mev = abs(row["difference"]) * 1000.0
        label = (
            f"{row['label']}\n"
            rf"$\Delta={sign}{diff_mev:.1f}$ meV"
        )
        ax.text(-0.105, y, label, ha="right", va="center", fontsize=5.9,
                linespacing=1.22, color=INK, clip_on=False)
        value_y = model_y + 0.18
        ax.text(mean, value_y, f"{mean:.4f} ± {se:.4f}", ha="right", va="bottom",
                fontsize=5.5, color=color, fontweight="bold")
        # Separate the nearly coincident neck-gap STS/model values vertically;
        # keep the other STS labels above their diamonds as before.
        if row["label"] == "Neck gap":
            ax.text(experimental, experimental_y - 0.11, f"{experimental:.1f}",
                    ha="center", va="top", fontsize=5.5, color=INK)
        else:
            ax.text(experimental, experimental_y + 0.11, f"{experimental:.1f}",
                    ha="center", va="bottom", fontsize=5.5, color=INK)

    ax.set_xlim(-0.12, 1.28)
    ax.set_ylim(-0.48, 2.78)
    ax.set_yticks([])
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax.set_xlabel("Gap or spatial contrast (eV)")
    ax.grid(True, axis="x", color=GRID, linewidth=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0.0)

    handles = [
        Line2D([0], [0], marker="|", color="none", markerfacecolor="#7B8189",
               markeredgecolor="#7B8189", markersize=7, markeredgewidth=1.1,
               label="model ±SE"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#7B8189",
               markeredgecolor="none", markersize=3.2, alpha=0.35,
               label="24 LOO"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=INK,
               markeredgecolor="white", markersize=4.8, label="STS"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02),
              ncol=3, frameon=False, handletextpad=0.35, columnspacing=0.65,
              borderaxespad=0.0)
    ax.text(
        0.98,
        0.018,
        citation + "\nSTS experimental comparator",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.1,
        color="#4D535B",
    )


def main() -> None:
    configure_style()
    holdout, prereg = load_sources()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.20, 3.15))
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.06, 1.55, 1.10],
        left=0.055,
        right=0.985,
        bottom=0.205,
        top=0.865,
        wspace=0.48,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    draw_geometry(ax_a, holdout, prereg)
    plot_ldos_panel(ax_b, holdout)
    plot_comparison_panel(ax_c, holdout)

    ax_a.set_title("(a) Fused PbSe superlattice", loc="left", pad=8.0)
    ax_b.set_title("(b) Spatially projected LDOS", loc="left", pad=8.0)
    ax_c.set_title("(c) Locked gap/contrast", loc="left", pad=8.0)

    fig.text(
        0.055,
        0.055,
        "Zero-retuning blind holdout: the neck gap agrees with STS, but the predicted spatial contrast does not.\n"
        "Purely geometric confinement under uniform zero-field passivation is falsified.",
        ha="left",
        va="center",
        fontsize=6.4,
        linespacing=1.35,
        color=INK,
        fontweight="bold",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig.savefig(
            OUT_PNG,
            dpi=300,
            metadata={"Software": "gen_fig3.py"},
        )
        fig.savefig(
            OUT_PDF,
            metadata={
                "Title": "Kavrik 2022 single-shot experimental holdout",
                "Author": "kane3d v1.0.0 manuscript lock",
                "Subject": "Locked zero-retuning PbSe CQD superlattice holdout",
                "Keywords": "PbSe, CQD, LDOS, jackknife, blind holdout",
                "CreationDate": None,
                "ModDate": None,
            },
        )
    plt.close(fig)

    for path in (OUT_PDF, OUT_PNG):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Figure output was not written: {path}")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
