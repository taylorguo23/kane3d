"""Run the fixed-profile numerical checks and keep the residual histories."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fixture import load
from kane3d.discovery.phonon import Column, coherent, solve


def drift(value, reference, floor):
    return abs(value-reference) / max(abs(value), abs(reference), floor)


def compare(cases, groups):
    """Test the central estimate against all prespecified variations.

    Use only converged fixed points to quantify sensitivity. Keep the
    central estimate unresolved if any required check is missing.
    """
    rows = []
    for g, keys in groups.items():
        entries = [cases[key] for key in keys]
        row = dict(entries[0])
        successful = [a for a in entries if a["converged"]]
        row["required"] = len(entries)
        row["passed"] = len(successful)
        ok = len(successful) == len(entries)
        for label, field, floor in (("I", "I_L_A", 1.e-25), ("P", "P_LO_W", 1.e-27)):
            values = [a[field] for a in successful]
            d = None
            if len(values) >= 2 and row["converged"]:
                d = max(drift(v, row[field], floor) for v in values)
                ok = ok and d < .01
            else:
                ok = False
            row["drift_"+label] = d
            if entries[0]["converged"] and entries[1]["converged"]:
                row["resolution_drift_"+label] = drift(entries[0][field], entries[1][field], floor)
            row["range_"+field] = max(values)-min(values) if len(values) >= 2 else None
        row["accepted"] = bool(ok)
        rows.append(row)
    return rows


def scalar_cases(c):
    """A smooth single-level check, independent of the PbSe Hamiltonian."""
    level = Column(np.array([[float(c.mu_eV)]]), np.array([[.020], [.020]]),
                   c.mu_eV, c.kT_eV, c.bias_V, c.lo_eV, 1)
    grids = [(32, 10, .5), (16, 10, .5), (32, 12, .5), (32, 10, .25)]
    controls = {}
    for i, (m, half, phase) in enumerate(grids):
        controls[i] = solve(level, .002, m=m, half_window_LO=half, phase=phase, tol=1.e-12)
    summary = compare(controls, {2.: list(controls)})[0]
    controls["equal"] = solve(replace(level, bias_V=0.), .002, m=32,
                              half_window_LO=10, tol=1.e-12)
    return summary, controls


def write_table(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row if key != "histories"))
    with path.with_suffix(".csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with path.with_suffix(".json").open("x", encoding="utf-8") as f:
        json.dump(rows, f, allow_nan=False, indent=2)
        f.write("\n")


def controls(directory):
    c = load()
    summary, cases = scalar_cases(c)
    write_table(directory/"scalar", [summary])
    with (directory/"scalar_details.json").open("x", encoding="utf-8") as f:
        json.dump(cases, f, allow_nan=False, indent=2)
        f.write("\n")
    return summary, cases["equal"]


# The four grids for each coupling. Mixing and iteration caps are
# numerical controls. These include retries after unstable pilots.
# Each tuple is (m, half_window_LO, phase, mixing, max_iter).
GRIDS = {
    .5: [(128, 10, .5, .35, 3500), (64, 10, .5, .08, 2500),
         (128, 12, .5, .35, 2000), (128, 10, .25, .024, 5000)],
    1.: [(128, 10, .5, .08, 3000), (64, 10, .5, .08, 3000),
         (128, 12, .5, .08, 3000), (128, 10, .25, .024, 5500)],
    2.: [(128, 10, .5, .6, 8000), (64, 10, .5, .35, 8000),
         (128, 12, .5, .6, 10500), (128, 10, .25, .3, 14000)],
}
PANELS = [(16, 10), (8, 10), (16, 12), (16, 55)]


def study(directory, cuda=False, control_only=False):
    directory.mkdir(parents=True, exist_ok=False)
    summary, equilibrium = controls(directory)
    print("Single-level check", summary["accepted"], flush=True)
    if not summary["accepted"] or not equilibrium["converged"]:
        raise ArithmeticError("Single-level control failed")
    if control_only:
        return
    accel = None
    if cuda:
        from phonon_cuda import iterate
        accel = iterate
    c = load()
    rows = {}
    groups = {0.: []}
    for order, half in PANELS:
        key = f"coherent-{order}-{half}"
        groups[0.].append(key)
        rows[key] = coherent(c, order=order, half_window_LO=half)
    for g, cases in GRIDS.items():
        groups[g] = []
        for m, half, phase, mixing, limit in cases:
            key = f"g{g:g}-{m}-{half}-{phase:g}"
            groups[g].append(key)
            row = solve(c, g*.001, m=m, half_window_LO=half, phase=phase, mixing=mixing,
                        max_iter=limit, tol=1.e-10, accelerator=accel)
            print(key, "single-grid checks", row["converged"], flush=True)
            with (directory/(key+".json")).open("x", encoding="utf-8") as f:
                json.dump(row, f, allow_nan=False, indent=2)
            row.pop("histories")
            row.update(mixing=mixing, max_iter=limit)
            rows[key] = row
    write_table(directory/"grids", list(rows.values()))
    write_table(directory/"results", compare(rows, groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the run")
    parser.add_argument("--cuda", action="store_true", help="use the example CuPy accelerator")
    parser.add_argument("--control-only", action="store_true", help="quick one-level CPU check")
    options = parser.parse_args()
    with threadpool_limits(limits=1):
        study(options.output, options.cuda, options.control_only)

