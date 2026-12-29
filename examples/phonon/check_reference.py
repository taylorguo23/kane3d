"""Verify the portable checksums, signs, gates and drift calculations."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from run import compare
from fixture import load

REF = Path(__file__).resolve().parent/"reference"


def read(name):
    return json.loads((REF/name).read_text(encoding="utf-8-sig"))


def require(condition, description):
    if not condition:
        raise ArithmeticError(description)


def validate(row, column):
    il, ir, jl, jr, ql, qr, iv, power = (
        row[name] for name in ("I_L_A", "I_R_A", "J_L_W", "J_R_W",
                               "Q_L_W", "Q_R_W", "IV_W", "P_LO_W"))
    np.testing.assert_allclose([ql, qr, iv], [jl-column.mu[0]*il, jr-column.mu[1]*ir,
                                              column.bias_V*il], rtol=1.e-12, atol=1.e-28)
    absolute = [abs(il+ir), abs(jl+jr-power), abs(ql+qr+iv-power)]
    scale = max(abs(iv)+abs(ql)+abs(qr)+abs(power), 1.e-27)
    relative = [absolute[0]/max(abs(il), abs(ir), 1.e-25), absolute[1]/scale, absolute[2]/scale]
    np.testing.assert_allclose(absolute, [row[k] for k in ("charge_abs_A", "energy_abs_W", "heat_abs_W")])
    np.testing.assert_allclose(relative, [row[k] for k in ("charge_rel", "energy_rel", "heat_rel")])
    ok = (row["residual"] < 1.e-10 and row["spectral_rel"] < 1.e-9 and
          row["causality_rel"] < 1.e-9 and max(relative) < 1.e-7 and row.get("direct_rel", 0.) < 1.e-7)
    require(bool(ok) == row["converged"], "Single-grid verdict differs")


def main():
    column = load()
    for line in (REF/"SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(hashlib.sha256((REF/name).read_bytes()).hexdigest() == expected, name)
    grids = dict(enumerate(read("grids.json")))
    require(len(grids) == 16, "Incomplete grid reference")
    groups = {}
    for key, row in grids.items():
        validate(row, column)
        groups.setdefault(row["g_meV"], []).append(key)
    summary = compare(grids, groups)
    require(summary == read("results.json"), "Inconsistent mesh-drift table")
    require([s["accepted"] for s in summary] == [True, False, False, False],
            "Unexpected column acceptance")
    with (REF/"attempts.csv").open(encoding="utf-8", newline="") as f:
        runs = list(csv.DictReader(f))
    with gzip.open(REF/"residuals.json.gz", "rt", encoding="utf-8") as f:
        traces = json.load(f)
    require(len(runs) == len(traces) == 38, "Incomplete attempt ledger")
    for r in runs:
        trace = traces[r["attempt"]]
        require(len(trace) == 2 and max(map(len, trace)) == int(r["iterations"]),
                "Missing sector or wrong iteration count")
    eq = read("equilibrium_cuda.json")
    require(eq["converged"] and eq["detailed_balance_rel"] < 1.e-9, "Equilibrium failed")
    scalar = read("scalar_details.json")
    controls = {i: scalar[str(i)] for i in range(4)}
    for row in controls.values():
        validate(row, column)
    require(compare(controls, {2.: list(controls)})[0]["accepted"], "Scalar drift failed")
    require(scalar["equal"]["P_LO_W"] == 0., "Equilibrium power differs")
    print("Verified 16 column grids, 38 coupled attempts, equilibrium and scalar control.")


if __name__ == "__main__":
    main()
