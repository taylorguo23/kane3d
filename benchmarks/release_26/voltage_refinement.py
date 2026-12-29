"""Lock an integer-millivolt check following the failed coarse interpolation study.

The primary disorder sample is reused. This is a study of numerical resolution
and contact-model sensitivity. All thresholds apply only to sampled voltages.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from column_panel import (
    a, read, write_panel, sha256_file, canonical_json_sha256, installed_wheel,
)


def prepare(original, lock, wheel, digest, dest):
    installed_wheel(wheel, digest)
    src = read(original / "manifest.json")
    if (sha256_file(original / "manifest.json") != lock or
            sha256_file(original / "normals.npz") != src["disorder_archive_sha256"]):
        raise ValueError("Primary panel changed")
    rows = sorted((r for r in src["cases"] if r["primary"]), key=lambda r: r["id"])
    pairs = sorted({r["pair"] for r in rows})
    if len(rows) != 64 or len(pairs) != 32:
        raise ValueError("Expected 32 primary pairs")
    with np.load(original / "normals.npz", allow_pickle=False) as f:
        vectors = {row["vector"]: f[row["vector"]] for row in rows}
    old = [0, 2, 5, 10, 15, 20, 25, 30, 35, 38, 40]
    fit = list(range(0, 41, 2))
    test = list(range(1, 40, 2))
    new = [x for x in test if x not in old]
    settings = dict(
        parent_lock=lock, parent_wheel=src["wheel_sha256"], script=sha256_file(Path(__file__)),
        purpose="Post hoc numerical resolution check on the same 32 paired columns.",
        bias_mV=list(range(41)), fit_mV=fit, test_mV=test, previously_sampled_mV=old,
        unseen_test_mV=new,
        current="signed_J_Q_A_cm2", conductance="G_Q_G0",
        condition="Recompute contacts, potential, Hamiltonian and current for every voltage.",
        old_fit=[0,5,10,20,30,35,40], old_test=[2,15,25,38],
        interpolation="PCHIP per column using 21 even voltages. Check 20 odd voltages including all 16 new ones.",
        threshold="Reject interpolation if any held-out absolute relative current error exceeds 0.10.",
        fallback="No imputation. Incomplete or rejected columns invalidate certification.",
        scope="An accepted finite-grid test cannot bound the response between sampled voltages.",
        paired="At 1 through 40 mV count J_odd < J_even, by voltage and by pair. Report any failures.",
        decreasing="Count negative adjacent increments. Flag resolved reversals when both mesh solutions decrease and the drop exceeds 10 times the sum of the two last-grid differences.",
        ensemble="Average signed currents in parallel first. Also inspect the maximum across all odd columns and voltages.",
        diagnostics="Compare to 40 mV held spectra, the original interpolation, and fitted two-mV results. Report all points.",
        cap_odd_A_cm2="Maximum odd 40 mV density among these 32 samples. Compare to every sampled odd current.",
    )
    for pair in pairs:
        partners = [r for r in rows if r["pair"] == pair]
        if (len(partners) != 2 or {p["config"]["biplane_step_parity"] for p in partners} != {0, 1}
                or len({p["vector"] for p in partners}) != 1):
            raise ValueError("Unpaired input")
    cases = []
    # Interleave the two parities and all geometries at each voltage. Run a
    # uniform four-mV screen first, then two-mV nodes, then the odd checks.
    order = [*range(0, 41, 4), *range(2, 41, 4), *test]
    if sorted(order) != settings["bias_mV"]:
        raise ValueError("Voltage grid incomplete")
    for mv in order:
        for row in rows:
            if (row["partition"] != "PbSe_L20" or row["config"]["bias_V"] != .04
                    or row["disorder_sha256"] != a.array_digest(vectors[row["vector"]])):
                raise ValueError("Primary case changed")
            cfg = dict(row["config"], bias_V=mv/1000.)
            cases.append(dict(id=f"{row['id']}_v{mv:03d}", parent=row["id"], pair=row["pair"],
                              vector=row["vector"], millivolts=mv,
                              partition="fit" if mv in fit else "test",
                              position=row["position"], config=cfg,
                              config_sha256=canonical_json_sha256(cfg), controls=row["controls"]))
    new_lock = write_panel(dest, purpose="millivolt_resolution", wheel=wheel, rows=cases,
                           vectors=vectors, context=settings)
    (dest / "LOCK.sha256").write_text(new_lock+"  manifest.json\n", encoding="ascii")
    print(len(cases), new_lock, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("original", "lock", "wheel", "digest", "dest"):
        p.add_argument(key, type=str if key in ("lock", "digest") else Path)
    prepare(**vars(p.parse_args()))
