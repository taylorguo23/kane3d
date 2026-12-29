"""Freeze a supplementary contact-voltage study of the primary disorder draws."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from column_panel import (a, read, write_panel, sha256_file,
                          canonical_json_sha256, installed_wheel)

FIT = (20, 5, 35, 10, 30)
CHECK = (2, 15, 25, 38)
OTHER = (-40, 0)


def prepare(original, lock, wheel, digest, dest):
    installed_wheel(wheel, digest)
    src = read(original / "manifest.json")
    if (sha256_file(original / "manifest.json") != lock or
            sha256_file(original / "normals.npz") != src["disorder_archive_sha256"]):
        raise ValueError("Original lock mismatch")
    primary = [j for j in src["cases"] if j["primary"]]
    assert len(primary) == 64
    assert all(j["partition"] == "PbSe_L20" and j["config"]["bias_V"] == .04
               for j in primary)
    pairs = sorted(set(j["pair"] for j in primary))
    assert len(pairs) == 32
    with np.load(original / "normals.npz", allow_pickle=False) as f:
        vectors = {j["vector"]: f[j["vector"]] for j in primary}
    cases = []
    for mv in FIT + CHECK + OTHER:
        role = "fit" if mv in FIT else ("test" if mv in CHECK else "endpoint")
        for j in primary:
            assert j["disorder_sha256"] == a.array_digest(vectors[j["vector"]])
            config = dict(j["config"], bias_V=mv/1000.)
            index = pairs.index(j["pair"])
            cases.append(dict(id=f"{j['id']}_v{mv:03d}", parent=j["id"], pair=j["pair"],
                              vector=j["vector"], millivolts=mv, role=role,
                              partition=f"fold{index % 2}", position=j["position"],
                              config=config, config_sha256=canonical_json_sha256(config),
                              controls=j["controls"]))
    rules = dict(
        parent_lock=lock, parent_wheel=src["wheel_sha256"], script=sha256_file(Path(__file__)),
        purpose="Post-primary voltage and series feedback sensitivity. No new independent seeds.",
        fit_mV=sorted([0, *FIT, 40]), fit_zero="exact zero current at zero bias",
        endpoints_mV=list(OTHER), withheld_mV=list(CHECK),
        current="signed_J_Q_A_cm2", area_normalization="2x2 footprint at microscopic pitch",
        comparison="Same disorder at each V. Rebuild film potential and Hamiltonian each time.",
        interpolation="PCHIP separately for each signed density. Report every withheld residual.",
        interpolation_gate="all withheld voltage current errors <= 10% relative to full solution",
        failure="Retain samples and withhold any claim of validated continuous interpolation on failure.",
        monotone="Report all negative forward increments of the measured current for each column.",
        series_R_ohm_cm2=[0., .05, .2, 1., 5., 10., 50.], fill=[.55, 1.],
        contact="Uniform internal voltage. Mix current densities before solving for contact drop.",
        hold_fixed="Diagnostic only. Compare to reservoir reweighting the original 40 mV spectrum.",
        mixing="Arithmetic parallel currents. Even contamination of odd ensemble at fixed area.",
        contamination=[0., 1.e-6, 1.e-5, 1.e-4, 1.e-3, .01, .1, .5, 1.],
        unmodeled="Lateral inter-tile transport, spatial correlations, heating, experimental calibration.",
    )
    new_lock = write_panel(dest, purpose="primary_voltage_stress", wheel=wheel,
                           rows=cases, vectors=vectors, context=rules)
    (dest / "LOCK.sha256").write_text(new_lock+"  manifest.json\n", encoding="ascii")
    print(len(cases), new_lock, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("original", "lock", "wheel", "digest", "dest"):
        p.add_argument(key, type=str if key in ("lock", "digest") else Path)
    prepare(**vars(p.parse_args()))
