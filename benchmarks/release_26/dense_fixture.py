"""Freeze exact transport operators for portable dense inverse checks.

A change of libm can shift the final bit of a regenerated hopping. Retain the
reference matrix and require an independent reconstruction on the worker
within a fixed absolute tolerance before using those exact bytes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from kane3d.discovery.oracle import comparator as c, ValleyControls
from kane3d.discovery.paired import array_digest
from kane3d.discovery.runner.portable import sha256_file, atomic_write_json
from kane3d.discovery.schemas import ColumnDisorderConfig


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def freeze(packet, destination):
    meta = read(packet / "packet.json")
    if sha256_file(packet / "input.npz") != meta["arrays_sha256"]:
        raise ValueError("Bad reference")
    arrays = {}
    with np.load(packet / "input.npz", allow_pickle=False) as inputs:
        for case in meta["cases"]:
            k = case["id"]
            cfg = ColumnDisorderConfig(**case["config"])
            ctrl = ValleyControls(**case["controls"])
            z = inputs[k + "_z"]
            if array_digest(z) != case["disorder_sha256"] or cfg.magnetic_field_T != 0.:
                raise ValueError("Bad disorder or finite field")
            for field in ("axial_z", "legacy_v24"):
                r = c._assemble_matched_column_realization(
                    cfg, c.resolve_oracle_precision_policy("cpu-ci"), z_disorder_vector=z,
                    valley_controls=ctrl, orbital_field=field)
                h, v = np.array(r["h_slices"]), np.array(r["v_forward"])
                if array_digest(h, v) == case["hamiltonian_sha256"]:
                    break
            else:
                raise ValueError(f"Cannot recover {k}")
            np.testing.assert_array_equal(v.conj().transpose(0, 2, 1), r["v_backward"])
            arrays.update({k + "_h": h, k + "_v": v, k + "_widths": linewidths(r)})
    destination.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(destination / "operators.npz", **arrays)
    info = dict(packet_sha256=sha256_file(packet / "packet.json"),
                arrays_sha256=sha256_file(destination / "operators.npz"),
                source_sha256=sha256_file(__file__), cases=len(meta["cases"]))
    atomic_write_json(destination / "operators.json", info)
    print(info)


def linewidths(r):
    return np.array([r["gamma_lead_eV"], r["scattering"]["gamma_ph_eV"]], dtype=float)


def use_fixture(packet, case, realization):
    info = read(packet / "operators.json")
    if (info["packet_sha256"] != sha256_file(packet / "packet.json")
            or info["arrays_sha256"] != sha256_file(packet / "operators.npz")
            or info["source_sha256"] != sha256_file(__file__)):
        raise ValueError("Fixture provenance mismatch")
    k = case["id"]
    with np.load(packet / "operators.npz", allow_pickle=False) as f:
        h, v, w = (f[k + s] for s in ("_h", "_v", "_widths"))
    if array_digest(h, v) != case["hamiltonian_sha256"]:
        raise ValueError("Reference operator differs")
    out = dict(realization, h_slices=h, v_forward=v, v_backward=v.conj().transpose(0, 2, 1),
               gamma_lead_eV=float(w[0]),
               scattering=dict(realization["scattering"], gamma_ph_eV=float(w[1])))
    errors = {}
    for key in ("h_slices", "v_forward", "v_backward", "linewidths"):
        a, b = ((linewidths(realization), w) if key == "linewidths"
                else (np.asarray(realization[key]), out[key]))
        np.testing.assert_allclose(a, b, rtol=0., atol=1.e-13, equal_nan=False)
        errors[key] = float(np.max(np.abs(a - b)))
    return out, dict(mode="frozen_operators", regenerated_max_absolute_eV=errors,
                     operator_sha256=sha256_file(packet / "operators.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("packet", type=Path)
    p.add_argument("destination", type=Path)
    freeze(**vars(p.parse_args()))
