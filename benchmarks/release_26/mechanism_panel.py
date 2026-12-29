"""Declare an exploratory transport control panel with matched disorder.

The fixed off-shell calculation in valley_geometry.py has different
assumptions. These are temperature-integrated, two-band open systems.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import datetime as dt

import numpy as np
from column_panel import (
    a, c, installed_wheel, sha256_file, write_panel, canonical_json_sha256,
)

COMMON = {
    "standard": {},
    "phase_off": dict(phase_enabled=False),
    "no_probes": dict(probe_scale=0.),
    "symmetric_only": dict(intervalley_fraction=0.),
    "shared_1pct": dict(intervalley_fraction=.01),
    "weak_probes": dict(probe_scale=.25),
    "strong_probes": dict(probe_scale=4.),
    "projector": dict(leakage=0.),
    "leak_18pct": dict(leakage=.18),
    "unsplit": dict(splitting=0.),
}
EXTENDED = {
    "shared_45pct": dict(intervalley_fraction=.45),
    "no_projector": dict(leakage=1.),
    "identity_coherent": dict(leakage=1., probe_scale=0.),
    "ideal": dict(leakage=0., splitting=0., probe_scale=0.),
    "ideal_symmetric": dict(leakage=0., splitting=0., intervalley_fraction=0.),
    "ideal_mixed": dict(leakage=0., splitting=0.),
    "larger_split": dict(splitting=.32),
    "coherent_projector": dict(leakage=0., probe_scale=0.),
    "coherent_unsplit": dict(splitting=0., probe_scale=0.),
}
SPECS = {
    "short": [(6, 8, {**COMMON, **EXTENDED})],
    "medium": [(10, 6, {**COMMON, **EXTENDED})],
    "long": [(20, 6, COMMON)],
    "width": [(6, 6, {"standard": {}}), (10, 4, {"standard": {}})],
}


def restrict(z, parent, child):
    """Keep identical sites, split levels and bonds on the common subgraph."""
    nx, ny, nz = parent.nx, parent.ny, parent.lz
    if child.lz != nz or child.nx > nx or child.ny > ny:
        raise ValueError("Require nested transverse boxes")
    start = 0
    pieces = []
    for i, k in enumerate([1, 4, 3, 1, 1, 2, 2, 1, 1]):
        nz_here = nz if i < 7 else nz-1
        n = nz_here * nx * ny * k
        part = z[start:start+n].reshape(nz_here, nx, ny, k)
        pieces.append(part[:, :child.nx, :child.ny].reshape(-1))
        start += n
    if start != len(z):
        raise ValueError("Disorder schema changed")
    return np.concatenate(pieces)


def matched_box(parent, child, pz, cz):
    """Compare every restricted bond, not just the disorder vector."""
    def product(cfg, z):
        return c._assemble_matched_column_realization(cfg, c.resolve_oracle_precision_policy("cpu-ci"),
                                                      z_disorder_vector=z)
    parent_data = product(parent, pz)
    child_data = product(child, cz)
    selected = np.arange(parent.nx*parent.ny*8).reshape(parent.nx, parent.ny, 8)[:child.nx, :child.ny].ravel()
    # Width changes the electrostatic network. Account separately for the
    # recomputed potential before checking the intrinsic onsite terms.
    def phi(data, card):
        return np.asarray(data["phi_dots_hamiltonian_V"]).reshape(card.lz, -1).repeat(8, axis=1)
    diff = phi(parent_data, parent)[:, selected] - phi(child_data, child)
    for key in ("h_slices", "v_forward", "v_backward"):
        old = np.array(parent_data[key])[:, selected][:, :, selected]
        new = np.asarray(child_data[key])
        if key == "h_slices":
            ix = np.arange(len(selected))
            np.testing.assert_allclose(old[:, ix, ix]-new[:, ix, ix], diff,
                                       atol=4.e-16, rtol=0., equal_nan=False)
            old[:, ix, ix] = new[:, ix, ix]
        np.testing.assert_array_equal(old, new)
    return float(np.max(np.abs(diff)))


def make(wheel, digest, out, kind):
    info = installed_wheel(wheel, digest)
    info.pop("package_path")
    table, vectors, voltage = [], {}, {}
    for length, count, settings in SPECS[kind]:
        for i in range(count):
            # Keep the same 2x2 draws in the main and nested-width studies.
            seed = 2610000000 + 100 * length + i
            base = a.get_canonical_discovery_configs(lz=length, seed=seed)["A2"]
            parent = replace(base, nx=3, ny=3)
            pz = a.standard_disorder(parent)
            boxes = [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3)] if kind == "width" else [(2, 2)]
            for nx, ny in boxes:
                cfg = replace(base, nx=nx, ny=ny)
                key = f"diag_{nx}{ny}_L{length:02d}_{i+1:02d}"
                z = restrict(pz, parent, cfg)
                if kind == "width":
                    for bit in (0, 1):
                        voltage[key+str(bit)] = matched_box(replace(parent, biplane_step_parity=bit),
                                    replace(cfg, biplane_step_parity=bit), pz, z)
                vectors[key] = z
                for variant, controls in settings.items():
                    pair = f"{key}_{variant}"
                    for bit, side in enumerate(("even", "odd")):
                        card = replace(cfg, biplane_step_parity=bit)
                        table.append(dict(id=f"{pair}_{side}", vector=key, config=card.to_dict(),
                                          config_sha256=canonical_json_sha256(card.to_dict()), pair=pair,
                                          position=i, partition=variant, controls=controls))
    context = dict(category=kind, wheel=info, max_abs_voltage_difference_V=voltage,
                   generator="3x3 PCG64 parent, cropped at the x,y origin",
                   parent_seed="2610000000 + 100 * length + zero_based_index",
                   predeclared=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   source_sha256=sha256_file(__file__), analysis="exploratory, keep all attempts")
    signature = write_panel(out, purpose="exploratory_mechanism", wheel=wheel, rows=table,
                            vectors=vectors, context=context)
    print(kind, len(table), signature)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel", type=Path)
    p.add_argument("digest")
    p.add_argument("out", type=Path)
    p.add_argument("kind", choices=SPECS)
    make(**vars(p.parse_args()))
