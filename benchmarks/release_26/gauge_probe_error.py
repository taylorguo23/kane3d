"""Reintegrate the difficult gauge comparisons with nonnegative elimination."""
from __future__ import annotations

import json
import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from kane3d.discovery.oracle import comparator as c
from kane3d.discovery.oracle.reciprocal import _positive_probe_solve
from kane3d.discovery.schemas import ColumnDisorderConfig
from kane3d.discovery.runner.portable import atomic_write_json, sha256_file, installed_wheel


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def eval_mode(cfg, field, orig):
    r = c._assemble_matched_column_realization(
        cfg, c.resolve_oracle_precision_policy("cpu-ci",force_full_grid_c128=True), orbital_field=field)
    e = c._build_composite_energy_grid(cfg, r, n_base=48)
    t = c._solve_oracle_q_cbr_transport(cfg, r, e, terminal_table_only=True)
    l, h, g, p, direct = (t[k] for k in ("from_left","from_right","to_right","between","direct"))
    rate = l + h + p.sum(axis=-1)
    rate = np.where(rate>0.,rate,1.)
    op = np.eye(p.shape[-1])-p/rate[:,:,None]
    rhs = np.stack([l, h],axis=-1)/rate[:,:,None]
    raw = np.linalg.solve(op, rhs)
    x = np.stack([_positive_probe_solve(a, b, d) for a, b, d in zip(p,l,h)])
    q = direct + (g*x).sum(axis=1)
    actual = direct + (g*raw[:,:,0]).sum(axis=1)
    diff = np.abs(q-actual)
    weight = c._fermi_derivative_weight(e,cfg.fermi_energy_eV,c.KB_EV_PER_K*cfg.temperature_K)
    def value(y):
        return float(np.trapezoid(weight*y, e) * r["channel_spin_weight"])
    i = int(np.argmax(weight * diff))
    j = int(np.argmax(weight * actual))
    return dict(positive=value(q), linear=value(actual), reference=orig, min_occupation=float(raw.min()),
                max_occupation=float(raw.max()), max_complement=float(np.max(abs(raw.sum(axis=-1)-1))),
                condition=float(np.linalg.cond(op[i])), worst_eV=float(e[i]), limit_eV=float(e[j]),
                principal_q=float(q[j]), peak_abs=float(diff[i]), direct=value(direct),
                probe_count=p.shape[-1], spectral_norm=float(np.linalg.norm(actual-q)))


def main(wheel, digest, anchors, measured, out):
    info = installed_wheel(wheel, digest)
    info.pop("package_path")
    failures = read(measured/"done.json")["failures"]
    rows = {}
    keys = ("axial_z","symmetric_z")
    for name in failures:
        cfg = ColumnDisorderConfig(**read(anchors/name)["source"]["config"])
        scores = read(measured/name)["values"]
        rows[name] = r = {m:eval_mode(cfg,m,scores[m]["quantum_conductance_G0"]) for m in keys}
        print(name, [(k,r[k]["linear"],r[k]["positive"],r[k]["max_complement"]) for k in keys],flush=True)
    atomic_write_json(out,dict(wheel=info, rows=rows, source_sha256=sha256_file(__file__)))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for k in ("wheel","digest","anchors","measured","out"):
        p.add_argument(k,type=str if k=="digest" else Path)
    with threadpool_limits(limits=1):
        main(**vars(p.parse_args()))
