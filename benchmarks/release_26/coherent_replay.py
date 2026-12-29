"""Reassemble prior coherent controls before testing the new mesh veto.

An input digest and a paired input check prevent changes of disorder,
geometry or phase convention. An old negative finding stays in the
report whether or not the newer audit would pass.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from column_panel import (a, c, installed_wheel, ColumnDisorderConfig, ValleyControls,
                          read, canonical_json_sha256, sha256_file)
from kane3d.discovery.oracle.coherent import audit_coherent
from kane3d.discovery.runner.portable import atomic_write_json


def replay(inputs, results, contours, rerun):
    m = read(inputs/"manifest.json")
    manifest = sha256_file(inputs/"manifest.json")
    if (m["purpose"] != "exploratory_mechanism" or
            sha256_file(inputs/"normals.npz") != m["disorder_archive_sha256"]):
        raise ValueError("Unrecognized panel")
    tab = read(contours)
    if tab["manifest"] != manifest:
        raise ValueError("Wrong contour manifest")
    cat = {r["id"]: r for r in tab["rows"]}
    rows = []
    with np.load(inputs/"normals.npz", allow_pickle=False) as ar:
        for j in m["cases"]:
            if j["controls"]["probe_scale"] != 0.:
                continue
            key = j["id"]
            src = results/(key+".json")
            data = read(src)
            old = data["row"]
            z = ar[j["vector"]]
            if (data["id"] != key or data["manifest_sha256"] != manifest
                    or old["config"] != j["config"] or old["controls"] != j["controls"]
                    or sha256_file(results/(key+".npz")) != data["spectrum_sha256"]
                    or a.array_digest(z) != j["disorder_sha256"]
                    or j["disorder_sha256"] != old["disorder_vector_sha256"]
                    or canonical_json_sha256(j["config"]) != j["config_sha256"]):
                raise ValueError("Invalid saved quadrature for "+key)
            cfg = ColumnDisorderConfig(**j["config"])
            ctrl = ValleyControls(**j["controls"])
            real = c._assemble_matched_column_realization(
                cfg, c.resolve_oracle_precision_policy("cpu-ci"),
                z_disorder_vector=z, valley_controls=ctrl)
            h = a.array_digest(real["h_slices"], real["v_forward"])
            q = SimpleNamespace(conductance_G0=old["G_Q_G0"], secant_G0=old["secant_G0"])
            ref = audit_coherent(cfg, real, q, atol=a.GRID_ATOL_G0, rtol=a.GRID_RTOL)
            if key in cat:
                item = cat.pop(key)
                if not item["passed"]:
                    raise ValueError("Independent contour check failed")
                target = np.array(item["contour"])
            elif j["partition"] == "ideal" and cfg.biplane_step_parity and cfg.lz > cfg.nx+cfg.ny:
                target = np.zeros(2)
            else:
                target = None
            err = None
            if target is not None and "resolved" in ref:
                val = np.array([ref["conductance_G0"], ref["secant_G0"]])
                err = float(max(abs(val-target)/(1.e-22 + 1.e-6*abs(target))))
            row = dict(id=key, sha256=sha256_file(src), partition=j["partition"],
                       old_accepted=old["accepted"], old_hamiltonian=old["hamiltonian_sha256"],
                       hamiltonian=h, same_hamiltonian=h == old["hamiltonian_sha256"],
                       mesh=[q.conductance_G0, q.secant_G0], veto=not ref["passed"],
                       old_status=data["status"], reference=ref, reference_error_units=err)
            if rerun:
                fresh = a.audit_column(cfg, disorder=z, controls=ctrl).summary
                if fresh["hamiltonian_sha256"] != h:
                    raise ValueError("Replay uses another Hamiltonian")
                row["replay"] = fresh
            rows.append(row)
            print(key, row["same_hamiltonian"], old["accepted"], ref["passed"], err, flush=True)
    if cat or not rows:
        raise ValueError("Incomplete coherent replay")
    return dict(manifest=manifest, contour_sha256=sha256_file(contours), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("contours", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--wheel", type=Path)
    p.add_argument("--digest")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    info = installed_wheel(args.wheel, args.digest) if args.wheel is not None else None
    with threadpool_limits(limits=1):
        bundle = replay(args.inputs, args.results, args.contours, args.rerun)
    bundle.update(wheel=info, source=sha256_file(__file__))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    atomic_write_json(args.out, bundle)
    rows = bundle["rows"]
    fail = [r["id"] for r in rows if not r["reference"].get("resolved")
            or (r["reference_error_units"] or 0.) > 1.]
    print(len(rows), "columns", sum(r["same_hamiltonian"] for r in rows), "same binary matrices",
          sum(r["old_accepted"] and r["veto"] for r in rows), "new vetoes", "unresolved", fail)
    if fail:
        raise SystemExit(2)
