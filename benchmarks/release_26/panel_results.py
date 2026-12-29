"""Read a complete or interrupted set of matched spectra without losing failures."""
from dataclasses import asdict
from pathlib import Path
from collections import defaultdict

import numpy as np

from column_panel import (
    a, read, sha256_file, canonical_json_sha256, ColumnDisorderConfig, ValleyControls, ThermalSettings,
)

RESIDUAL_KEYS = {"hermiticity", "unitarity", "kirchhoff", "monomer", "probe", "occupation",
                 "intraslice_reciprocity"}


def validate_record(path, case, manifest, digest, z):
    """Verify exact input identity and reintegrate the saved weighted spectrum."""
    key=case["id"]
    raw=path.with_suffix(".npz")
    record=read(path)
    if (record["id"]!=key or record["manifest_sha256"]!=digest
            or record["host"]["wheel_sha256"]!=manifest["wheel_sha256"]):
        raise ValueError("Result has different provenance")
    if record["status"]=="error":
        return None, dict(state="error", reason=record["message"])
    row=record["row"]
    if (row["schema"]!="kane3d.column-audit.v1" or row["config"]!=case["config"]
            or row["controls"]!=case["controls"] or row["disorder_vector_sha256"]!=case["disorder_sha256"]
            or row["disorder_vector_sha256"]!=a.array_digest(z)
            or row["reporting_floor_G0"]!=manifest["floor_G0"]
            or row["backend"]!="numpy-scipy-cpu" or row["precision"]!="complex128"
            or record["spectrum_sha256"]!=sha256_file(raw)):
        raise ValueError("Mismatched result, spectrum or controls")
    steps=row["mesh_records"]
    if len(steps)<2 or [s["settings"] for s in steps]!=manifest["settings"][:len(steps)]:
        raise ValueError("Mesh policy mismatch")
    if set(row["residuals"])!=RESIDUAL_KEYS:
        raise ValueError("Missing numerical diagnostic")
    for tag in ("G_Q_G0","G_C_G0","secant_G0","absorption_Q","absorption_C","prediction_archived"):
        if not (np.isfinite(row[tag]) and row[tag]>=0):
            raise ValueError("Nonfinite or negative "+tag)
    floor=manifest["floor_G0"]
    np.testing.assert_allclose((row["G_C_G0"]+floor)/(row["G_Q_G0"]+floor),row["suppression"],rtol=2e-15,atol=0)
    with np.load(raw,allow_pickle=False) as f:
        np.testing.assert_array_equal(f["disorder"],z)
        e,w,t,c=f["energy_eV"],f["weights_eV"],f["transmission"],f["contributions_G0"]
        if (not len(e) or len(e)!=steps[-1]["nodes"] or t.shape!=e.shape or w.shape!=e.shape
                or c.shape!=(len(e),2) or not np.all(np.diff(e)>0) or not np.all(w>0)
                or not np.isfinite([e,w,t]).all() or not np.isfinite(c).all()):
            raise ValueError("Invalid thermal grid")
        cfg=row["config"]
        kt=cfg["temperature_K"]*a.c.KB_EV_PER_K
        # Independent positive form of the normalized thermal derivative.
        u=np.exp(-abs(e-cfg["fermi_energy_eV"])/kt)
        reconstructed=t*w*u/(kt*(1.+u)**2)
        np.testing.assert_allclose(reconstructed,c[:,0],rtol=3e-13,atol=1e-300)
        np.testing.assert_allclose(c.sum(axis=0), [row["G_Q_G0"],row["secant_G0"]],rtol=2e-12,atol=1e-300)
        np.testing.assert_allclose(row["current_A"],a.c.G0_CONDUCTANCE_SI*row["secant_G0"]*cfg["bias_V"],
                                   rtol=2e-14,atol=1.e-300)
    drift_ok=all(abs(steps[-2][k]-steps[-1][k])<=manifest["grid_atol_G0"]+
                 manifest["grid_rtol"]*abs(steps[-1][k]) for k in ("G_Q_G0","secant_G0"))
    checked=(record["status"]=="passed" and row["accepted"] and row["grid_agreement"] and drift_ok
             and steps[-1]["converged"] and steps[-2]["converged"] and row["cross_solver"]["passed"]
             and row["conservation_passed"] and all(0.<=v<1.e-10 for v in row["residuals"].values()))
    return row, dict(state="passed" if checked else "failed", drift_ok=bool(drift_ok),
                     max_residual=max(row["residuals"].values()), record_sha256=sha256_file(path),
                     spectrum_sha256=sha256_file(raw), elapsed_seconds=record["elapsed_seconds"])


def read_pairs(inputs, directory, *, require_wheel=None):
    src=inputs/"manifest.json"
    digest=sha256_file(src)
    manifest=read(src)
    if (manifest["schema"]!="kane3d.column-panel.v1"
            or sha256_file(inputs/"normals.npz")!=manifest["disorder_archive_sha256"]
            or (require_wheel and manifest["wheel_sha256"]!=require_wheel)):
        raise ValueError("Invalid manifest or wheel")
    ledger, rows, by_pair={}, {}, defaultdict(dict)
    with np.load(inputs/"normals.npz",allow_pickle=False) as normal:
        if set(normal.files)!={r["vector"] for r in manifest["cases"]}:
            raise ValueError("Incomplete stream archive")
        for case in manifest["cases"]:
            key,pair=case["id"],case["pair"]
            side=("even","odd")[case["config"]["biplane_step_parity"]]
            if key in ledger or side in by_pair[pair] or Path(key).name!=key:
                raise ValueError("Duplicate or invalid case")
            by_pair[pair][side]=key
            path=directory/(key+".json")
            if not path.is_file():
                ledger[key]=dict(state="missing")
                continue
            z=normal[case["vector"]]
            try:
                row,entry=validate_record(path,case,manifest,digest,z)
            except Exception as exc:
                row=None
                entry=dict(state="invalid",reason=f"{type(exc).__name__}: {exc}"[:450])
            ledger[key]=entry
            if row is not None:
                rows[key]=row
    pairs={}
    for key, ids in by_pair.items():
        if set(ids)!={"even","odd"}:
            raise ValueError("Manifest missing a parity")
        pair=dict(ids=ids,complete=False)
        if all(i in rows for i in ids.values()):
            try:
                cmp=a.compare_pair(rows[ids["even"]],rows[ids["odd"]])
                pair.update(comparison=cmp,complete=bool(cmp["accepted"] and all(
                    ledger[i]["state"]=="passed" for i in ids.values())))
            except (KeyError,ValueError,ArithmeticError) as exc:
                pair["reason"]=str(exc)[:400]
        pairs[key]=pair
    return manifest, rows, dict(manifest_sha256=digest,cases=ledger,pairs=pairs,
                                completed=sum(p["complete"] for p in pairs.values()),
                                complete=bool(pairs) and all(p["complete"] for p in pairs.values()))
