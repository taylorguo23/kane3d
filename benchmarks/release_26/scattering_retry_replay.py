"""Repeat one failed quadrature with linked diagnostics on an unchanged Hamiltonian."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import spectral_quadrature as q
from column_panel import (a, c, read, sha256_file, ColumnDisorderConfig, ValleyControls,
                          canonical_json_sha256, installed_wheel)


class Observed(q.ReciprocalColumn):
    def __init__(self, *args):
        super().__init__(*args)
        self.events = []
        self.calls = 0
        self.ne = 0

    def spectrum(self, en, **kwargs):
        result = super().spectrum(en, **kwargs)
        for r in result.scattering_retries:
            if not np.any(en == r.energy_eV):
                raise ArithmeticError("Changed energy at retry")
            self.events.append(dict(call=self.calls, **asdict(r)))
        self.ne += len(en)
        self.calls += 1
        return result


def verify(row, original, events):
    limit = c.GATE_TOLERANCE
    if original["passed"] or not original["converged"] or original["defects"]["unitarity"] < limit:
        raise ValueError("Expected an independent conservation failure")
    if not events or any(max(e["block_unitarity"], e["block_reciprocity"]) < limit
                         or not all(np.isfinite(v) for v in e.values())
                         or max(e["pivoted_unitarity"], e["pivoted_reciprocity"],
                                e["inverse_backward_error"]) >= limit for e in events):
        raise ArithmeticError("Unresolved retry")
    peak = max(max(e["block_unitarity"] for e in events), row["defects"]["unitarity"])
    delta = abs(np.array(row["total"])-original["total"])
    return dict(
        accepted=bool(row["passed"] and max(row["defects"].values()) < limit),
        original_flux_reproduced=bool(abs(peak-original["defects"]["unitarity"]) < 1.e-14),
        equal_mesh=all(row[k] == original[k] for k in ("nodes","final_panels","mesh")),
        equal_integrals=bool(np.all(delta <= 1.e-22+1.e-7*np.abs(original["total"]))))


def run(wheel, digest, panel, lock, prior, prior_sha, out):
    if out.exists():
        raise FileExistsError(out)
    package = installed_wheel(wheel,digest)
    if sha256_file(panel/"manifest.json") != lock or sha256_file(prior) != prior_sha:
        raise ValueError("Incorrect source")
    manifest, old = read(panel/"manifest.json"), read(prior)
    contract = old["contract"]
    if (contract["manifest"] != lock or
            sha256_file(panel/"normals.npz") != manifest["disorder_archive_sha256"] or
            set(contract["code"]) != {"spectral_quadrature.py","column_panel.py","pole_reference.py"} or
            any(sha256_file(Path(__file__).with_name(f)) != h for f,h in contract["code"].items())):
        raise ValueError("Changed experiment or quadrature implementation")
    case, = [r for r in manifest["cases"] if r["id"] == old["id"]]
    with np.load(panel/"normals.npz",allow_pickle=False) as archive:
        z = archive[case["vector"]]
    if not (a.array_digest(z) == case["disorder_sha256"] == old["disorder_sha256"]
            and canonical_json_sha256(case["config"]) == case["config_sha256"]):
        raise ValueError("Disorder or experiment mismatch")
    cfg = ColumnDisorderConfig(**case["config"])
    start = perf_counter()
    with threadpool_limits(limits=1):
        rr = c._assemble_matched_column_realization(
            cfg,c.resolve_oracle_precision_policy("cpu-ci"),z_disorder_vector=z,
            valley_controls=ValleyControls(**case["controls"]))
        h = a.array_digest(*[np.asarray(rr[k]) for k in ("h_slices","v_forward")])
        if h != old["hamiltonian_sha256"]:
            raise ValueError("Repeat on original platform to retain exact matrix entries")
        col = Observed(cfg,rr)
        answer = q.measure(col, cfg, q.Settings(**contract["settings"]))
        if answer["nodes"] != col.ne:
            raise ArithmeticError("Missing energy evaluations")
    checks = verify(answer, old, col.events)
    record = dict(script=sha256_file(__file__), installed=package, prior=prior_sha, panel=lock,
                  id=old["id"], hamiltonian_sha256=h, disorder_sha256=case["disorder_sha256"],
                  original=old, fresh=answer, events=col.events, checks=checks,
                  passed=all(checks.values()), elapsed=perf_counter()-start)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as stream:
        json.dump(record,stream,indent=2,allow_nan=False)
    print(sha256_file(out), checks, len(col.events), answer["defects"],answer["total"])
    if not record["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for key in ("wheel","digest","panel","lock","prior","prior_sha","out"):
        parser.add_argument(key,type=str if key in ("digest","lock","prior_sha") else Path)
    run(**vars(parser.parse_args()))
