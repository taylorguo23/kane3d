"""Compare every assembled block on two hosts, retaining bitwise mismatches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import re

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from kane3d.discovery import paired
from kane3d.discovery.oracle import comparator as c
from kane3d.discovery.oracle.valleys import ValleyControls
from kane3d.discovery.schemas import ColumnDisorderConfig
from kane3d.discovery.runner.checkpoint import sha256_file, atomic_write_json, canonical_json_sha256
from kane3d.discovery.runner.portable import installed_wheel


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def blocks(folder):
    m = read(folder/"manifest.json")
    if (m["schema"] != "kane3d.column-panel.v1" or
            sha256_file(folder/"normals.npz") != m["disorder_archive_sha256"]):
        raise ValueError("Unknown manifest or disorder")
    names = set()
    with np.load(folder/"normals.npz", allow_pickle=False) as arc:
        for r in m["cases"]:
            key = r["id"]
            z = arc[r["vector"]]
            if (not re.fullmatch(r"[a-zA-Z0-9_.-]+", key) or key in names
                    or paired.array_digest(z) != r["disorder_sha256"]
                    or canonical_json_sha256(r["config"]) != r["config_sha256"]):
                raise ValueError("Unmatched inputs")
            names.add(key)
            cfg = ColumnDisorderConfig(**r["config"])
            ctrl = ValleyControls(**r["controls"])
            real = c._assemble_matched_column_realization(
                cfg, c.resolve_oracle_precision_policy("cpu-ci"), z_disorder_vector=z, valley_controls=ctrl)
            a = dict(h=np.asarray(real["h_slices"]), v=np.asarray(real["v_forward"]),
                     potential=np.asarray(real["phi_dots_hamiltonian_V"]),
                     widths=np.array([real["gamma_lead_eV"], real["scattering"]["gamma_ph_eV"],
                                      real["channel_spin_weight"]]))
            if not all(np.isfinite(n).all() for n in a.values()):
                raise ArithmeticError("Non-finite matrix")
            yield key, a


def host(wheel, digest, inputs):
    return dict(wheel=installed_wheel(wheel, digest), code=sha256_file(__file__),
                inputs=sha256_file(inputs/"manifest.json"), os=platform.system(),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


def dump(wheel, digest, inputs, out):
    info = host(wheel, digest, inputs)
    bank = {}
    catalog = {}
    for key, matrices in blocks(inputs):
        ids = {}
        for name, a in matrices.items():
            i = paired.array_digest(a)
            bank.setdefault(i, a)
            ids[name] = i
        catalog[key] = ids
    with out.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f, **bank)
    info.update(arrays=sha256_file(out.with_suffix(".npz")), catalog=catalog)
    atomic_write_json(out, info)
    print(out, len(catalog), len(bank), out.with_suffix(".npz").stat().st_size)


def check(wheel, digest, inputs, out, ref, results):
    info = host(wheel, digest, inputs)
    prev = read(ref)
    if (info["inputs"] != prev["inputs"] or info["code"] != prev["code"] or
            sha256_file(ref.with_suffix(".npz")) != prev["arrays"]):
        raise ValueError("Unmatched reference")
    catalog = prev["catalog"].copy()
    data = []
    with np.load(ref.with_suffix(".npz"), allow_pickle=False) as ar:
        for key, ours in blocks(inputs):
            ids = catalog.pop(key)
            if ids.keys() != ours.keys():
                raise ValueError("Missing reference matrices")
            theirs = {k: ar[s] for k, s in ids.items()}
            errors = {}
            for k, b in theirs.items():
                a = ours[k]
                if (b.dtype != a.dtype or b.shape != a.shape or paired.array_digest(b) != ids[k]
                        or not np.isfinite(b).all()):
                    raise ValueError("Inconsistent reference")
                errors[k] = dict(changed=int(np.count_nonzero(a != b)),
                                 exact=paired.array_digest(a) == ids[k],
                                 delta=float(np.abs(a-b).max()),
                                 zeros_changed=int(np.count_nonzero((a == 0.) != (b == 0.))))
            local = paired.array_digest(ours["h"], ours["v"])
            remote = paired.array_digest(theirs["h"], theirs["v"])
            rec = dict(id=key, local=local, remote=remote, blocks=errors)
            if results:
                r = read(results/(key+".json"))
                if r["manifest_sha256"] != info["inputs"] or r["id"] != key:
                    raise ValueError("Unmatched calculation")
                rec["original"] = r["row"]["hamiltonian_sha256"]
                rec["matches_original"] = rec["original"] in (local, remote)
            rec["passed"] = (rec.get("matches_original", True) and
                             all(d["delta"] <= 1.e-14 and d["zeros_changed"] == 0 for d in errors.values()))
            data.append(rec)
    if catalog or not data:
        raise ValueError("Incomplete reference")
    info.update(rows=data, reference=sha256_file(ref), reference_host=prev["os"],
                reference_wheel=prev["wheel"]["sha256"])
    atomic_write_json(out, info)
    print(len(data), sum(x["local"] == x["remote"] for x in data), "bit-identical Hamiltonians",
          {k: max(r["blocks"][k]["delta"] for r in data) for k in data[0]["blocks"]},
          sum(bool(x["passed"]) for x in data), "within tolerance")
    if not all(x["passed"] for x in data):
        raise SystemExit(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel", type=Path)
    p.add_argument("digest")
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ref", type=Path)
    p.add_argument("--results", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        if args.ref:
            check(**vars(args))
        else:
            dump(args.wheel, args.digest, args.inputs, args.out)
