"""Check two accelerator outputs, archived grids and every selected energy."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(p):
    return sha(p.read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


METRICS = {"inverse_absolute", "relative_reciprocity", "unitarity", "terminal_symmetry",
           "probe_balance", "occupation_violation"}


def qualifies(row):
    require(set(row["defects"]) == METRICS and row["agreement"] and all(
        np.isfinite(v) and v >= 0. for v in row["defects"].values()), "Invalid diagnostics")
    issues = {k for k, v in row["defects"].items() if v >= 1.e-10}
    require(row["passed"] is (not issues), "Invalid original status")
    require(not issues or issues == {"occupation_violation"}, "Unresolved GPU calculation")
    return not issues


def validate_retry(original, row, retries, energy):
    retry, raw = retries
    require(retry["id"] == row["id"] and retry["contract"] == row["contract"]
            and retry["script"] == digest(Path(__file__).with_name("dense_probe_retry.py"))
            and retry["original_passed"] is row["passed"] and retry["prior_record"] == sha(original)
            and retry["prior_raw"] == row["sha256"] and retry["original_defects"] == row["defects"]
            and retry["raw"] == sha(raw) and retry["passed"] is True, "Unlinked retry")
    require(retry["quantities"] == ["normalized_residual", "occupation", "complement"]
            and all(len(retry[k]) == 3 for k in ("before", "after"))
            and all(0. <= v < 1.e-10 for v in retry["after"])
            and all(0. <= v and np.isfinite(v) for v in retry["before"]), "Invalid closure audit")
    seen = set()
    for event in retry["events"]:
        idx = event["index"]
        require(type(idx) is int and 0 <= idx < len(energy) and idx not in seen
                and event["energy"] == energy[idx] and len(event["before"]) == 3
                and all(0. <= v <= w for v,w in zip(event["before"],retry["before"]))
                and max(event["before"]) >= 1.e-10
                and event["method"] == "positive floating-terminal elimination", "Invalid retry node")
        seen.add(idx)
    require(bool(seen) == (max(retry["before"]) >= 1.e-10)
            and (row["passed"] or (seen and retry["before"][1] >= 1.e-10)),
            "Unexplained occupation failure")
    return {**row, "sha256": retry["raw"], "passed": True, "defects": retry["defects"],
            "G_Q_G0": retry["G_Q_G0"], "reference_G_Q_G0": retry["ref_G_Q_G0"]}, raw


def check_one(original, raw, original_grid, expected, meta, packet_hash, code_hash, retries):
    row = json.loads(original)
    original_ok = qualifies(row)
    args = original_grid, expected, meta, packet_hash, code_hash
    y, info = compare(row, raw, *args)
    info["first_pass"] = original_ok
    info["original_sha256"] = row["sha256"]
    info["original_defects"] = row["defects"]
    if retries is None:
        require(original_ok, "Unresolved GPU calculation, supply a linked retry")
        return y, info
    solved, newraw = validate_retry(original, row, retries, original_grid[:,0])
    require(qualifies(solved), "Unresolved GPU retry")
    new, newinfo = compare(solved, newraw, *args)
    diff = np.abs(y-new)
    require(np.all(diff <= 1.e-11+1.e-7*original_grid[:,2:])
            and np.allclose(diff.max(axis=0), retries[0]["max_change"], rtol=1.e-12, atol=0.),
            "Retry changed spectra")
    newinfo.update(first_pass=original_ok, original_sha256=row["sha256"],
                   original_defects=row["defects"], retry=retries[0])
    return new, newinfo


def retry_data(local, remote, checksum, expected):
    if local is None and remote is None and checksum is None:
        return {}, {}
    require(local is not None and remote is not None and checksum is not None
            and digest(remote) == checksum, "Both verified retries required")
    names = {k.stem for k in local.glob("*.npz")}
    require(names and names <= expected and names == {k.stem for k in local.glob("*.json")},
            "Bad local retry list")
    here = {k: (json.loads((local/(k+".json")).read_bytes()), (local/(k+".npz")).read_bytes())
            for k in names}
    with zipfile.ZipFile(remote) as z:
        files = {Path(f).name:f for f in z.namelist()}
        require(len(files) == len(z.namelist()) and z.testzip() is None
                and names == {Path(f).stem for f in files if f.endswith(".npz")}
                and names == {Path(f).stem for f in files if f.endswith(".json")},
                "Bad Colab retry list")
        there = {k: (json.loads(z.read(files[k+".json"])), z.read(files[k+".npz"])) for k in names}
    return here, there


def compare(row, raw, orig, expected, meta, packet_hash, code_hash):
    key = expected["id"]
    contract = row["contract"]
    require(key == row["id"] and sha(raw) == row["sha256"], "Corrupt result")
    require(contract["packet_sha256"] == packet_hash and
            contract["source_sha256"] == code_hash and
            contract["wheel"]["sha256"] == meta["source_wheel"] and
            contract["wheel"]["package_path_checked"] and contract["backend"] == "cupy-dense-c128",
            "Mismatched dense contract")
    require(row["hamiltonian_sha256"] == expected["hamiltonian_sha256"], "Different Hamiltonian")
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        e = a["energies"]
        y = np.column_stack((a["transmission"],a["direct"]))
    require(e.dtype == y.dtype == np.float64 and y.shape == (expected["n"], 2)
            and np.isfinite(y).all() and np.all(y >= 0.) and len(e) == row["n"]
            and np.array_equal(e, orig[:, 0]), "Mismatched energy nodes or values")
    delta = abs(y-orig[:, 2:])
    scale = 1.e-11+1.e-7*np.abs(orig[:,2:])
    require(np.all(delta <= scale), "Inconsistent spectra")
    integrals, ratio = None, None
    if expected["full_integral"]:
        cfg = expected["config"]
        kt = (1.380649e-23/1.602176634e-19)*cfg["temperature_K"]
        x = (e-cfg["fermi_energy_eV"])/kt
        a = .5*abs(cfg["bias_V"])/kt
        derivative = orig[:,1]/(4.*kt*np.cosh(x/2.)**2)
        secant = orig[:,1]*np.sinh(a)/(abs(cfg["bias_V"])*(np.cosh(x)+np.cosh(a)))
        weights = np.vstack([derivative, secant])
        ref, cand = weights@orig[:,2], weights@y[:,0]
        require(abs(ref[0]-row["reference_G_Q_G0"]) <= 1.e-22+1.e-10*ref[0]
                and abs(cand[0]-row["G_Q_G0"]) <= 1.e-22+1.e-10*ref[0], "Integral mismatch")
        require(np.all(abs(cand-ref) <= 1.e-22+1.e-7*ref), "Thermal current drift")
        integrals = dict(reference=ref.tolist(), dense=cand.tolist())
        ratio = float(max(abs(cand/ref-1.)))
    return y, dict(max_abs=delta.max(axis=0).tolist(), normalized_error=float(np.max(delta/scale)),
                   defects=row["defects"], representation=row["representation"], integrals=integrals,
                   integral_rel=ratio, seconds=row["performance"]["synchronized_seconds"],
                   hardware=contract["hardware"]["name"], batch=contract["batch"],
                   sha256=row["sha256"])


def main(source, lock, packet, root, backup, backup_sha, out, count, local_retry=None, colab_retry=None, retry_sha=None):
    if out.exists():
        raise FileExistsError(out)
    meta = json.loads((source/"packet.json").read_text())
    require(meta["manifest"] == lock and digest(source/"packet.json") == packet
            and digest(source/"input.npz") == meta["arrays_sha256"], "Input not locked")
    require(digest(backup) == backup_sha, "Wrong Colab archive")
    code_hash = digest(Path(__file__).with_name("dense_scattering.py"))
    rows = []
    with np.load(source/"input.npz", allow_pickle=False) as a, zipfile.ZipFile(backup) as z:
        require(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())), "Archive error")
        files = {Path(f).name:f for f in z.namelist()}
        expected = meta["cases"][:count]
        names = {row["id"] for row in expected}
        require(len(names) == count and names == {Path(f).stem for f in files if f.endswith(".npz")},
                "Wrong dense subset")
        local_retries, remote_retries = retry_data(local_retry, colab_retry, retry_sha, names)
        if len(expected) == len(meta["cases"]):
            for remote_device in (True, False):
                fetch = (lambda f: z.read(files[f])) if remote_device else (lambda f: (root/f).read_bytes())
                checked = json.loads(fetch("done.json"))
                require(len(checked["index"]) == count
                        and {i["file"] for i in checked["index"]} == {k+".json" for k in names}
                        and (checked["contract"]["tier"] == "colab-t4") == remote_device,
                        "Incomplete index")
                for item in checked["index"]:
                    data = fetch(item["file"])
                    itemrow = json.loads(data)
                    require(sha(data) == item["sha256"] and item["passed"] is itemrow["passed"]
                            and itemrow["contract"] == checked["contract"], "Index mismatch")
        for case in expected:
            key = case["id"]
            grid = a[key+"_grid"]
            j, p = key+".json", key+".npz"
            tx, local = check_one((root/j).read_bytes(), (root/p).read_bytes(),
                                  grid, case, meta, packet, code_hash, local_retries.get(key))
            ty, remote = check_one(z.read(files[j]), z.read(files[p]),
                                   grid, case, meta, packet, code_hash, remote_retries.get(key))
            require(local["hardware"] != remote["hardware"], "Device contrast missing")
            d = np.abs(tx-ty)
            require(np.all(d <= 1.e-11+1.e-7*grid[:, 2:]), "Inter-device mismatch")
            rows.append(dict(id=key, local=local, colab=remote, n=len(grid),
                             max_abs=d.max(axis=0).tolist(), full=case["full_integral"]))
    summary = dict(cases=len(rows), full=sum(x["full"] for x in rows),
                   nodes=sum(x["n"] for x in rows),
                   max_abs=np.max([x["max_abs"] for x in rows],axis=0).tolist())
    for host in ("local","colab"):
        data = [r[host] for r in rows]
        summary[host] = dict(hardware=data[0]["hardware"], original_seconds=sum(r["seconds"] for r in data),
            failed_original=[r["id"] for r in rows if not r[host]["first_pass"]],
            retries=sum(len(r["retry"]["events"]) for r in data if "retry" in r),
            original_max_defect=max(max(r["original_defects"].values()) for r in data),
            max_defect=max(max(r["defects"].values()) for r in data),
            max_abs=np.max([r["max_abs"] for r in data],axis=0).tolist(),
            worst_ratio_to_tolerance=max(r["normalized_error"] for r in data),
            max_integral_rel=max(r["integral_rel"] for r in data if r["integrals"]))
    record = dict(script=digest(Path(__file__)), dense_code=code_hash, manifest=lock, packet=packet,
                  backup=backup_sha, retry_backup=retry_sha, summary=summary, rows=rows, passed=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x",encoding="utf8") as f:
        json.dump(record, f, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps(summary))
    print(digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source","lock","packet","root","backup","backup_sha","out","count"):
        p.add_argument(k,type=int if k == "count" else (str if k in ("lock","packet","backup_sha") else Path))
    p.add_argument("--local-retry",type=Path)
    p.add_argument("--colab-retry",type=Path)
    p.add_argument("--retry-sha")
    main(**vars(p.parse_args()))
