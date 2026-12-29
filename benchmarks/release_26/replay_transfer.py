"""Verify Linux spectra in place, then reconcile to the locked Windows run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

import column_panel as cp
import panel_results as pr
from column_panel import read, sha256_file, canonical_json_sha256, installed_wheel

NUMBERS=("G_Q_G0","secant_G0","G_C_G0","current_A","suppression","absorption_Q",
         "absorption_C","prediction_archived")
MATCH=("disorder_vector_sha256","config","controls","backend","model","current_probe_model",
       "conductance_definition","reporting_floor_G0","below_or_at_floor")


def codes():
    return {Path(f).name:sha256_file(f) for f in (__file__,pr.__file__,cp.__file__)}


def verify(ok,name):
    if not ok:
        raise ValueError(name)


def reduce(wheel,digest,inputs,lock,data,out):
    account=installed_wheel(wheel,digest)
    account.pop("package_path")
    verify(sha256_file(inputs/"manifest.json")==lock,"Inputs changed")
    m,rows,ledger=pr.read_pairs(inputs,data,require_wheel=digest)
    complete=ledger["complete"] and len(rows)==len(m["cases"])==256
    values={}
    for k,r in rows.items():
        values[k]=dict(fixed=canonical_json_sha256({name:r[name] for name in MATCH}),
                       matrix=r["hamiltonian_sha256"],numbers={name:r[name] for name in NUMBERS},
                       nodes=r["mesh_records"][-1]["nodes"],drift=r["max_final_relative_grid_drift"])
    result=dict(code=codes(),wheel=account,lock=lock,ledger=ledger,values=values,complete=complete)
    with zipfile.ZipFile(out,"x",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        z.writestr("verified.json",json.dumps(result,allow_nan=False))
    print(sha256_file(out),len(rows),complete,out.stat().st_size)
    if not complete:
        raise SystemExit(2)


def check(source,original,old_lock,replay,new_lock,matrices,matrix_sha,packet,packet_sha,out):
    verify(sha256_file(source/"manifest.json")==old_lock and
           sha256_file(replay/"manifest.json")==new_lock and sha256_file(matrices)==matrix_sha
           and sha256_file(packet)==packet_sha,"Changed source files")
    matrix=read(matrices)
    h={r["id"]:r for r in matrix["rows"]}
    with zipfile.ZipFile(packet) as z:
        verify(z.namelist()==["verified.json"] and z.testzip() is None,"Corrupt packet")
        v=json.loads(z.read("verified.json"))
    old,rows,ledger=pr.read_pairs(source,original)
    m=read(replay/"manifest.json")
    verify(v["complete"] and v["code"]==codes() and v["lock"]==new_lock and
           v["ledger"]["manifest_sha256"]==new_lock and v["ledger"]["complete"] and
           v["wheel"]["sha256"]==m["wheel_sha256"] and m["purpose"]=="software_replay" and
           m["context"]["parent_manifest"]==old_lock and
           all(old[k]==m[k] for k in old if k not in ("purpose","context","wheel_sha256","wheel_name"))
           and ledger["complete"] and rows.keys()==v["values"].keys()==h.keys(),
           "Experiment mismatch")
    checks={}
    for k,r in rows.items():
        x=v["values"][k]
        equal=(v["ledger"]["cases"][k]["state"]=="passed" and
               x["fixed"]==canonical_json_sha256({name:r[name] for name in MATCH}))
        matrix_ok=(r["hamiltonian_sha256"]==h[k]["local"] and x["matrix"]==h[k]["remote"])
        diff={name:abs(x["numbers"][name]-r[name])/max(abs(r[name]),1.e-30) for name in NUMBERS}
        checks[k]=dict(original=ledger["cases"][k]["record_sha256"],
                       replay=v["ledger"]["cases"][k]["record_sha256"],fields=equal,
                       matching_platform_matrices=matrix_ok,relative=diff,
                       passed=bool(equal and matrix_ok and max(diff.values())<=.001))
    failed=[k for k,z in checks.items() if not z["passed"]]
    maxima={key:max(z["relative"][key] for z in checks.values()) for key in NUMBERS}
    summary=dict(verified=len(checks),matching_matrices=sum(z["matching_platform_matrices"]
                  for z in checks.values()),nodes=sum(q["nodes"] for q in v["values"].values()),
                 maxima=maxima,failures=failed,passed=not failed)
    with out.open("x",encoding="utf8") as f:
        json.dump(dict(code=codes(),original=old_lock,replay=new_lock,packet=packet_sha,
                       matrices=matrix_sha,summary=summary,rows=checks),f,allow_nan=False,indent=2)
    print(sha256_file(out),summary)
    if failed:
        raise SystemExit(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes=parser.add_subparsers(dest="mode",required=True)
    for name,opts in (("reduce","wheel digest inputs lock data out"),
                      ("check","source original old_lock replay new_lock matrices matrix_sha packet packet_sha out")):
        sub=modes.add_parser(name)
        for opt in opts.split():
            sub.add_argument(opt,type=str if opt.endswith(("sha","digest","lock")) else Path)
    args=vars(parser.parse_args())
    {"reduce":reduce,"check":check}[args.pop("mode")](**args)
