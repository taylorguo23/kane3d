"""Select complete spectra or deterministic nodes to verify on another solver."""
import argparse
from pathlib import Path

import numpy as np
from column_panel import read,sha256_file,atomic_write_json
from panel_results import read_pairs


def packet(inputs,data,dst,positions,probe,include=None):
    m,raw,ledger=read_pairs(inputs,data)
    if not ledger["complete"] or not raw:
        raise ValueError("Only export a complete, verified panel")
    arrays={}
    cases=[]
    for item in m["cases"]:
        key=item["id"]
        pos=int(item["position"]+1 if "position" in item else item["rank_bin"])
        if include and pos not in include:
            continue
        row=raw[key]
        archive=data/(key+".npz")
        with np.load(archive) as f:
            v=np.column_stack([f[tag] for tag in ("energy_eV","weights_eV","transmission","direct")])
            k=np.arange(len(v))
            if pos not in positions:
                important=np.argsort(-f["contributions_G0"][:,0],kind="stable")[:probe]
                k=np.unique(np.r_[important, np.linspace(0,len(v)-1,probe,dtype=int)])
            arrays[key+"_grid"]=v[k]
            arrays[key+"_z"]=f["disorder"]
        cases.append(dict(id=key,config=row["config"],controls=row["controls"],n=len(k),
                          full_integral=pos in positions,disorder_sha256=row["disorder_vector_sha256"],
                          hamiltonian_sha256=row["hamiltonian_sha256"],source_sha256=sha256_file(archive)))
    if not cases:
        raise ValueError("No test cases selected")
    dst.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(dst/"input.npz",**arrays)
    atomic_write_json(dst/"packet.json",dict(manifest=ledger["manifest_sha256"],cases=cases,
                      source_wheel=m["wheel_sha256"],arrays_sha256=sha256_file(dst/"input.npz"),
                      full_positions=positions,probe=probe,selection_sha256=sha256_file(__file__)))
    print(len(cases),sum(c["n"] for c in cases),sha256_file(dst/"packet.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("inputs","data","dst"):
        p.add_argument(name,type=Path)
    p.add_argument("--positions",nargs="*",type=int,default=[])
    p.add_argument("--include",nargs="*",type=int)
    p.add_argument("--probe",type=int,default=24)
    packet(**vars(p.parse_args()))
