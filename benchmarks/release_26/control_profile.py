"""Separate the bias window and the nodal potential in the PbS Ohm test.

Physics diagnostic only. Freeze the Hamiltonian and probe broadening at
zero voltage while continuing to bias both reservoirs and solve each
floating probe self-consistently. Use the identical disorder stream at
all biases. Compare both bias directions, keeping the original positive
bias threshold and fit unchanged.
"""
from __future__ import annotations
from dataclasses import replace
import argparse
import numpy as np
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from kane3d.discovery.schemas import ColumnDisorderConfig
from kane3d.discovery.oracle import comparator as c, voltage_spectrum as vs
from kane3d.discovery.runner.checkpoint import atomic_write_json,sha256_file

def measure(base,voltage,profile):
    cfg = replace(base,bias_V=voltage)
    policy = c.resolve_oracle_precision_policy("cpu-ci")
    r = c._assemble_matched_column_realization(replace(cfg,bias_V=profile),policy)
    radius = 32*c.KB_EV_PER_K*base.temperature_K + abs(voltage)/2.
    energies=base.fermi_energy_eV+np.linspace(-radius,radius,2049)
    result=vs.nested_voltage_current(cfg,r,energies,strides=(2,1),max_table_bytes=2**31)
    def compact(x):
        s=x.solution
        return dict(current_A=x.current_A,J=x.current_density_A_cm2,unitarity=x.unitarity,
                    reciprocity=x.reciprocity,converged=s.converged,residual=s.relative_residual,
                    terminal_mismatch_eV=s.terminal_mismatch_eV,max_probe_mu=max(s.potentials_eV),
                    min_probe_mu=min(s.potentials_eV))
    return dict(window=voltage,profile=profile,
                max_abs_potential=float(np.max(abs(r["phi_dots_hamiltonian_V"]))),
                grids=[compact(x) for x in result])

def regression(v,i):
    g = float(np.dot(v,i)/np.dot(v,v))
    r = float(1.-np.sum((i-g*v)**2)/np.sum((i-i.mean())**2))
    return dict(slope_S=g, r2=r, passed=r>=.9995,
                ratio_high_to_low_secant=float((i[-1]/v[-1])/(i[0]/v[0])))

def run(folder,dst,idx):
    source=folder/f"r{idx:02d}.json"
    original=json.loads(source.read_text(encoding="utf8"))
    cfg=ColumnDisorderConfig(**original["config_300K"])
    inputs={Path(p).name:sha256_file(p) for p in [source,__file__,vs.__file__,c.__file__]}
    points=[]
    for label in ("zero","applied"):
        for s in (1.,-1.):
            grid=s*np.array([.01,.05,.1,.15,.2])
            name=f"r{idx:02d}_{label}_{'positive' if s>0 else 'negative'}"
            path=dst/(name+".json")
            if path.is_file():
                row=json.loads(path.read_text(encoding="utf8"))
                if row["inputs"]!=inputs:
                    raise ValueError("Incompatible diagnostic")
            else:
                values=[measure(cfg,v,v if label=="applied" else 0.) for v in grid]
                y=np.array([[z["current_A"] for z in x["grids"]] for x in values])
                fits=[regression(grid,t) for t in y.T]
                checks=all(q["converged"] and max(q["unitarity"],q["reciprocity"],q["residual"],
                    q["terminal_mismatch_eV"])<1.e-10 for x in values for q in x["grids"])
                row=dict(index=idx,name=name,inputs=inputs,config=cfg.to_dict(),profile=label,points=values,
                         fits=fits,max_mesh_drift=float(np.max(abs(y[:,0]/y[:,1]-1.))),checks=checks)
                atomic_write_json(path,row)
            print(name,row["checks"],row["fits"][-1]["r2"],row["max_mesh_drift"],flush=True)
            points.append(row)
    return points

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--rounds",type=int,nargs="+",default=[13,17,19,1])
    args=p.parse_args()
    with threadpool_limits(limits=1):
        for idx in args.rounds:
            run(args.source,args.output,idx)
