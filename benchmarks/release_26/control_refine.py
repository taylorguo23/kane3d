"""Independent quadratures for the PbS control on the exact signed biases.

Reintegrate each terminal kernel on both meshes. Solve all voltage probes
again for every seed, construction and bias. Keep the original response as
a replay benchmark even if this diagnostic changes a classification.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from adaptive_voltage import KEYS, segment, c, voltage, ColumnDisorderConfig
from control_iv import SEEDS, VOLT, installed_wheel, atomic_write_json, sha256_file

# Each thermal panel is shorter than 1.05 kT for all ten voltages.
MESH = dict(first=(91,1,12,1.e-8,40.), second=(109,2,16,1.e-10,44.))


def evaluate(cfg, mesh, ncol):
    panels,count,order,tol,tails = MESH[mesh]
    r = c._assemble_matched_column_realization(cfg,c.resolve_oracle_precision_policy("cpu-ci"))
    ef = cfg.fermi_energy_eV
    kt = cfg.temperature_K*c.KB_EV_PER_K
    bias = cfg.bias_V
    radius = .5*abs(bias)+tails*kt
    if 2*radius/(panels*kt)>1.05:
        raise ValueError("Too few integration panels")
    steps = np.linspace(ef-radius,ef+radius,panels+1)
    table = {}
    energies = np.empty((panels,order+1))
    info = []
    for i,(lo,hi) in enumerate(zip(steps,steps[1:])):
        f = segment(r,cfg,lo,hi,count,order,tol/panels,40000)
        if i==0:
            ids = f["ids"]
            for key in KEYS:
                table[key] = np.empty((energies.size,)+f[key].shape[1:])
        np.testing.assert_array_equal(f["ids"],ids)
        energies[i] = f["energies"]
        for key in KEYS:
            table[key][i*(order+1):(i+1)*(order+1)] = f[key]
        info.append(dict(nodes=int(f["calls"]),kept=len(f["spectral"]),depth=int(f["depth"]),
                         indicator_eV=float(f["indicator"]),unitarity=float(f["unit"])))
    sol = voltage.solve_voltage_probes(
        energies=energies.ravel(),weights=np.ones(energies.size),
        mu_left=ef+.5*bias,mu_right=ef-.5*bias,kt=kt,
        initial=ef+r["phi_dots_hamiltonian_V"][ids],**table)
    actual = 100.0/(r["n_perp"]*(r["micro"]["pitch_nm"]*.001)**2)
    if abs(actual-ncol)>1.e-7 or ncol!=1.e6:
        raise ValueError("Inconsistent 10-micron array convention")
    amps = sol.current_eV*r["channel_spin_weight"]*c.G0_CONDUCTANCE_SI*ncol
    err = sum(p["indicator_eV"] for p in info)
    peak = max(p["unitarity"] for p in info)
    tests = dict(unitary=peak<1.e-10, converged=sol.converged, residual=sol.relative_residual<1.e-10,
                 balance=sol.terminal_mismatch_eV<1.e-10, sign=amps*bias>0, indicator=err<=tol)
    result = asdict(sol)
    result.update(potentials_eV=sol.potentials_eV.tolist())
    return dict(current_A=amps,solution=result,max_unitarity=peak,panels=info,
                energies=sum(p["nodes"] for p in info),indicator_eV=err,
                checks=tests,passed=all(tests.values()))


def one(inputs,out,seed,bias,mesh,contract):
    src = inputs/f"seed{seed}.json"
    orig = json.loads(src.read_text())
    if (orig["seed"]!=seed or orig["contract"]["wheel"]!=contract["wheel"] or
            orig["contract"]["script"]!=contract["code"]["control_iv.py"] or
            orig["biases_V"]!=list(VOLT) or
            orig["config_300K"]["seed"]!=seed or
            any(x["current_probe_model"]!="integrated_voltage_probes" or
                x["voltage_probe_fallback"] is not None for x in orig["bias_checks"])):
        raise ValueError("Unmatched configuration or probe model")
    name = f"s{seed}_mv{int(round(bias*1000)):+04d}_{mesh}"
    ref = sha256_file(src)
    path = out/(name+".json")
    if path.exists():
        row = json.loads(path.read_text())
        if (row["contract"]!=contract or row["input"]!=ref or row["mesh"]!=mesh
                or row["seed"]!=seed or row["bias_V"]!=bias):
            raise ValueError("Incompatible resume")
    else:
        t = time.perf_counter()
        cfg = ColumnDisorderConfig(**{**orig["config_300K"],"bias_V":bias})
        with threadpool_limits(limits=1):
            payload = evaluate(cfg,mesh,orig["n_parallel_2x2_columns"])
        row = dict(input=ref,contract=contract,seed=seed,bias_V=bias,mesh=mesh,**payload,
                   original_A=orig["i_quantum_mesa_A"][VOLT.index(bias)],seconds=time.perf_counter()-t)
        row = json.loads(json.dumps(row,allow_nan=False,default=lambda v:v.tolist()))
        atomic_write_json(path,row)
    return name,row


def main(wheel,digest,inputs,out,seeds,polarity,meshes,workers):
    w = installed_wheel(wheel,digest)
    w.pop("package_path")
    scripts = ("control_iv.py","control_refine.py","adaptive_voltage.py","resolve_voltage.py")
    contract = dict(wheel=w,code={s:sha256_file(Path(__file__).with_name(s)) for s in scripts},
                    settings={k:list(v) for k,v in MESH.items()},numpy=np.__version__,scipy=scipy.__version__)
    out.mkdir(parents=True,exist_ok=True)
    if not seeds or len(set(seeds))!=len(seeds) or len(set(meshes))!=len(meshes):
        raise ValueError("Unique seeds and meshes required")
    ok = True
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(one,inputs,out,s,v,m,contract)
                 for m in meshes for s in seeds for v in VOLT
                 if polarity=="both" or (v>0)==(polarity=="positive")]
        for task in as_completed(tasks):
            name,row = task.result()
            print(name,row["energies"],row["current_A"],row["current_A"]/row["original_A"]-1,
                  row["passed"],round(row["seconds"],2),flush=True)
            ok &= row["passed"]
    if not ok:
        raise SystemExit(2)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel",type=Path)
    p.add_argument("digest")
    p.add_argument("inputs",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--meshes",choices=MESH,nargs="+",default=list(MESH))
    p.add_argument("--polarity",choices=("positive","negative","both"),default="both")
    p.add_argument("--workers",type=int,default=1)
    main(**vars(p.parse_args()))
