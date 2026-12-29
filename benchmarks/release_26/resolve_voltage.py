"""High-resolution integrated currents with memory bounded independently of grid length.

A diagnostic for narrow resonances. Only the smooth reservoir Fermi factors
are interpolated. Transmission probabilities are evaluated at every point on
the uniform grid. Refitting all chemical potentials on every stride avoids
holding the less resolved probe solution fixed during convergence checks.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import time

for _key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from kane3d.discovery.oracle import comparator as c, voltage
from kane3d.discovery.schemas import ColumnDisorderConfig


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)


def partial(r, cfg, energies, start, stop, size, count, order, strides, chunk):
    # Interpolate the Fermi differences within each panel at Lobatto nodes.
    u = -np.cos(np.pi * np.arange(order + 1) / order)
    interp = BarycentricInterpolator(u, np.eye(len(u)), wi=(-1.)**np.arange(len(u)) *
                                      np.r_[.5,np.ones(len(u)-2),.5])
    keys = ["direct","to_left","from_left","to_right","from_right","between"]
    result, ids = {}, None
    peak = 0.
    spec = []
    for i in range(start, stop, chunk):
        idx = np.arange(i, min(stop, i + chunk))
        sub = c._solve_oracle_q_cbr_transport(cfg, r, energies[idx], terminal_table_only=True)
        if ids is None:
            ids = sub["dot_index"]
            for k in keys:
                result[k] = np.zeros((len(strides), len(u)) + sub[k].shape[1:])
        assert sub["dot_index"] == ids
        peak = max(peak, sub["unitarity"])
        spec.extend(zip(sub["direct"], sub["from_left"].sum(axis=1),
                        sub["to_right"].sum(axis=1), sub["between"].sum(axis=(1,2))))
        # Each sample belongs to a single panel. Lobatto endpoint
        # interpolation at shared panel boundaries is exact.
        basis = interp((idx-start)*2./count - 1.)
        w = (idx[None,:] % strides[:,None] == 0) * (strides[:,None] * (energies[-1]-energies[0])/size)
        w[:, (idx == 0) | (idx == size)] *= .5
        A = (w[:,:,None] * basis[None,:,:]).transpose(0,2,1).reshape(-1,len(idx))
        for k in keys:
            result[k] += (A @ sub[k].reshape(len(idx),-1)).reshape(result[k].shape)
    x = energies[start] + .5 * (1. + u) * (energies[start+count] - energies[start])
    return dict(**result, energies=x, ids=np.array(ids), unitarity=np.array(peak), spectrum=np.array(spec))


def compute(case, out, scratch, size=65536, panels=128, order=12, policy="cpu-ci", chunk=48):
    if size % panels or size < 16 or size & (size - 1):
        raise ValueError("Use a power-of-two grid divisible by panels")
    out.mkdir(parents=True, exist_ok=True)
    args = dict(case=case, size=size, panels=panels, order=order, policy=policy,
                hashes={Path(f).name:sha(f) for f in (__file__, c.__file__, voltage.__file__)})
    run = hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()
    folder = scratch / run
    folder.mkdir(parents=True,exist_ok=True)
    cfg = ColumnDisorderConfig(**case["config"])
    r = c._assemble_matched_column_realization(cfg,c.resolve_oracle_precision_policy(policy))
    ef, bias, kt = cfg.fermi_energy_eV, cfg.bias_V, c.KB_EV_PER_K * cfg.temperature_K
    radius = abs(bias)/2 + 40*kt
    if 2*radius / panels / kt > 1.05 or order < 10:
        raise ValueError("Use narrower panels and order >= 10")
    energies = np.linspace(ef-radius,ef+radius,size+1)
    strides = 2**np.arange(int(np.log2(size))-12,-1,-1)
    count = size//panels
    prefix = f"{case['key']}_{policy}_{size}_{order}"
    start_time = time.perf_counter()
    def path(p):
        return folder / f"{p:04d}.npz"
    spec = []
    unit = 0.
    for p in range(panels):
        begin = p * count
        end = begin+count+int(p == panels-1)
        file = path(p)
        if not file.exists():
            d = partial(r,cfg,energies,begin,end,size,count,order,strides,chunk)
            tmp = file.with_suffix(".temp.npz")
            np.savez(tmp,**d)
            os.replace(tmp,file)
        with np.load(file) as f:
            if p == 0:
                ids = f["ids"]
            np.testing.assert_array_equal(f["ids"], ids)
            unit = max(unit,float(f["unitarity"]))
            spec.append(f["spectrum"])
        if (p+1)%8==0:
            print("panels",p+1,panels,"seconds",round(time.perf_counter()-start_time,1),flush=True)
    s_file = out/(prefix + "_energies.npz")
    np.savez_compressed(s_file, energies=energies, components=np.concatenate(spec),
                        names=np.array(["direct","left_to_probes","probes_to_right","between"]))
    rows = []
    for b, stride in enumerate(strides):
        grid = np.empty((panels, order+1))
        table = {}
        for p in range(panels):
            with np.load(path(p)) as f:
                grid[p] = f["energies"]
                for key in ("direct","to_left","from_left","to_right","from_right","between"):
                    v = f[key][b]
                    if p == 0:
                        table[key] = np.empty((panels*(order+1),) + v.shape[1:])
                    table[key][p*(order+1):(p+1)*(order+1)] = v
        sol = voltage.solve_voltage_probes(
            energies=grid.ravel(), weights=np.ones(grid.size), mu_left=ef+.5*bias, mu_right=ef-.5*bias,
            kt=kt, initial=ef+r["phi_dots_hamiltonian_V"][ids], **table)
        g0 = sol.current_eV * r["channel_spin_weight"] / bias
        row = asdict(sol)
        row.update(potentials_eV=sol.potentials_eV.tolist(), n_energies=int(size//stride+1),secant_G0=g0)
        rows.append(row)
        print(row["n_energies"],g0,sol.converged,sol.relative_residual,flush=True)
        del table
    write(out/(prefix+".json"),dict(**args, input_sha256=run,spectrum_sha256=sha(s_file),
            seconds=time.perf_counter()-start_time, unitarity=unit, results=rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", type=Path)
    ap.add_argument("key")
    ap.add_argument("out", type=Path)
    ap.add_argument("scratch", type=Path)
    ap.add_argument("--size", type=int, default=65536)
    ap.add_argument("--panels", type=int, default=128)
    ap.add_argument("--order", type=int, default=12)
    ap.add_argument("--policy", default="cpu-ci")
    opts = vars(ap.parse_args())
    key = opts.pop("key")
    cases = json.loads(opts.pop("cases").read_text(encoding="utf8"))
    case, = [x for x in cases if x["key"] == key]
    compute(case, **opts)
