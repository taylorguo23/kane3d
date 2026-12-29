"""Time a gated superlattice and archive all densities before comparing runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from kane3d import __version__
from kane3d.electrostatics import poisson_3d as p
from kane3d.discovery.runner.portable import sha256_file, atomic_write_json


def trial(folder, workers=None, repeat=1):
    folder.mkdir(exist_ok=False, parents=True)
    grid = (22,22,21)
    pars = dict(valence_eV=-.20, conduction_eV=.20, t_val_eV=.020,
                t_cond_eV=-.030, t_inter_eV=.008, disorder_eV=.010,
                bc="dirichlet_z", seed=42)
    settings = dict(spacing_nm=5.5, kappa=12., temperature_K=300., doping_cm3=2.e17,
                    bc="dirichlet_z", phi_z_bc_V=(-.25,.35), dot_radius_nm=2.5,
                    tol_V=1.e-6, max_iter=20)
    if workers is not None:
        settings.update(probe_workers=workers)
    H = p.build_cqd_superlattice_hamiltonian(grid, **pars)
    records = []
    with threadpool_limits(limits=1):
        for i in range(repeat):
            t = time.perf_counter()
            result = p.solve_self_consistent_poisson_schrodinger(H,grid,**settings)
            elapsed = time.perf_counter()-t
            n,h = result.n_electron_cm3,result.p_hole_cm3
            rho = (h-n+settings["doping_cm3"])*p.NM3_PER_CM3
            phi = p.solve_poisson_3d_fft(rho,spacing_nm=5.5,kappa=12.,bc="dirichlet_z",
                                         phi_z_bc_V=settings["phi_z_bc_V"])
            residual = float(np.max(np.abs(phi-result.phi_V)))
            passed = bool(result.converged and result.n_iterations<20 and
                result.residual_history[-1]<1.e-6 and abs(result.net_charge_e)<1.e-8
                and residual<1.e-6 and n[:,:,-1].mean()>n[:,:,0].mean()
                and h[:,:,0].mean()>h[:,:,-1].mean())
            values = dict(phi=result.phi_V, electrons=n, holes=h, ef=result.ef_eV,
                          residuals=result.residual_history, charge=result.net_charge_e,
                          poisson=phi)
            fn=folder/f"trial_{i}.npz"
            np.savez_compressed(fn,**values)
            rec = dict(repeat=i, sha256=sha256_file(fn), wall_s=elapsed,
                  measured_s=result.elapsed_s, under_10=result.elapsed_s<10., physics=passed,
                  final_error_V=residual, charge_e=result.net_charge_e, iterations=result.n_iterations,
                  convergence=result.residual_history, diagnostics=result.diagnostics)
            print(i, result.elapsed_s, elapsed, passed, result.n_iterations, result.net_charge_e,
                  rec["diagnostics"].get("probe_workers",1),flush=True)
            records.append(rec)
    atomic_write_json(folder/"runs.json",dict(version=__version__, module=sha256_file(p.__file__),
        script=sha256_file(Path(__file__)), python=sys.version.split()[0], platform=platform.system(),
        numpy=np.__version__,scipy=scipy.__version__, grid=grid, model=pars,settings=settings,
        records=records, all_physical=all(x["physics"] for x in records)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--workers",type=int,choices=[1,2])
    parser.add_argument("--repeat",type=int,default=1)
    trial(**vars(parser.parse_args()))
