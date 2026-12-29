"""Run all three n=12 HgTe band-edge regressions with synchronized timings."""
import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from kane3d.discovery.runner.portable import (
    DeviceUsage, atomic_write_json, device, installed_wheel, sha256_file,
)
from kane3d.gpu_tb.block_sparse_stencil import BlockSparseZincblendeStencil
from kane3d.gpu_tb.chebfd_gpu import find_qd_band_edges_stoichiometric
from kane3d.gpu_tb.qd_geometries import build_qdsl_mask, build_single_qd_mask
from kane3d.hamiltonians.atomistic_sk import HALASZ_BALENTS_2012_SP3S_STAR
from kane3d.hamiltonians.materials_library import get_material_card

# Values inherited from the packaged v2.1 regression, used only for comparison.
REFERENCES = {"dot": (-.1272683, .0484801), "shell": (-.1789511, .0852532),
              "array": (-.1481287, .0963371)}


def structure(label):
    hg = get_material_card("HgTe")
    a = float(hg.a0_A[hg.cations[0]])
    if label == "dot":
        mask = build_single_qd_mask(shape="sphere", core_diameter_nm=6., n=12,
                                    a_ref_A=a, lattice="zincblende")
    elif label == "shell":
        mask = build_single_qd_mask(shape="sphere", core_diameter_nm=4.5,
                                    shell_thickness_nm=.65, n=12, a_ref_A=6.4615,
                                    lattice="zincblende")
        hg = HALASZ_BALENTS_2012_SP3S_STAR
    elif label == "array":
        mask = build_qdsl_mask(geometry="sc_necked", n=12, core_diameter_nm=5.4,
                               neck_diameter_nm=0., vacuum_pores=True,
                               a_ref_A=a, lattice="zincblende")
    else:
        raise ValueError(label)
    return mask, BlockSparseZincblendeStencil.from_qd_mask(
        mask, params=hg, k_frac=(0., 0., 0.), passivation_anion_shift_eV=-15.,
        passivation_cation_shift_eV=+15.)


def certificate(result, st, side, backend):
    if result.backend != backend:
        raise RuntimeError("Unexpected solver backend")
    # Repeat on host in double precision outside the timed solve.
    vector = np.asarray(result.eigenvectors, dtype=np.complex128)
    residual = []
    for e, x in zip(result.energies, vector.T):
        residual.append(float(np.linalg.norm(st.matvec_cpu(x.copy()).reshape(-1)-e*x)/np.linalg.norm(x)))
    orth = float(np.linalg.norm(vector.conj().T @ vector - np.eye(vector.shape[1]), ord=np.inf))
    keep = ("converged window_complete window_certified outer_iters matvec_count backend filter_dtype "
            "ritz_dtype polished_in_c128 n_atoms dimension spectral_bounds e_window poly_degree "
            "subspace_dim batch_size streamed_from_host peak_host_ram_gb peak_vram_gb").split()
    return dict(side=side, energies_eV=result.energies.tolist(), solver_residuals_eV=result.residuals.tolist(),
                cpu_residuals_eV=residual, orthogonality=orth,
                **{k: getattr(result, k) for k in keep})


def benchmark(wheel, digest, out, tier, *, repeats=2, labels=None, dtype="c64"):
    if repeats < 1:
        raise ValueError("At least one measured repetition is required")
    out.mkdir(exist_ok=True, parents=True)
    wheel_info = installed_wheel(wheel, digest)
    wheel_info.pop("package_path")
    cp, hardware = device(tier)
    backend = "gpu" if cp else "cpu"
    settings = dict(backend=backend, dtype=dtype, ritz_dtype="c128", subspace_dim=14,
                    max_outer_iters=7, tol=1e-6, kramers_tol=1e-5, kpm_moments=512,
                    kpm_random=4, compute_dipoles=True, compute_ipr=True, seed=1729)
    contract = dict(wheel=wheel_info, source_sha256=sha256_file(Path(__file__)),
                    hardware=hardware, settings=settings, python=sys.version.split()[0],
                    system=platform.system(), numpy=np.__version__, scipy=scipy.__version__,
                    repeats=repeats, warmups=1, tier=tier)
    index = []
    for label in (labels or REFERENCES):
        t0 = time.perf_counter()
        mask, st = structure(label)
        build_seconds = time.perf_counter()-t0
        for i in range(repeats+1):
            dst = out / f"{label}-{i}.json"
            if dst.exists():
                raise FileExistsError(dst)
            gc.collect()
            with DeviceUsage(cp) as perf:
                res = find_qd_band_edges_stoichiometric(st, **settings)
            timing = perf.summary()
            v, c = [res.pop(key+"_result") for key in ("vbm", "cbm")]
            certs = [certificate(v, st, "both" if v is c else "valence", backend)]
            if v is not c:
                certs.append(certificate(c, st, "conduction", backend))
            errors = np.abs(np.array([res["vbm_eV"],res["cbm_eV"]])-REFERENCES[label])
            peak = max(max(x["cpu_residuals_eV"]) for x in certs)
            valid = (all(res[k] for k in ("converged","interband_verified","window_certified"))
                     and res["kramers_eV"] <= 1.e-5 and res["max_residual_eV"] <= 1.e-6
                     and res["vbm_character"]["anion_p"] > .50 and res["vbm_character"]["cation_s"] < .25
                     and res["cbm_character"]["cation_s"] > .25 and errors.max() < 1.e-5
                     and peak <= 1.e-6 and max(x["orthogonality"] for x in certs) < 1.e-7)
            record = dict(contract=contract, label=label, warmup=(i==0), iteration=i, result=res,
                          build_seconds=build_seconds, performance=timing, windows=certs,
                          reference_eV=REFERENCES[label], absolute_error_eV=errors.tolist(),
                          cpu_max_residual_eV=peak, passed=bool(valid))
            obj = json.loads(json.dumps(record, allow_nan=False, default=lambda x:x.tolist()))
            atomic_write_json(dst, obj)
            print(label, i, res["gap_eV"], peak, float(errors.max()), timing, bool(valid), flush=True)
            if not valid:
                raise ArithmeticError("Band-edge verification failed")
            index.append(dict(name=dst.name, sha256=sha256_file(dst)))
            del v, c, certs
        del mask, st
        if cp:
            cp.get_default_memory_pool().free_all_blocks()
    atomic_write_json(out/"done.json", dict(index=index, contract=contract))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel", type=Path)
    p.add_argument("digest")
    p.add_argument("out", type=Path)
    p.add_argument("tier")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--labels", nargs="+", choices=REFERENCES)
    p.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    with threadpool_limits(limits=1):
        benchmark(**vars(p.parse_args()))
