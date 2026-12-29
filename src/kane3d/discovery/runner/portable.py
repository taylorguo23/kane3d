"""Reproducible, restartable numerical benchmarks on one installed wheel.

These routines allocate no cloud resources. The caller owns its runtime.
A local CUDA driver or a Colab tier is required for a CUDA dispatch.
No discovery or holdout verdict is inferred from a screening benchmark.
"""
from __future__ import annotations

from dataclasses import replace
from importlib import metadata
import json
from pathlib import Path
import platform
import sys
import threading
import time
from zipfile import ZipFile

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

import kane3d
from ..dynamics import get_canonical_discovery_configs
from ..oracle import batched_tail as b
from ..paired import array_digest
from .checkpoint import atomic_write_json, canonical_json_sha256, sha256_file


def installed_wheel(wheel: Path, sha256: str) -> dict:
    """Check the expected archive and the bytes used by this Python process."""
    wheel = Path(wheel).resolve()
    if sha256_file(wheel) != sha256 or len(sha256) != 64:
        raise ValueError("Wheel digest mismatch")
    dist = metadata.distribution("kane3d")
    pkg = Path(kane3d.__file__).resolve().parent
    if (dist.version != kane3d.__version__ or Path(dist.locate_file("kane3d")).resolve() != pkg
            or [Path(p).resolve() for p in kane3d.__path__] != [pkg]):
        raise RuntimeError("Conflicting installed package or source overlay")
    with ZipFile(wheel) as z:
        names = [k for k in z.namelist() if k.startswith("kane3d/") and not k.endswith("/")]
        dist_info = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
        if (len(dist_info) != 1 or f"\nVersion: {dist.version}\n" not in z.read(dist_info[0]).decode()
                or "kane3d/__init__.py" not in names or len(set(names)) != len(names)):
            raise ValueError("Unexpected package contents")
        for key in names:
            local = (pkg.parent/key).resolve()
            if not local.is_relative_to(pkg) or not local.is_file() or local.read_bytes() != z.read(key):
                raise RuntimeError(f"Installed file differs from wheel at {key}")
    extra = {p.relative_to(pkg.parent).as_posix() for p in pkg.rglob("*.py")} - set(names)
    if extra:
        raise RuntimeError(f"Unexpected Python files in installed package {sorted(extra)}")
    for key, module in tuple(sys.modules.items()):
        if key.startswith("kane3d.") and getattr(module, "__file__", None):
            loc = Path(module.__file__).resolve()
            if not loc.is_relative_to(pkg) or loc.relative_to(pkg.parent).as_posix() not in names:
                raise RuntimeError(f"Source overlay in loaded module {key}")
    return dict(archive=wheel.name, sha256=sha256, version=dist.version, verified_files=len(names),
                package_path=str(pkg), package_path_checked=True)


def device(tier):
    """Require a physical device compatible with the requested benchmark."""
    if tier == "cpu-ci":
        return None, dict(name="CPU", architecture=platform.machine())
    # Keep the established precision tiers. Preserve the actual GPU in
    # the result even where more than one device maps to the same tier.
    requested = {"local-rtx4060-smoke": ("RTX 4060",),
                 "colab-t4": ("T4",), "colab-l4": ("L4","G4","RTX PRO 6000","BLACKWELL"),
                 "colab-a100": ("A100","H100")}
    if tier not in requested:
        raise ValueError("Unknown accelerator benchmark")
    from .tier_router import _auto_bootstrap_venv_cuda_path
    _auto_bootstrap_venv_cuda_path()
    import cupy as cp
    idx = cp.cuda.Device().id
    prop = cp.cuda.runtime.getDeviceProperties(idx)
    name = prop["name"]
    name = name.decode() if isinstance(name,bytes) else str(name)
    if not any(tag in name.upper() for tag in requested[tier]):
        raise RuntimeError(f"Tier {tier} requested on incompatible GPU {name}")
    cp.cuda.Stream.null.synchronize()
    return cp, dict(name=name, sm=[prop["major"],prop["minor"]], memory_bytes=int(prop["totalGlobalMem"]),
                    runtime=cp.cuda.runtime.runtimeGetVersion(), driver=cp.cuda.runtime.driverGetVersion(),
                    cupy=cp.__version__)


class DeviceUsage:
    """Sample whole-device occupancy. Includes other processes on a shared device."""

    def __init__(self, cp, interval=.025):
        self.cp, self.interval = cp, interval
        self.samples = []
        self.stop = threading.Event()

    def _measure(self):
        free, total = self.cp.cuda.runtime.memGetInfo()
        self.samples.append(int(total-free))

    def _sample(self):
        with self.cp.cuda.Device(self.index):
            while not self.stop.wait(self.interval):
                self._measure()

    def __enter__(self):
        if self.cp:
            self.index = self.cp.cuda.Device().id
            self.cp.cuda.Stream.null.synchronize()
            self._measure()
            self.thread = threading.Thread(target=self._sample,daemon=True)
            self.thread.start()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        try:
            if self.cp:
                self.cp.cuda.Stream.null.synchronize()
            self.elapsed = time.perf_counter() - self.start
        finally:
            if self.cp:
                self.stop.set()
                self.thread.join()
                self._measure()

    def summary(self):
        data = dict(synchronized_seconds=self.elapsed)
        if self.cp:
            data.update(device_initial_bytes=self.samples[0], device_sampled_peak_bytes=max(self.samples),
                        samples=len(self.samples), poll_seconds=self.interval,
                        cupy_pool_reserved_at_end_bytes=self.cp.get_default_memory_pool().total_bytes())
        return data


def screen_cases(lz):
    base = get_canonical_discovery_configs(lz=lz, seed=230411)
    return {"A2_even":replace(base["A2"],biplane_step_parity=0),
            "A2_odd":base["A2"], "A0":replace(base["A0"],seed=230412),
            "A1":replace(base["A1"],seed=230413)}


def screen_batch(case, z, tier, cp):
    policy = b.resolve_oracle_precision_policy(tier, requested_grid_dtype="complex64")
    with DeviceUsage(cp) as timing:
        result = b._evaluate_batched_z_vectors(case,z,policy,n_energies=16,g_floor_G0=1.e-10)
    expected = "cupy-nvrtc-c64-f64" if cp else "numpy-vectorized-f64"
    if result["backend"] != expected or result["grid_storage_dtype"] != "complex64":
        raise RuntimeError(f"Expected {expected}, got {result['backend']}")
    gq, gc = result["gq_G0"], result["gc_G0"]
    if (not np.isfinite([gq,gc]).all() or min(gq.min(),gc.min()) < 0.
            or not all(0. <= result[k] < 1.e-10 for k in ("unitarity_residual","hermiticity_residual"))):
        raise FloatingPointError("Nonphysical reduced scattering results")
    return dict(disorder_sha256=array_digest(z), backend=result["backend"], model=result["model"],
                grid_storage_dtype=result["grid_storage_dtype"], energy_grid_points=result["energy_grid_points"],
                flux_error=result["unitarity_residual"], hermiticity=result["hermiticity_residual"],
                G_Q_G0=gq.tolist(), G_C_G0=gc.tolist(), performance=timing.summary())


def run_screen(out, *, tier, wheel_info, n=256, batch=128, lz=10, stop_after=None):
    """Resume the current benchmark after the last completely written batch.

    The normal sequence is generated once per geometry and material, so
    changing the batch size preserves the disorder realizations. Each
    checkpoint carries the inputs and payload checksum. Intentionally
    stopping after a batch exercises restart without fabricating a failure.
    """
    if not (2 <= lz <= 20 and 1 <= n <= 65536 and 1 <= batch <= 4096):
        raise ValueError("Unsupported benchmark dimensions")
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive")
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    cases = screen_cases(lz)
    cp, gpu = device(tier)
    contract = dict(schema="kane3d.portable-screen.v1", wheel_sha256=wheel_info["sha256"],
                    version=kane3d.__version__,tier=tier,hardware=gpu,
                    numpy=np.__version__,scipy=scipy.__version__,python=platform.python_version(),
                    batch=batch,n=n,lz=lz, cases={k:v.to_dict() for k,v in cases.items()},
                    model="two_channel_cascade_v2", precision="complex64", accumulator="float64",
                    generator="coordinate_sha256_pcg64",n_energies=16)
    digest = canonical_json_sha256(contract)
    cp_file = out/"contract.json"
    if cp_file.exists():
        if canonical_json_sha256(json.loads(cp_file.read_text(encoding="utf8"))) != digest:
            raise ValueError("Cannot resume with a different execution contract")
    elif any(out.iterdir()):
        raise ValueError("Expected an empty directory or a valid contract")
    else:
        atomic_write_json(cp_file,contract)
    if cp is not None:
        small = b._deterministic_seed_batch_z(cases["A2_odd"], 2)
        with threadpool_limits(limits=1):
            warm = screen_batch(cases["A2_odd"],small,tier,cp)
    else:
        warm = None
    fresh, reused, jobs = 0, 0, []
    with threadpool_limits(limits=1):
        for key, case in cases.items():
            vectors = b._deterministic_seed_batch_z(case,n)
            for start in range(0,n,batch):
                path = out/f"{key}_{start:06d}.json"
                sub = vectors[start:start+batch]
                stamp = dict(case=key, start=start, count=len(sub), contract_sha256=digest)
                if path.exists():
                    doc = json.loads(path.read_text(encoding="utf8"))
                    if (doc["id"] != stamp or doc["result"]["disorder_sha256"] != array_digest(sub)
                            or doc["result_sha256"] != canonical_json_sha256(doc["result"])):
                        raise ValueError(f"Incompatible or damaged checkpoint {path.name}")
                    reused += 1
                else:
                    result = screen_batch(case,sub,tier,cp)
                    doc = dict(id=stamp,result=result,result_sha256=canonical_json_sha256(result))
                    atomic_write_json(path,doc)
                    fresh += 1
                jobs.append(dict(name=path.name,sha256=sha256_file(path),**stamp))
                if stop_after and fresh >= stop_after:
                    return dict(complete=False,written=fresh,reused=reused)
            print(f"{key} checked {n} reduced columns on {gpu['name']}",flush=True)
    summary = dict(complete=True, scope="screen_only", prediction_audit="not_evaluated",
                   grid_convergence_checked=False, contract_sha256=digest, wheel=wheel_info,
                   warmup=warm["performance"] if warm else None, batches=jobs,
                   written=fresh,reused=reused)
    atomic_write_json(out/"complete.json",summary)
    return summary


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--tier", choices=["cpu-ci","local-rtx4060-smoke","colab-t4","colab-l4","colab-a100"],required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--n",type=int,default=256)
    parser.add_argument("--batch",type=int,default=128)
    parser.add_argument("--lz",type=int,default=10)
    parser.add_argument("--stop-after",type=int)
    args = vars(parser.parse_args(argv))
    args["wheel_info"] = installed_wheel(args.pop("wheel"),args.pop("sha256"))
    result = run_screen(**args)
    print(json.dumps({k:result[k] for k in ("complete","written","reused")}),flush=True)


if __name__ == "__main__":
    main()
