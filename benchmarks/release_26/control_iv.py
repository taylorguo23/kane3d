"""Recheck the original positive-voltage PbS control and diagnose polarity.

The 19 archived seeds are replays. Seeds 0 and 101 are examples. A signed
sweep is an additional diagnostic. Never substitute its R² for the original
five-point test: centering is different. The solver uses identical parallel
columns and an imposed chemical potential. SI currents are model values.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from kane3d.discovery.oracle import evaluate_zone_a0_bulk_pbs_control
from kane3d.discovery.runner.checkpoint import atomic_write_json, sha256_file
from kane3d.discovery.runner.portable import installed_wheel

POS = (.01, .05, .10, .15, .20)
VOLT = POS + tuple(-v for v in POS)
CUTOFF = .9995
SEEDS = (0, 101) + tuple(20261300 + 97*i for i in range(1, 20))


def origin_fit(volts, amps):
    """Recompute with scalar compensated sums and no adjustable offset."""
    v = list(map(float, volts))
    y = list(map(float, amps))
    if (len(v) != len(y) or len(set(v)) < 2 or
            not all(map(math.isfinite, v + y))):
        raise ValueError("Finite paired samples at distinct voltages required")
    g = math.fsum(a*b for a, b in zip(v, y))/math.fsum(a*a for a in v)
    mu = math.fsum(y)/len(y)
    sst = math.fsum((b-mu)**2 for b in y)
    if not sst > 0:
        raise ValueError("Undefined centered R²")
    residual = [b-g*a for a, b in zip(v, y)]
    rss = math.fsum(u*u for u in residual)
    return dict(g_S=g, r2=1-rss/sst, residual_A=residual, rss_A2=rss, sst_A2=sst)


def summarize(v, y):
    n = len(POS)
    if tuple(v) != VOLT or len(y) != len(v) or any(a*b <= 0 for a,b in zip(v,y)):
        raise ValueError("Check order and sign of the current trace")
    pos, neg = y[:n], y[n:]
    odd = [(a-b)/2 for a,b in zip(pos,neg)]
    even = [(a+b)/2 for a,b in zip(pos,neg)]
    branches = dict(positive=origin_fit(POS,pos), negative=origin_fit(VOLT[n:],neg),
                    signed=origin_fit(v,y), odd_component=origin_fit(POS,odd))
    return dict(fits=branches, even_A=even, odd_A=odd,
                secant_S=[b/a for a,b in zip(v,y)],
                largest_even_to_odd=max(abs(a/b) for a,b in zip(even,odd)),
                pos_high_to_low_secant=pos[-1]*POS[0]/(pos[0]*POS[-1]),
                pos_pass=branches["positive"]["r2"] >= CUTOFF)


def run(seed, out, contract):
    with threadpool_limits(limits=1):
        dest = out/f"seed{seed}.json"
        if dest.exists():
            r = json.loads(dest.read_text())
            if r["contract"] != contract or r["seed"] != seed:
                raise RuntimeError(f"Resume mismatch at {dest}")
            return r
        t0 = time.monotonic()
        r = evaluate_zone_a0_bulk_pbs_control(seed=seed, biases_V=VOLT, tier="cpu-ci")
        for key in ("result_150K","result_300K"):
            r.pop(key)
        r["contract"] = contract
        r["refits"] = {}
        for k in ("quantum", "classical"):
            s = summarize(r["biases_V"],r[f"i_{k}_mesa_A"])
            signed = s["fits"]["signed"]
            if not (math.isclose(signed["g_S"],r[f"g_{k}_mesa_S"],rel_tol=1e-13)
                    and abs(signed["r2"]-r[f"ohmic_r2_{k}"]) < 1e-13):
                raise ArithmeticError(f"Inconsistent signed fit for {k}")
            r["refits"][k] = s
        r["positive_gate"] = all(b["pos_pass"] for b in r["refits"].values())
        r["seconds"] = time.monotonic()-t0
        atomic_write_json(dest, json.loads(json.dumps(r,allow_nan=False)))
        return r


def main(wheel, digest, out, seeds, workers):
    station = installed_wheel(wheel,digest)
    station.pop("package_path")
    contract = dict(wheel=station, script=sha256_file(Path(__file__)),
                    system=platform.system(), python=platform.python_version(),
                    scipy=scipy.__version__, numpy=np.__version__, cutoff=CUTOFF,
                    original_test="positive_only", voltages=list(VOLT))
    if not seeds or len(seeds)!=len(set(seeds)) or workers < 1:
        raise ValueError("Require unique seeds and at least one process")
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(run,s,out,contract):s for s in seeds}
        for task in as_completed(pending):
            r = task.result()
            print(r["seed"], r["positive_gate"],
                  [b["fits"]["positive"]["r2"] for b in r["refits"].values()],
                  round(r["seconds"],2),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel", type=Path)
    p.add_argument("digest")
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+",type=int, default=SEEDS)
    p.add_argument("--workers", type=int, default=1)
    main(**vars(p.parse_args()))
