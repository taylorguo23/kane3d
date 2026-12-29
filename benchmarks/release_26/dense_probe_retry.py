"""Retain the dense inverse and retry ill-conditioned probe probabilities.

The unmodified solver and all original failures are required inputs. An array
namespace adapter observes only the final, real, two-RHS Dirichlet problem.
The full complex matrix inverse and Caroli traces stay on the original device.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import dense_scattering as D
from dense_scattering import (DenseCheck, ColumnDisorderConfig, ValleyControls, c,
    installed_wheel, sha256_file, device, read, atomic_write_json, array_digest)


def positive(a, rhs):
    """Perform stochastic elimination without subtracting nearly equal rates."""
    size = len(a)
    if not (a.shape == (size,size) and rhs.shape == (size,2)
            and np.all(np.diag(a)==1.) and np.isfinite(a).all() and np.isfinite(rhs).all()):
        raise ValueError("Invalid Dirichlet problem")
    weights = np.column_stack((-a, rhs)).astype(np.longdouble)
    np.fill_diagonal(weights[:, :size], 0.)
    if np.any(weights < 0.) or np.max(abs(weights.sum(axis=1)-1.)) > 1.e-12:
        raise ArithmeticError("Not a normalized grounded probe table")
    for i in range(size):
        links = weights[i,i+1:]
        total = links.sum()
        if not total > 0.:
            raise ArithmeticError("Ungrounded component")
        links /= total
        below = weights[i+1:,i+1:]
        below += weights[i+1:,i,None]*links[None]
        np.fill_diagonal(below[:, :size-i-1], 0.)
    out = np.zeros((size+2, 2), dtype=weights.dtype)
    out[size:] = np.eye(2)
    for i in range(size-1,-1,-1):
        out[i] = weights[i,i+1:] @ out[i+1:]
    return np.asarray(out[:size],float)


class DirichletAudit:
    def __init__(self, xp, energies):
        self.base = xp
        self.energies = energies
        self.offset = 0
        self.events = []
        self.worst = np.zeros(3)
        self.final = np.zeros(3)

    def __getattr__(self, key):
        return getattr(self.base.linalg,key)

    def metrics(self, a, z, b):
        x = self.base
        residual = x.max(x.abs(a@z-b),axis=(1,2))
        violation = x.maximum(x.maximum(x.max(z,axis=(1,2))-1.,-x.min(z,axis=(1,2))),0.)
        complement = x.max(x.abs(z.sum(axis=2)-1.),axis=1)
        return x.stack((residual,violation,complement),axis=1)

    def solve(self,a,b):
        xp = self.base
        transfer = xp.asnumpy if xp is not np else np.asarray
        z = xp.linalg.solve(a,b)
        before = transfer(self.metrics(a,z,b))
        if not np.isfinite(before).all():
            raise ArithmeticError("Nonfinite initial solve")
        self.worst = np.maximum(self.worst, before.max(axis=0))
        for i in np.flatnonzero(before.max(axis=1)>=1.e-10):
            row = positive(transfer(a[i]),transfer(b[i]))
            z[i] = xp.asarray(row)
            event = dict(index=int(i+self.offset), energy=float(self.energies[i+self.offset]),
                         before=before[i].tolist(), method="positive floating-terminal elimination")
            self.events.append(event)
        after = transfer(self.metrics(a,z,b))
        self.offset += len(a)
        self.final = np.maximum(self.final,after.max(axis=0))
        if not np.isfinite(after).all() or np.max(after) >= 1.e-10:
            raise ArithmeticError("Probe retry failed closure checks")
        return z


class ObservedBackend:
    def __init__(self, xp, grid):
        self.base = xp
        self.linalg = DirichletAudit(xp, grid)

    def __getattr__(self, key):
        return getattr(self.base,key)


def trial(wheel, digest, packet, prior, dest, key):
    info = installed_wheel(wheel,digest)
    info.pop("package_path",None)
    old = read(prior/(key+".json"))
    contract = old["contract"]
    meta = read(packet/"packet.json")
    case, = [j for j in meta["cases"] if j["id"] == key]
    if (sha256_file(packet/"packet.json") != contract["packet_sha256"] or
            sha256_file(packet/"input.npz") != meta["arrays_sha256"] or
            sha256_file(Path(D.__file__)) != contract["source_sha256"] or
            digest != contract["wheel"]["sha256"] or
            sha256_file(prior/(key+".npz")) != old["sha256"]):
        raise ValueError("Original inputs changed")
    cfg = ColumnDisorderConfig(**case["config"])
    with np.load(packet/"input.npz",allow_pickle=False) as f:
        z = f[key+"_z"]
        e,w,t,d = f[key+"_grid"].T
    if array_digest(z) != case["disorder_sha256"]:
        raise ValueError("Disorder changed")
    with np.load(prior/(key+".npz"),allow_pickle=False) as f:
        previous = np.column_stack((f["transmission"], f["direct"]))
        if not np.array_equal(e,f["energies"]):
            raise ValueError("Energy grid changed")
    rr = c._assemble_matched_column_realization(
        cfg,c.resolve_oracle_precision_policy("cpu-ci"),z_disorder_vector=z,
        valley_controls=ValleyControls(**case["controls"]))
    if (packet/"operators.json").exists():
        from dense_fixture import use_fixture
        rr, _ = use_fixture(packet,case,rr)
    if array_digest(np.array(rr["h_slices"]),np.array(rr["v_forward"])) != old["hamiltonian_sha256"]:
        raise ValueError("Different Hamiltonian")
    cp,hw = device(contract["tier"])
    if hw["name"] != contract["hardware"]["name"]:
        raise ValueError("Different device")
    st = DenseCheck(cfg,rr,cp)
    st.xp = ObservedBackend(st.xp,e)
    audit = st.xp.linalg
    values,defects = st.evaluate(e,contract["batch"])
    reference = np.column_stack([t,d])
    delta = abs(values-reference)
    prior_delta = abs(values-previous)
    ww = w/(4.*st.kt*np.cosh((e-cfg.fermi_energy_eV)/(2*st.kt))**2)
    g, g0 = float(ww@values[:,0]), float(ww@t)
    passed = bool(audit.offset == len(e) and np.all(delta <= 1.e-11+1.e-7*reference)
                  and all(0.<=v<1.e-10 for v in defects.values()) and values.min()>=0.
                  and (not case["full_integral"] or abs(g-g0) <= 1.e-22+1.e-7*g0))
    dest.mkdir(exist_ok=True,parents=True)
    out = dest/(key+".npz")
    with out.open("xb") as f:
        np.savez_compressed(f, energies=e, transmission=values[:,0], direct=values[:,1])
    summary = dict(id=key, script=sha256_file(__file__), contract=contract,
                   prior_raw=old["sha256"], prior_record=sha256_file(prior/(key+".json")),
                   original_passed=old["passed"], original_defects=old["defects"],
                   events=audit.events, quantities=["normalized_residual","occupation","complement"],
                   host_mantissa_bits=np.finfo(np.longdouble).nmant+1, before=audit.worst.tolist(),
                   after=audit.final.tolist(), raw=sha256_file(out), defects=defects, passed=passed,
                   max_change=prior_delta.max(axis=0).tolist(), max_error=delta.max(axis=0).tolist(),
                   G_Q_G0=g if case["full_integral"] else None,
                   ref_G_Q_G0=g0 if case["full_integral"] else None)
    atomic_write_json(dest/(key+".json"),summary)
    print(key,len(e),len(audit.events),summary["before"],summary["after"],
          summary["max_change"],passed,flush=True)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for param in ("wheel","digest","packet","prior","dest","key"):
        p.add_argument(param,type=str if param in ("digest","key") else Path)
    trial(**vars(p.parse_args()))
