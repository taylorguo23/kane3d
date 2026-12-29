"""Run with the installed wheel. All energies are in eV."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from scipy.special import expit
from kane3d.discovery.oracle import (common_filter, compute_contact_bounds,
    energy_response_derivative, terminal_blocks)
from kane3d.discovery.oracle.voltage import solve_voltage_probes

DATA = Path(__file__).with_name("eight_dot.npz")
PIN = "f44e09cd7c4cbd31151c797386f6761fa1ff48ded610d0f879f9c161ce22fe2f"


def transmission(q, e):
    """Direct dense retarded Green function, independent of block recursion."""
    h, gamma, center, width = (q[k] for k in ("hamiltonian","gamma","center","width"))
    if h.shape != (64,64) or np.max(abs(h-h.conj().T)) > 1e-12:
        raise ValueError("Invalid Hamiltonian")
    t = np.empty((len(e), 14, 14))
    i = np.arange(len(h))
    for j, energy in enumerate(e):
        a = gamma * np.exp(-.5*np.minimum(140., ((energy-center)/width)**2))
        inv = -h.copy()
        inv[i,i] += energy + .5j*a.sum(axis=0)
        green = np.linalg.inv(inv)
        t[j] = a @ (green.real**2 + green.imag**2) @ a.T
    return terminal_blocks(t)


def evaluate(path=DATA, full=False):
    if sha256(path.read_bytes()).hexdigest() != PIN:
        raise ValueError("Eight-dot input checksum mismatch")
    result = {"field_mV":42.210, "denominator":"fixed-field voltage-probe conductance G"}
    with np.load(path, allow_pickle=False) as q:
        mu, kt = float(q["mu"]), float(q["kt"])
        for key in (("standard", "fine", "split2", "split3") if full else ("fine","split3")):
            e, w = q[key+"_energy"], q[key+"_weight"]
            t = transmission(q,e)
            if key.startswith("split"):
                mask = expit(((e-mu)*1000 - 80.) / 1.)
                result[key] = common_filter(e,w,mu,kt,t,mask)
                continue
            r, detail = compute_contact_bounds(e,w,mu,kt,t)
            if not r["valid"]:
                raise ArithmeticError("Bound failed closure checks")
            g = r["G"]
            result[key] = dict(G=g, thermal=r["thermal"]/g, optimal=r["optimal"]/g,
                gap=(g-r["elastic"])/g, flux=r["flux"], closure=r["closure"])
            if key != "fine":
                continue
            # The biased differential response is a separate observable.
            # Perturb the left reservoir only. The scattering table stays fixed.
            left, right = mu+.021105, mu-.021105
            def solve(l, initial):
                v = solve_voltage_probes(energies=e,weights=w,mu_left=l,mu_right=right,
                                         kt=kt,initial=initial,**t)
                if not v.converged:
                    raise ArithmeticError("Probe potentials did not converge")
                return v
            base = solve(left, right + (left-right)*detail["potential"])
            d, _ = energy_response_derivative(e,w,t,base.potentials_eV,left,right,kt)
            if not d["valid"]:
                raise ArithmeticError("Invalid response derivative")
            eps = 1e-6
            centered = (solve(left+eps,base.potentials_eV).current_eV -
                        solve(left-eps,base.potentials_eV).current_eV) / (2*eps)
            result["biased"] = dict(shift_meV=d["mean_kT"]*1000*kt, response=d["response"],
                                    centered=centered, closure=base.residual_eV)
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(full=True), indent=2))
