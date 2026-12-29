"""Direct equilibrium detailed balance using the full fixed-profile column."""
from dataclasses import replace
import argparse
import json

import numpy as np
from fixture import load
from scipy.special import expit
from threadpoolctl import threadpool_limits
from kane3d.discovery import phonon as p


def check(cuda=False):
    accelerator = None
    if cuda:
        from phonon_cuda import iterate
        accelerator = iterate
    c = replace(load(), bias_V=0.)
    g, m, half = .001, 32, 10
    energy = c.mu_eV + (np.arange(-half*m, half*m)+.5)*c.lo_eV/m
    f = expit((c.mu[:, None]-energy)/c.kT_eV)
    histories, spectra, err = [], [], []
    for idx, h, leads in c.sectors():
        ret, x, history = p._solve_sector(h, leads, idx.shape[1], energy, f, m,
                                           p._bose(c), g, .5, 1200, 1.e-10, None, accelerator)
        histories.append(history)
        spectra.append((leads, x))
        a = 1j*(ret-p._adj(ret))
        n = np.einsum("ae,adeij->deij", f, x)
        holes = np.einsum("ae,adeij->deij", 1-f, x)
        bose = p._bose(c)
        emitted = (bose+1)*np.einsum("deij,deji->de", n[:, m:], holes[:, :-m]).real
        absorbed = bose*np.einsum("deij,deji->de", holes[:, m:], n[:, :-m]).real
        scale = np.max(np.abs(a))
        err.append([*p._checks(ret, x),
                    np.max(abs(n-f[0, :, None, None]*a))/scale,
                    np.max(abs(holes-(1-f[0, :, None, None])*a))/scale,
                    np.max(abs(emitted-absorbed))/np.max(abs(emitted))])
    row = p._summary(c, g, energy, np.full_like(energy, c.lo_eV/m), f, m, spectra)
    s, ca, n, h, b = np.max(err, axis=0)
    row.update(m=m, half_window_LO=half, g_meV=1., phase=.5, bias_V=0., cuda=cuda,
               spectral_rel=s, causality_rel=ca, kms_in_rel=n, kms_out_rel=h,
               detailed_balance_rel=b, histories=histories,
               residual=max(t[-1] for t in histories))
    row["converged"] = bool(max(s, ca, n, h, b, row["residual"]) < 1.e-9 and
                            max(abs(row[k]) for k in ("I_L_A", "I_R_A")) <= 1.e-25 and
                            max(abs(row[k]) for k in ("J_L_W", "J_R_W", "P_LO_W")) <= 1.e-27)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    options = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(check(options.cuda), allow_nan=False, indent=2))

