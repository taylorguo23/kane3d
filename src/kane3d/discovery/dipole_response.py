"""One polarisation of a periodic, driven coupled-dipole model.

Solve [(w-id)I - H - irP]p = 1, with P = 11^T/N and H real symmetric.
The drive-normalised extinction, Im(mean(p)), equals the sum of two
nonnegative losses. Local work can have either sign. The interaction is
the scalar zz projection of a model kernel, not a retarded Maxwell solver.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import solve_banded


def kernel(dims: tuple[int, int, int]) -> np.ndarray:
    """Minimum-image zz coupling, with zero self interaction."""
    x, y, z = np.meshgrid(*(np.fft.fftfreq(n)*n for n in dims), indexing="ij")
    r = np.sqrt(x*x + y*y + z*z)
    safe = np.where(r == 0., 1., r)
    return np.where(r == 0., 0., (1 - 3*(z/safe)**2)*np.cos(.045*r)/safe**3)


def _projected(diagonal, links, energies, width):
    """Solve shifted Jacobi systems for one normalised uniform source."""
    k = len(diagonal)
    rhs = np.zeros(k)
    rhs[0] = 1.
    band = np.zeros((3, k), dtype=np.complex128)
    band[0, 1:] = band[2, :-1] = -np.asarray(links[:k-1])
    y = np.empty((len(energies), k), dtype=np.complex128)
    for i, w in enumerate(energies):
        band[1] = (w - 1j*width) - np.asarray(diagonal)
        if k == 1:
            y[i, 0] = 1. / band[1, 0]
        else:
            y[i] = solve_banded((1, 1), band, rhs)
    return y


def solve(detunings, coupling, energies, width, radiative, *, xp=np, max_steps=4096):
    """Share one FFT Lanczos sequence between shifts and verify the full equation.

    Use the last coefficient only to schedule a reconstruction. Recompute
    the rank-one correction from the reconstructed mean and always check
    the actual residual. No assumption of perfect Lanczos orthogonality
    enters the acceptance decision.
    """
    det = xp.asarray(detunings, dtype=xp.float64)
    w = np.asarray(energies, dtype=np.float64)
    if (det.ndim != 3 or not det.size or not bool(xp.isfinite(det).all()) or
            w.ndim != 1 or not w.size or not np.isfinite(w).all() or
            not np.all(np.isfinite([coupling, width, radiative])) or
            width <= 0 or radiative < 0 or max_steps < 1):
        raise ValueError("Expected a finite 3D field, finite energies and passive linewidths")
    n = det.size
    axes = (-3, -2, -1)
    fk = coupling * xp.fft.fftn(xp.asarray(kernel(det.shape)))
    shifts = xp.asarray(w)[:, None, None, None] - 1j * width

    def interact(p):
        return xp.fft.ifftn(fk * xp.fft.fftn(p, axes=axes), axes=axes)

    # The k-dimensional projection acts on 1/sqrt(N). Restore unit
    # amplitude per site when reconstructing all complex solutions at once.
    q = xp.full(det.shape, 1. / math.sqrt(n))
    prev = xp.zeros_like(q)
    beta = 0.
    diagonal, links, vectors = [], [], []
    for k in range(1, max_steps + 1):
        vectors.append(q.ravel())
        hq = det*q - interact(q).real - beta*prev
        a = float(xp.sum(hq*q))
        hq -= a*q
        beta = float(xp.linalg.norm(hq.ravel()))
        diagonal.append(a)
        links.append(beta)
        breakdown = beta < 1.e-15
        if breakdown or k % 64 == 0 or k == max_steps:
            z = _projected(diagonal, links, w, width)
            if breakdown or k == max_steps or beta*np.max(abs(z[:, -1])) < 2.e-12:
                v = xp.stack(vectors)
                # Real GEMM for both real and imaginary parts.
                out = xp.asarray(np.concatenate((z.real, z.imag))) @ v
                y = math.sqrt(n) * (out[:len(w)] + 1j*out[len(w):]).reshape(-1, *det.shape)
                p = y / (1 - 1j*radiative*y.mean(axis=axes, keepdims=True))
                mean = p.mean(axis=axes)
                error = (shifts - det)*p + interact(p) - 1j*radiative*mean[:, None, None, None] - 1
                residual = xp.sqrt(xp.mean(abs(error)**2, axis=axes))
                local = width*xp.mean(abs(p)**2, axis=axes)
                shared = radiative*abs(mean)**2
                balance = abs(mean.imag - local - shared) / (local + shared)
                if (float(xp.max(residual)) <= 5.e-11 and float(xp.max(balance)) <= 5.e-10
                        and bool(xp.all(mean.imag > 0))):
                    return p, {
                        "lanczos_steps": k,
                        "max_relative_residual": float(xp.max(residual)),
                        "max_relative_balance_error": float(xp.max(balance)),
                        "extinction_per_eV": mean.imag.tolist(),
                        "homogeneous_loss_per_eV": local.tolist(),
                        "radiative_loss_per_eV": shared.tolist(),
                    }
                del v, out, y, p, error
        if breakdown:
            break
        prev, q = q, hq / beta
    raise ArithmeticError(f"Failed coupled-dipole residual or power balance after {k} steps")


def evaluate_grid(*, xp: Any, smoke: bool) -> dict[str, Any]:
    """Match the legacy realisations. All ratios are pointwise on this finite grid."""
    dims = (6,)*3 if smoke else (16,)*3
    n = math.prod(dims)
    disorders = (.2, 1.2) if smoke else (.15, .8, 1.8)
    polarons = (.1, 1.2) if smoke else (.05, .5, 1.2)
    j0, d, r1 = .0085, .0035/2, 2.5e-5/2
    grid = []
    for dis in disorders:
        for pol in polarons:
            attenuation = math.exp(-.65*pol)
            sigma = dis*j0*4
            seed = int(round(dis*1000 + pol*10000 + 77))
            det = np.random.default_rng(seed).normal(0., sigma, size=dims)
            span = 3 * max(sigma, j0)
            w = np.linspace(-span, span, 13 if smoke else 21)
            r = r1 * min(n, 256) * attenuation
            _, response = solve(det, j0*attenuation, w, d, r, xp=xp)
            mono = ((d+r1) / ((w[:, None] - det.ravel())**2 + (d+r1)**2)).mean(axis=1)
            grid.append({
                "n_nanocrystals": n, "pi_dis": dis, "pi_pol": pol, "seed": seed,
                "coupling_eV": j0*attenuation, "homogeneous_halfwidth_eV": d,
                "radiative_halfwidth_eV": r, "monomer_radiative_halfwidth_eV": r1,
                "detuning_eV": w.tolist(), "monomer_extinction_per_eV": mono.tolist(),
                "extinction_ratio_at_same_energy": (np.asarray(response["extinction_per_eV"])/mono).tolist(),
                **response,
            })
    return {
        "schema": "kane3d.dipole-response.v2",
        "question_id": "Q4_dyadic_polaronic_superabsorption",
        "scope": "Scalar zz response per site. Finite samples do not establish a gain in spectral weight.",
        "array_dims": list(dims), "phase_grid": grid,
        "backend": "numpy" if xp is np else "cupy",
        "projected_solver": "scipy.linalg.solve_banded",
        "residual_gate_passed": all(r["max_relative_residual"] <= 5.e-11 for r in grid),
        "power_balance_gate_passed": all(r["max_relative_balance_error"] <= 5.e-10 for r in grid),
        "max_relative_residual": max(r["max_relative_residual"] for r in grid),
        "max_relative_balance_error": max(r["max_relative_balance_error"] for r in grid),
    }
