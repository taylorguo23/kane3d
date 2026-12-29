"""Parallel Chebyshev products must preserve the order within each row."""
import numpy as np
import pytest

from kane3d.electrostatics.poisson_3d import (
    build_cqd_superlattice_hamiltonian,
    solve_self_consistent_poisson_schrodinger,
)


@pytest.mark.parametrize("method", ["chebyshev_probing", "kpm_stochastic"])
@pytest.mark.parametrize("complex_h", [False, True])
@pytest.mark.parametrize("boundary", ["periodic", "dirichlet_z"])
def test_threaded_probe_preserves_charge_and_history(method, complex_h, boundary):
    shape = (5, 6, 5)
    h = build_cqd_superlattice_hamiltonian(
        shape, valence_eV=-.20, conduction_eV=.20, t_val_eV=.020,
        t_cond_eV=-.030, t_inter_eV=.008, disorder_eV=.010, bc=boundary, seed=42,
    )
    if complex_h:
        phase = np.exp(1j*np.linspace(0.,.3,len(h.data)))
        h = h.astype(complex)
        h.data *= phase
        h = .5*(h+h.getH())
    def solve(workers):
        return solve_self_consistent_poisson_schrodinger(
            h, shape, spacing_nm=5.5, kappa=12., temperature_K=300.,
            doping_cm3=2.e17, bc=boundary, phi_z_bc_V=(-.025,.035),
            tol_V=1.e-9, max_iter=4, method=method, cheb_order=22, seed=31,
            n_kpm_probes=7, probe_workers=workers)
    a, b = solve(1), solve(2)
    assert a.diagnostics["probe_workers"] == 1
    assert b.diagnostics["probe_workers"] == 2
    for k in ("phi_V","n_electron_cm3","p_hole_cm3","ef_eV",
              "residual_history","converged","net_charge_e","n_iterations"):
        np.testing.assert_array_equal(getattr(a,k),getattr(b,k))


def test_invalid_probe_worker_count_rejected():
    with pytest.raises(ValueError, match="probe_workers"):
        solve_self_consistent_poisson_schrodinger(
            np.eye(16), (2,2,2), spacing_nm=5., probe_workers=0)
