"""Self-consistent 3D FFT Poisson-Schrödinger electrostatics for CQD superlattices."""
from __future__ import annotations

from kane3d.electrostatics.poisson_3d import (
    CM3_PER_NM3,
    COULOMB_KE_EV_NM,
    E_CHARGE_C,
    EPS0_E_PER_V_NM,
    EPS0_F_PER_M,
    KB_EV_PER_K,
    NM3_PER_CM3,
    PoissonBackendMetadata,
    PoissonSchrodingerResult,
    build_cqd_superlattice_hamiltonian,
    compute_dot_charging_energy_eV,
    debye_screening_length_nm,
    solve_poisson_3d_fft,
    solve_poisson_3d_variable_eps,
    solve_self_consistent_poisson_schrodinger,
    thomas_fermi_screening_length_nm,
)

__all__ = [
    "E_CHARGE_C",
    "EPS0_F_PER_M",
    "EPS0_E_PER_V_NM",
    "KB_EV_PER_K",
    "NM3_PER_CM3",
    "CM3_PER_NM3",
    "COULOMB_KE_EV_NM",
    "PoissonBackendMetadata",
    "PoissonSchrodingerResult",
    "compute_dot_charging_energy_eV",
    "debye_screening_length_nm",
    "thomas_fermi_screening_length_nm",
    "build_cqd_superlattice_hamiltonian",
    "solve_poisson_3d_fft",
    "solve_poisson_3d_variable_eps",
    "solve_self_consistent_poisson_schrodinger",
]
