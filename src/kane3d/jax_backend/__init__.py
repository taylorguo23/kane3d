"""Differentiable GPU-ready JAX backend and inverse-design engines for ``kane3d``."""
from __future__ import annotations

from kane3d.jax_backend.kane8_jax import (
    build_kane8_pw_matrix_from_tables_jax,
    build_kane8_pw_matrix_jax,
    build_kane8_velocity_matrices_from_xmat_jax,
    build_kane8_velocity_matrices_jax,
    enable_x64,
    jax_eshelby_strain_3d,
    jax_fourier_coeffs_from_field,
    jax_fourier_matrix_from_field,
    jax_pikus_bir_pw_matrix,
    make_3d_pw_basis,
    safe_eigh,
    solve_k_path_jax_vmap,
)
from kane3d.jax_backend.inverse_design import (
    QDLowAugerDesignResult,
    SuperlatticeDesignResult,
    optimize_3d_superlattice_gap,
    optimize_qd_low_auger_swir,
    project_exact_volume_fraction,
)

__all__ = [
    "enable_x64",
    "safe_eigh",
    "make_3d_pw_basis",
    "jax_eshelby_strain_3d",
    "jax_pikus_bir_pw_matrix",
    "jax_fourier_coeffs_from_field",
    "jax_fourier_matrix_from_field",
    "build_kane8_pw_matrix_from_tables_jax",
    "build_kane8_pw_matrix_jax",
    "build_kane8_velocity_matrices_from_xmat_jax",
    "build_kane8_velocity_matrices_jax",
    "solve_k_path_jax_vmap",
    "project_exact_volume_fraction",
    "SuperlatticeDesignResult",
    "QDLowAugerDesignResult",
    "optimize_3d_superlattice_gap",
    "optimize_qd_low_auger_swir",
]
