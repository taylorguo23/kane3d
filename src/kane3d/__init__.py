"""kane3d: Spurious-free 3D 8-band Kane k·p + Atomistic Tight-Binding Platform."""
from __future__ import annotations

__version__ = "1.0.0"

from kane3d.materials.database import (
    HBAR2_OVER_2M0,
    Kane8Material,
    MaterialCard,
    EllipticityReport,
    check_ellipticity,
    get_material_pair,
    list_presets,
)
from kane3d.schema.spec import SimulationSpec, GeometrySpec, SolverSpec
from kane3d.geometry.fields import CompositionField, generate_composition_field
from kane3d.mechanics.elasticity import StrainField, solve_3d_eshelby_strain
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8, bulk_kane8_hamiltonian
from kane3d.hamiltonians.atomistic_sk import AtomisticSKModel, get_sk_preset
from kane3d.solvers.pw_solvers import BandSolveResult, solve_k_path
from kane3d.solvers.fft_vca import AtomisticSolveResult, solve_atomistic_vca_k

__all__ = [
    "__version__",
    "HBAR2_OVER_2M0",
    "Kane8Material",
    "MaterialCard",
    "EllipticityReport",
    "check_ellipticity",
    "get_material_pair",
    "list_presets",
    "SimulationSpec",
    "GeometrySpec",
    "SolverSpec",
    "CompositionField",
    "generate_composition_field",
    "StrainField",
    "solve_3d_eshelby_strain",
    "PlaneWaveKane8",
    "bulk_kane8_hamiltonian",
    "AtomisticSKModel",
    "get_sk_preset",
    "BandSolveResult",
    "solve_k_path",
    "AtomisticSolveResult",
    "solve_atomistic_vca_k",
]
