"""Matrix-free GPU atomistic tight-binding engine (>100 million atoms on 1 GPU).

Unifies zero-CSR, zero-inv_k algorithms on the native primitive-FCC layout
``(2*nx, 2*ny, nz, 2, local_dim)`` for Zincblende (4-NN tetrahedral) and
Rocksalt (6-NN octahedral + optional 12 2nd-NN) quantum dots and QD
superlattices:

- ``stencil_cuda``: 1-bit periodic and 2-bit vacuum/core/shell/passivated
  3D zincblende stencils, fused float64 KPM step, batched spMMVM, and exact
  velocity stencil ``v_alpha = i [H, r_alpha]``.
- ``stencil_rocksalt_cuda``: matching 1-bit/2-bit rocksalt (PbS/PbSe/PbTe)
  6-NN (+ optional 12 2nd-NN) GPU stencil with octahedral passivation.
- ``qd_geometries``: O(1)-RAM slice-by-slice builders for single vacuum/shell
  QDs, periodic necked QDSLs, and disordered 100M+ atom CQD supercrystals.
- ``kpm_and_chefsi``: tight Lanczos spectral bounds, fused float64 Jackson KPM
  DOS, simultaneous multi-region LDOS, and legacy streamed CheFSI.
- ``chebfd_gpu``: Pieper-style high-degree batched GPU Chebyshev Filter
  Diagonalization (ChebFD) for converged multi-million-atom interior eigenstates,
  optical transition dipoles, and 3D localization metrics (IPR / xi).
- ``kubo_optical_gpu``: strictly 4-vector TBPM linear-response Kubo-Greenwood
  optical conductivity Re sigma_xx(omega) and absorption alpha(hbar*omega).
- ``fft_vca_gpu``: zero-inv_k 10x10 Schur-complement block-circulant FFT-VCA
  preconditioner paired with matrix-free GMRES/Arnoldi/FEAST.
"""
from __future__ import annotations

__all__ = [
    "MatrixFreeZincblendeStencil",
    "MatrixFreeRocksaltStencil",
    "MatrixFreePerovskiteStencil",
    "recommended_rocksalt_passivation",
    "BlockSparseZincblendeStencil",
    "quantize_vff_bond_strains",
    "eshelby_spherical_core_shell_strain",
    "analytic_eshelby_core_shell_strain",
    "build_analytic_radial_strain_q",
    "RocksaltSKParams",
    "QDMaskResult",
    "PerovskiteMaskResult",
    "build_single_qd_mask",
    "build_qdsl_mask",
    "build_2d_qdsl_mask",
    "build_perovskite_nanocube_mask",
    "build_perovskite_superlattice_mask",
    "build_disordered_cqd_supercrystal_mask",
    "estimate_spectral_bounds_lanczos",
    "estimate_dos_gap",
    "estimate_core_ldos_gap",
    "pos_kb2_kernel",
    "pos_kb2_effective_sigma_eV",
    "compute_kpm_dos",
    "compute_kpm_multiregion_ldos",
    "CSRMatrixFreeStencilAdapter",
    "RegionProjectedLDOSResult",
    "compute_region_projected_ldos",
    "reconstruct_exact_eigenpair_region_ldos",
    "extract_locked_ldos_onset_gap",
    "solve_chefsi_streamed",
    "solve_chebfd",
    "find_qd_band_edges_stoichiometric",
    "stoichiometric_electron_count",
    "verify_interband_edges",
    "ChebFDResult",
    "recommended_kubo_params",
    "compute_kubo_optical_conductivity",
    "exact_kubo_optical_conductivity_dense",
    "KuboOpticalResult",
    "hutchpp_trace",
    "HutchPPTraceResult",
    "compute_kubo_bastin_dc",
    "exact_kubo_bastin_dc_dense",
    "KuboBastinDCResult",
    "compute_kubo_hutchpp_optical",
    "KuboHutchPPOpticalResult",
    "verify_optical_f_sum_rule",
    "OpticalFSumRuleResult",
    "checkpointed_kpm_moments_and_grad",
    "CheckpointedChebAdjointResult",
    "adamw_inverse_design_kpm",
    "AdamWInverseDesignResult",
    "OnTheFlyFFTVcaPreconditioner",
    "solve_matrixfree_fft_vca",
    "solve_matrixfree_fft_vca_feast",
]


def __getattr__(name: str):
    if name == "MatrixFreeZincblendeStencil":
        from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
        return MatrixFreeZincblendeStencil
    if name in ("MatrixFreeRocksaltStencil", "RocksaltSKParams", "recommended_rocksalt_passivation"):
        from kane3d.gpu_tb import stencil_rocksalt_cuda
        return getattr(stencil_rocksalt_cuda, name)
    if name == "MatrixFreePerovskiteStencil":
        from kane3d.gpu_tb.stencil_perovskite_cuda import MatrixFreePerovskiteStencil
        return MatrixFreePerovskiteStencil
    if name in (
        "BlockSparseZincblendeStencil",
        "quantize_vff_bond_strains",
        "eshelby_spherical_core_shell_strain",
        "analytic_eshelby_core_shell_strain",
        "build_analytic_radial_strain_q",
    ):
        from kane3d.gpu_tb import block_sparse_stencil
        return getattr(block_sparse_stencil, name)
    if name in (
        "QDMaskResult",
        "PerovskiteMaskResult",
        "build_single_qd_mask",
        "build_qdsl_mask",
        "build_2d_qdsl_mask",
        "build_perovskite_nanocube_mask",
        "build_perovskite_superlattice_mask",
        "build_disordered_cqd_supercrystal_mask",
    ):
        from kane3d.gpu_tb import qd_geometries
        return getattr(qd_geometries, name)
    if name in (
        "estimate_spectral_bounds_lanczos",
        "estimate_dos_gap",
        "estimate_core_ldos_gap",
        "pos_kb2_kernel",
        "pos_kb2_effective_sigma_eV",
        "compute_kpm_dos",
        "compute_kpm_multiregion_ldos",
        "CSRMatrixFreeStencilAdapter",
        "RegionProjectedLDOSResult",
        "compute_region_projected_ldos",
        "reconstruct_exact_eigenpair_region_ldos",
        "extract_locked_ldos_onset_gap",
        "solve_chefsi_streamed",
    ):
        from kane3d.gpu_tb import kpm_and_chefsi
        return getattr(kpm_and_chefsi, name)
    if name in (
        "solve_chebfd",
        "find_qd_band_edges_stoichiometric",
        "stoichiometric_electron_count",
        "verify_interband_edges",
        "ChebFDResult",
    ):
        from kane3d.gpu_tb import chebfd_gpu
        return getattr(chebfd_gpu, name)
    if name in (
        "recommended_kubo_params",
        "compute_kubo_optical_conductivity",
        "exact_kubo_optical_conductivity_dense",
        "KuboOpticalResult",
    ):
        from kane3d.gpu_tb import kubo_optical_gpu
        return getattr(kubo_optical_gpu, name)
    if name in (
        "hutchpp_trace",
        "HutchPPTraceResult",
        "compute_kubo_bastin_dc",
        "exact_kubo_bastin_dc_dense",
        "KuboBastinDCResult",
        "compute_kubo_hutchpp_optical",
        "KuboHutchPPOpticalResult",
        "verify_optical_f_sum_rule",
        "OpticalFSumRuleResult",
    ):
        from kane3d.gpu_tb import kubo_hutchpp
        return getattr(kubo_hutchpp, name)
    if name in (
        "checkpointed_kpm_moments_and_grad",
        "CheckpointedChebAdjointResult",
        "adamw_inverse_design_kpm",
        "AdamWInverseDesignResult",
    ):
        from kane3d.gpu_tb import cheb_adjoint
        return getattr(cheb_adjoint, name)
    if name in (
        "OnTheFlyFFTVcaPreconditioner",
        "solve_matrixfree_fft_vca",
        "solve_matrixfree_fft_vca_feast",
    ):
        from kane3d.gpu_tb import fft_vca_gpu
        return getattr(fft_vca_gpu, name)
    raise AttributeError(f"module 'kane3d.gpu_tb' has no attribute {name!r}")
