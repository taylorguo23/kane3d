# kane3d API Reference

Public Python API for kane3d v2.6.1rc3.

## Materials

### Material database

::: kane3d.materials.database
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Geometry

### Geometry fields

::: kane3d.geometry.fields
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Mechanics

### Elasticity

::: kane3d.mechanics.elasticity
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Pikus and Bir Hamiltonian

::: kane3d.mechanics.pikus_bir
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Valence force field and ligands

::: kane3d.mechanics.vff_and_ligands
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Hamiltonians

### Kane eight band plane wave Hamiltonian

::: kane3d.hamiltonians.kane8_pw
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Atomistic Slater Koster Hamiltonian

::: kane3d.hamiltonians.atomistic_sk
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Multi-material Zincblende and Rocksalt SK library

::: kane3d.hamiltonians.materials_library
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Solvers

### Plane wave solvers

::: kane3d.solvers.pw_solvers
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Plane wave MFFFT GPU solvers

::: kane3d.solvers.pw_mffft_gpu
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### FFT virtual crystal approximation

::: kane3d.solvers.fft_vca
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## GPU Tight Binding

### CUDA stencil kernels

::: kane3d.gpu_tb.stencil_cuda
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Kernel polynomial method and CHEFSI

::: kane3d.gpu_tb.kpm_and_chefsi
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### GPU FFT virtual crystal approximation

::: kane3d.gpu_tb.fft_vca_gpu
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Rocksalt 6-NN CUDA stencil

::: kane3d.gpu_tb.stencil_rocksalt_cuda
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Cubic Pm-3m halide perovskite CUDA stencil

::: kane3d.gpu_tb.stencil_perovskite_cuda
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Quantum dot and 2D/3D supercrystal geometries

::: kane3d.gpu_tb.qd_geometries
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Block-sparse void-skipping and int8 analytic Eshelby radial strain stencil

::: kane3d.gpu_tb.block_sparse_stencil
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Batched GPU Chebyshev Filter Diagonalization (ChebFD)

::: kane3d.gpu_tb.chebfd_gpu
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Four-vector TBPM Kubo-Greenwood optical absorption

::: kane3d.gpu_tb.kubo_optical_gpu
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Hutch++ Kubo-Bastin DC and band-edge optical response

::: kane3d.gpu_tb.kubo_hutchpp
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Checkpointed Chebyshev reverse-mode adjoints

::: kane3d.gpu_tb.cheb_adjoint
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Multiscale Surrogates and Electrostatics

### Overlapping Wannier-patch Schur downfolding

::: kane3d.multiscale.wannier_patch
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Equivariant quaternion LoRA dimer surrogate and KV-Cache

::: kane3d.multiscale.lora_dimer_tb
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Hybrid QTT plus sparse defect compression

::: kane3d.multiscale.qtt_hybrid
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Self-consistent 3D FFT Poisson-Schrodinger electrostatics

::: kane3d.electrostatics.poisson_3d
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Observables

### Optical observables

::: kane3d.observables.optics
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Auger and exciton observables

::: kane3d.observables.auger_and_exciton
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Topology

### Topological invariants

::: kane3d.topology.invariants
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Quantum geometry

::: kane3d.topology.quantum_geometry
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Input and Output

### Bundle input and output

::: kane3d.io.bundle
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Interoperability utilities

::: kane3d.io.interop
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Transport bundle v2 export

::: kane3d.io.transport_export
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## JAX Backend

### Kane eight band JAX backend

::: kane3d.jax_backend.kane8_jax
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Inverse design

::: kane3d.jax_backend.inverse_design
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Multi-Physics Superlattice Cases and Zero-Fit Quantum Discovery

### Multi-physics validation cases (Cases 1 to 3)

::: kane3d.physics_cases
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Quantum and classical discovery with simulated device controls

::: kane3d.discovery
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Reduced dynamical models

See the [diagnostic guide](dynamics.md) for the scope of each model and the report schemas.

::: kane3d.discovery.dynamics
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"
