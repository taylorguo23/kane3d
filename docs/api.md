# `kane3d` API Reference

Public Python API for `kane3d` (`v1.0.0`).

## Schema and Crystal Contracts

### Declarative simulation specification

::: kane3d.schema.spec
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Realized crystal contract and hopping-graph certification

::: kane3d.schema.crystal_contract
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Materials

### Continuum material database and ellipticity verification

::: kane3d.materials.database
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Geometry

### Periodic composition fields

::: kane3d.geometry.fields
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Mechanics

### 3D Fourier Khachaturyan-Eshelby elasticity

::: kane3d.mechanics.elasticity
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Pikus-Bir strain Hamiltonian

::: kane3d.mechanics.pikus_bir
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Keating valence force field and ligands

::: kane3d.mechanics.vff_and_ligands
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Hamiltonians

### Plane-wave 8-band Kane Hamiltonian

::: kane3d.hamiltonians.kane8_pw
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Atomistic Slater-Koster Hamiltonian

::: kane3d.hamiltonians.atomistic_sk
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### 19-card Zincblende, Rocksalt, and Perovskite Slater-Koster library

::: kane3d.hamiltonians.materials_library
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Layer-0 spin-orbit and Kramers symmetry verification

::: kane3d.hamiltonians.layer0_symmetry
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Solvers

### Plane-wave continuum eigensolvers

::: kane3d.solvers.pw_solvers
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Matrix-free 3D-FFT plane-wave GPU/CPU solver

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

### Path P1 sparse contact-block reduction and Sylvester inertia

::: kane3d.solvers.contact_slicing
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Path P1 certified superlattice energy-diagram workflow

::: kane3d.solvers.energy_diagram_mvp
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Path P2 atomistic regional LDOS and multi-k Kubo optical extractor

::: kane3d.solvers.atomistic_optical_extractor
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### 3D disordered CQD superlattice transport and photodiode handoff

::: kane3d.solvers.cqd_superlattice_transport
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Zero-fit literature envelope and Pecunia-2025 BLIP audit

::: kane3d.solvers.literature_envelope_audit
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## GPU Tight-Binding (`kane3d.gpu_tb`)

### Zincblende 2-bit CUDA/CPU stencil

::: kane3d.gpu_tb.stencil_cuda
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Rocksalt 6-NN / 12-NNN CUDA/CPU stencil

::: kane3d.gpu_tb.stencil_rocksalt_cuda
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Cubic Pm-3m halide perovskite CUDA/CPU stencil

::: kane3d.gpu_tb.stencil_perovskite_cuda
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Quantum-dot and 2D/3D superlattice mask builders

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

### Kernel Polynomial Method (`Pos-KB2` / Jackson) and streamed CheFSI

::: kane3d.gpu_tb.kpm_and_chefsi
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Batched GPU Chebyshev Filter Diagonalization (`ChebFD`)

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

### Zero-inv_k on-the-fly Schur FFT-VCA preconditioner

::: kane3d.gpu_tb.fft_vca_gpu
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## Multiscale Surrogates and Electrostatics

### Path P3 multi-pivot Wannier-patch Schur downfolding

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

## Observables and Topology

### Optical observables

::: kane3d.observables.optics
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Auger and Brus exciton observables

::: kane3d.observables.auger_and_exciton
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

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

## Input/Output, Hardware Governance, and Local Studio

### SHA-256 run bundle input and output

::: kane3d.io.bundle
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Wannier90, XYZ, and VTK interoperability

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

### Hardware governor and simulation budget prober

::: kane3d.system.hardware_governor
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Local 3D Studio HTTP server

::: kane3d.web.studio_server
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

## JAX Backend

### Differentiable 3D 8-band Kane JAX backend

::: kane3d.jax_backend.kane8_jax
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"

### Inverse design utilities

::: kane3d.jax_backend.inverse_design
    options:
      show_root_heading: false
      show_source: false
      show_if_no_docstring: true
      filters:
        - "!^_"
