# `kane3d` (`v1.0.0`)

`kane3d` (`v1.0.0`) is an open-source Python, SciPy, JAX, and CuPy simulation and verification framework for three-dimensional colloidal quantum dots (CQDs), core/shell nanocrystals, and epitaxially fused 2D/3D quantum-dot superlattices (CQDSLs).

It connects continuum 8-band Kane $\mathbf{k}\cdot\mathbf{p}$ band theory and a 19-card relativistic Slater–Koster tight-binding registry (`HgTe`, `CdTe`, `HgSe`, `CdSe`, `ZnSe`, `ZnS`, `InAs`, `GaAs`, `PbS`, `PbSe`, `PbTe`, `CsPbBr3`, `CsPbI3`, `CsPbCl3`) to topological hopping-graph certification, three observable-routed atomistic solver paths (Paths P1, P2, and P3), 3D disordered mesoscopic Peierls/Kirchhoff transport, `cqd-ir-sim` Tier-2 photodiode coupling (`calibration_profile="literature_uncalibrated"`), and zero-fit literature envelope and Pecunia-2025 BLIP auditing.

## Architecture and solver paths

### Crystal contract and topological `HoppingGraphCertificate`
- **Immutable specification and SHA-256 provenance (`kane3d.schema.crystal_contract`, `kane3d.hamiltonians.materials_library`)**: Binds each calculation to an explicit `RealizedCrystalSpec`, material-card SHA-256 digest, and 3D 2-bit crystal mask SHA-256 digest across 19 DOI-verified bulk Slater–Koster parameter sets (13 Zincblende with two-anion core/shell support, 3 IV-VI Rocksalt, and 3 cubic $Pm\bar{3}m$ halide perovskites).
- **Pre-solve graph and symmetry certification**: `certify_hopping_graph` computes the cycle-space periodic winding rank (`[0]` for isolated ligand-spaced clusters, `[2]` for 2D epitaxially necked slabs with out-of-plane vacuum isolation, `3` for 3D periodic supercrystals), verifies the gauged Bloch null residual (`< 1e-12`), and checks Layer-0 spin–orbit and time-reversal symmetries (`kane3d.hamiltonians.layer0_symmetry`).

### Continuum 8-band Kane $\mathbf{k}\cdot\mathbf{p}$
- **Spurious-free 3D plane-wave Burt–Foreman solver (`kane3d.hamiltonians.kane8_pw`, `kane3d.jax_backend`)**: Exact asymmetric operator ordering with $\kappa$ interface commutators, bulk inversion asymmetry (BIA), 3D Fourier Khachaturyan–Eshelby Pikus–Bir strain (`kane3d.mechanics.elasticity`), Vepřek–Steiger–Witzigmann ellipticity verification (`kane3d.materials.database`), and Kramers-safe JAX autodiff (`safe_eigh`).
- **Matrix-free 3D-FFT bulk-preconditioned solver (`kane3d.solvers.pw_mffft_gpu`)**: Applies the 3D Burt–Foreman and Pikus–Bir operator via batched 3D FFTs with an $8\times 8$ bulk-block preconditioner for high plane-wave cutoffs (`M >= 5`).

### Observable-routed atomistic tight-binding (Paths P1, P2, and P3)
- **Path P1 — Sparse Contact Block Reduction & Sylvester Inertia (`kane3d.solvers.contact_slicing`, `kane3d.solvers.energy_diagram_mvp`)**: Partitions periodic unit cells into interior ($I$) and boundary-contact ($B$) spin-orbitals and certifies complete eigenvalue recovery in every energy window via exact sparse Hermitian $LDL^H$ Sylvester inertia counts (`WindowCountCertificate`, `count_match == True`).
- **Path P2 — Matrix-Free GPU/CPU `Pos-KB2` KPM, `ChebFD`, & `complex128` Kubo Optics (`kane3d.gpu_tb`, `kane3d.solvers.atomistic_optical_extractor`)**: Zero-matrix 2-bit and $B=4$ block-sparse CUDA/CPU stencils (`MatrixFreeZincblendeStencil`, `MatrixFreeRocksaltStencil`, `MatrixFreePerovskiteStencil`, `BlockSparseZincblendeStencil`), positivity-preserving `Pos-KB2` KPM regional LDOS across disjoint dot-center, bridge-only neck, and surface masks with leave-one-out probe jackknife uncertainty, stoichiometric Chebyshev Filter Diagonalization (`ChebFD`), and unclipped `complex128` multi-$\mathbf{k}$ Kubo–Greenwood and `Hutch++` optical/DC conductivity.
- **Path P3 — 6-Pivot Bordered Schur, 3D Defect Supercells, & 3D FFT Poisson (`kane3d.multiscale`, `kane3d.electrostatics.poisson_3d`)**: Multi-pivot Krylov-bordered Wannier–Schur downfolding (`multi_pivot_bordered_schur`), `ResolventNSAOperator` resonant neck-trap promotion on 3D periodic defect supercells, self-consistent 3D FFT Poisson–Schrödinger electrostatics, and blind Hybrid QTT + sparse defect compression.

### 3D mesoscopic transport, photodiode handoff, and zero-fit literature auditing
- **3D disordered superlattice transport (`kane3d.solvers.cqd_superlattice_transport`)**: Couples position-gauge Peierls tight-binding minibands (exact pre-diagonalization diamagnetic optical $f$-sum conservation `< 1e-4`) with periodic Miller–Abrahams Kirchhoff resistor networks (nodal KCL residual `< 1e-13 A`), self-consistent dot/trap Fermi–Dirac neutrality, Bruggeman local-field infrared absorption, and `cqd-ir-sim` Tier-2 handoff generation.
- **Zero-fit literature envelope and Pecunia-2025 BLIP audit (`kane3d.solvers.literature_envelope_audit`)**: Evaluates pessimistic, nominal, and clean-ceiling quality envelopes without parameter fitting across 20 published CQD studies alongside exact SI Planck $300\,\mathrm{K}$ background $D^*_{\mathrm{BLIP}}$ and Pecunia-2025 operating-tuple checks.

## Verification suite

Run the complete `1,697`-test verification suite and deterministic release gates:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pytest -q
python scripts/verify_release_gates.py --worktree . --gate all
```

## Quickstart

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev,docs]"

# Material ellipticity audit & declarative continuum 8-band Kane run
kane3d presets
kane3d run examples/configs/hgte_cdte_14nm_cage.yaml --out runs/cage_14nm
kane3d audit runs/cage_14nm

# Standalone CPU and archived Colab GPU working examples
python examples/01_continuum_kane8_strained_qd.py
python examples/02_certified_minibands_and_3d_defect_cpu.py
python examples/03_gpu_pbse_rocksalt_superlattice.py --mode archived
python examples/04_gpu_hgte_inverted_superlattice.py --mode archived
python examples/05_gpu_epitaxial_neck_pinching_ablation.py --mode archived --material PbS
python examples/06_bonus_3d_disordered_transport_devsim_and_audit.py
```
