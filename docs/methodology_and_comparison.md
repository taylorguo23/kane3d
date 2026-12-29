# Methodology and peer comparison

!!! note "Historical design note"
    This chapter describes the v2.1 benchmark set. Its hardware figures, method comparisons and command examples refer to that version. See the [current tutorials](tutorials.md) for the new validation cases.

`kane3d` v2.1.0 simulates 3D narrow-gap semiconductor nanostructures, colloidal quantum dots (CQDs), core/shell nanocrystals, and 2D or 3D coupled quantum-dot superlattices (QDSLs) on a single workstation GPU.
This page explains which physical systems the codebase handles, what `kane3d` changes relative to conventional tight-binding and $\mathbf{k}\cdot\mathbf{p}$ workflows, how `kane3d` compares with eleven peer electronic-structure packages, and when to pick `kane3d` or a peer tool.

## Physical systems handled by `kane3d` v2.1.0

`kane3d` v2.1.0 covers three crystal symmetries through 19 DOI-verified bulk Slater-Koster parameter cards (`kane3d.hamiltonians.materials_library`) and two DOI-tracked continuum 8-band Kane parameter sets (`kane3d.materials.database`).
Users can also load custom zincblende, rocksalt, or perovskite cards through strict `from_dict` and `from_json` constructors that enforce `None != 0` validation.

1. **3D zincblende core/shell nanocrystals and CQD supercrystals.**
   Eight core zincblende materials (`HgTe`, `CdTe`, `HgSe`, `CdSe`, `ZnSe`, `ZnS`, `InAs`, and `GaAs`, plus five higher-orbital variants across `sp3s*+SOC`, `sp3d5s*+SOC`, and spinless `sp3d5`) model single dots, common-anion heterostructures (`HgTe/CdTe`, `InAs/GaAs`), and two-anion core/shells (`CdSe/ZnS`, `CdSe/ZnSe`, `ZnSe/ZnS`).
   Open-boundary 2-bit stencils (`00` vacuum, `01` core, `10` shell or barrier, `11` passivated surface) resolve epitaxial necks, size polydispersity, vacuum pores, and radial shell strain up to `262.14M` box-equivalent atoms (`40.06M` active crystal atoms across `8,000` QDs).

![3D colloidal quantum dot core/shell nanocrystal superlattice modeled with kane3d Track A and Track B](assets/renders/nanobanana_cqd_superlattice.png)

*Figure 1. Faceted 3D core/shell colloidal quantum dot superlattice with inter-dot neck bridges and porous voids. `kane3d` solves porous arrays of this type at `134.22M` to `262.14M` box-equivalent atoms on one GPU using $B=4$ block-sparse void skipping and `int8` analytic Eshelby radial strain.*

2. **3D cubic $Pm\bar{3}m$ halide perovskite nanocubes and superlattices.**
   Primary-source `sp3d5s*+SOC` parameter cards for `CsPbBr3`, `CsPbI3`, and `CsPbCl3` (Nestoklon et al. 2023) run on a 4-active-site `PbX3` octahedral stencil (`MatrixFreePerovskiteStencil`) with direct gaps at the $R$ point and native $B=4$ void skipping.
   Single nanocubes (`1.76` to `8.21 nm`) reproduce experimental confinement curves with zero artificial surface passivation, while superlattice arrays scale to `46,656` coupled nanocubes (`119.44M` box-equivalent `ABX3` atoms, `39.34M` active `BX3` atoms, `786.8M` active spin-orbitals) in `29.14 GiB` VRAM on one A100-40GB GPU.

![3D cubic Pm-3m CsPbBr3 halide perovskite nanocube superlattice](assets/renders/nanobanana_perovskite_cspbbr3.png)

*Figure 2. Cubic $Pm\bar{3}m$ halide perovskite (`CsPbBr3`) nanocube superlattice showing corner-sharing $\mathrm{PbBr}_6$ octahedra. `kane3d` models each unit cell on a 4-site $\mathrm{PbX}_3$ GPU stencil (`8.61e-17` `c128` CSR parity) with native $B=4$ void skipping.*

3. **2D square and honeycomb rocksalt and zincblende QDSLs.**
   Three octahedral IV-VI rocksalt cards (`PbS` and `PbSe` in 20-orbital `sp3d5s*+SOC`; `PbTe` in 8-orbital `sp3+SOC` with 12 second-nearest neighbors) and zincblende cards drive 2D square and honeycomb superlattice builders (`kane3d.gpu_tb.qd_geometries`).
   Batched GPU `ChebFD` resolves odd/even parity shifts in 2D `PbSe` square lattices and Dirac-like miniband formation in 2D `PbSe` and `HgTe` honeycomb superlattices (`W_e = 44.9 meV`, `W_h = 85.3 meV` for `PbSe`; `W_e = 10.4 meV`, `W_h = 6.6 meV` for `HgTe`), matching Kalesaki et al. (2013, 2014) and Beugeling et al. (2015).

![2D honeycomb superlattice of epitaxially neck-connected rocksalt PbSe nanocrystals](assets/renders/nanobanana_2d_honeycomb_pbse.png)

*Figure 3. 2D honeycomb superlattice of epitaxially neck-connected rocksalt `PbSe` nanocrystals. `kane3d` builds periodic 2D square and honeycomb masks directly on the primitive-FCC grid and solves minibands via stoichiometric GPU `ChebFD` with TRIM Kramers splittings below `3.06e-12 eV`.*

4. **Continuum 3D heterostructures and `10,000`-QD mesoscale arrays.**
   Above `10 nm`, the 3D plane-wave 8-band Kane engine handles graded alloys, 1D quantum wells (`HgTe/Hg0.3Cd0.7Te` inversion critical thickness `d_c = 6.22` to `6.46 nm`), 3D superlattice cages, and JAX gradient-based inverse design.
   At the device-array scale (`10,000` to `10,164` disordered QDs), Track B compresses atomistic dimers into symmetry-exact effective Hamiltonians coupled to 3D FFT Poisson-Schrödinger electrostatics.

## What `kane3d` changes relative to conventional tight-binding and $\mathbf{k}\cdot\mathbf{p}$ tools

Conventional atomistic tight-binding and 3D $\mathbf{k}\cdot\mathbf{p}$ workflows stall on four bottlenecks when applied to narrow-gap colloidal nanostructures: explicit sparse matrix memory, vacuum-pore VRAM waste combined with folded-spectrum stalls, unconverged spectral or continuum discretizations, and unverified multiscale handoffs.
Figures 4 and 5 show how `kane3d` replaces each stage of that pipeline on a single GPU.

![Conceptual progression from monolithic dense atomic grid to block-sparse active tiles to mesoscale superlattice network](assets/renders/nanobanana_methodology_visual.png)

*Figure 4. Three data representations across `kane3d`. The left panel shows a dense atomic grid for a full supercell without sparse matrix storage. The center panel shows $B^3$ block-sparse compaction in Track A, where active nanocrystal tiles allocate GPU state vectors and empty vacuum tiles allocate zero bytes. The right panel shows a Track B downfolded QD-level superlattice network after overlapping Wannier-patch Schur compression.*

![kane3d v2.1.0 methodology architecture compared with conventional tight-binding and k dot p workflows](assets/kane3d_methodology_scheme.png)

*Figure 5. End-to-end methodology comparison between conventional tight-binding or finite-difference $\mathbf{k}\cdot\mathbf{p}$ pipelines and `kane3d` v2.1.0, together with measured memory footprints at `n = 256` (`134.2M` box atoms in `sp3s*+SOC`). A vector version is stored at [kane3d_methodology_scheme.svg](assets/kane3d_methodology_scheme.svg), and the figure regenerates deterministically from `benchmarks/v2_1_outputs/*.json` via `python scripts/generate_methodology_scheme.py`.*

### 1. Eliminating explicit CSR matrices and pre-stored `inv_k` tables

A cubic `n = 256` zincblende supercell contains `134,217,728` atoms (`1.342B` spin-orbitals in 10-orbital `sp3s*+SOC`).
With `19.8` pruned nearest-neighbor entries per row, the nonzero count crosses $2^{31}$ at `n = 111`, forcing 64-bit CSR indices.
At `n = 256`, one pruned CSR matrix requires `604.0 GiB` in `complex128` (`406.0 GiB` in `complex64`), and storing a Virtual Crystal Approximation reciprocal-space inverse table (`inv_k`) adds another `200.0 GiB` in `complex64` (`400.0 GiB` in `complex128`).
Both exceed single-GPU VRAM by an order of magnitude.

`kane3d` removes both tables completely:

- **Primitive-FCC torus isomorphism and uniform Bloch gauge.**
  An exact group isomorphism maps the 2-atom primitive FCC torus onto a contiguous 3D rectangular grid `(2*n_x, 2*n_y, n_z)` whenever `n_z` divides `n_x` and `n_y`.
  Every tetrahedral zincblende bond (4 offsets), octahedral rocksalt bond (6 first-NN offsets and optional 12 second-NN offsets), and simple-cubic $Pm\bar{3}m$ perovskite bond (6 `Pb-X` and 8 `X-X` offsets) reduces to constant grid strides with position-independent Bloch phases.
- **1-bit and 2-bit material masks with zero-overhead two-anion heterostructures.**
  The full `n = 256` geometry fits in `8.00 MiB` (1-bit periodic, `72,960x` smaller than CSR in `sp3s*` and `243,158x` in `sp3d5s*`) or `32.0 MiB` (2-bit vacuum/core/shell/surface).
  Indexing a $3 \times 3$ `(anion_code, cation_code)` hopping lookup table and distinct shell-anion onsite blocks resolves mixed-anion heterostructures such as `CdSe/ZnS` with zero additional VRAM and `1.98e-16` relative error against explicit `complex128` CSR.
  Live NVIDIA L4 silicon parity certifies all stencils to machine precision (`2.41e-16` to `3.65e-16` for 1-bit zincblende, `3.13e-16` for block-sparse Eshelby, `2.11e-16` for `PbS`, `3.05e-16` for `PbTe`, and `8.61e-17` for `CsPbBr3`).
- **On-the-fly Schur-complement `FFT-VCA` preconditioner.**
  Instead of storing `25.0 GiB` (`n = 128`) to `200.0 GiB` (`n = 256`) of `inv_k`, `kane3d` recomputes each $2 d_{\mathrm{loc}} \times 2 d_{\mathrm{loc}}$ reciprocal block inverse inside CUDA registers using a constant `9,200 B` GPU lookup table independent of `n` (`2,917,777x` memory reduction at `n = 128`).

### 2. Compacting porous vacuum voids, radial shell strain, and interior eigensolves

Porous colloidal QD films leave `50%` to `85%` of their rectangular supercell filled with vacuum or insulating ligands.
Uniform dense arrays waste GPU VRAM and memory bandwidth on empty space.
Meanwhile, folded-spectrum eigensolvers $(H - \sigma I)^2$ square the spectral condition number near narrow gaps and stall `LOBPCG` at `0.048 eV` residuals.

`kane3d` replaces uniform arrays and folded spectra with three primitives:

- **$B^3$ block-sparse void skipping.**
  Inspired by tile-level sparsity in FlashAttention, `BlockSparseZincblendeStencil` and `MatrixFreePerovskiteStencil` partition the grid into $4 \times 4 \times 4$ macro-blocks and allocate state vectors only for occupied blocks.
  On vacuum-pored core/shell `HgTe/CdTe` films (`n = 64` to `320`), void skipping saves `62.2%` to `62.6%` of state-vector VRAM and delivers a `2.11x` to `2.59x` Chebyshev step speedup over unstrained dense stencils on an A100-40GB GPU (`18.76 ms` vs. `48.64 ms` at `n = 256`).
  At `n = 320` (`262.14M` box-equivalent atoms, `40.06M` active crystal atoms, `97.18M` allocated block atoms across `8,000` QDs), dense 2-vector storage runs out of memory (`>39.5 GiB`), whereas block-sparse execution finishes full `M = 2,048` global KPM (`59.63 s`) and core-LDOS (`59.65 s`) in `15.31 GiB` peak VRAM.
- **`int8` analytic Lamé-Eshelby radial bond strain.**
  Core/shell mismatch and epitaxial neck strain map onto a quantized 4-byte-per-cell bond-strain table (`95.26 MiB` at `n = 256`, `185.35 MiB` at `n = 320`) that enforces zero bare-QD strain at $t_{\mathrm{shell}} = 0$ and exact continuum radial stress continuity ($\sigma_{rr}(R_c^+)/\sigma_{rr}(R_c^-) = +1.000000$).
  Smaller CPU supercells use full atomistic Keating VFF relaxation (`keating_vff_relax`) wired directly into `AtomisticSKModel` (`4.26 meV` eigenstate shift on a `512`-atom relaxed cell).
- **Stoichiometric batched GPU `ChebFD`.**
  For high-contrast nanocrystals and multi-million-atom trap supercrystals where `FFT-VCA` preconditioning degrades, batched Chebyshev filter diagonalization (`solve_chebfd`, `find_qd_band_edges_stoichiometric`) uses exact stoichiometric electron counting ($N_{\mathrm{occ}} = 8 N_{\mathrm{anion}}$ or $2 N_B + 8 N_X$), orbital-character interband checks, and TRIM Kramers/even-count certification.
  Across Track A3 benchmarks, `ChebFD` converges `32/32` single QDs (`3` to `10 nm`), `12/12` cubic perovskite nanocubes (`1.8` to `8.2 nm`), `7/7` core/shell curves, `7/7` 3D QDSLs, and `4/4` 2D QDSLs to `4.25e-10` to `4.44e-7 eV` residuals, and extracts 6 exact trap eigenstates in a `16.78M`-atom (`167.8M`-orbital) supercrystal in `776.2 s` and `33.50 GiB` VRAM (`3.15e-7 eV` residual, `1.31e-13 eV` Kramers splitting, `93.7%` trap-core hole weight).
  For moderate-contrast periodic supercells up to `85,184` atoms (`n = 22`), `c128` `FFT-VCA` shift-invert reaches `7.15e-7 eV` (`67,000x` sharper than folded-spectrum `LOBPCG`).

### 3. Fixing spectral dilution, optical ringing, and 3D continuum fermion doubling

Large-scale tight-binding and continuum solvers can return numerically plausible curves that hide physical failures.
In dense `HgTe/CdTe` CQD matrix supercrystals where `83.2%` of atoms belong to wide-gap CdTe barriers, global KPM DOS inflates the apparent band gap by `2.33x` (`1.028 eV` instead of the true `0.442 eV` QD gap).
Short time-domain Kubo windows introduce negative sub-gap ringing, and collocated 3D finite-difference 8-band Kane grids produce in-gap Nyquist spurious eigenstates carrying `99.985%` high-momentum weight even when parameters pass continuum ellipticity tests.

`kane3d` enforces explicit physical convergence gates across all three regimes:

- **Fused `float64` KPM and core-projected LDOS.**
  Warp-level `float64` moment reductions inside `complex64` CUDA Chebyshev kernels produce strictly `0` negative DOS points across `n = 22` to `256` (`31.55 s/vec` at `134.22M` active atoms on A100-40GB, `20.60 GiB` VRAM).
  An automated pure bulk `HgTe` negative control (`2.10M` atoms) returns `0.0000 eV` (`is_true_gap = False`).
  Projecting LDOS onto the `22.61M` `HgTe` core atoms recovers the `0.4522 eV` ordered gap (within `10.2 meV` of the exact `0.442 eV` unit-cell `ChebFD` gap) and resolves a `-94.1 meV` Lifshitz disorder redshift (`0.3581 eV`) at `10%` size polydispersity.
- **Window-converged 4-vector TBPM Kubo optics, `Hutch++` transport, and $\mathcal{O}(\sqrt{M})$ adjoints.**
  Dynamic time-window sizing enforces Gaussian decay $W(t_{\max}) \le 10^{-3}$ and room-temperature Fermi smearing ($T_{\mathrm{eff}} = 300.0\,\mathrm{K}$, $\sigma_f = 25.85\,\mathrm{meV}$).
  Raw unclipped negative absorption stays at `0.00%` to `0.03%` on `56.62M`-atom matrix arrays (`515` to `517 s`, `17.46 GiB`, monotonic Urbach tail broadening `E_U = 47.6`, `66.0`, `77.5 meV`), `0.00%` on `134.22M`-box block-sparse arrays (`597.9 s`, `15.62 GiB`), and `0.13%` on `16.78M`-box 20-orbital rocksalt `PbS`.
  For DC transport and exact sum-rule auditing, linear-in-$M$ `Hutch++` reduces trace-estimation MSE by `76.4x`, resolves a `12`-decade insulating DC gap (`6.68e-10` vs. `555.2 S/cm`) and `1S-1P` minigap (`3.81 S/cm`) on a 3D QDSL, matches exact dense optics to `0.492%`, and satisfies the exact lattice optical $f$-sum rule to `7.97e-4`.
  Checkpointed Chebyshev reverse-mode differentiation stores $\mathcal{O}(\sqrt{M})$ states (`45` checkpoints for `M = 512`, `11.38x` memory saving) and matches 3D atomistic finite-difference gradients to `7.37e-10`.
- **Spurious-free 3D plane-wave Burt-Foreman $\mathbf{k}\cdot\mathbf{p}$ with `MF-FFT`.**
  Expanding 3D 8-band Kane wavefunctions in a spherical plane-wave basis eliminates lattice fermion doubling by construction.
  Dense JAX `c64_ritz128` scales through `M = 7` (`dim = 11,352`, `12.041 s/k`, `9.63 GiB`, `0.0022%` outer-shell weight) with degeneracy-safe `safe_eigh` autodiff, while dense `c128` hits live `OOM` at `M = 7` on a `22.0 GiB` NVIDIA L4.
  Matrix-free `MF-FFT c128` breaks that wall, solving `M = 8` (`dim = 16,872`) in `20.85 s/k` and `1.50 GiB` VRAM (versus `4.24 GiB` for one dense matrix alone) with `8.17e-10 eV` residual, `2.22e-16 eV` Kramers splitting, and `0.0004%` outer-shell weight.

### 4. Symmetry-preserving multiscale downfolding and tamper-evident handoff

Device-scale CQD arrays containing `10,000` disordered nanocrystals represent `33.54M` physical zincblende atoms at $R = 3\,\mathrm{nm}$ (`79.50M` at $R = 4\,\mathrm{nm}$), making self-consistent 3D Poisson-Schrödinger iterations intractable in raw atomic orbitals.
Naively cutting isolated dot basis functions severs inter-dot necks and introduces large hybridization errors.

Track B solves this compression problem with explicit mathematical and runtime guards:

- **Overlapping Wannier-patch Löwdin/Schur downfolding with cut-bond rejection.**
  An automated Loop-2 falsification guard (`check_cut_bond_boundary_weight`) rejects any disjoint partition whose boundary weight exceeds `5%`.
  On a 3D `256`-atom necked `HgTe/CdTe` dimer, the guard rejects naive disjoint cuts (`45.23%` cut weight), whereas overlapping dot-plus-neck patches drive cut weight to `0.0%` and yield `0.2478 meV` band MAE with `1.39e-16 eV` Kramers splitting (`0.0286 meV` trimer MAE on a 14-dot spinor superlattice).
- **Real-atomistic $SU(2) \times \mathcal{T}$ quaternion `LoRA` with `KV-Cache` and live `MoE` fallback.**
  Trained directly on `22` real 3D atomistic Wannier-patch dimers (`38.44 s` dataset build, `0.071 s` fit, `1.40 meV` held-out validation MAE), the quaternion surrogate preserves Hermiticity (`0.0` error) and Kramers time-reversal symmetry (`1.39e-17` error) structurally.
  It assembles a `20 x 20 x 25 = 10,000`-QD superlattice (`D_eff = 40,000`, `8,385x` Hilbert-space compression, `1.12M` nonzeros) in `21.42 s` on CPU with a `98.79%` quantized `KV-Cache` hit rate and `28` live exact-Schur `MoE` fallbacks for out-of-distribution defects.
- **3D FFT Poisson-Schrödinger, strictly blind Hybrid `QTT`, and SHA-256 `bundle.v2`.**
  Anderson-mixed 3D FFT electrostatics converges a gated `22 x 22 x 21 = 10,164`-QD array in `21` iterations (`351.4 s` on a Tesla T4 GPU, `3.05e-7 V` residual).
  `HybridQTTSparsePotential.from_total_potential` compresses smooth multiscale potentials by `111.5x` to `210.1x` and automatically separates `1%` discrete point defects without oracle indices (`36.53x` byte compression, `8.29e-12` relative error).
  `export_cqd_transport_bundle` writes real compressed subarrays (`64` QDs, `288` edges) into `kane3d.bundle.v2` with verified SHA-256 digests, Hermiticity, and Kramers invariance.

## Candid comparison of `kane3d` v2.1.0 against eleven peer codes

Every electronic-structure package optimizes for a distinct physics regime and hardware architecture.
Table 1 compares `kane3d` v2.1.0 directly with eleven established open-source, academic, and commercial packages, stating core methodology, genuine strengths, and candid tradeoffs for every tool including `kane3d`.

| Package (License / Target Hardware) | Core idea and methodology | Benefits and strengths | Shortcomings and tradeoffs |
|---|---|---|---|
| **`kane3d` v2.1.0** (MIT / Single NVIDIA GPU + CPU) | Unifies spurious-free 3D plane-wave Burt-Foreman 8-band Kane $\mathbf{k}\cdot\mathbf{p}$ (`MF-FFT`, JAX AD) with Track A zero-CSR 2-bit GPU tight-binding (`ZB` 2-anion, `RS`, $Pm\bar{3}m$, $B^3$ void skipping, `int8` Eshelby strain, fused-`f64` KPM, 4-vec Kubo, `Hutch++`, stoichiometric `ChebFD`) and Track B Wannier-patch Schur + quaternion `LoRA` + 3D FFT Poisson-Schrödinger. | Fits `134.2M` active (`262.1M` box ZB, `119.4M` box `CsPbBr3`) atoms on one workstation GPU; solves `16.78M`-atom interior eigenstates via `ChebFD`; covers 19 DOI-verified cards plus custom JSON cards; builds `10,000`-QD multiscale arrays with electrostatics; enforces 532 automated Loop 1 to Loop 3 and Studio tests and SHA-256 bundles. | Large-scale GPU strain (`>10^6` atoms) uses scalar radial `int8` Lamé-Eshelby scaling rather than full non-affine 3D Keating VFF (full VFF runs on CPU); GPU stencils cover cubic ZB, RS, and $Pm\bar{3}m$ only (no wurtzite or $Pnma$, no RS void skipping yet); single-GPU only (no multi-GPU `NCCL`); large-scale Kubo optics are single-particle without CI/BSE excitons; no built-in NEGF transport or magnetic Landau-fan solver; narrow-window `c64` `FFT-VCA` FEAST fails certification when GMRES caps at 60 iterations; `QTT` ranks saturate on uncorrelated white noise. |
| **`NEMO 3-D`** (LGPL / Distributed MPI HPC clusters) | Matrix-free MPI `sp3d5s*` empirical tight-binding paired with distributed atomistic Keating VFF relaxation and MPI Lanczos or folded-spectrum interior eigensolvers. | Proven at `52M` atoms (`1.04B` active `sp3d5s*` orbitals) and `64M`-atom real 3D Keating VFF including full bond-angle and onsite strain perturbations; mature benchmark reference for epitaxial III-V and Si/Ge quantum dots. | Requires multi-node MPI clusters rather than a single GPU; legacy C/MPI workflow with no Python/JAX autodiff; no linear-scaling KPM/Kubo optical or DC response for `10^8`-atom disordered CQD supercrystals; no multiscale `10,000`-QD Poisson-Schrödinger compression. |
| **`NEMO5`** (Academic / Distributed MPI HPC clusters) | Multiscale semiconductor TCAD suite uniting continuum $\mathbf{k}\cdot\mathbf{p}$, atomistic `sp3d5s*` tight-binding, Keating VFF strain, 3D Poisson-Schrödinger, and open-boundary NEGF transport. | End-to-end industrial and academic nanodevice modeling from atomistic band structure through self-consistent 3D electrostatics to ballistic and scattering NEGF currents. | Non-OSI academic distribution; heavy C++/MPI cluster stack; lacks single-GPU zero-CSR void-skipping CQD stencils, cubic perovskite or CQD surface-chemistry libraries, and differentiable JAX or Chebyshev inverse design. |
| **`OMEN`** (Academic / Supercomputer MPI + GPU) | Full-band atomistic `sp3d5s*` tight-binding NEGF quantum transport engine parallelized across MPI and GPU accelerators up to `1.44 Pflop/s`. | Unmatched scale for full-band open-boundary quantum transport, ballistic transistors, and electron-phonon dissipative device simulation across multi-million-atom channels. | Closed academic distribution oriented toward supercomputing clusters; not built for single-GPU colloidal nanocrystal optical spectroscopy, linear-scaling KPM/LDOS on `10^8`-atom supercrystals, or continuum 3D PW $\mathbf{k}\cdot\mathbf{p}$. |
| **`PESCAN`** (Academic / Distributed MPI HPC clusters) | Plane-wave empirical pseudopotential method (EPM) with real Keating VFF relaxation, folded-spectrum conjugate gradient (`>10^6` atoms), and many-body configuration-interaction (CI) excitons. | Captures continuum-like atomic potentials without tight-binding orbital basis truncation and computes full many-body CI excitonic fine structure, biexcitons, and multi-exciton Auger physics. | Limited to roughly `10^6` atoms on distributed MPI clusters; folded-spectrum CG is costly for dense interior spectra; no single-GPU `10^8`-atom supercrystal optics or multiscale device-array pipeline; non-permissive academic license. |
| **`KITE`** (GPL-3.0 / Shared-memory OpenMP CPU nodes) | Matrix-free C++/Python Chebyshev KPM engine over arbitrary user-defined tight-binding lattices, implementing DOS, LDOS, linear and nonlinear optical susceptibilities, and Kubo-Bastin/Hall DC conductivity. | Scales to multi-billion orbitals (`3.6B` atoms demonstrated on large-memory CPU nodes); supports arbitrary lattice symmetries, nonlinear optical response, and transverse Hall/topological conductivities. | CPU-only execution (no CUDA GPU kernels); spectral KPM only with no interior eigensolver (`ChebFD`, Lanczos, or FEAST) for explicit wavefunctions; no built-in 3D VFF/Eshelby strain, semiconductor parameter library, or multiscale Poisson-Schrödinger electrostatics. |
| **`TBPLaS 2.0`** (BSD-3 / Multi-core CPU, MPI, and CUDA GPU) | General-lattice tight-binding propagation method (TBPM) with Cython, MPI, and NVIDIA CUDA GPU backends scaling to multi-billion orbitals, paired with sparse Lanczos/FEAST solvers and Berry/Chern diagnostics. | Flexible Python API covering arbitrary crystal symmetries (including twisted 2D materials and quasicrystals), multi-node MPI plus GPU propagation, Kubo optics/DC, and exact sparse diagonalization. | Lacks $B^3$ block-sparse void skipping for porous vacuum-pored CQD films; no built-in continuum 3D PW $\mathbf{k}\cdot\mathbf{p}$; no integrated Eshelby/VFF strain or core/shell surface-passivation chemistry; no Track B Wannier-patch/`LoRA` multiscale electrostatics. |
| **`GPUQT`** (GPL-3.0 / Single and multi-GPU CUDA) | Linear-scaling quantum transport (LSQT) CUDA code computing Green-Kubo velocity-autocorrelation and Einstein mean-square-displacement DC conductivity on arbitrary real-space neighbor lists (`>10^7` sites). | Directly ingests MD-relaxed, amorphous, or heavily distorted atomistic structures without regular crystal-grid assumptions, and supports multi-GPU scaling. | Explicit neighbor-list storage limits per-GPU atom capacity compared with zero-CSR bit-stencils; time-evolution transport only with no interior eigensolver, no 3D $\mathbf{k}\cdot\mathbf{p}$, no Kubo optical absorption suite, and no multiscale electrostatics. |
| **`Kwant`** (BSD-2 / CPU sparse and MUMPS) | Python quantum-transport framework assembling sparse tight-binding and symbolic `kwant.continuum` finite-difference Hamiltonians for scattering-matrix (MUMPS), Green's function, and CPU KPM calculations. | Gold standard for mesoscopic multi-terminal Landauer-Büttiker scattering, arbitrary lead attachments, topological transport prototyping, and accessible Python modeling. | Explicit CPU CSR assembly and sparse direct LU (`MUMPS`) constrain 3D atomistic systems well below `10^7` orbitals; no GPU matrix-free stencils; no 3D elastic strain or semiconductor parameterization; finite-difference `kwant.continuum` requires manual fermion-doubling mitigation in 3D Kane models. |
| **`pybinding`** (BSD-2 / C++-backed CPU CSR) | Python tight-binding model builder backed by C++ CSR matrices with ARPACK, FEAST, and KPM solvers plus user-defined strain and electromagnetic fields. | Clean, concise Python geometry and modifier syntax for rapid prototyping of 2D/3D tight-binding flakes, ribbons, and strained nanostructures. | Explicit CSR storage hits the memory wall far below `10^8` atoms; CPU-only solver backends; no built-in 3D 8-band Kane $\mathbf{k}\cdot\mathbf{p}$, no VFF/Eshelby elasticity, and no self-consistent electrostatics. |
| **`kdotpy`** (GPL-3.0 / CPU + CuPy GPU) | Finite-difference 8-band Kane $\mathbf{k}\cdot\mathbf{p}$ solver targeting 1D quantum wells, 2D strips/ribbons, and 3D bulk zincblende crystals with magnetic fields, Landau fans, optical transitions, and Hartree self-consistency. | Authoritative HgTe/CdTe parameter curation, exact magnetic-field Landau-level dispersion, optical magneto-absorption, and self-consistent Hartree electrostatics with CuPy GPU support. | Focused on 1D/2D confined geometries and 3D bulk rather than full 3D confined nanocrystals or supercrystals; no atomistic tight-binding engine, no 3D Eshelby strain, and no JAX autodiff inverse design. |
| **`nextnano`** (Proprietary / Commercial and academic workstations) | Comprehensive 3D semiconductor device simulation suite integrating 3D 8-band $\mathbf{k}\cdot\mathbf{p}$, 3D elastic strain, empirical tight-binding, 3D Poisson-Schrödinger, NEGF transport, and configuration-interaction (CI) excitons. | Broad, vetted semiconductor material database, coupled 3D continuum/electrostatic/NEGF workflows, multi-exciton CI solver, and polished GUI for industrial and academic device teams. | Proprietary closed-source license; CPU-centric finite-difference/finite-element solvers rather than single-GPU zero-CSR `10^8`-atom CQD stencils; no open JAX or Chebyshev reverse-mode autodiff; no open automated verification or SHA-256 bundle infrastructure. |

## When to use `kane3d` versus a peer tool

Use Table 2 to pick the right tool for a specific physical problem and compute budget.

| Target simulation task | Recommended tool | Concrete technical reason |
|---|---|---|
| `10^7` to `2.6 x 10^8`-atom disordered zincblende, rocksalt, or cubic perovskite CQD supercrystal DOS, core-LDOS, and linear optical absorption on one GPU | **`kane3d` v2.1.0 (Track A1/A2)** | Zero-CSR 2-bit stencils, $B=4$ void skipping (`62.3%` VRAM saved), fused-`f64` KPM (`0` neg DOS), and window-converged 4-vec Kubo fit on one 22 to 40 GiB GPU. |
| Exact band-edge eigenstates and optical dipoles of `1.8` to `10 nm` QDs, 2D/3D QDSLs, or `16.78M`-atom trap supercrystals on one GPU | **`kane3d` v2.1.0 (Track A3 `ChebFD`)** | Stoichiometric electron counting, TRIM Kramers certification, and GPU `c128` Rayleigh-Ritz avoid intraband lock-on and folded-spectrum stalls. |
| Spurious-free 3D 8-band Kane $\mathbf{k}\cdot\mathbf{p}$, 3D Eshelby strain, and gradient-based inverse design | **`kane3d` v2.1.0 (PW + `MF-FFT` + JAX)** | Spherical plane waves eliminate collocated FD fermion doubling (`0.0004%` outer-`k` at `M=8`), and `safe_eigh` gives NaN-free gradients through Kramers/quartet degeneracies. |
| Self-consistent 3D electrostatics and transport-ready effective Hamiltonians for `10,000`-QD disordered arrays | **`kane3d` v2.1.0 (Track B)** | Overlapping Wannier-patch Schur downfolding (`>5%` cut-bond guard), $SU(2)\times\mathcal{T}$ `LoRA`/`MoE`, 3D FFT Poisson-Schrödinger, and SHA-256 `bundle.v2`. |
| `10^7` to `5 x 10^7`-atom III-V or Si/Ge eigenstates with full 3D non-affine atomistic Keating VFF on an MPI cluster | **`NEMO 3-D`** | Runs full 3D bond-angle and onsite Keating VFF (`64M` atoms) and `52M`-atom `sp3d5s*` MPI Lanczos, whereas `kane3d` GPU strain is scalar radial Lamé-Eshelby. |
| Open-boundary atomistic ballistic or electron-phonon dissipative NEGF transistor transport | **`OMEN`** or **`NEMO5`** | Full-band atomistic NEGF with scattering and self-consistent device electrostatics; `kane3d` does not include an internal NEGF solver. |
| Many-body CI exciton fine structure, biexcitons, or Auger rates in `<10^6`-atom single nanocrystals | **`PESCAN`** or **`nextnano`** | Full atomistic configuration-interaction (CI) excitonic vertex corrections, whereas `kane3d` offers single-particle Kubo optics plus Brus/direct exciton post-processing. |
| 1D HgTe quantum-well or 2D ribbon Landau fans and magneto-optics in an external magnetic field | **`kdotpy`** | Native magnetic-field Landau-level discretization and Hartree self-consistency for 1D/2D topological heterostructures. |
| Arbitrary multi-terminal mesoscopic Landauer-Büttiker scattering matrices and leads | **`Kwant`** | Direct scattering-matrix and Green's-function machinery for arbitrary lead geometries without manual boundary assembly. |
| Amorphous, polycrystalline, or MD-relaxed real-space DC quantum transport on GPUs | **`GPUQT`** | Native neighbor-list GPU LSQT handles arbitrary non-crystalline atomic coordinates across single or multiple GPUs. |
| Arbitrary-lattice (wurtzite, twisted 2D, quasicrystal) multi-billion-orbital propagation or nonlinear/Hall optics | **`TBPLaS 2.0`** or **`KITE`** | General lattice definitions (`TBPLaS 2.0` on MPI/CUDA with Berry/Chern; `KITE` on shared-memory CPU with nonlinear optics and Kubo-Bastin Hall response), whereas `kane3d` GPU stencils currently target cubic ZB, RS, and $Pm\bar{3}m$. |

## Reproducibility command

Regenerate Figure 5 directly from the archived benchmark outputs in `benchmarks/v2_1_outputs/` with:

```bash
.venv/bin/python scripts/generate_methodology_scheme.py
```
