# Changelog

All notable changes to `kane3d` are documented here.

## 2.6.1rc4

- Connect **Run Simulation** to local CPU solvers for ten built-in presets. Show progress, elapsed time, cancellation and numerical warnings.
- Add **Results** with model-specific charts and CSV, JSON, PNG and printable reports. Store inputs and results in a local **History** for reopening, editing and comparing runs.
- Ship a versioned Windows installer and shortcuts. Keep uploaded coordinates available for preview and separate the quick material readout from computed results.

## 2.6.1rc3

- Preserve v1 defaults for null fields and provide an explicit v1 path for legacy simulation files.
- Make the Windows memory query available to spawned v1 solver workers.
- Require a visible CuPy runtime for GPU selection. Separate historical Studio benchmarks from current capabilities.

## 2.6.1rc2

- Restore 33 package exports, the Studio port check and legacy device arguments.
- Route three v1 commands and unmodified scripts through a separate v1 installation.
- Keep the v2 physics and caches separate from legacy workflows.

## 2.6.1rc1

- Restore field reversal for PbS and PbSe with a transverse orbital moment. Recompute finite-field results with fresh caches.
- Warn that screening bases through 64 share the same nodes.
- Add a block-sparse rocksalt operator and expose its public constructors. Reject incorrect packed lengths before skipping empty blocks.
- Validate real terminal data and flux balance. Check low-precision Hamiltonians for poles decoupled from the contacts.
- Add an atom-to-pixel file exporter with local noise, physical domain and absorption checks. The JSON manifest commits the pair. Require explicit box atom counts when using solver objects.
- Rename the transport report method to 'to_photodiode_tcad_handoff' with the corresponding updated schema. See docs/migration.md for API changes since v1.

- Keep Q4 and Q5 as diagnostic controls. The older gain and optical switching interpretations are withdrawn. A2 remains a negative prediction benchmark.
- The archived discovery script refuses current certification. Its explicit archival mode checks historical file consistency only.

## 2.6.0

- Warn on screening grids. Add resonance-refined integration for supported voltage and dephasing probes.
- Add common contact bounds and differential energy responses. Include an independent dense eight-dot example.
- Introduce an optional two-terminal phonon calculation. Its bath and boundary conditions differ from the voltage-probe example.
- Keep A2 as a negative benchmark. Retire the absorption enhancement and light switching interpretations.


- Resolve near ties when ordering the expression search. Algebraically proportional candidates could differ by one floating-point rounding step in absolute correlation. This changed the parents of later expressions, even when Windows and Linux read identical training records.
- Use the comparison key only for ordering. Keep all observations, physical tests, training eligibility, predictions and audit thresholds at their original precision. A formula with a nonpositive prediction still fails the logarithmic predictive audit. Existing reports retain their original formulas.
- The executable screening, scattering, band and optical models are unchanged from RC8. See the [prediction audit](docs/prediction.md) for the populations used by the A2 example.

## 2.6.0rc8 · private candidate

- Add `kane3d gamma`, a compact optical and gap-slope example for six HgTe masks. The wheel includes the projected derivative matrices and their source identifiers.

- Use singular values between local multiplets in the trap-assisted classical model. The previous entrywise rule depended on the choice of degenerate eigenvectors. Expect changed results in trap-containing columns. Keep the original wheel with historical reports.
- Compute side-branch voltage drops by a cut equation. This avoids overflow when a weak branch lies in parallel with a conducting path.
- Record the trap model in discovery reports, paired runs, width tests and voltage controls. Add regression tests against rotations and high-precision network elimination. See [classical transport](docs/classical.md) for the definitions.

## 2.6.0rc7 · private candidate

- Match a discovery sample with `paired --stream discover`. The default normal stream and paired transport equations are unchanged. Both commands report the stream and the Hamiltonian digest.
- Replace the historical Q4 coherence-weighted gain with per-site spectra, an FFT Lanczos solve, full residuals and an independent loss balance. Remove the Q5 switching count. Check two local gaps at all eight momenta by harmonic diagonalization and an exact rotating frame.
- Sample thermal momenta directly in Q1. Correct the histogram origin and check all four analytic branch probabilities in Q2. Check acoustic modes and stability in Q3. Identify the separate cooling model for Q6.
- Check Q7 against the exact finite-record mean spectrum of the assumed classical process. Report a sampled reversal threshold for Q10 and individual realizations in the slab screen.
- Require CuPy when the CLI selects `--dynamics-backend gpu`. Include optional conservation verdicts in the exit code. See [schema changes and limitations](docs/dynamics.md) before migrating analysis scripts.

## 2.6.0rc6 · private candidate

- An exact dimer callback may omit velocity blocks. Missing terms now contribute zero. On an implicit 3D grid the onsite correction follows the same bond axis as its longitudinal hopping. Explicit-edge calculations retain all three components.
- Limit temporary predictions to batches, apply real polynomial weights to paired real and imaginary columns, and write distinct blocks into scalar CSR storage. Preserve the order of sums for repeated edges. Retain the five-second 10,000-dot test.
- Add an optional test of the HgTe valence doublet under displacement from M. Check projected derivatives, occupation counts on either side, residuals and agreement between independent CPU and GPU solutions. The accompanying source examples use the response extra.

## 2.6.0rc5 · private candidate

- Use a two-channel specialization of the CUDA screening kernel for one-dot cross sections. Cache the general and narrow kernels separately on each device. The measured time still includes initial compilation.
- Check the source distribution and synchronize the version in project metadata. Keep the legacy manuscript text used by historical checks under benchmarks/archive_v24.
- Add independent checks of polarity in the PbS control, band counts at adjacent energies and direct reconstruction of the confined states.

## 2.6.0rc4 · private candidate

- Recompute a failed reciprocal scattering node with a pivoted dense factorization at the identical energy. Keep both residuals, verify the inverse and incident flux from each contact, and stop on an unresolved failure. Do not change the integration tolerances or the historical scores.
- Reuse flat electrostatic sampling indices and split large CPU probe matrices into disjoint row blocks. Set `probe_workers=1` for a serial solve. Both paths use the same summation order for the density and moments.
- Add an independently checked current decomposition, a circuit identifiability bound, finite-bias controls and a strict two-device replay. The release report distinguishes computations made with each candidate.

## 2.6.0rc3 · private candidate

- Use one safeguarded circuit solve for scalar and batched pinhole counts. Remove the low-voltage clipping that could violate the contact limit. Verify the voltage residual and keep converged entries fixed.
- Sum the discrete Poisson mixture for all mesa areas. Replace the five-node approximation and fixed cutoff with a bounded tail and check both quantile probabilities. Reject a zero-current log observable.
- Apply the quantum weight symmetrically. Report the finite search as an upper bound. An identical A1 pair previously produced a spurious above-threshold B2 distance. Replaying checkpoints still compares recomputed results and stops on drift. Keep old campaigns with their original version.
- Compare both numerical fixes with scalar root finding, independent branch evaluations and direct Poisson probabilities. Recompute any device-protocol scores used in a new analysis. The paired transport Hamiltonian and its thermal integration are unchanged from rc2.

## 2.6.0rc2 · private candidate

The earlier entries describe the claims and scope of their own releases. The 2.5.0 archive is a separate manuscript kit. This code continues the 2.4.0 source line.

- Add a matched-disorder experiment and an independent two-sector reciprocal Green function. Both bands feed the same floating terminals. Report signed current, fixed-profile thermal conductance, raw integrals, grid diagnostics, a classical null and the regularization scale.
- Verify coherent grids against a complex-pole thermal integral. A failed check keeps both answers. Classify successful transmitted weight by visits to symmetric and shared reservoirs and check the result after interchanging the contacts.
- Preserve weak probe links by positive elimination and omit only structurally isolated components. Correct the axial orbital field and retain an explicit convention for historical replays.
- Separate numerical validation from prediction. Preserve direct training samples, identify resampled batches, and report actual temperatures and backend choices. The 19 historical discovery rounds include failures. Their selected fits do not certify new samples.
- Use a symmetric positive covariance root for portable sampling. Add Windows path and encoding tests, a process-local CuPy configuration, a test fixture for the earlier reference code and wheel assets for Studio.
- Verify package files before starting the notebook or resuming a blocked GPU screen. Require a matching experiment configuration for each checkpoint.

The first candidate's locked transport experiment remains a separate record. The second candidate adds the coherent veto after a diagnostic found shared grid misses. Its reruns use the original inputs and count as reproducibility checks.

## Historical versions

## v0.1.0

### Added
- The initial release provides a differentiable 3D 8-band Kane k·p and atomistic tight-binding engine.
- The Burt-Foreman plane-wave Kane8 Hamiltonian includes bulk inversion asymmetry and automatic ellipticity verification.
- The plane-wave implementation eliminates collocated finite-difference fermion doubling.
- The JAX GPU backend supports Eshelby elasticity, Pikus-Bir strain, and Kramers/quartet-safe eigendecomposition.
- The FFT-VCA bulk preconditioner and sp³d⁵s* Slater-Koster Hamiltonian provide scalable atomistic solves.
- Keating VFF relaxation and facet-selective ligand passivation model mechanics and surface chemistry.
- The inverse-design module supports differentiable 3D superlattice and quantum-dot optimization.
- Quantum geometry, topology, exciton, optics, and interop modules extend the simulation workflow.
- Loop-3 cross-code and experimental anchors verify the implementation.
- The YAML-driven CLI emits SHA-256 verified bundles and launches a bilingual Streamlit workbench.
- The 94-test suite and Colab GPU quickstart support validation and onboarding.

## v0.2.0

### Added
- The matrix-free bit-packed GPU zincblende stencil enables KPM/CheFSI at >100M atoms.
- The zero-inv_k Schur-complement GPU FFT-VCA accelerates large-scale atomistic solves.
- The GPU MF-FFT PW-Kane8 path accelerates plane-wave Kane8 simulations.

### Changed
- GPU execution paths now cover large-scale atomistic and plane-wave workflows.

## v1.0.0

### Added
- MkDocs API docs document the public modules and interfaces.
- The SciPost Physics Codebases Userguide describes reproducible workflows and benchmarks.
- Stable public API and release packaging support production use.
- Reproducibility and validation artifacts accompany the stable release.

### Changed
- The differentiable Kane and tight-binding engine is promoted to a stable 1.0 release.


## v2.0.0

### Added
- **Multi-Material Bulk SK Library (`hamiltonians.materials_library`)**: 16 DOI-verified Zincblende (`HgTe`, `CdTe`, `HgSe`, `CdSe`, `ZnSe`, `ZnS`, `InAs`, `GaAs`) and Rocksalt (`PbS`, `PbSe`, `PbTe`) parameter cards (`sp3s*`, `sp3d5s*`, `sp3` + SOC) with custom `from_dict`/`from_json` API and bulk $\Gamma/X/L$ band-edge certification.
- **Track A1 — 2-Bit QD/QDSL + Rocksalt + Block-Sparse Void-Skipping + `int8` VFF Strain CUDA Engine (`gpu_tb.stencil_cuda`, `stencil_rocksalt_cuda`, `qd_geometries`, `block_sparse_stencil`)**: 2-bit vacuum/core/shell/ligand passivation encoding, 6-NN + 12-NNN Rocksalt CUDA stencil, $8\times 8\times 8$ block-sparse void-skipping stencil (`53–80%` VRAM saving, scaling to `191M` box-equivalent atoms on a single 22.5 GiB GPU), `int8` quantized Keating VFF Harrison bond strains (`4 B/cell`), FlashAttention-style SRAM-tiled fused `float64` Chebyshev kernel, batched `spMMVM`, and zero-memory exact velocity operator $v_\alpha = i[H, r_\alpha]$.
- **Track A2 — Batched GPU `ChebFD`, 4-Vector TBPM Kubo Optical Absorption, `Hutch++` Kubo–Bastin DC & $\mathcal{O}(\sqrt{M})$ Checkpointed Adjoints (`gpu_tb.chebfd_gpu`, `kubo_optical_gpu`, `kubo_hutchpp`, `cheb_adjoint`)**: Lanczos spectral bounds (`~2×` tighter than Gershgorin), converged multi-million-atom interior eigensolver with optical dipoles and IPR, strictly 4-vector linear-response optical absorption $\mathrm{Re}\,\sigma_{xx}(\omega)$ up to `134.2M` box-equivalent atoms, variance-reduced `Hutch++` with Loop-2 flat-spectrum fallback, exact optical $f$-sum rule certification, and $\mathcal{O}(\sqrt{M})$ checkpointed Chebyshev reverse-mode `AdamW` inverse design.
- **Track B — Amortized Multiscale Engine (`multiscale.wannier_patch`, `lora_dimer_tb`, `qtt_hybrid`, `electrostatics.poisson_3d`, `io.transport_export`)**: Overlapping periodic Wannier-patch Schur downfolding (with Loop-2 `>5%` cut-bond falsification guard), $SU(2)\times\mathcal{T}$-equivariant quaternion `LoRA` dimer surrogate + `KV-Cache` + `MoE` routing (assembling `10,000`-QD / `10^8`-atom-equivalent arrays in ~1.4 s), self-consistent 3D FFT Poisson–Schrödinger solver (`10,164`-QD gated superlattice), Hybrid QTT + sparse defect compression, and SHA-256 `kane3d.bundle.v2` transport export.

### Fixed (All 7 Post-v1.0 Audit Findings Resolved)
- Eliminated misleading KPM bulk-HgTe gap threshold artifact via Lanczos bounds and zero-gap-honest valley diagnostics (`0.000 eV` on pure bulk HgTe); made Fig. 2(c) gap shading strictly data-driven.
- Replaced unconverged `P2B` CheFSI with certified batched GPU `ChebFD` (`<1e-6` to `<1e-8 eV` residuals, exact Kramers doublets).
- Wired `keating_vff_relax` relaxed coordinates, `apply_facet_ligand_passivation`, and `periodic=(False,False,False)` vacuum carving directly into `AtomisticSKModel`.
- Fixed empty-window FEAST ghost-state bug in `fft_vca_gpu.py`, unified `PlaneWaveKane8` `force_fft` parity to `<1e-15 eV` with JAX, corrected `M=7`/`M=8` dimensions (`11,352`/`16,872`) and exact CSR memory accounting (`435.9 GB c64 / 604.0 GiB c128`), and directly benchmarked dense JAX `M=7` on L4 GPU.
- Eliminated `3×` unfused KPM overhead and `float32` negative Jackson DOS points via fused `float64` CUDA warp reductions.

## v2.1.0

### Added
- **Cubic $Pm\bar{3}m$ Halide Perovskite GPU Stencil & Cards (`materials_library`, `gpu_tb.stencil_perovskite_cuda`)**: Verbatim Nestoklon et al. (2023) `CsPbBr3`, `CsPbI3`, and `CsPbCl3` $sp^3d^5s^*+\mathrm{SOC}$ parameter cards ($\le 0.04\,\mathrm{meV}$ bulk $R$-point parity) and `MatrixFreePerovskiteStencil` (4-site $BX_3$ lattice, native `B=4` block-sparse void skipping up to `119.44M` box-equivalent $ABX_3$ / `45.71M` active $ABX_3$ / `39.34M` active $BX_3$ atoms in `29.14 GiB` live A100-40GB VRAM and `77.3 s`, `8.61e-17` `c128` CSR parity for matvec and `1.25e-16` for velocity).
- **2D Square & Honeycomb QDSL Builders (`gpu_tb.qd_geometries`)**: Added `square_2d` and `honeycomb_2d` QDSL builders validated against Kalesaki et al. (*PRB* 2013, *PRX* 2014) `PbSe` and Beugeling et al. (*Nat. Commun.* 2015) `HgTe` 2D superlattices.
- **True Two-Anion Zincblende GPU Core/Shell Support (`stencil_cuda`, `block_sparse_stencil`)**: Full $3\times 3$ `(an_code, cat_code)` bond table and distinct shell-anion onsite blocks enable exact `CdSe/ZnS` core/shell GPU simulations at `0` extra VRAM bytes and `<2e-16` (`c128`) CSR parity (`0%` VBO error).
- **Stoichiometric Band-Edge Solver, TRIM Kramers Guard & Brus Exciton Post-Processor (`chebfd_gpu`, `observables.auger_and_exciton`)**: Added `stoichiometric_electron_count`, `find_qd_band_edges_stoichiometric`, `verify_interband_edges`, TRIM even-state/Kramers certification, and `compute_brus_exciton_correction` (Brus 1984).
- **Core-LDOS KPM Gap Estimation & Dynamic Kubo Convergence (`kpm_and_chefsi`, `kubo_optical_gpu`)**: Added `estimate_core_ldos_gap` (with local Jackson resolution $\Delta E(E)$) and `recommended_kubo_params` enforcing $W(t_{\max}) \le 10^{-3}$, $T = 300\,\mathrm{K}$ Fermi smearing ($\sigma_f \le 30\,\mathrm{meV}$), and $<1\%$ unclipped sub-gap positivity.
- **Zero-Drift Release Gates (`scripts/verify_v21_predicates.py`, `scripts/lint_manuscript_vs_json.py`, `scripts/verify_release_v21.sh`)**: Executable `P1`–`P10` falsification suite, manuscript-vs-JSON consistency linter, and `482`-test suite across 24 test modules.

### Fixed (All 13 Post-v2.0 `/interrogate` Findings + 9 Wave S1–S3 Live Bugs Resolved)
- Eliminated `HgTe` `1S_e -> 1P_e` intraband lock-on and `2.22×` mass contradiction by pairing stoichiometric electron counting with `HgTe_sp3d5s_star` (Allan & Delerue 2012) and proper `sp3d5s*` anion passivation (`-5.5/+15.0 eV`), agreeing with Allan–Delerue (2012) and Continuum Anchor 2 within `<4%`.
- Fixed `CdSe/ZnS` zero-Sulfur GPU corruption via true 2-anion GPU stencils (`1.98e-16` live GPU CSR parity).
- Fixed all 3 continuum elasticity bugs in `build_analytic_radial_strain_q` (`t_shell=0` exact zero strain, exact Lamé–Eshelby radial stress continuity $\sigma_{rr}(R^+)/\sigma_{rr}(R^-) = +1.000000$, and honest `"int8 analytic Eshelby radial strain"` labeling).
- Fixed `PbTe` $sp^3$ surface-state pollution via `recommended_rocksalt_passivation` (`-4.0/+4.0 eV`, dropping surface weight from `56.5%` to `<15%`).
- Fixed Dense JAX `M=7` mid-gap band extraction (`sigma_eV=0.075` -> `eg_gamma = 0.1957 eV`, outer-$k = 0.0022\%$, live allocator telemetry `9.625 GiB`).
- Replaced synthetic Track B `LoRA`, oracle `QTT`, and dummy `bundle.v2` with real 3D atomistic Wannier-patch `LoRA` + live exact-Schur `MoE` fallback, strictly blind `HybridQTTSparsePotential.from_total_potential`, and real `4×4×4` subarray bundle export.
- Fixed Track A2 Bandpass `Hutch++` optical parity (`0.49%` L2 vs exact dense) and real 3D `sp3s*+SOC` `AdamW` inverse-design parameter recovery (`0.258%` max error).
- Fixed 2.000× perovskite Kubo cell-volume factor, MGS2 relative norm scaling, Ritz `P_c` guard, aliased GPU AXPY, local Jackson $\sqrt{1-x^2}$ factor, and `n=2` periodic bundle wrap caught during Wave S1–S3 auditing.
- Updated literature tables (`NEMO 3-D`, `NEMO5`, `OMEN`, `PESCAN`, `nextnano`, `TBPLaS 2.0`, `GPUQT`, `KITE`, `kdotpy`), standardized PDF Figures 1–6 with direct experimental & published TB overlays, and archived all live GPU parity numbers in JSON.

## v2.3.0

### Added
- **Multi-Physics Validation Suite (`kane3d.physics_cases`, `benchmarks/run_v23_physics_validation_cases.py`)**:
  - **Case 1 (`case1_hgte_fet_coherence`)**: 10-mode $SO(3)\times SU(2)$ equivariant HgTe QDSL miniband coherence crossover ($\eta = 8 \to 100\,\mathrm{meV}$, peak/valley $15.89\times \to 0.89\times$) and 3D Thomas–Fermi–Newton gated HgTe QDSL FET ($10{,}212.23\times$ pristine / $235.83\times$ defected ON/OFF, $-604.03\,\mu\mathrm{S/V}$ $1S_e$–$1P_e$ minigap transconductance dip).
  - **Case 2 (`case2_pbs_thermal_crossover`)**: Wills–Harrison thermal expansion + $L$-point $J_p(L) = 0.5704$ Fan–Debye–Waller size-dependent $dE_g/dT$ sign reversal in PbS QDs ($-0.071 \to +0.136\,\mathrm{meV/K}$ across $D = 2.5 \to 8.5\,\mathrm{nm}$) and $\langle 100\rangle/\langle 110\rangle$ polaronic mobility crossover ($\mu_{20\,\mathrm{K}} = 357.63 \to \mu_{300\,\mathrm{K}} = 24.8\,\mathrm{cm^2/Vs}$).
  - Case 3 models collective optics in a perovskite array. The isolated-site normalization and solver checks must be specified before interpreting the spectra. This example does not establish superabsorption.

### Fixed
- Restored strict Courant clamping (`max(0.002, 0.65 / max_rate)`) and contiguous batched BLAS `@` contractions (`5.6x` speedup) in 2nd-order cumulant time stepping, reducing `L2_photon_conservation` drift under $\sigma_E = 35\,\mathrm{meV}$ disorder from `6.26%` to `1.30e-5` (`0.0013%`).
- Upgraded 3D `dTWA` dipole convolutions to zero-allocation GPU `CuPy` `cuFFT` with runtime `libcufft` probing and exact NumPy fallback.

## v2.4.0

### Added
- **Zero-Fit Quantum-vs.-Classical Mesoscopic Discovery Engine (`kane3d.discovery`, `kane3d discover` CLI)**:
  - **Path A Comparator & 16-Level Crank–Nicolson AMS (`discovery.oracle`)**: Matched non-Hermitian Schur + thermal Büttiker quantum solver (`Oracle Q`) vs. 3D broken-neck Poisson–Kirchhoff / Beer–Lambert classical solver (`Oracle C`) across `HgTe`, `PbSe`, `PbS`, and `CsPbBr3` with `< 1e-10` unitarity/Kirchhoff gates, `c128` precision anchors (`1.77e-5` max drift across `145,920` Schur evaluations and `3.87M` GPU tail columns), clean `Zone A0` `PbS` $300\,\mathrm{K}$ Ohmic control ($1/G \propto L_z$ $R^2 = 0.999999$), and 16-level Crank–Nicolson Adaptive Multilevel Splitting (`2.22e-16` covariance defect, `98.9%` parity with $1.05\mathrm{M}$-column Monte Carlo).
  - The dimensionally constrained expression search remains available. The fitted A2 expression had 96.43% median relative error and log R² of −5.033 on three PbS holdouts. See [prediction limits](docs/prediction.md).
  - The minimax protocols compare simulated observations with a restricted family of defect models. The finite search gives an upper bound on minimum separation. A large result does not establish experimental separation.
  - Historical dynamics models include Auger, exciton transfer, phonons, telegraph noise and driven transport. Q4 and Q5 are retained as diagnostic controls. The corrected absorption ratio is 0.9415. The zero-drive Floquet control showed static zone folding and truncation. See [diagnostic limits](docs/dynamics.md).
