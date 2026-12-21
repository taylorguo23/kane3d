# Theory and Algorithms (`kane3d` `v1.0.0`)

`kane3d` unites a spurious-free Fourier plane-wave Burt–Foreman 8-band Kane $\mathbf{k}\cdot\mathbf{p}$ engine, periodic 3D cubic elasticity, a connectivity-certified three-path atomistic Slater–Koster tight-binding architecture (Paths P1, P2, and P3), a 3D disordered mesoscopic Peierls/Kirchhoff superlattice transport solver, and zero-fit literature envelope and Pecunia-2025 BLIP photodetector metrology.

---

## 1. Collocated Finite Differences and Fourier Burt–Foreman Kane Theory

### 1.1 Fermion doubling in collocated finite differences

A collocated central-difference derivative on a uniform grid with spacing $a$,

$$
D_a f_j = \frac{f_{j+1}-f_{j-1}}{2a},
$$

maps a plane wave $f_j = e^{ikja}$ to

$$
D_a e^{ikja} = i\frac{\sin(ka)}{a}e^{ikja}.
$$

Whereas the continuum derivative has symbol $ik$, the collocated symbol acquires an unphysical zero at the Brillouin-zone boundary $ka = \pi$. In three dimensions, tensor-product collocated stencils generate checkerboard fermion-doubling modes that pollute the semiconductor bandgap across sharp heterointerfaces.

### 1.2 Fourier plane-wave basis

Expanding the envelope spinor in reciprocal-lattice vectors $\mathbf{G}$,

$$
\psi(\mathbf{r}) = \sum_{\|\mathbf{n}\|\le M} c_{\mathbf{G}} e^{i(\mathbf{k}+\mathbf{G})\cdot\mathbf{r}},
$$

diagonalizes the spatial derivative operator exactly:

$$
-i\nabla e^{i(\mathbf{k}+\mathbf{G})\cdot\mathbf{r}} = (\mathbf{k}+\mathbf{G}) e^{i(\mathbf{k}+\mathbf{G})\cdot\mathbf{r}}.
$$

Because the symbol $\mathbf{k}+\mathbf{G}$ has no spurious Nyquist zeros, collocated fermion doubling is eliminated by construction and spherical cutoff truncation $\|\mathbf{n}\| \le M$ converges variationally.

### 1.3 Burt–Foreman 8-band Kane Hamiltonian and ellipticity

In the 8-band basis $\{|S\uparrow\rangle, |S\downarrow\rangle, |X\uparrow\rangle, |Y\uparrow\rangle, |Z\uparrow\rangle, |X\downarrow\rangle, |Y\downarrow\rangle, |Z\downarrow\rangle\}$, the continuum Hamiltonian reads

$$
H = H_0(\mathbf{r}) + H_{\mathbf{k}} + H_{\mathrm{BF}} + H_{\mathrm{BIA}} + H_\epsilon(\mathbf{r}) + V_{\mathrm{conf}}(\mathbf{r}).
$$

Position-dependent inverse-mass parameters across core/barrier interfaces follow the asymmetric Burt–Foreman operator ordering,

$$
H_{\mathrm{BF}} = \sum_i P_i \pi_i + \frac{1}{2}\sum_{i,j} \pi_i M_{ij}(\mathbf{r}) \pi_j + H_\kappa,
$$

including exact $\kappa$ interface commutators that preserve Hermiticity and current continuity. Before assembling $H$, `check_ellipticity` audits the Vepřek–Steiger–Witzigmann principal-symbol coercivity margins ($1 + 2F$, $\gamma_1 - 2|\gamma_2|$, $\gamma_1 - 2|\gamma_3|$, and directional Burt–Foreman eigenvalues) on both core and barrier material cards.

---

## 2. 3D FFT Khachaturyan–Eshelby Elasticity and Novik Pikus–Bir Strain

For a periodic composition field $x(\mathbf{r})$ in an anisotropic cubic crystal ($C_{11}, C_{12}, C_{44}$) with lattice-mismatch eigenstrain $\epsilon^*_{kl}(\mathbf{r})$, mechanical equilibrium $\partial_i \sigma_{ij} = 0$ with $\sigma_{ij} = C_{ijkl}(\epsilon_{kl} - \epsilon^*_{kl})$ reduces in Fourier space to decoupled $3\times 3$ linear systems at every wavevector $\mathbf{q} \ne \mathbf{0}$:

$$
\left(C_{ijkl} q_i q_k\right) \hat{u}_l(\mathbf{q}) = -i q_i C_{ijkl} \hat{\epsilon}^*_{kl}(\mathbf{q}).
$$

`solve_3d_eshelby_strain` solves all $\mathbf{q} \ne \mathbf{0}$ modes in $\mathcal{O}(N_g^3 \log N_g)$ operations via 3D FFTs to machine-precision equilibrium residuals ($\|\nabla\cdot\boldsymbol{\sigma}\| < 10^{-12}$) and couples the resulting strain tensor $\epsilon_{ij}(\mathbf{r})$ into the $8\times 8$ Novik Pikus–Bir deformation-potential matrix $H_\epsilon$ ($a_c$, $a_v$, uniaxial shear $b$, and spin-shear $d$). For high-cutoff runs ($M \ge 5$), `kane3d.solvers.pw_mffft_gpu` applies $H$ matrix-free via batched 3D FFTs with an $8\times 8$ reciprocal-space bulk-block preconditioner $P_{\mathbf{G}}(\sigma) = [H_{\mathrm{bulk}}(\mathbf{k}+\mathbf{G}) - \sigma I_8]^{-1}$.

---

## 3. Crystal Contracts, Topological `HoppingGraphCertificate`, and 2-Bit Stencils

### 3.1 `RealizedCrystalSpec` and `HoppingGraphCertificate`

Every atomistic tight-binding calculation in `kane3d` is governed by an immutable `RealizedCrystalSpec` (`kane3d.schema.crystal_contract`) binding the 3D 2-bit active/species crystal mask (`mask_sha256`) and bulk Slater–Koster parameter card (`card_sha256` across 19 DOI-verified Zincblende, IV-VI Rocksalt, and cubic $Pm\bar{3}m$ halide perovskite cards).

Before any eigensolver or spectral trace executes, `certify_hopping_graph` constructs the realized bond graph with oriented cell-crossing translation vectors $\mathbf{s}_e \in \mathbb{Z}^3$ and directed vertex-edge incidence matrix $B$, certifying:

1. **Cycle-space periodic winding rank** for each connected component,

$$
r_{\mathrm{wind}} = \operatorname{rank}\!\begin{bmatrix} B & S \end{bmatrix} - \operatorname{rank}(B) \in \{0, 1, 2, 3\},
$$

which cleanly distinguishes isolated 0D clusters ($r_{\mathrm{wind}} = 0$, flat $\mathbf{k}$-independent levels), 1D chains ($r_{\mathrm{wind}} = 1$), 2D epitaxially fused slabs isolated by out-of-plane vacuum ($r_{\mathrm{wind}} = 2$), and 3D periodic supercrystals ($r_{\mathrm{wind}} = 3$). When a user requests `neck_mode="epitaxial_contact"` on a disconnected geometry whose realized winding rank collapses below the target dimension, `kane3d` fails closed rather than silently returning uncoupled dot levels.
2. **Gauged Bloch null residual** ($< 10^{-12}$) and rank-0 axis dispersion invariance ($< 10^{-11}\,\mathrm{eV}$).
3. **Layer-0 spin–orbit and Kramers symmetry** (`kane3d.hamiltonians.layer0_symmetry`), verifying Hermiticity $\|H(\mathbf{k}) - H(\mathbf{k})^\dagger\|$ and time-reversal anti-unitary commutation $\|\Theta H(\mathbf{k}) \Theta^{-1} - H(-\mathbf{k})\|$ to machine precision.

---

## 4. Observable-Routed Atomistic Solver Paths (Paths P1, P2, and P3)

`kane3d` routes atomistic calculations according to system scale and target observable rather than forcing one solver across incompatible regimes:

### 4.1 Path P1 — Sparse Contact Block Reduction (CBR) and Sylvester $LDL^H$ inertia

For unit-cell periodic superlattice band diagrams $E_n(\mathbf{k})$ up to $\sim 2\times 10^4$ spin-orbitals (`kane3d.solvers.contact_slicing`, `kane3d.solvers.energy_diagram_mvp`), the active orbitals are partitioned into cell-interior degrees of freedom $I$ (whose bonds never cross unit-cell boundaries, making $H_{II}$ strictly $\mathbf{k}$-independent) and boundary-contact degrees of freedom $B$ ($|B| \ll |I|$):

$$
H(\mathbf{k}) = \begin{pmatrix} H_{II} & H_{IB}(\mathbf{k}) \\ H_{BI}(\mathbf{k}) & H_{BB}(\mathbf{k}) \end{pmatrix}.
$$

Eliminating the $\mathbf{k}$-independent interior block yields the boundary Schur complement $S_B(E, \mathbf{k}) = H_{BB}(\mathbf{k}) - E I_B - H_{BI}(\mathbf{k})(H_{II} - E I_I)^{-1} H_{IB}(\mathbf{k})$. At every energy window $[E_{\min}, E_{\max}]$ and wavevector $\mathbf{k}$, `kane3d` performs sparse Hermitian $LDL^H$ factorizations at the window endpoints and applies Sylvester's law of inertia,

$$
\nu\big(H(\mathbf{k}) - \sigma I\big) = \nu(H_{II} - \sigma I_I) + \nu\big(S_B(\sigma, \mathbf{k})\big),
$$

emitting a `WindowCountCertificate` (`count_match == True`) that guarantees zero missed or spurious roots inside $[E_{\min}, E_{\max}]$.

### 4.2 Path P2 — Matrix-free `Pos-KB2` KPM regional LDOS, `ChebFD`, and `complex128` Kubo optics

For large 2D/3D superlattices and quality ablations ($3\times 10^4$ to $>10^8$ spin-orbitals) where explicit sparse factorization fill-in becomes prohibitive, `kane3d.gpu_tb` and `kane3d.solvers.atomistic_optical_extractor` apply the Hamiltonian directly from 2-bit primitive-cell masks (and $B=4$ block-sparse void-skipping tiles) on CUDA GPUs or CPUs:

- **Positivity-preserving `Pos-KB2` regional LDOS**: Standard Jackson-damped Chebyshev expansions can exhibit small Gibbs oscillations near sharp band edges; `kane3d` provides the non-negative squared Kaiser–Bessel kernel (`kernel="pos_kb2"`), guaranteeing $\rho_R(E) \ge 0$ everywhere for any spatial region projector $P_R$ (disjoint dot-center, bridge-only epitaxial neck, core-interior, and surface masks), paired with leave-one-out Rademacher probe jackknife standard errors and an analytical kernel leakage floor that separates true sub-gap surface-state flooding from finite-moment broadening.
- **Stoichiometric `ChebFD` (`OF-RR`)**: Preconditioner-free Chebyshev-filtered subspace iteration with `complex128` overlap-free Rayleigh–Ritz projection and exact stoichiometric electron counting ($N_{\mathrm{occ}}$) resolves discrete band-edge and mid-gap trap states with TRIM Kramers verification.
- **Unclipped `complex128` multi-$\mathbf{k}$ Kubo–Greenwood and `Hutch++` response**: Evaluates velocity-correlator optical absorption $\alpha(\omega)$ and sheet conductance $G_{\mathrm{sheet}}(\omega)$ across Brillouin-zone sub-batches without artificial zero-clipping, tracking peak statistical $z$-scores and verifying the absence of statistically significant ($> 2\sigma$) negative spectral samples alongside linear-in-$M$ `Hutch++` Kubo–Bastin DC conductivity.

### 4.3 Path P3 — Multi-pivot bordered Wannier–Schur reduction and 3D defect supercells

Static isolated-monomer projections and single-energy Schur linearizations lose accuracy across fused epitaxial necks because boundary hybridization varies across the valence-to-conduction window. `kane3d.multiscale` overcomes this via multi-pivot Krylov-bordered Wannier–Schur contraction (`multi_pivot_bordered_schur`) across $P$ energy pivots spanning the target window, augmented by `ResolventNSAOperator` to detect and promote resonant mid-window neck-throat defect sinks into the active spinor subspace while preserving Hermiticity and time-reversal symmetry. At device scale, reduced supercells couple directly to self-consistent 3D FFT Poisson–Schrödinger electrostatics (`kane3d.electrostatics.poisson_3d`) and blind Hybrid QTT + sparse defect compression (`kane3d.multiscale.qtt_hybrid`).

---

## 5. 3D Disordered Mesoscopic Transport and Zero-Fit Literature Auditing

### 5.1 Position-gauge Peierls transport, Kirchhoff percolation, and Bruggeman IR optics

`kane3d.solvers.cqd_superlattice_transport` models disordered 2D and 3D quantum-dot superlattices conditioned on core diameter $D$, polydispersity $\sigma_D/D$, epitaxial neck width $d_{\mathrm{neck}}$, ligand tunnel length and barrier, broken-neck bond fraction $p_{\mathrm{broken}}$, mid-gap trap density $N_{\mathrm{trap}}$, doping, matrix permittivity $\kappa_{\mathrm{matrix}}$, and temperature $T$:

1. **Position-gauge Peierls $f$-sum conservation**: Constructs the disorder-realized Bloch Hamiltonian $H(\mathbf{k})$, velocity $v_x(\mathbf{k}) = \hbar^{-1}\partial H/\partial k_x$, and exact pre-diagonalization diamagnetic curvature $M_x(\mathbf{k}) = \partial^2 H/\partial k_x^2$, verifying the lattice optical $f$-sum rule to relative error $< 10^{-4}$.
2. **Self-consistent dot/trap neutrality and Kirchhoff bond percolation**: Solves grand-canonical Fermi–Dirac charge neutrality across mobile dot states and mid-gap traps, combining coherent band conductivity with a 3D periodic Miller–Abrahams resistor network solved to nodal Kirchhoff current-law (KCL) residuals $< 10^{-13}\,\mathrm{A}$.
3. **Bruggeman local-field infrared optics and `cqd-ir-sim` handoff**: Applies self-consistent Bruggeman effective-medium screening ($|F_{\mathrm{LF}}|^2$) to extract $\alpha(\lambda)$, 50% cutoff wavelength $\lambda_c$, and Urbach tail energy $E_U$, packaging microscopic parameters into `kane3d.cqd_ir_sim_handoff.v1.0.0` payloads (`calibration_profile="literature_uncalibrated"`).

### 5.2 Zero-fit literature envelope and Pecunia-2025 Planck BLIP audit

`kane3d.solvers.literature_envelope_audit` evaluates published CQD transport and photodetector papers without curve-fitting free parameters to individual devices. Each paper's reported geometry and synthesis characterization is mapped deterministically onto monotonic `[pessimistic, nominal, clean_ceiling]` mobility envelopes (`all_envelopes_monotonic == True`), abstaining explicitly (`UNTESTABLE_INSUFFICIENT_SPEC` or `OUTSIDE_MODEL_DOMAIN`) when primary structural inputs are omitted or when electrolyte gating exceeds the $1S$ shell capacity. For infrared photodetectors, reported specific detectivities $D^*$ are audited against exact SI Planck $300\,\mathrm{K}$ blackbody background-limited ceilings,

$$
D^*_{\mathrm{BLIP}}(\lambda_c, T_{\mathrm{bg}}, \theta_{1/2}, \eta) = \frac{\lambda_c}{h c}\,\sqrt{\frac{\eta}{2\,\Phi_{\mathrm{bg}}(\lambda_c, T_{\mathrm{bg}}, \theta_{1/2})}},
$$

both at the device's thin-film absorptance and field of view and at the thermodynamic hemispherical ($\theta_{1/2} = 90^\circ$, $\mathrm{FOV} = 180^\circ$, $\eta = 1$) ceiling, alongside Pecunia-2025 completeness checks over $(T, V, \lambda_c, p, f_{\mathrm{mod}}, \Delta f, \mathrm{FOV})$.

---

## 6. Automated Verification and Release Gates

`kane3d` (`v1.0.0`) is protected by `1,697` unit, symmetry, convergence, and literature-anchor tests (`pytest -q`) together with programmatic release verification (`scripts/verify_release_gates.py`) checking exact window root counts, zero embargoed strings, runtime hopping-graph certificates, hardware telemetry consistency, historical negative/positive regression canaries, `claims.yaml` SHA-256 bijection, and Crossref DOI parity.
