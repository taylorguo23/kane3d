# Theory of `kane3d` v2.1.0

!!! note "Historical design note"
    This chapter describes the v2.1 benchmark set. Its hardware figures, method comparisons and command examples refer to that version. See the [current tutorials](tutorials.md) for the new validation cases.

`kane3d` combines a Fourier plane-wave Burt-Foreman 8-band Kane model, periodic 3D elasticity, and an atomistic tight-binding engine. The theory uses periodic boundary conditions unless stated otherwise. Repeated Cartesian indices are summed. The strain tensor is $\epsilon_{ij}$, the eigenstrain is $\epsilon^*_{ij}$, and the elastic stiffness tensor is $C_{ijkl}$.

## 1. Collocated Finite Differences and Fourier Burt-Foreman Kane Theory

### 1.1 Fermion Doubling in Collocated Finite Differences

A collocated central-difference derivative on a uniform grid is

$$
D_a f_j = \frac{f_{j+1}-f_{j-1}}{2a}.
$$

For a plane wave $f_j=e^{ikja}$, its symbol is

$$
D_a e^{ikja} = i\frac{\sin(ka)}{a}e^{ikja}.
$$

The continuum derivative has symbol $ik$. The finite-difference symbol therefore differs from the continuum result and acquires an extra zero at $ka=\pi$. The corresponding grid mode alternates sign on every site and is a spurious fermion-doubling mode. In three dimensions, a tensor-product collocated stencil produces checkerboard modes at the Brillouin-zone corners. Variable coefficients and heterointerfaces introduce additional ordering problems unless the discretization is carefully symmetrized.

The legacy collocated FD8 implementation exhibited a spurious outer-shell weight of approximately $99.985\%$ in the affected regime.

### 1.2 Fourier Plane Waves

The plane-wave expansion is

$$
\psi(\mathbf r)=\sum_{\mathbf G} c_{\mathbf G}e^{i(\mathbf k+\mathbf G)\cdot\mathbf r}.
$$

The derivative is diagonal in this basis:

$$
-i\nabla e^{i(\mathbf k+\mathbf G)\cdot\mathbf r}
= (\mathbf k+\mathbf G)e^{i(\mathbf k+\mathbf G)\cdot\mathbf r}.
$$

The Fourier representation has no additional zeros in its derivative symbol. It therefore eliminates collocated-grid fermion doubling by construction. Truncation produces ordinary variational convergence with plane-wave cutoff, not a doubling instability.

### 1.3 Burt-Foreman 8-Band Kane Hamiltonian

The 8-band basis is

$$
\{|S\uparrow\rangle, |S\downarrow\rangle,
|X\uparrow\rangle, |Y\uparrow\rangle, |Z\uparrow\rangle,
|X\downarrow\rangle, |Y\downarrow\rangle, |Z\downarrow\rangle\}.
$$

The Hamiltonian is assembled as

$$
H = H_0 + H_{\mathbf k} + H_{\rm BF}
+ H_{\rm BIA} + H_\epsilon + V_{\rm conf}.
$$

Here $H_0$ contains the band-edge energies, $H_{\mathbf k}$ contains the homogeneous Kane terms, $H_{\rm BF}$ contains the Burt-Foreman ordered terms, $H_{\rm BIA}$ is the bulk inversion asymmetry term, $H_\epsilon$ is the Pikus-Bir strain matrix, and $V_{\rm conf}$ is the confinement potential.

The Burt-Foreman form symmetrizes products of momentum and position-dependent inverse-mass or coupling matrices. Schematically,

$$
H_{\rm BF}
= \sum_i P_i\pi_i
+ \frac12\sum_{ij}\{\gamma_i,\pi_i\pi_j\}
+ H_\kappa,
$$

where $\pi_i=-i\hbar\partial_i+(e/\hbar)A_i$, $P_i$ are Kane coupling matrices, $\gamma_i$ are inverse-mass coefficients, and $H_\kappa$ contains the Burt-Foreman commutator corrections. At a heterointerface, $\gamma_i(\mathbf r)$ and $\pi_i$ do not commute. The $\kappa$ commutators restore Hermiticity and enforce the correct interface boundary conditions.

The BIA term is odd under inversion and linear in momentum. It preserves time-reversal symmetry and splits the otherwise degenerate bulk bands of zincblende materials.

The Veprek-Steiger-Witzig verification checks the ellipticity of the ordered differential operator and the absence of nonphysical high-momentum roots. The plane-wave implementation passes this check without the collocated-FD doubling modes.

## 2. 3D FFT Khachaturyan-Eshelby Elasticity and Novik Pikus-Bir Strain

### 2.1 Cubic Elasticity

For a cubic crystal, the independent elastic constants are $C_{11}$, $C_{12}$, and $C_{44}$. The stiffness tensor satisfies

$$
C_{ijkl}=C_{jikl}=C_{ijlk}.
$$

The total strain is

$$
\epsilon_{ij}=\frac12(\partial_i u_j+\partial_j u_i),
$$

and the stress is

$$
\sigma_{ij}=C_{ijkl}(\epsilon_{kl}-\epsilon^*_{kl}).
$$

Mechanical equilibrium requires

$$
\partial_i\sigma_{ij}=0.
$$

With the Fourier convention $u(\mathbf r)=\sum_{\mathbf q}\hat u(\mathbf q)e^{i\mathbf q\cdot\mathbf r}$, the equilibrium equation becomes

$$
C_{ijkl}q_iq_k\hat u_l
= -i q_i C_{ijkl}\hat\epsilon^*_{kl}.
$$

For each nonzero $\mathbf q$, this is a $3\times3$ linear system for $\hat u(\mathbf q)$. The $\mathbf q=0$ mode fixes the mean displacement and does not affect internal strains. The FFT implementation evaluates all wavevectors in parallel and never forms a dense elastic matrix.

The Khachaturyan formulation treats the eigenstrain as a periodic inclusion field. The Eshelby solution is recovered for an isolated inclusion in the appropriate limit. Composition gradients, lattice mismatch, and thermal expansion enter through $\epsilon^*(\mathbf r)$.

### 2.2 8x8 Novik Pikus-Bir Strain Matrix

The strain Hamiltonian in the 8-band basis is

$$
H_\epsilon=
\begin{pmatrix}
a_c\operatorname{Tr}(\epsilon)I_2 & 0\\
0 & H_v(\epsilon)
\end{pmatrix},
$$

where $a_c$ is the conduction-band hydrostatic deformation potential and

$$
H_v(\epsilon)
= a_v\operatorname{Tr}(\epsilon)I_6
+ D_b(\epsilon)\otimes I_2
+ D_d(\epsilon).
$$

Here $a_v$ is the valence-band hydrostatic deformation potential, $b$ is the valence-band shear deformation potential, and $d$ is the spin-shear deformation potential. The orbital part is

$$
D_b(\epsilon)=b
\begin{pmatrix}
\dfrac{2\epsilon_{xx}-\epsilon_{yy}-\epsilon_{zz}}{3}
& 2\epsilon_{xy} & 2\epsilon_{xz}\\[4pt]
2\epsilon_{xy}
& \dfrac{2\epsilon_{yy}-\epsilon_{xx}-\epsilon_{zz}}{3}
& 2\epsilon_{yz}\\[4pt]
2\epsilon_{xz} & 2\epsilon_{yz}
& \dfrac{2\epsilon_{zz}-\epsilon_{xx}-\epsilon_{yy}}{3}
\end{pmatrix}.
$$

The $D_d$ block contains the standard Novik spin-shear terms. The implementation uses the full Novik normalization, including $D_d$. Different publications absorb factors of two into $b$ and $d$, so deformation-potential values must use the same convention as the matrix.

The total strain obtained from the FFT elasticity solve is inserted directly into $H_\epsilon$. The resulting 8x8 matrix is added to the Kane Hamiltonian at every plane-wave coefficient.

## 3. Matrix-Free FFT-Bulk PW Preconditioner

The plane-wave Hamiltonian is decomposed as

$$
H = H_{\rm bulk} + V_{\rm conf} + H_\epsilon + H_{\rm BIA}.
$$

The homogeneous bulk part is block diagonal in reciprocal space:

$$
H_{\rm bulk}
= \bigoplus_{\mathbf G} H_{\rm bulk}(\mathbf k+\mathbf G).
$$

For an iterative eigensolver or linear solver with spectral shift $\sigma$, the bulk preconditioner is

$$
P_{\mathbf G}(\sigma)
= \left[H_{\rm bulk}(\mathbf k+\mathbf G)-\sigma I_8\right]^{-1}.
$$

Its application requires only an $8\times8$ inversion for each plane wave. Singular blocks are treated with a small shift or a pseudoinverse.

The position-dependent terms are applied without forming dense matrices. If $\mathcal F$ denotes the FFT between plane-wave coefficients and real-space values, a local potential is applied as

$$
\widehat{V\psi}_{\mathbf G}
=
\mathcal F^{-1}
\left[
V(\mathbf r)\,\mathcal F[\widehat\psi](\mathbf r)
\right]_{\mathbf G}.
$$

The same procedure applies to the strain and BIA matrices. The full matvec therefore costs $O(N_G\log N_G)$ for $N_G$ plane waves and uses no LU fill-in. The preconditioner is exact for a homogeneous bulk crystal and becomes increasingly effective as the confinement and strain variations are represented by the FFT terms.

## 4. Atomistic FFT-VCA, KPM, and CheFSI

### 4.1 Primitive-FCC Bit-Packed Zincblende Stencil

Zincblende consists of two interpenetrating FCC sublattices. Its primitive cell contains two atoms. A supercell with $n_x$, $n_y$, and $n_z$ conventional cells is represented on a primitive-FCC rectangular grid of size

$$
(2n_x,\,2n_y,\,n_z)
$$

with a two-atom basis. The total number of atoms is

$$
N_{\rm atom}=8n_xn_yn_z.
$$

The atomistic basis is Jancu-style $sp^3d^5s^*$, with ten orbitals per atom. Spin doubles the local block to twenty orbitals when spin-orbit coupling is included. The zincblende neighbor connectivity, orbital indices, and hopping identifiers are stored in bit-packed arrays. This representation reduces memory traffic and gives coalesced GPU accesses for the sparse stencil.

### 4.2 Zero-inv_k 10x10 Schur-Complement FFT-VCA

The virtual crystal approximation replaces the inhomogeneous atomistic Hamiltonian by its periodic configuration average $H_{\rm VCA}$. This Hamiltonian is block circulant. Its Fourier blocks are

$$
H_{\rm VCA}(\mathbf k)=\mathcal F H_{\rm VCA}\mathcal F^{-1}.
$$

The spinless orbital block is $10\times10$. The inverse preconditioner is

$$
P(\mathbf k)
= \left[H_{\rm VCA}(\mathbf k)-\sigma I\right]^{-1}.
$$

At $\mathbf k=0$, the translational zero mode makes the inverse singular. The implementation uses the zero-inv_k convention

$$
P(\mathbf 0)=0.
$$

For $\mathbf k\ne0$, the inverse is evaluated through a Schur complement. If

$$
H_{\rm VCA}(\mathbf k)=
\begin{pmatrix}
A&B\\
C&D
\end{pmatrix},
$$

then

$$
S=D-CA^{-1}B,
$$

and

$$
H_{\rm VCA}^{-1}=
\begin{pmatrix}
A^{-1}+A^{-1}BS^{-1}CA^{-1} & -A^{-1}BS^{-1}\\
-S^{-1}CA^{-1} & S^{-1}
\end{pmatrix}.
$$

The inverse is applied by FFT to reciprocal space, multiplication by the on-the-fly $10\times10$ Schur inverse blocks ($7.03\,\mathrm{KiB}$ device table), and inverse FFT to real space. The method eliminates all LU fill-in and pre-stored reciprocal-space inverse tables, reproduces the legacy $sp^3s^*$ bulk spectrum to better than $10^{-14}\,\mathrm{eV}$, and preconditions moderate-contrast supercells efficiently; for high-contrast vacuum-passivated colloidal QDs and multi-million-atom trap supercrystals, `kane3d` v2.1.0 uses preconditioner-free stoichiometric Batched GPU Chebyshev Filter Diagonalization (`ChebFD`).

### 4.3 Two-Vector Jackson-Damped KPM

The kernel polynomial method approximates spectral functions of $H$ with Chebyshev polynomials. The Hamiltonian is first scaled to $[-1,1]$:

$$
\widetilde H=\frac{H-cI}{a}.
$$

For a random probe vector $|v_0^{(r)}\rangle$, the Chebyshev recurrence is

$$
|v_1^{(r)}\rangle=\widetilde H|v_0^{(r)}\rangle,
$$

$$
|v_{n+1}^{(r)}\rangle
=2\widetilde H|v_n^{(r)}\rangle-|v_{n-1}^{(r)}\rangle.
$$

The moments are

$$
\mu_n^{(r)}
=\langle v_0^{(r)}|T_n(\widetilde H)|v_0^{(r)}\rangle.
$$

The two-vector implementation uses two independent random probes and averages their moments. This reduces stochastic trace noise without increasing the stencil memory footprint. Jackson damping multiplies the Chebyshev coefficients by a smooth kernel that vanishes at the truncation order and suppresses Gibbs oscillations in the reconstructed spectrum.

Each KPM order requires one sparse Hamiltonian matvec. The method is therefore matrix-free and scales to more than $100$ million atoms on one GPU.

### 4.4 Column-Streamed CheFSI

CheFSI is Chebyshev filtered subspace iteration. For a target energy window, a Chebyshev polynomial $p(H)$ amplifies the desired part of the spectrum. Given a subspace $Q$, the iteration performs

$$
Y=p(H)Q,
$$

followed by QR orthonormalization,

$$
Y=QR,\qquad Q\leftarrow Q,
$$

and a Rayleigh-Ritz projection,

$$
T=Q^\dagger H Q,\qquad T=U\Lambda U^\dagger,\qquad Q\leftarrow QU.
$$

The column-streamed implementation applies the Chebyshev recurrence to one column of $Q$ at a time or in small column blocks. Orthogonalization is performed in blocks, and the full filtered matrix $Y$ is never materialized. This reduces peak memory and permits large subspace dimensions on large atomistic systems.

## 5. Loop 1-3 Verification Gates

The verification suite contains 532 automated tests across 27 test modules. Loops 1 and 2 are hard numerical gates. Loop 3 is a cross-code and published literature anchor gate.

### Loop 1: Operator and Bulk Gates

Loop 1 verifies the Kane and elasticity operators before device calculations. It checks the Burt-Foreman ordering, the $\kappa$ interface commutators, the BIA term, the Veprek-Steiger-Witzig ellipticity condition, and the absence of collocated-FD doubling modes. It also checks the 3D FFT elasticity solution against analytic cubic-elasticity limits.

The JAX backend is checked against NumPy to $2.22\times10^{-16}\,\mathrm{eV}$. The custom-VJP `safe_eigh` preserves Kramers and quartet degeneracies and agrees with finite differences to $4.26\times10^{-10}$.

### Loop 2: Device and Solver Gates

Loop 2 verifies plane-wave convergence, solver residuals, and atomistic parity. The maximum outer-shell weight must be below $0.06\%$ at $M=5$, and the hard Loop-2 gate is below $2\%$. The legacy collocated-FD value of approximately $99.985\%$ fails this gate.

The FFT-VCA preconditioner must retain bulk parity below $10^{-14}\,\mathrm{eV}$ and exact Schur/stencil equivalence; for real-axis Shift-Invert on the $n=22$ ($851{,}840$-dimensional) superlattice cage it achieves $7.15\times10^{-7}\,\mathrm{eV}$ max residual and $1.15\times10^{-13}\,\mathrm{eV}$ Kramers splitting on GPU without CSR or `inv_k` storage. In `kane3d` v2.1.0, Loop 2 additionally enforces exact stoichiometric electron counting and TRIM even-state/Kramers certification in `ChebFD`, dynamic Kubo window decay ($W(t_{\max}) \le 10^{-3}$) and `<1%` unclipped positivity, the zero-gap pure bulk HgTe negative control (`zero_threshold_frac = 1e-3`) plus core-LDOS KPM gap extraction, exact continuum Lamé–Eshelby radial stress continuity ($\sigma_{rr}(R^+)/\sigma_{rr}(R^-) = +1.000000$), `Hutch++` flat-spectrum tail-ratio fallback (`>0.5`), blind QTT white-noise rank monitoring, and the Wannier-patch `>5%` cut-bond leakage falsification guard.

### Loop 3: Cross-Code and Published Literature Anchors

Loop 3 compares the engine against independent codes and published nanostructure benchmarks. The 1D HgTe/Hg$_{0.3}$Cd$_{0.7}$Te quantum-well topological inversion occurs at

$$
d_c = 6.22\text{ to }6.46\,\mathrm{nm},
$$

bracketing the published König et al. (2007) and `kdotpy` value of $6.3\,\mathrm{nm}$ ($6.22\,\mathrm{nm}$ unstrained Novik, $6.45\,\mathrm{nm}$ strained Beugeling/`kdotpy`, $6.46\,\mathrm{nm}$ strained Novik, and $7.11\,\mathrm{nm}$ for pure CdTe barriers).

For 3D spherical HgTe/CdTe quantum dots across diameters $D = 3.5$–$11.0\,\mathrm{nm}$ (`M=4`, Burt–Foreman + 3D Eshelby strain), the $0\,\mathrm{K}$ fundamental gap sweeps smoothly across the SWIR/MWIR bands from $0.9215\,\mathrm{eV}$ ($1.35\,\mathrm{\mu m}$) at $3.5\,\mathrm{nm}$ to $0.1599\,\mathrm{eV}$ ($7.75\,\mathrm{\mu m}$) at $11.0\,\mathrm{nm}$, while the $1S_e$ $\Gamma_6$ character decreases monotonically from $75.4\%$ to $55.3\%$ with outer-shell high-$k$ weight below $1.5\%$ throughout.
