# Optical phonons on a fixed eight-dot profile

The opt-in experiment returns **one mesh-resolved current** on the PbSe column.
At zero coupling the current from the left lead into the device is
+12.72350118 fA. The three finite-coupling cases fail the 1% mesh test.
Their values below illustrate how a calculation can conserve charge and energy
while giving an unreliable current. They do not determine a material response.

| g (meV) | Left current, m = 64 → 128 (fA) | Bath power, m = 64 → 128 (fW) | Current drift | Power drift | Individual grids passing |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 11.8474 → 8.5619 | 0.015295 → 0.003378 | 27.73% | 77.92% | 3 of 4 |
| 1 | 6.0608 → 6.7675 | 0.024534 → 0.006161 | 10.44% | 74.89% | 3 of 4 |
| 2 | 13.6774 → 53.0541 | 0.240304 → 0.887570 | 74.22% | 72.93% | 4 of 4 |

All six centered solutions in this table pass the fixed-point, spectral,
charge and energy gates. Both the spacing and the location of a quadrature
node relative to a narrow resonance matter. The narrowest conduction pole of
the bare open system has a half-width of about 3.9 neV. At m = 128 the spacing
is 128.9 µeV. Scattering changes the pole structure. The bare width alone
does not predict the required grid for a dressed calculation.

## Reproduction

Install the project and run from the source root. Use one BLAS thread.
The first three commands check the archive, reconstruct the column and run
a fast scalar control. Output directories for new runs must be absent.

```shell
python examples/phonon/check_reference.py
python examples/phonon/fixture.py
python examples/phonon/run.py scalar-check --control-only
python examples/phonon/equilibrium.py --cuda
python examples/phonon/run.py phonon-check --cuda
```

The last two commands use CuPy and a compatible CUDA device. The recorded
runs used complex128 on an RTX 4060 with CuPy 14.3.0, NumPy 2.5.5 and
SciPy 1.18.1. The optional accelerator uses warp-level 4 × 4 elimination and
periodic least-squares mixing. It retains up to 28 histories and caps history
storage near 3.5 GB. The host recomputes the final unmixed step, residual and
observables with pivoted NumPy solves. The unpivoted device iteration can
fail on ill-conditioned inputs. A CPU-only run without `--cuda` uses damped
fixed-point iteration, may take substantially longer and can miss the
stopping threshold. Slow or unstable iterates are diagnostics. The recorded
iteration counts and convergence paths need not be identical on other
platforms. No threshold is relaxed for a retry.

The public CPU entry points are `Column`, `solve` and `coherent` in
`kane3d.discovery.phonon`. The default transport pipeline is unchanged.
Only a Hermitian nearest-neighbor Hamiltonian and two end contacts are
accepted. The caller is responsible for supplying bare hopping and site
energies. The module cannot recognize hidden phenomenological dressing from
a matrix alone.

## Inputs and physics

`supplied_02.json` records the original card. `fixture.py` reassembles its
eight PbSe dots with seed 369421217. Setting the reorganization energy to
zero reverses the original on-site polaron shifts and removes the hopping
factor exp[−0.022164/(2 × 0.0165)] = 0.51087192. The comparison checks the
realization, electrostatic profile, rotations, all seven bonds and the two
diagonal wide-band end contacts. Each contacted orbital has a width of
50.02598465 meV. The undressed 64-state matrix and contact vectors are in
`undressed.npz`. Probe scale is zero. The calculation contains no artificial
damping, virtual terminals, probe reinjection or external broadening.

Keep the potential fixed at its 42.210 mV profile. Use
μL,R = 0.303602 ± 0.021105 eV and T = 112.425 K. The equilibrium check sets
both occupations to the same chemical potential on that same profile.
Each dot couples through its local density projector to an independent
equilibrium oscillator with Ω = 16.5 meV and N = 1/expm1(Ω/kT).
The self-consistent Born approximation (SCBA) includes only the Fock term.
Static Hartree shifts, phonon heating feedback and electrostatic updates are
omitted. The couplings are illustrative and uncalibrated. Within each
eight-orbital dot block the Hamiltonian and contacts preserve two invariant
four-orbital sectors. Exact factorization leaves all orbital coherences within
each sector intact.

For local blocks n = −iG< and p = iG>, let a superscript ± denote a shift
by ±Ω, with both endpoints of every allowed transition on the grid.

```text
S_in  = g² [(N+1)n⁺ + N n⁻]
S_out = g² [(N+1)p⁻ + N p⁺]
Γ     = S_in + S_out
Σʳ(E) = PV ∫ Γ(E′) dE′ / [2π(E−E′)] − i Γ(E)/2
```

At each step a left and right Schur recursion evaluates Dyson and Keldysh
blocks. To avoid subtracting large equilibrium terms, write
n = Σα fα Xα and p = Σα (1−fα) Xα. Detailed balance gives the following
equivalent update for each physical lead label α.

```text
Yα    = g² [(N+fα⁺) Xα⁺ + (N+1−fα⁻) Xα⁻]
Xα    = [Gʳ (Γα + Yα) Gᵃ]local
Γ     = YL + YR
```

The Y matrices are block diagonal in dot space. The representation follows
by substituting the two Fermi functions into the original in and out rates.
For example fα(E)[N+fα(E+Ω)] = (N+1) fα(E+Ω).
Tests also form both rates from n and p directly. Equilibrium cancellation in
the flux formula is algebraic. `equilibrium.py` separately checks
n = f i(Gʳ−Gᵃ), its hole counterpart and the forward and reverse pair
products. The full-column equilibrium run at g = 1 meV and m = 32 has an
unmixed residual of 9.91 × 10⁻¹⁵ and a relative pair imbalance of
5.18 × 10⁻¹⁵. This checks detailed balance on one mesh.

## Currents, power and numerical checks

All electronic currents are positive into the device. The lead integrand is
Tr[Γα(fα p − (1−fα)n)]. For L it reduces to (fL−fR) Tr[ΓL XR] and for R
to (fR−fL) Tr[ΓR XL]. Integrate each separately with weights 1 and E to
obtain Iα and Jα. Energies are in eV. Multiplication by 2e²/h gives amperes
for the unweighted integral and watts for
the energy-weighted integral. The factor two counts the spin doublet once.

Compute bath power independently by summing net emission over ordered
neighboring energies E+Ω and E and all local blocks.

```text
P_LO = (2e²/h) g² Ω ∫ Σdots Tr[(N+1)n⁺ p − N p⁺ n] dE
Qα = Jα − μα Iα
IL + IR = 0
JL + JR = P_LO
QL + QR + IL V = P_LO
```

The code cancels same-label terms analytically and forms cross-label pair
products. The small-chain test compares against the direct pair formula.
Absolute and normalized charge, energy and heat defects appear in each row.
The two scales are max(|IL|,|IR|,10⁻²⁵ A) and
max(|IL V|+|QL|+|QR|+|P_LO|,10⁻²⁷ W).

At nonzero g the spacing is Ω/m. Shift by exactly m indices, with zero
extension and no wraparound. For the principal value at j sum over odd
j−k with kernel 1/[π(j−k)]. The 2ΔE quadrature spacing cancels the
energy denominator and the kernel includes the factor 1/(2π). Padding to
at least twice the array length makes the FFT a linear convolution. The
four grids compare m = 64 and 128 at EF ± 10Ω, widen to ±12Ω at m = 128
and shift the midpoint phase from 0.5 to 0.25 at m = 128. At g = 0
Gauss–Legendre panels split at the open-system pole positions and geometric
multiples of their widths. Increasing order from 8 to 16 changes the current
by 4.06 × 10⁻⁸ relative. The 16-point reference agrees with independent dense
Landauer inversion to 1.45 × 10⁻¹³ relative.

A row marked `converged` passes the individual mesh checks. The unmixed
maximum absolute rate change divided by the maximum updated rate must be
below 10⁻⁹, with a stricter 10⁻¹⁰ target in the recorded column runs.
The spectral identity X_L + X_R = i(Gʳ−Gᵃ) and the negative eigenvalue defect
of Xα use the maximum spectral amplitude as scale and a 10⁻⁹ threshold.
Each normalized balance defect must be below 10⁻⁷.
The flag `accepted` additionally requires every grid to converge and both
current and bath power to change by less than 1%. Drift divides the absolute
difference by the larger magnitude with the same absolute floors.
`resolution_drift_I` and `resolution_drift_P` compare the two resolutions.
`drift_I` and `drift_P` use the largest deviation from the central estimate
over converged grids. Absolute ranges cover those grids only. Shifted
solutions for g = 0.5 and 1 meV did not converge.

## Evidence

- `reference/results.csv` and `results.json` contain the four central rows.
  Only g = 0 is accepted. `grids.csv` and `grids.json` retain the 16 checks.
- `attempts.csv` includes all 38 biased finite-coupling attempts, including
  discarded acceleration trials and failed grids. `residuals.json.gz`
  records their two per-sector histories keyed by attempt number. The last
  device residual can differ slightly from the final CPU recomputation.
  Early development attempts predated separate accelerator hashes.
- `equilibrium.json` retains the CPU pilot that missed the residual threshold.
  `equilibrium_cuda.json` contains the subsequent successful equilibrium check.
- `preregistration.json` records the original gates. `protocol-extension.json`
  documents subsequent numerical choices and the separate control.
- `scalar.csv` and `scalar_details.json` describe a single level at EF with
  ΓL = ΓR = 20 meV, g = 2 meV and the same bath and bias. This smooth
  implementation check gives IL = 2.088317 µA and P_LO = 127.183 pW.
  The maximum relative changes are 1.36 × 10⁻⁶ and 2.52 × 10⁻⁶. Both
  equal-occupation lead currents and bath power vanish. The scalar
  experiment provides no material calibration.

