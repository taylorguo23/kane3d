# What the optional dynamics calculations measure

Each calculation starts from its own model. A successful numerical check certifies an equation or identity for that model. Agreement with a measured spectrum, current, rate or transition would require separate data.

```console
python -m kane3d discover --zone A2 --lz 6 --skip-minimax --dynamics q4_superabsorption --out runs/dipoles.json
python -m kane3d discover --zone A2 --lz 6 --skip-minimax --dynamics q5_floquet --out runs/drive.json
```

The Q labels and CLI names are stable so that earlier commands remain usable. Read the nested `schema` before interpreting the output. Historical JSON files in the benchmark archive keep the legacy scores. They should only be used to reproduce the historical reports.

## Q4 · Power balance of driven dipoles

A scalar dipole along z occupies each site of a periodic cube. Write the real symmetric matrix as H = diag(detunings) − J K. The minimum-image kernel K has a zero diagonal and off-site entries (1 − 3z²/R²) cos(0.045R)/R³ in lattice units. The attenuation of J, the width cap of 256 sites and the disorder scales are assumptions. This kernel represents one projection of a dipole interaction. A full retarded vector electromagnetic calculation would require additional terms.

For the all-ones incident field, P is the orthogonal projector onto that field. The homogeneous halfwidth d is positive and the shared radiative halfwidth r is nonnegative. With energy w measured from the bare resonance the solver evaluates

```text
[(w − id) I − H − irP] p = 1
```

The first Lanczos vector is the normalized incident field. One real FFT sequence serves all detunings. After solving the shifted tridiagonal systems on CPU, reconstruct y for r = 0 and apply p = y/(1 − ir mean(y)). The code checks the original site equation at every frequency, even if the projected residual appears small. The relative norm tolerance is 5 × 10⁻¹¹.

Multiply the equation by p†, take its imaginary part and divide by site count. Then

```text
Im mean(p) = d mean(|p|²) + r |mean(p)|² .
```

The left hand side is the normalized drive extinction per site. The two terms give homogeneous and radiative loss in inverse eV. A relative mismatch above 5 × 10⁻¹⁰ rejects the solution. The local imaginary part can be negative. Clipping it would violate this relation.

For fixed widths, the response averaged over sites is analytic below the real energy axis and behaves as 1/w at infinity. Closing the integral below the real axis gives an imaginary-part area of π for both the coupled and isolated model. This area concerns the normalized resolvent over all real detunings. It is distinct from a physical power integral with frequency-dependent weights. A pointwise enhancement can accompany spectral redistribution. A short sampled grid cannot establish increased oscillator strength.

Inspect `extinction_ratio_at_same_energy` for equal-energy comparisons with the isolated sites at the same detunings. The generator retains the historical seed at each parameter point, so changing the polaron parameter also changes the disorder. The clipped, coherence-weighted `max_superabsorption_gain` and `survives_anderson_disorder` fields have been retired.

## Q5 · Circular drive at eight momenta

This four-band illustrative Hamiltonian keeps a polynomial mass dressing and a first harmonic of the circular drive. The unit of each momentum coordinate is π. At the eight binary momenta the two spin blocks reduce to

```text
H_s(t) = m τ_z + g [s τ_x cos(ωt) + τ_y sin(ωt)],   s = ±1
m = 0.035 + 0.056 [3 − (1 − A²/4 + A⁴/64)(cos kx + cos ky) − cos kz] eV
g = 0.036 A eV .
```

The xy drive distinguishes z. All eight momenta are evaluated explicitly. With harmonic convention exp(inωt), an upper orbital of index n couples only to the lower orbital of index n+s. For W = ℏω each spin supplies two physical branches

```text
s W/2 ± sqrt[(m − s W/2)² + g²]  modulo W .
```

The report gives energies folded into [−W/2,W/2). The tests also integrate one period of the time-dependent Schrödinger equation. The finite harmonic matrix contains repeated branches and unpaired states at the truncation edges. Compare every eigenvalue to its analytic counterpart, then use one complete representative of each branch for the physical spectrum. This avoids assigning a parity to a vanishing central harmonic.

Each sampled gap is twice the minimum quasienergy distance to either zero or the zone boundary, across these momenta. A resonance can close either gap even at A = 0. The undriven static reference has positive mass everywhere and eight negative occupied-pair parities. Its strong index is zero. The [Fu–Kane criterion](https://doi.org/10.1103/PhysRevB.76.045302) concerns a time-reversal-invariant insulator with inversion. A finite circular drive breaks ordinary time reversal here. The sampled energies do not certify a bulk gap or classify the evolution over a period. For a discussion of why driven systems can require information beyond quasienergy bands, see the two-dimensional example of [Rudner and coauthors](https://doi.org/10.1103/PhysRevX.3.031005).

Use `sampled_zero_gap_eV` and `sampled_pi_gap_eV`. The former `quasi_energy_gap_eV`, `z2_strong_index_nu0` and `n_light_induced_topological_z2_points` fields are retired. A value of `not_evaluated` for driven topology leaves the question open.

## Other model checks

| Probe | What to inspect | Interpretation |
| --- | --- | --- |
| Q1 | `phase_space_per_eV`, sampling standard error and bulk proxy | Three momenta sampled from the thermal weights fix the fourth by momentum conservation. The empirical reference has an activation floor and a capped exponent. The ratio and the selected maximum are illustrative. |
| Q2 | Four terminal probabilities and their analytic check | A Markov process uses prescribed cooling, hopping, trapping and multiplication rates. The triple convolution uses the sum of three bin centres. Yield counts a multiplication event twice and a hop or cooling event once at 25 ps. |
| Q3 and Q6 | Zero modes, stability and Hermiticity | The spring model and the assumed cooling coefficients are separate. A cooling time here is independent of the calculated phonon density of states. |
| Q7 | Simulated exponent and fit to the exact mean periodogram in the same band | The independent classical two-state processes have single-direction jump rates λ. The probability of an odd number of jumps in Δt is (1 − exp(−2λΔt))/2. The exponential readout is assumed. A finite-band exponent cannot establish a quantum origin. |
| Q10 | Capture at reversal and at the end of the pulse | The peak-speed grid gives the largest sampled value reaching half capture at reversal. Norm conservation does not establish a critical velocity or grid convergence. |
| Slab | Per-sample seed, grid, model, target and error | The structural stream changes with width. A transverse screen also mixes sample variability into any apparent geometry trend. |

Q1 now reports `max_proxy_ratio_at_or_below_150K`, Q7 reports `simulation.exponent_alpha` and `analytic_mean_spectrum.exponent_alpha`, and Q10 reports `max_sampled_half_capture_speed_nm_ps`. Retain the original reports when comparing with the previous estimators. The default CPU backend is sufficient. A CLI request for `--dynamics-backend gpu` requires an available CuPy device. Inspect the per-probe backend because several operations still run on CPU.
