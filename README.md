# Kane3D 2.6.1rc2

**Release candidate for review.** Read the [migration guide](docs/migration.md) before upgrading from 1.0.0. Keep earlier environments for exact reproduction. This candidate changes the command line and Python APIs.

The compact rocksalt operator and the atom-to-pixel exporter can be tested on small examples. A validated file pair establishes consistency of the supplied arrays and metadata. It cannot establish the origin of a sample, large-scale performance, detector calibration or completion of a device simulation. See [validation scope](docs/validation.md).

Kane3D calculates electronic states in semiconductor nanostructures and compares transport models for disordered quantum-dot arrays. This release adds a paired PbSe/PbS experiment, a thermal integration audit, resumable GPU screening and an explicit check of predictions on unseen disorder.

The [classical transport model](docs/classical.md) now resolves trap channels using singular values within degenerate local states. This removes sensitivity to arbitrary eigenvector rotations. Very weak parallel branches use a bounded voltage solve. Reproduce earlier trap-containing studies with their original software version.

## Interpret the transport checks

The numbers below summarize the earlier 2.6.0 studies. This candidate changes the finite-field PbS and PbSe valley term to restore field reversal. Recompute finite-field observables before comparing versions. The zero-field results are independent of this term.

The strained eight-band HgTe/CdTe periodic cage, the ten-orbital atomistic HgTe neck and the four-valley PbSe/PbS transport model use separate Hamiltonians. Results do not transfer automatically between them.

- Only 48 of 384 PbS conductances agreed with refined integration to 0.1% on the base-48 grid. See [refined integration](docs/refined_transport.md).
- A2 is a negative prediction benchmark. The three PbS holdouts gave a median error of 96.43% and log R² of −5.033. On 384 cases the two-number parity baseline beat the fitted expression on 29 of 32 grids, with median errors of 10.06% and 14.30%, respectively.
- Odd steps reduced conductance in 128 of 128 matched pairs, with 256 exact column replays. The sign is qualitative. Changing the floor moved the contrast from 4012.1 to 9.02. A parallel even-step area of 0.0231% halves the contrast at 77 K and 40 mV.
- The corrected absorption ratio is 0.9415 after fixing clipping, coherence and residual checks. The earlier 20.9807 enhancement and the light-switch interpretation are withdrawn. The zero-drive Floquet control identified static zone folding and harmonic truncation.
- Run `python examples/contact/eight_dot.py` from the source tree for the [contact calculation](docs/contact_response.md). The model holds the internal potential fixed.

## Check the projected HgTe band edge

After installation run `python -m kane3d gamma --neck-nm 2.5 --direction 1 1 1 --out runs/gamma`. This CPU example uses six-state projections of an atomistic Hamiltonian. It writes numerical tests, a table and a figure for the directional gap and linear polarization. The [derivation and example](docs/gamma.md) explain why the longitudinal channel vanishes on the body diagonal.

## Run the paired experiment

To reproduce a specific A2 discovery sample, add `--stream discover` and use the same seed, column dimensions and default controls. The [sample comparison](docs/paired.md#match-the-discovery-screen) checks both the microscopic Hamiltonian and the screening grid. The default paired stream remains unchanged.

Use Python 3.11 or newer in a clean virtual environment. Run the following commands in the directory containing the verified release wheel. Check its SHA-256 against the release manifest before installation. With a source tree instead, run `python -m pip install .` from its root.

```console
python -m pip install ./kane3d-2.6.1rc2-py3-none-any.whl
python -m kane3d --version
python -m kane3d paired --material PbSe --nx 2 --ny 2 --lz 6 --seed 101 --out runs/pair
```

The paired example runs on a CPU. Choose a new output directory on each run. The command compares columns at 77 K with identical disorder. The odd step reverses two valley amplitudes on every forward bond. The classical network uses hopping magnitudes, so its conductance should stay fixed. Test the sign convention with `--disable-phase` and a separate output directory.

Open **pair.json** to inspect the actual probe model, grid checks, residuals and matched-input hashes. Each parity also has a compressed NumPy archive with the normal vector, energies, weights, transmission and contributions to both integrals. The command returns 0 for a numerically accepted pair, 1 for an unsuccessful comparison and 2 for handled input or output errors. Acceptance has no requirement on which parity conducts more.

When no interior dephasing probe is active, the thermal audit also integrates the wide-band transmission from its complex poles. Two real grids can miss the same resonance. A discrepancy or an unresolved modal expansion vetoes the numerical result. The diagnostic preserves the sampled spectrum and both values. For dephasing columns the pole shortcut is inapplicable because the probe widths vary with energy.

The solver sets the left occupation to one and the right to zero, then interchanges them. At every connected probe the two solutions must sum to one. When that check, the current residual or the occupation bounds fail, it repeats the calculation by eliminating probes with positive transition rates. The mesh report records these recalculations. It separately counts rows in components with exactly zero connection to either lead. Their occupations are undetermined and do not enter the measured current. Even the weakest nonzero connection is retained.

The example records the thermal derivative at a fixed potential profile and the finite-bias current separately. The derivative can differ from the secant conductance and the differential conductance of a self-consistent device. The reported suppression is
`(G_C + G_f) / (G_Q + G_f)`, with `G_f = 1e-10 G_0` and `G_0 = 2e²/h`. The floor regularizes the ratio. It has no demonstrated connection to a detector's noise floor. Check the raw values before interpreting a large ratio.

The notebook in the release bundle uses the same wheel and produces a figure. It checks every installed package file against that wheel and exercises a restart after an interrupted screen. A Colab run needs the matching wheel, a compatible Python environment and, for GPU screening, CuPy built for the runtime's CUDA version. The notebook writes to a new working directory without mounting Drive.

## What the earlier paired experiments tested

The 2.6.0 study fixed 128 new disorder realizations across 2 × 2 PbSe and PbS columns of lengths 10 and 20. With the default model at 77 K the odd-step calculation gave lower quantum conductance in every pair. All 128 odd values were below the reporting floor. The archived expression missed both prediction criteria on the individual odd columns. A numerical pass therefore says little about the size or predictability of a device effect. The release report separates these results from the historical campaign and records the second candidate's replay.

Use `kane3d.discovery.oracle.column_probe_paths` to separate the direct term, paths through each family of dephasing probes, and paths through both. These are contributions to the model transmission at fixed energy. A visit to a shared reservoir does not establish a microscopic change of valley.

Add `--paths` to the paired command and choose a fresh directory to generate two more NumPy archives. The `probe_paths` entries in `pair.json` identify the order of the four classes, conditional visit counts and sum checks. Use `--intervalley-fraction 0` for a separate intervention that disables the shared reservoir. The propagator changes under that intervention.

### Numerical diagnostics

The reciprocal solver checks probability conservation and reciprocity per energy. At a flagged node it factors each full band matrix with pivoting. The retry uses the same energy, contacts and probe widths. It checks the inverse residual and flux from both contacts, then records the original and replacement defects under `scattering_retries`. A second failure stops the calculation. A numerical pass does not guarantee convergence of a separate energy integral, particularly for narrow resonances with probes switched off.

The three-dimensional self-consistent solver uses up to two CPU workers for sparse matrix applications on large probe blocks. For a constrained batch job choose `probe_workers=1` and limit external BLAS threads. Record wall time separately from the iteration count, potential, density and residual.

## Choose a physical model

| Question | Method | Scope of the check |
| --- | --- | --- |
| How do interfaces and strain affect confinement? | Eight-band Kane Hamiltonian in a periodic plane-wave basis with Burt–Foreman ordering and Pikus–Bir strain | Hermiticity, basis and mesh convergence, high-momentum weight, time-reversal pairs |
| Which states bound an atomistic gap? | Tight binding with spin–orbit coupling and surface passivation, stochastic density of states and Chebyshev filtering | Electron count, orbital character, residuals, small dense references |
| Does an imposed valley phase affect an intact column? | Multi-terminal Green functions and a matched classical network for PbSe or PbS | Identical inputs, independent grids, flux and probe balance, phase controls |
| Can a large disorder ensemble be ranked quickly? | Reduced two-channel batched scattering with an approximate reinjection rule | Check incident flux, grid sensitivity and a subset against the full column calculation |

The column model uses effective gaps, neck couplings and scattering parameters. It does not automatically downfold the atomistic or eight-band Hamiltonian. The absorption estimate uses a separate optical model. Comparisons with fabricated devices require independent calibration of the couplings, contacts, disorder and measurement sensitivity.

For a nonzero scalar magnetic field, the full comparator uses a uniform axial field in the Landau gauge. In Python, `orbital_field="symmetric_z"` selects an equivalent gauge. The `legacy_v24` convention reproduces older orbital phases with a different curl. Keep those finite-field results separate. The two-channel screen supports zero field only.

## Other entry points

From the source root, run the 14 nm HgTe/CdTe cage, then inspect one historical screening preset.

```console
python -m kane3d run examples/hgte_cdte_14nm_cage.yaml --out runs/cage
python -m kane3d discover --zone A2 --lz 6 --seed 101 --tier cpu-ci --skip-minimax --json --out runs/screen.json
```

For the cage, test the basis separately from the composition mesh. Higher cutoffs can reduce the outer-shell weight while increasing the probability above a fixed momentum threshold. The companion `benchmarks/release_26/cage_validation.py` program reports both quantities. Retain failed tests.

The [optional dynamics guide](docs/dynamics.md) explains how to interpret drive spectra, dipole power balance, switching noise and kinetic estimates. Historical optical gain and driven-topology labels are superseded. The release reports frequency-resolved extinction and local quasienergies instead.

The `discover` command evaluates a preset on a screening grid. Its tier sets a precision policy for the column calculation on CPU. The batched screen and atomistic solvers can use a GPU. Each report identifies the executed backend. The paired and screening commands use different disorder generators. Share an explicit normal vector for a model-to-model comparison.

| Preset | Default case |
| --- | --- |
| A0 | PbS at 300 K, single control column. The full Ohmic test requires several voltages. |
| A1 | HgTe at 77 K, neck and trap transport |
| A2 | PbSe at 77 K, odd step |
| A3 | HgTe at 70 K, Auger observable |
| A4 | CsPbBr₃ at 15 K, collective absorption |

An archived expression can parse and conserve units yet extrapolate poorly. The structural tests, conservation checks and out-of-sample prediction scores have separate outcomes. Keep direct cohorts and any resampling around a peak separate. The [A2 prediction audit](docs/prediction.md) explains why the example can pass its software test while a fitted expression fails on new data. See the [changes](CHANGELOG.md) and [benchmark programs](benchmarks/release_26/) for the verification workflow.

## Atom-to-pixel handoff

`python -m kane3d export-handoff --input sections.json --arrays spectra.npz --out runs/pixel --stem sample`

Supply `meta`, `optical_kubo`, `transport_miniband`, `provenance` and optional `vibrational` lines as defined in [the v1 exporter](src/kane3d/solvers/atom_to_pixel_handoff.py). The four equal-length NPZ vectors are `omega_eV`, `sigma_re_S_m`, `sigma_re_stderr_S_m` and `alpha_cm1`. Alternatively put them under `arrays` in the input JSON and omit `--arrays`. The exporter validates raw conductivity and errors before writing `sample.npz` and its SHA-256-locked `sample.json`. Use a fresh stem. File and canonical payload digests are computed by the writer, not supplied by the caller.

For in-memory results use `kane3d.solvers.build_handoff_from_kubo_and_superlattice(kubo_result, transport_report, ...)`. Supply the run's target wavelength, gap matching mode, active count, block size, KPM moment count and provenance (`git_commit`, `wheel_sha256`, `gpu_name`). Always provide the physical box atom count as `n_box_atoms`. Padded sites and basis dimensions can differ from the atom count. An unavailable Urbach fit requires an explicit `e_u_urbach_meV`. The exact full trace has no sampling variance; stochastic runs must include standard errors.

## Test and reproduce

On Linux set `OPENBLAS_NUM_THREADS=1` before starting Python to avoid OpenBLAS oversubscription and stalls in the FFT-VCA ARPACK comparison. The release wrapper also pins OpenMP and MKL.

From the source tree, install the development dependencies. The `jax`, `io`, `web`, `gpu` and `docs` extras enable additional components. The `gpu` extra targets CUDA 12. Use a single CuPy distribution that matches your driver and runtime.

```console
python -m pip install ".[dev,jax,io,docs]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -ra --junitxml=runs/tests.xml
python -m mkdocs build --strict
```

For a wheel-only test set `KANE3D_TEST_INSTALLED=1` and remove any source overlay from `PYTHONPATH`. The host compiler tests require g++. The large three-geometry HgTe regression runs when a compatible GPU is detected or `KANE3D_RUN_SLOW_N12=1` is set. Compare reports by test name with [summarize_test_coverage.py](scripts/summarize_test_coverage.py). The legacy reference data are bundled. Set `KANE3D_TB_GUI_DIR` only to repeat the comparison against a separate installation of the original reference code.

### Windows and CUDA

On the tested Windows CUDA 12.9 host the default CuPy 14.3.0 FFT path through nvmath 1.1 terminated a full regression process. Use the included PowerShell launcher in your activated environment. It sets `CUPY_ACCELERATORS=cub` and one CPU thread per math library for this process, then restores the previous values. The test still uses the GPU. For direct Python sessions set the same environment variable before importing CuPy.

```powershell
.\scripts\windows_gpu.ps1 -m pytest -q -ra --junitxml=runs/windows-gpu.xml
```

The compiler-dependent tests can run under Linux or Ubuntu in WSL. Check the union of passing test identifiers before reporting full coverage. The portable A2 disorder sampler uses a symmetric covariance square root. Explicit stored disorder vectors take precedence when replaying historical inputs.

### Candidate verification

Run `python scripts/verify_candidate.py --help` in the source distribution. Supply the wheel and an independently recorded digest. Add `--installed` from the environment to validate all installed package files and `--sdist` with `--sdist-sha256` to check every source member. The notebook is tied to this wheel. A rebuild with a different digest requires a separately generated notebook. Reconcile complete test reports with `--reports` and `--test-count`. This static check complements the [physical examples](docs/tutorials.md).

The CUDA screen selects a two-channel specialization for one-dot cross sections. Wider columns use the general kernel. An initial call can include compilation, and a different width can introduce a second compilation. Time first calls and repeated calls separately. Report the device, cache state, problem size and residuals alongside any timings.

The [paired guide](docs/paired.md) explains the parity model and the three controls. The text in `benchmarks/archive_v24` is an immutable input to the v2.1 reference predicates. Its figure order and wording are checked separately from the revised manuscript.

## Device-model audit

The mesa solver returns current and voltage magnitudes. It checks the sum of the internal and contact drops against the applied bias for each pinhole count. The DC, B1 and B2 log-current protocols require positive current at nonzero bias. B1 integrates a discrete Poisson mixture over pinhole count, including for large mesas. It widens the initial support until the probability omitted from the two tails is below $5\times10^{-16}$ in exact arithmetic. This bounds missing probability mass. It does not bound quantile displacement where the density is small.

Both arguments use the same weighting rule. An implicit quantum weight is derived from observable divergence only for a mixed quantum–classical pair. Two quantum laws retain their own weights. Identical laws admit the same defect sample and must give zero distance. Older Path B checkpoints can fail their deterministic replay check after these corrections. Keep the original environment for archival replay and use a fresh directory for updated analyses.

A finite adversarial search supplies a feasible distance and hence an **upper bound** on the minimum. A small distance can exhibit a confounder. A large search result alone cannot guarantee experimental separation. Activation energies, defect ranges and noise in these protocols are model inputs. Keep these calculations separate from the microscopic predictions.

## Citation and license

Use [CITATION.cff](CITATION.cff) and record the exact version, wheel digest, configuration, backend and random stream. This release has no assigned publication DOI. The code is distributed under the [MIT license](LICENSE).

## Additional verification in the source archive

The [HgTe example](docs/band_edges.md) predicts a displaced band edge before solving the extra points. It includes the cyclic layer solver, the two-state response calculation and checks against an independent stencil. Install the optional response dependencies for that example. The same guide describes the longitudinal convention for sparse velocity assembly on an implicit 3D grid.
