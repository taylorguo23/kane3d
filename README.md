# Kane3D 2.6.1rc4

**Simulate semiconductor quantum dots and arrays.** Build a structure in 3D, calculate its energy levels and see where the electrons concentrate. Use Python to compare charge transport through arrays with the same disorder.

**[Download Studio for Windows x64](https://github.com/taylorguo23/kane3d/releases/download/v2.6.1rc4/Kane3D-Studio-2.6.1rc4-Setup.exe)** · [SHA-256](https://github.com/taylorguo23/kane3d/releases/download/v2.6.1rc4/SHA256SUMS.txt) · [First run](#run-your-first-simulation) · [Python installation](#install-from-source) · [Worked examples](#worked-examples) · [Manuscripts](#manuscripts)

[![Two periodic HgTe cells with additional sites in gold. Increasing neck diameter from 1.20 to 1.40 nm reduces the calculated gap at Γ from 628 to 425 meV.](docs/assets/hgte-neck.svg)](docs/assets/hgte-neck.svg)

**What happens when two dots share a wider neck?** In this HgTe array, widening the neck by 0.20 nm adds 24 sites per cell (gold). The gap at Γ, the center of the Brillouin zone, falls by **203 meV**.

## Open Studio

The [Windows installer](https://github.com/taylorguo23/kane3d/releases/download/v2.6.1rc4/Kane3D-Studio-2.6.1rc4-Setup.exe) includes Python. This prerelease is **unsigned**. Check the [checksum](https://github.com/taylorguo23/kane3d/releases/download/v2.6.1rc4/SHA256SUMS.txt), then select **Install** → **Launch**. Keep the control window open. Studio runs offline.

You need Windows 10 or 11 x64, .NET Framework 4.8 and a WebGL 2 browser. The installer was tested on Windows 11. If rc3 is still installed, open **Kane3D Studio 2.6.1rc4** from the Start menu. [Windows guide](packaging/windows/User%20guide.md) · [Release notes](https://github.com/taylorguo23/kane3d/releases/tag/v2.6.1rc4)

### Run your first simulation

| Set the geometry | Compare runs |
| --- | --- |
| [![The green Run Simulation button above the periodic array and the neck control at left](docs/assets/studio-periodic.png)](docs/assets/studio-periodic.png) | [![The comparison table shows both gaps, active sites and residuals](docs/assets/studio-compare.png)](docs/assets/studio-compare.png) |

1. In **3D Studio & Upload**, keep the default **3D Periodic Necked QDSL** with **Vacuum Pores** checked. The solver uses a single periodic cell with a 2.60 nm HgTe dot in vacuum. Tiling repeats it on screen.
2. Click **Run Simulation** above the 3D view on the right. Follow the progress bar or select **Cancel**. **Results** opens automatically with [energy levels and a density map](docs/assets/studio-results.png).
3. Choose **Edit inputs**, set **Neck Diameter** to 1.40 nm and run again. In **History**, select **Compare** on the first run.

| Neck diameter | Active sites per cell | Calculated gap at Γ |
| --- | ---: | ---: |
| 1.20 nm (default) | 290 | 0.627620 eV |
| 1.40 nm | 314 | 0.424968 eV |
| 1.60 nm | 314 | 0.424968 eV |

The last two settings select the same lattice sites. This is why changing a slider can leave the spectrum unchanged.

### Find and save results

- **Results** offers **JSON** for the full run, **CSV** for plotted data, **PNG** for a chart and **Print / Save PDF** for a report. Your browser controls where files go.
- **History** reopens runs after a restart. The Windows database is `%USERPROFILE%\.kane3d\studio.sqlite3`.

All ten presets support local CPU calculations within [Studio’s size limits](docs/studio.md#what-each-preset-computes). Run one at a time for up to ten minutes. **Quick preview** shows estimates and references. Coordinate uploads are for viewing only. [Studio walkthrough](docs/studio.md)

## Where do the electrons concentrate?

In **3D Studio & Upload**, choose **Try band structure** → **Run Simulation**. This loads a separate model of a **14 nm strained HgTe/CdTe cage**. Keep the plane-wave cutoff at M = 4.

[![Calculated energies along Γ–X–M–R–Γ, a ring of high probability density in a slice through the cage, and the x-polarized absorption spectrum at Γ](docs/assets/cage-spectrum.svg)](docs/assets/cage-spectrum.svg)

- **Bands.** The spacing between sorted levels 10 and 11 falls from **194.7 meV at Γ** to **54.0 meV at R**. A single Γ calculation cannot establish the minimum gap. Lines join levels by energy rank at each sampled point.
- **Density.** The bright ring marks high probability density for Γ levels 11–12. The plot averages the two states and scales the slice to its peak.
- **Absorption.** For x-polarized light, the selected Γ transitions give a peak near 0.213 eV at 0 K with 15 meV Gaussian broadening.

[Open the Studio results](docs/assets/studio-bands.png) · [Inspect strain and convergence](docs/tutorials.md#the-periodic-cage) · [Reproduce from the command line](#worked-examples)

## Choosing and checking a model

| Question | Model | Start here |
| --- | --- | --- |
| How does a neck or shell affect discrete levels? | Atomistic tight binding with spin–orbit coupling | [HgTe dots and arrays](docs/studio.md) |
| How does strain redistribute states in a periodic cage? | Eight-band Kane model with plane waves | [Cage calculation](docs/tutorials.md#the-periodic-cage) |
| How does disorder affect the distribution of energies? | Kernel polynomial estimate of a broadened density of states | [Film and trap presets](docs/studio.md#what-each-preset-computes) |
| Can a valley phase change conductance at fixed disorder? | Four-valley PbSe/PbS transport with contacts and probes | [Matched columns](docs/paired.md) |

The atomistic, continuum and transport calculations use different Hamiltonians. Specify the model when reporting results. The film and trap estimates cannot resolve individual levels or a gap. [Validation guide](docs/validation.md)

## Install from source

Use Python 3.11 or 3.12. Run the installation commands from the folder containing `pyproject.toml`. The browser interface comes prebuilt. These examples run without CUDA or Node.js.

```console
git clone https://github.com/taylorguo23/kane3d.git
cd kane3d
```

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m kane3d studio --device cpu
```

</details>

<details>
<summary><strong>Linux or WSL</strong></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m kane3d studio --device cpu
```

</details>

Keep the terminal open. If the tab does not open, visit the printed local address, normally [127.0.0.1:8502](http://127.0.0.1:8502). Press **Ctrl+C** to stop. The Windows installer chooses an available port and provides **Stop and exit**.

[Install the release wheel](docs/installation.md#install-from-a-wheel) · [CPU settings](docs/installation.md#run-the-cpu-examples) · [Upgrade from v1](docs/migration.md) · [Run the tests](docs/installation.md#source-tests)

## Worked examples

Run these commands from the repository root with the environment active. On Windows you can replace `python` with `.\.venv\Scripts\python.exe`. Use a fresh output directory for each calculation.

### 1. Find the gap of a strained periodic cage

```console
python -m kane3d run examples/hgte_cdte_14nm_cage.yaml --out runs/cage
python -m kane3d audit runs/cage --json
```

The [input file](examples/hgte_cdte_14nm_cage.yaml) samples 13 points along Γ–X–M–R–Γ. Look for `passed` in the audit and a Γ spacing near **0.194721 eV**. The audit checks the saved arrays and numerical tolerances at this cutoff. [Test basis convergence separately](docs/tutorials.md#the-periodic-cage).

### 2. Test how the HgTe gap changes with direction

```console
python -m kane3d gamma --neck-nm 2.5 --direction 1 1 1 --out runs/gamma
```

In `runs/gamma/ray.json`, the projected atomistic gap initially decreases along [111] with a slope of **−7.218 meV per reciprocal lattice unit**. This is a directional derivative near Γ. The command also saves the angular scan in CSV, PNG and PDF.

<details>
<summary>See the angular scan and polarization</summary>

[![Gap slope and polarization along an angular path from the cube axis through the body diagonal](docs/assets/hgte-meridian.png)](docs/gamma.md)

[Read the derivation and symmetry checks](docs/gamma.md).

</details>

### 3. Compare matched PbSe columns

```console
python -m kane3d paired --material PbSe --nx 2 --ny 2 --lz 6 --seed 317 --refined --out runs/pair
```

The two columns share the same disorder. The odd step changes relative signs of valley amplitudes while keeping classical hopping magnitudes fixed. Open `runs/pair/pair.json` and check `pair.accepted` is `true`. A coarse-grid warning is expected. Use the refined values below for seed 317, with G₀ = 2e²/h.

| G/G₀ | Even step | Odd step |
| --- | ---: | ---: |
| Quantum | 3.4968 × 10⁻⁸ | 7.1733 × 10⁻¹⁰ |
| Classical | 1.1027 × 10⁻⁸ | 1.1027 × 10⁻⁸ |

Treat the [odd-step trend](docs/paired.md) as qualitative. In the earlier [sensitivity study](NUMERICAL_NOTES.md), changing the reporting floor moved the contrast from 4012.1× to 9.02×. At 77 K and 40 mV, just 0.0231% of the area conducting in parallel through even steps halved the contrast.

### 4. Bound the effect of contact heating

```console
python examples/contact/eight_dot.py
```

This example replays a fixed eight-dot PbSe Hamiltonian. Each percentage is a fraction of the **voltage-probe conductance G at the fixed internal field of 42.210 mV**. The script prints JSON fractions. Multiply them by 100 for percentages.

| Case | JSON key | % of G |
| --- | --- | ---: |
| Uniform heating | `fine.thermal` | 1.00% |
| Logistic filter at 80 meV | `split3.fraction` | 51.65% |
| Optimal common filter | `fine.optimal` | 52.82% |
| Full voltage-probe minus elastic gap | `fine.gap` | 98.54% |

These [contact bounds](docs/contact_response.md) describe conductance changes. They cannot determine the energy dissipated. In the separate [phonon example](examples/phonon/README.md), finite-coupling results still fail the mesh convergence test.

## Manuscripts

| Manuscript by Tianle Guo | Read | Rebuild |
| --- | --- | --- |
| Kane3D software guide for SciPost Physics Codebases | [PDF](papers/Kane3D_guide.pdf) | [LaTeX and figures](papers/Kane3D_guide_latex_source.zip) |
| Bounding the conductance change from energy relaxation with contact currents | [PDF](papers/Contact_energy_relaxation.pdf) | [LaTeX and figures](papers/Contact_energy_relaxation_latex_source.zip) |

The [drafts](papers/README.md) describe 2.6.1rc3. For the rc4 interface, use the [Studio guide](docs/studio.md). Cite the software with [CITATION.cff](CITATION.cff) and report your configuration, version, numerical precision and random seed.

## Reference and validation

- [Command reference](docs/cli.md) · [Python API](docs/api.md) · [Colab notebook](notebooks/kane3d_neoai_anomaly_colab_campaign.ipynb)
- [Numerical notes](NUMERICAL_NOTES.md) cover the unsuccessful A2 fit, withdrawn optical and switching interpretations, and integration limits. Recompute [finite-field PbS and PbSe results](docs/validation.md#finite-magnetic-field) before comparing versions.
- Studio's GPU benchmarks are historical v2.1 results. This release makes no new GPU scaling claim.
- [Build the installer](packaging/windows/README.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
