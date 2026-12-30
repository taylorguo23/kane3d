# Kane3D 2.6.1rc3

**Explore semiconductor quantum dots in 3D, calculate their electronic states and compare transport through disordered arrays.**

**[Download Kane3D Studio for Windows x64](https://github.com/taylorguo23/kane3d/releases/download/v2.6.1rc3/Kane3D-Studio-2.6.1rc3-Setup.exe)** · [SHA-256 checksum](https://github.com/taylorguo23/kane3d/releases/download/v2.6.1rc3/SHA256SUMS.txt) · [Release notes](https://github.com/taylorguo23/kane3d/releases/tag/v2.6.1rc3)

[Open Studio](#open-studio) · [Worked examples](#worked-examples) · [Manuscripts](#manuscripts) · [Upgrading from v1](docs/migration.md) · [Verification](docs/validation.md)

[![Kane3D Studio showing a 2 × 2 × 2 array of necked HgTe/CdTe dots, diameter and tiling controls, and the simulation preview toolbar](docs/assets/studio-periodic.png)](docs/studio.md)

*The HgTe/CdTe superlattice in Studio. Change the neck diameter, rotate the structure and inspect the interface between neighboring dots. [Follow the illustrated walkthrough](docs/studio.md).*

## Open Studio

**Windows desktop.** The [2.6.1rc3 installer](https://github.com/taylorguo23/kane3d/releases/download/v2.6.1rc3/Kane3D-Studio-2.6.1rc3-Setup.exe) is an unsigned preview for Windows 10 or 11 x64. Verify the [SHA-256 checksum](https://github.com/taylorguo23/kane3d/releases/download/v2.6.1rc3/SHA256SUMS.txt), run setup and select **Install**, then **Launch**. Studio includes Python and runs CPU previews offline. You need .NET Framework 4.8 and a browser with WebGL 2. See the [Windows guide](packaging/windows/User%20guide.md) or [build from source](packaging/windows/README.md).

**From source.** Download and extract the repository, or clone it with Git. Open a terminal in the folder containing `pyproject.toml`. Use Python 3.11 or 3.12 and a browser with WebGL 2. No CUDA or Node.js installation is needed for Studio.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m kane3d studio --device cpu
```

**Linux or WSL**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m kane3d studio --device cpu
```

The Python command opens [127.0.0.1:8502](http://127.0.0.1:8502). Keep the terminal open. Press **Ctrl+C** to stop the server. The desktop installer chooses an available port and provides a **Stop and exit** button.

### Try a core/shell dot

1. In **3D Studio & Upload**, choose **2-Anion Core/Shell QD + Eshelby Strain**.
2. Keep the CdSe/ZnS defaults. Drag to rotate, scroll to zoom and select **Darkroom** to match the view below.
3. Click **Run Fast kane3d Audit**. Find **Live Backend** and compare the bulk material gap with the stored confined reference.

![CdSe core with a ZnS shell and the live audit readout below the viewport](docs/assets/studio-audit.png)

For this preset the CdSe bulk card gives **1.7780 eV**. The **2.3887 eV** confined gap is an archived benchmark for a particular geometry. Moving a slider updates the scene. To compute and save a new spectrum, use a solver with a specified geometry and basis.

## Worked examples

Run these from the source root in your virtual environment. On Windows replace `python` with `.\.venv\Scripts\python.exe` if the environment is inactive. Give each run a fresh output directory. See [installation and CPU settings](docs/installation.md) for wheel verification, thread limits and Windows troubleshooting.

### 1. Find the gap of a strained periodic cage

```console
python -m kane3d run examples/hgte_cdte_14nm_cage.yaml --out runs/cage
python -m kane3d audit runs/cage --json
```

The eight-band continuum calculation samples 13 wave vectors. At cutoff M = 4, the gap at Γ is about **0.19472 eV**. Check `passed` in the audit output. It verifies the saved files and numerical tolerances at this cutoff. [Check basis convergence separately](docs/tutorials.md#the-periodic-cage).

### 2. Test how the HgTe gap changes with direction

```console
python -m kane3d gamma --neck-nm 2.5 --direction 1 1 1 --out runs/gamma
```

Open `runs/gamma/ray.json` for the requested [111] direction. In the projected atomistic model the gap slope is **−7.218 meV per reciprocal lattice unit**. The negative sign means the direct gap initially decreases away from Γ. It does not locate the global minimum.

[![The calculated slope follows the symmetry prediction, and the longitudinal polarization fraction vanishes along the body diagonal](docs/assets/hgte-meridian.png)](docs/gamma.md)

*The command also generates this angular scan as `meridian.png`, `meridian.pdf` and `meridian.csv`. [Read the derivation](docs/gamma.md).*

### 3. Compare matched PbSe columns

```console
python -m kane3d paired --material PbSe --nx 2 --ny 2 --lz 6 --seed 317 --refined --out runs/pair
```

Open `runs/pair/pair.json`. Both columns use the same disorder. The odd step changes the relative signs of valley amplitudes while the classical hopping magnitudes stay fixed.

| Check | Expected for seed 317 |
| --- | ---: |
| Even quantum conductance, G/G₀ | 3.4968 × 10⁻⁸ |
| Odd quantum conductance, G/G₀ | 7.1733 × 10⁻¹⁰ |
| Absolute classical difference, G/G₀ | 0 |
| `pair.accepted` | `true` |

The calculation includes a coarse screening comparison, so a grid warning is expected. Interpret the refined results. The direction of the change is qualitative. The [matched transport guide](docs/paired.md) explains the reporting floor, leakage controls and quadrature checks.

### 4. Bound the effect of contact heating

```console
python examples/contact/eight_dot.py
```

The eight-dot PbSe example holds the internal field fixed at **42.210 mV**. Each entry is a fraction of the **voltage-probe conductance G** at that field.

| Perturbation or comparison | JSON field | Fraction of G |
| --- | --- | ---: |
| Uniform heating | `fine.thermal` | 1.00% |
| Logistic filter at 80 meV | `split3.fraction` | 51.65% |
| Optimal common filter | `fine.optimal` | 52.82% |
| Full voltage-probe minus elastic gap | `fine.gap` | 98.54% |

The JSON stores fractions. Multiply by 100 for percentages. The bounds describe changes in conductance. They cannot tell you how much energy dissipates. [See the contact calculation](docs/contact_response.md).

## Manuscripts

| Manuscript by Tianle Guo | Read | Rebuild |
| --- | --- | --- |
| Kane3D software guide for SciPost Physics Codebases | [PDF](papers/Kane3D_guide.pdf) | [LaTeX and figures](papers/Kane3D_guide_latex_source.zip) |
| Bounding the conductance change from energy relaxation with contact currents | [PDF](papers/Contact_energy_relaxation.pdf) | [LaTeX and figures](papers/Contact_energy_relaxation_latex_source.zip) |

These are [manuscript drafts](papers/README.md). Cite the software using [CITATION.cff](CITATION.cff) and report the version, configuration, numerical precision and random seed.

## Choosing and checking a model

The strained eight-band HgTe/CdTe cage, ten-orbital atomistic HgTe neck and four-valley PbSe/PbS columns have different Hamiltonians. Results do not transfer automatically between them. Studio displays historical v2.1 GPU benchmarks. This candidate makes no new GPU scaling claim.

- [Validation limits](docs/validation.md) and [numerical notes](NUMERICAL_NOTES.md) cover convergence, floor sensitivity, the unsuccessful A2 fit and the withdrawn optical and switching interpretations. Recompute finite-field PbS and PbSe results before comparing versions.
- [Command reference](docs/cli.md) · [Python API](docs/api.md) · [Colab notebook](notebooks/kane3d_neoai_anomaly_colab_campaign.ipynb) · [Test instructions](docs/installation.md#source-tests)
- [Migration from 1.0.0](docs/migration.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
