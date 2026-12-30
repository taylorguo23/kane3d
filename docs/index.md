# Kane3D 2.6.1rc4

Kane3D models electronic states in semiconductor nanostructures and charge transport through arrays of quantum dots. This release includes an eight-band continuum solver, an atomistic tight-binding solver and a reduced transport model. Each uses a different basis and a different physical input.

[Install Kane3D](installation.md) and run `python -m kane3d studio` to explore a structure in your browser. The [Studio walkthrough](studio.md) shows how to run a solver, compare saved results and export data and plots.

[![Studio showing a periodic array of HgTe dots with vacuum pores](assets/studio-periodic.png)](studio.md)

## Choose a calculation

| Question | Starting point | Check before interpretation |
| --- | --- | --- |
| How does the gap first change away from Γ? | [Directional limit and polarization](gamma.md) | Initial multiplet, orbital positions and final-state sum |
| Where do states concentrate in an HgTe/CdTe cage? | [Periodic continuum calculation](tutorials.md#the-periodic-cage) | Basis cutoff, strain, Kramers pairs and high-momentum content |
| Does the lowest sampled transition occur at Γ? | [Atomistic calculation](tutorials.md#the-atomistic-gap) | Occupied-state count, direct and indirect gaps and k-point coverage |
| How does a valley-dependent sign affect transmission? | [Matched PbSe or PbS columns](paired.md) | Identical disorder, probe model, quadrature and reporting floor |
| Can two simulated device responses be distinguished? | [Screening and controls](tutorials.md#screening-and-controls) | Parallel leakage, contacts, detector assumptions and an identical-model null |

## First calculation

After [installation](installation.md), run one short pair. Give each run a new output directory.

```console
python -m kane3d paired --material PbSe --nx 2 --ny 2 --lz 6 --seed 101 --out runs/pair
```

Read `pair.json` alongside its two spectral archives. A numerical acceptance indicates that the input and solver checks passed. A physical comparison additionally needs controls and a target observable. The [paired guide](paired.md) explains the sign convention and the limits of the model.

## What changed in this release

Before upgrading from 1.0.0, check the [migration guide](migration.md). The candidate adds a compact rocksalt operator, revises field reversal for PbS and PbSe, and validates optical file pairs. Review the [verification limits](validation.md) before comparing with earlier calculations. The archived 2.6.0 example data use their original Hamiltonians.

The paired calculation retains spectra, mesh diagnostics, branch choices and matched-input digests. It records retries at the sampled energies. Screening on a single transverse dot uses a compact CUDA implementation of the same recurrence as wider columns. The [installation guide](installation.md) covers Windows, GPU selection and source verification.

The v2.1 design notes describe an earlier benchmark release. Their performance numbers and example commands have historical scope. Use the [command reference](cli.md) for this release.
