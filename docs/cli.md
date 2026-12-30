# Command reference

Use `python -m kane3d --help` to see the commands in the selected Python environment. Add `--help` to any subcommand for the argument syntax of that installation.

## Optical export

Use the [file exchange instructions](validation.md#file-exchange) with the raw optical spectrum and its sampling errors.

    python -m kane3d export-handoff --input sections.json --arrays spectra.npz --out runs/pixel --stem sample

The output is a data exchange bundle. Device simulation and calibration are outside this command.

## State calculations

| Invocation after `python -m kane3d` | Output |
| --- | --- |
| `--version` | Package version |
| `presets` | Material cards and preset checks |
| `run SPEC --out DIRECTORY` | Solve a YAML or JSON specification and write a numerical bundle |
| `audit DIRECTORY --json` | Check both SHA-256 digests and the saved numerical gates |
| `benchmark --M 4 --strain --precision c128 --out DIRECTORY` | Solve the periodic HgTe/CdTe cage in double precision |

The benchmark supports M = 3 and M = 4. Use `--no-strain` to switch off the elastic contribution. The mixed-precision option is `c64_ritz128`. Compare energies and residuals in the retained subspace before interpreting a small difference.

## Paired transport

```console
python -m kane3d paired --material PbSe --nx 2 --ny 2 --lz 6 --seed 101 --out runs/pair
```

`--material` accepts PbSe and PbS. A length of at least two and a nonnegative seed are required. The output directory must be new or empty.

| Control | Meaning |
| --- | --- |
| `--stream` | Use `paired` (default) for the original normal vector, or `discover` to reproduce the screened A2 sample |
| `--disable-phase` | Disable the imposed parity-dependent sign |
| `--leakage` | Non-projective hopping amplitude, default 0.045 |
| `--splitting` | Onsite valley splitting scale, default 0.08 |
| `--probe-scale` | Overall dephasing width scale, default 1 |
| `--intervalley-fraction` | Fraction of coupling assigned to the shared reservoir |
| `--paths` | Record the four classes of transmission paths and their sum checks |

The paired command returns 0 for a numerically accepted comparison, 1 for an unsuccessful comparison and 2 for a handled argument or execution error. The [paired guide](paired.md) explains the meaning of each intervention.

## Optional dynamics

Use `--dynamics q4_superabsorption` or `--dynamics q5_floquet` with `discover`. The [diagnostic guide](dynamics.md) explains the updated observables, retired fields and numerical checks. `--dynamics-backend gpu` requires CuPy and applies only to the optional Q models. The column and 3D slab screens continue to run on CPU. The default smoke grids are for quick checks. `--no-smoke` selects larger model grids.

## Column screening

```console
python -m kane3d discover --zone all --lz 10 --seed 101 --tier cpu-ci --json --out runs/presets.json
```

| Preset | Default material and temperature | Model question |
| --- | --- | --- |
| A0 | PbS, 300 K | Well-coupled negative control |
| A1 | HgTe, 77 K | Neck, contact and defect sensitivity |
| A2 | PbSe, 77 K | Valley phase in the odd-step configuration |
| A3 | HgTe, 70 K | Auger-related preset |
| A4 | CsPbBr₃, 15 K | Collective absorption preset |

`--zone` defaults to A1. `--energy-grid-n` controls the base quadrature, with a historical default of 48. The composite grid has additional windows and more total points. `--tier` chooses a precision policy for the CPU column calculation. Check the reported backend for the numerical execution. `--skip-minimax` omits the simulated device comparison. The optional `--dynamics` probes use smaller grids unless `--no-smoke` is supplied. A high score, an archived prediction and an independently confirmed observation are distinct quantities.

## Inspect local resources

```console
python -m kane3d studio --device auto --print-limits-only
```

This reports the selected device and local simulation budget, then exits. The base package includes [3D Studio](studio.md). Run `python -m kane3d studio` to launch it, or add `--no-browser` to print the local URL and open it manually. The separate `python -m kane3d ui` command uses Streamlit and Plotly. Install those optional dependencies with `python -m pip install ".[web]"` from the repository root. The numerical examples run directly in the terminal.
