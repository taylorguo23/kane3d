# A paired transport calculation

A pair compares two reduced columns with the same normal variates, geometry, temperature and contact settings. The paired preset fixes 77 K, a 40 mV applied bias and a Fermi energy of 0.25 eV. Conductance is reported in units of G₀ = 2e²/h. The 40 mV current, its secant and the thermally weighted conductance answer different questions.

## Match the discovery screen

The two commands below compare the **same odd sample** on the historical screen and on the refined grids.

```console
python -m kane3d discover --zone A2 --lz 6 --seed 101 --tier cpu-ci --skip-minimax --json --out runs/a2-screen.json
python -m kane3d paired --lz 6 --seed 101 --stream discover --out runs/a2-check
```

A seed alone does not identify a structural realization. The default `paired` command seeds PCG64 directly and draws one normal vector. This keeps the paired experiment reproducible across material changes. The `discover` stream first hashes the material, dimensions, seed and card identifier and then interleaves normal and uniform draws. For an intact, trap-free sample, the paired audit can store those uniforms as normal quantiles because they only determine binary masks. It verifies the resulting Hamiltonian and contact width against the native screen for each parity.

Run both commands on the same machine and precision policy with matching geometry, valley controls and the default screen grid. Compare the **odd** audit to A2. The stored even calculation supplies the separate control. An agreement in the two screen values does not establish thermal convergence.

```python
import json
import math
from pathlib import Path

def read(name):
    return json.loads(Path(name).read_text(encoding="utf8"))

screen = read("runs/a2-screen.json")["zones"][0]
odd = read("runs/a2-check/pair.json")["odd"]
assert screen["config"] == odd["config"]
assert screen["hamiltonian_sha256"] == odd["hamiltonian_sha256"]
assert screen["energy_grid_points"] == odd["screen_points"]
assert math.isclose(screen["quantum_conductance_G0"], odd["screen_G_Q_G0"], rel_tol=2.e-10)
print("Screen and refined G/G0", odd["screen_G_Q_G0"], odd["G_Q_G0"])
```

Byte digests are strict in one environment. Different numerical libraries can change the last bit of a trigonometric function or matrix entry. Keep the full normal vector and record both libraries for cross-platform numerical comparisons.

## The bond convention

Use four equivalent envelope components per band. In the symmetric mode u = (1,1,1,1)/2, the dominant hopping has projector P = uu†. The odd bond multiplies one end by D = diag(1,−1,1,−1). For v = Du the ideal positive link becomes uv†. Its adjoint is the reverse link. Applying the same site basis change consistently to all incident links and reservoirs cannot by itself change an observable.

In the coherent rank-one limit label u at site (x,y,z) by x+y+z and v by x+y+z−1. For identical odd signs on every positive axis, a hop preserves this label. Ideal full end contacts have disjoint support for Lz > nx + ny. A transverse hop can reconnect two successive axial hops in a shorter box. This argument assumes open lateral boundaries, valley-independent onsite terms and nonzero scalar bonds. Finite leakage, onsite splitting and reservoirs that share an occupation across modes change the conclusion. The chosen sign is a modeling assumption. A geometrical plane count alone cannot fix microscopic hopping amplitudes.

## Reproduce the controls

```console
python -m kane3d paired --material PbSe --lz 6 --seed 101 --paths --out runs/standard
python -m kane3d paired --material PbSe --lz 6 --seed 101 --disable-phase --out runs/no-phase
python -m kane3d paired --material PbSe --lz 6 --seed 101 --intervalley-fraction 0 --out runs/no-shared-probe
```

The first run partitions the integrated transmission into paths through neither, one or both probe families. The second removes the imposed sign difference, so the matched parities should coincide. The third removes one reservoir family and recomputes propagation. A path may visit the shared reservoir even when changing that reservoir has little effect on net transmission.

## Read the evidence

The [classical network](classical.md) page describes the local dimer channels and the treatment of weak branches. The paired preset uses intact, trap-free columns. The separate A1 preset exercises the trap model.

- Check the pass flags and the matched-input hashes before comparing the two spectra. Distinct adaptive grids can have different lengths. Use each archive's own nodes and weights.
- In a dephasing probe the occupation balances at every energy. In a voltage probe a chemical potential balances the integrated current. Keep these conventions separate. A failed solve or a fallback can change the comparison.
- Inspect reciprocal-scattering and probe retries. The dense retry keeps the energy and couplings fixed. In a coherent column the pole integral can veto agreement between two real grids that miss the same resonance.
- Read raw GQ and GC before computing S = (GC + f)/(GQ + f). At the default f = 10⁻¹⁰ G₀ a value below f is especially sensitive to the chosen regularization. Try f = 0, 0.1f, f and 10f using the same raw data. The floor has no detector calibration.
- Equal classical or optical outputs can follow from the terms retained in the model. Demonstrating an optical gain or assigning an experimental detection threshold requires independent evidence.

The included `benchmarks/release_26` programs cover the geometric selection rule, finite-bias integration, independent replay, contact feedback and path decomposition. Keep the archived prediction and all held-out outcomes fixed when comparing a new fit.
