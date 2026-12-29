# Checking energy integration

The default comparator uses the historical composite screening grid. At base 48, only 48 of 384 new PbS benchmark conductances agreed within 0.1% of their refined values. The API warns at screening bases up to 64 because they use identical nodes. A larger base carries no accuracy guarantee. Every mode requires a positive integer base, even though refinement chooses its own nodes.

Run a short PbSe example with a machine-readable report.

```console
python -m kane3d discover --zone A2 --lz 3 --skip-minimax --refined --json
```

The supported presets are A0 (PbS) and A2 (PbSe). The default A1 preset and the mixed `all` request are unsupported in refined mode. Diagnostics go to stderr. Each entry in `zones` includes the mode, rule digest, model and convergence history.

```python
from kane3d.discovery import get_canonical_discovery_configs
from kane3d.discovery.oracle import compare_quantum_classical

cfg = get_canonical_discovery_configs(lz=3)["A2"]
result = compare_quantum_classical(cfg, refined=True)
audit = result.extra_observables
print(result.quantum_conductance_G0, audit["conductance_definition"])
for rule in audit["refinement"]:
    print(rule["order"], rule["nodes"], rule["drift"], rule["residuals"])
```

The evaluator, batch comparison, precision anchor, conjugate sweep and `QuantumClassicalComparator` also accept `refined=True`. An instance can override its mode for one call. To identify an integration in downstream caches, include `energy_grid_mode` and `energy_rule_sha256` with the configuration, Hamiltonian digest, precision and probe controls. The digest covers the screening nodes or the refined nodes and their eV weights.

## How a rule is evaluated

The solver uses one realization of a connected eight-orbital PbS or PbSe column with a 1×1 or 2×2 cross section, 3 through 20 layers, active interior probes and temperature at least 1 K. It extends both sides of the bias window by 40 kBT. The resulting interval has half-width |V|/2 + 40 kBT in eV. Frozen damping eigenvalues guide panel placement. The solver reevaluates the energy-dependent linewidths and all directional transmissions on every Gauss–Legendre node.

| Order | Hint bin width / kBT | Offset within bin | Panel width / pole distance | Background width / kBT |
| --- | --- | --- | --- | --- |
| 6 | 1.5 | 0.50 | 3.10 | 2.30 |
| 8 | 0.86 | 0.35 | 1.95 | 1.80 |
| 10 | 0.55 | 0.63 | 1.25 | 1.15 |
| 12 | 0.375 | 0.50 | 0.825 | 0.72 |

The solver requires pole guidance somewhere in the full interval. This includes thermal tails beyond the central 12 kBT used to select dense comparison samples in the published energy example. Subdivision uses a minimum pole width of 2×10⁻¹² eV. The quadrature checks positive weights, increasing nodes, total span and polynomial moments through degree three.

The scattering calculation processes up to 40 energies per batch. Each row is a receiving terminal and each column an injecting terminal. Ordered dot and channel identities must match between batches. The retained probe-to-probe array has a 512 MiB limit. On each complete grid, the finite-bias intraband model fits all voltage probes together and reports a current secant. Energy-resolved dephasing instead solves each energy separately and reports a thermal derivative at fixed electrostatic profile. Noise and local activation retain their original spectral definitions. All transport integrals use the same quadrature weights.

The first rule establishes a reference. Subsequent rules must give a relative conductance drift |G(previous)/G(current) − 1| below 2×10⁻⁴ before the solver can return. The flux, probe and terminal checks must each stay below 10⁻¹⁰. A failed solve, a model change, missing pole guidance or exhausted rules raises an error. This empirical check addresses conductance. It gives no independent error bound for noise, optical response or holdout predictions.

## Reproduction test

`tests/test_refined_transport.py` uses the public eight-dot PbSe example `supplied_02`. The finite-field Hamiltonian uses the [revised valley moment](validation.md#finite-magnetic-field). The test independently reconstructs conductance in units of G₀ with each grid and both sets of fitted potentials.

| Integration grid | Screening potentials | Refined potentials |
| --- | --- | --- |
| Screening | 1.4993598014 × 10⁻⁶ | 9.1621870019 × 10⁻⁶ |
| Refined | 1.5196848751 × 10⁻⁶ | 8.7257266674 × 10⁻⁶ |

The off-diagonal entries show why a grid change requires a fresh probe fit. The test checks all four values to relative tolerance 10⁻⁸ and verifies that substituting trapezoids on the same refined nodes fails. Separate tests use a narrow Lorentzian with an analytic integral and dense Green function inversion at finite magnetic field.
