# Reproducible examples

Run the commands from the extracted source directory with the verified package installed. The paths below assume that `runs/` is available for new output. The full physics reports and the input hashes accompany this candidate separately.

## The periodic cage

```console
python -m kane3d run examples/hgte_cdte_14nm_cage.yaml --out runs/cage
python -m kane3d audit runs/cage --json
```

The 14 nm cell contains a diffuse HgTe/CdTe interface. A Fourier elasticity calculation supplies the strain tensor that enters the Pikus–Bir Hamiltonian. The strain trace can change sign between the core and the walls. At cutoff M = 4, 257 plane waves with eight envelope components give a 2,056-dimensional operator. Four path segments with four points per segment share endpoints, giving 13 k points.

The example yields a Γ gap of about 194.721 meV between the two doublets bracketing 70 meV. Verify `arrays.npz` against `manifest.json` before plotting. The residual and Kramers tests apply to the computed states in the finite basis. Agreement between two solvers at fixed M cannot establish basis convergence.

![Cage composition, strain trace, doublet densities and two resolution tests](assets/cage_check.png)

The near-central section lies at z = 0.146 nm on the 48³ grid. Each density is the doublet mean divided by the cell mean. The upper pattern in this section forms a ring. The lower pattern concentrates nearer the corners. The bottom plots keep the composition grid fixed. The fixed-momentum diagnostic counts components with any |nᵢ| ≥ 3 at Γ. The moving outer shell counts |n| > M − ½. A stable gap can coexist with appreciable fixed-momentum weight. Here the 2% limit is exceeded at M = 5, 6 and 7.

To verify the basis trend, run `benchmarks/release_26/cage_validation.py --help` with Python. It accepts a reference wheel, the expected digest and an output folder. The full dense reference at larger M requires considerably more memory. The `cage_audit.py` program checks pointwise wavefunction sums, the strain equation and doublet overlaps.

## The atomistic gap

The atomistic HgTe example uses a separate zincblende Hamiltonian, contracted on active atoms. Each Te anion contributes eight electrons to the nominal occupation in this spin-resolved model. At a given k point the direct gap is E(N+1,k) − E(N,k). Subtracting the highest sampled valence level from the lowest sampled conduction level instead gives a sampled indirect gap. With correct band indices this is an upper bound on the global fundamental gap.

For small cases, compare a sparse matrix with the stencil acting on the same vector. The `hgte_bloch.py` script records the device, solver residuals and edge characters. The `hgte_inertia.py` script counts states below a chosen energy by pivoted block elimination. The `hgte_edge_brackets.py` script evaluates four nearby counts. The count must cross N at the lower edge and exceed N at the upper edge. Neither this test nor a prominent density-of-states peak locates a global extremum in k.

## Screening and controls

```console
python -m kane3d discover --zone A0 --lz 10 --seed 101 --tier cpu-ci --json --out runs/a0.json
python -m kane3d discover --zone A2 --lz 6 --seed 101 --tier cpu-ci --skip-minimax --json --out runs/a2.json
python -m kane3d discover --zone all --lz 10 --seed 101 --tier cpu-ci --json --out runs/presets.json
```

The first line exercises a single PbS column. To evaluate Ohm's law, test five positive voltages on the 20-layer control and fit through the origin. The following code is a compact example.

```python
from kane3d.discovery.oracle import evaluate_zone_a0_bulk_pbs_control

control = evaluate_zone_a0_bulk_pbs_control(seed=101, tier="cpu-ci")
print(control["biases_V"], control["i_quantum_mesa_A"])
print(control["ohmic_r2_quantum"], control["ohmic_r2_classical"])
print(control["bias_checks"])
```

The original pass rule requires R² ≥ 0.9995 independently for both currents. Its centered total sum of squares uses the positive samples. Pooling positive and negative biases changes that denominator. Vary the sign separately and keep the original gate. Mesa current in this control assumes identical parallel columns, with no added series contact drop.

The second command computes one A2 realization. Use the [paired calculation](paired.md) to test a step while holding the inputs fixed. The third command also evaluates the other presets. A successful numerical check for one seed cannot establish the accuracy of the archived prediction on other seeds.
