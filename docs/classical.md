# Classical transport on a disordered network

The comparison holds site energies, contacts, temperature and neck disorder fixed. It replaces coherent propagation between dots by rates for individual dimers. Solving Kirchhoff's equations then gives the conductance of the resulting positive network. This comparison is a model choice. An actual dephasing mechanism need not reduce a quantum calculation to this network.

## Why a degenerate dot needs a channel definition

Consider two equivalent orbitals on each side of a bond. A change of the local eigenvectors can turn a diagonal coupling into a matrix with four nonzero entries while leaving the Hamiltonian unchanged. Squaring the entries and applying a saturating transmission to each of them gives two different answers. For a resonant coupling of unit magnitude and a squared linewidth of four, the diagonal matrix gives a total of one. A unitary mixing with four entries of modulus \(1/\sqrt2\) gives \(4/3\) under the entrywise rule.

The release-candidate model groups a sorted eigenspectrum into sets whose entire energy span is at most \(128\,\epsilon_{64}\max(1\,\mathrm{eV},\max_i |E_i|)\). This tolerance covers small diagonalization errors. It does not stand for lifetime broadening or experimental resolution. A cluster takes a common band or trap assignment from its mean energy.

For a pair of local multiplets \(A,B\) involving a trap, the projected hopping is \(M_{AB}=U_A^\dagger T U_B\). Each nonzero singular value \(s_j\) describes one channel. Its transmission is

\[
 T_j=\frac{4s_j^2}{4s_j^2+(\Gamma_{\rm ph}/2)^2+
           (\bar E_A-\bar E_B-\Delta\phi_{\rm uniform})^2}.
\]

The shifted edges \(\bar E\) are averages over the members of each multiplet. This convention treats the effective-medium shift as unresolved within that multiplet. The code retains squared couplings above \(10^{-30}\,\mathrm{eV}^2\) and transmissions above \(10^{-30}\). It applies the thermal and polaron weights to the individual open channels. A change of orthonormal frames \(M\mapsto V_A^\dagger M V_B\) preserves all \(s_j\). The example above gives one in either basis. A pair of singlets gives the original scalar dimer result. The separate intraband channels still use singular values of the band blocks. The construction forbids a direct valence-to-conduction channel between trap-free dots.

The two-dimensional singular-value example also marks the limits of the approximation. A perturbation resolving the multiplet can change the channels. The calculation assumes that the splitting is either numerically zero or resolved by the local Hamiltonian. A bath that interpolates continuously between these limits would need a separate model.

## Voltage drops on weak branches

The solver builds a maximum spanning tree in log conductance. It measures currents in units of the conductance of the weakest tree bond on the terminal path. On that path, converting a scaled current to a voltage drop multiplies it by a number no larger than one. On a weak side branch, the inverse multiplier could overflow even for a finite voltage drop.

For each off-path tree bond \(t\), removing \(t\) leaves both terminals on the same side of its cut. The cut carries no net current. If \(C_{ct}\) gives the orientation of tree edge \(t\) on the path of chord \(c\), the voltage drops obey

\[
 d_t + \sum_{c:\,C_{ct}\ne0}
 C_{ct}\frac{g_c}{g_t}\sum_j C_{cj}d_j=0 .
\]

The tree property gives \(g_c/g_t\leq1\) on the cycle. Known terminal-path drops supply the right-hand side. An isolated tree branch carries zero current. The test suite compares the drops with a separate 80-digit nodal elimination, including two parallel paths whose conductances differ by a factor of order \(\exp(2500)\). A current below the floating-point range can still round to zero. The calculation recovers the finite drops needed for the noise diagnostic without exponentiating a large positive number.

## Reproducibility

The output field `trap_channel_model` identifies `degenerate_dimer_singular_values_v2`. Preserve the package version and the realization with each report. Older trap-containing results use an entrywise rule and require their original environment for historical replay. Use a fresh run directory when comparing versions. Trap-free paired columns use the same conductance rule as before.

```console
python -m pytest -q tests/test_classical_channels.py
python -m kane3d discover --zone A1 --lz 10 --seed 101 --tier cpu-ci --skip-minimax --json --out runs/a1.json
```
