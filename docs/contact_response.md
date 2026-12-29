# Which energy masks reveal probe relaxation?

The eight-dot example fixes the electrostatic potential profile of a PbSe column at 42.210 mV. With this Hamiltonian held fixed, the two contacts have a common equilibrium chemical potential for the bounds. The voltage model enforces one integrated zero-current equation per floating probe. The elastic model solves those equations independently at each energy. For a reciprocal column the difference between the two conductances is the nonnegative cost of making the probe potentials independent of energy.

Run `python examples/contact/eight_dot.py` from the source distribution after installing the wheel. The input archive contains the Hamiltonian, lead and probe linewidths, their energy dependence and four positive quadrature rules. The script checks its digest and recomputes the transmissions by dense inversion. Set BLAS threads to one for small inversions.

| Quantity | Fraction of voltage-probe conductance G |
| --- | ---: |
| Uniform contact heating | 1.00% |
| Logistic mask at 80 meV, width 1 meV | 51.65% |
| Optimal common mask | 52.82% |
| Full voltage minus elastic gap | 98.54% |

Each percentage has the same denominator G at that fixed internal field. The bounds do not estimate the fraction of energy dissipated. The logistic mask and the thermal mask need not rank in this order for a different column.

## Reuse the arrays

With energies in eV, build the directed transmission table with receiving terminals on rows and emitting terminals on columns. The first two terminals are the leads. Use `terminal_blocks(table)` from `kane3d.discovery.oracle`. Pass its result as the last argument of `compute_contact_bounds(e, w, mu, kt, blocks)` and check the returned validity flag. The scalar response of a general mask is available from `common_filter(e, w, mu, kt, blocks, mask)`.

A constant contact perturbation is a gauge shift. Each trial mask is centered with the contact-to-probe weights. If its cross response is C and dissipation is H, the lower bound is C²/H. Optimization projects out the constant mode and solves a reduced system in the space spanned by the injection and escape vectors. The directed case requires the local antisymmetric correction before comparing the bound to the conductance gap.

## Biased response

The last check perturbs the left reservoir alone about a finite bias. It solves the voltage probes again and compares a centered derivative with `energy_response_derivative`. The mean exit energy minus mean injection energy is −38.99033 meV. This is a moment of differential transmitted charge. It does not isolate a microscopic phonon mechanism. The two-terminal phonon calculation uses a separately specified device.

## Replaying an earlier Hamiltonian

The percentages above refer to the specific frozen Hamiltonian supplied with the 2.6.0 eight-dot example. Replaying the archived matrix and constructing a new Hamiltonian from the same geometry at nonzero field are different calculations. For the current finite-field term see the [validation notes](validation.md#finite-magnetic-field). Refit the probe potentials and recompute the percentages before applying any of them to a changed Hamiltonian.
