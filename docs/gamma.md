# Directional band edges and polarization in HgTe

The fastest example uses three 6 by 6 complex matrices for each of six simple-cubic arrays. The program diagonalizes the velocity projected into the upper occupied quartet. It computes the empty doublet slopes separately, then sums the two transition probabilities. The calculation checks two predictions with the same eigenvectors.

```console
python -m kane3d gamma --neck-nm 2.5 --direction 1 1 1 --out runs/body-diagonal
```

The terminal and `ray.json` describe the requested ray. The separate meridian scan in `meridian.csv` and the two figures follow [100] through [111] to [011]. The vertical guide marks [111]. At the coordinate axis the initial level is a doublet. The diamond represents its equal-population average. Immediately off the axis, the upper eigenline is isolated. Its polarization can have a different limit. Connecting the diamond to both curves would hide that distinction.

## Read the units

Write the dimensionless wave vector as \(r\mathbf n\), with unit direction \(\mathbf n\). One reciprocal unit corresponds to \(2\pi/L\) for the cubic array period \(L\). Denote the embedded hopping derivatives by \(D_i\) in eV. Their upper left \(4\times4\) blocks are \(A_i\). The occupied quartet splits to first order. The empty pair is stationary at that order. For

\[
 p=\sqrt{3\sum_{i<j}n_i^2 n_j^2},\qquad
 \alpha=\sqrt{\mathrm{Tr}(A_x^2)/4},
\]

the predicted radial derivative of the direct gap is \(-\alpha\sqrt{1+p}\). A negative derivative means that an arbitrarily small step in that direction reduces the direct gap in the projected model. It does not locate a global band edge.

## Check the polarization

Use the top eigenvector \(v\) of \(\sum_i n_i A_i\) and sum over the two empty states. With \(M_{ai}=\langle c_a|D_i|v\rangle\), define

\[
 R=\frac{\mathrm{Re}(M^\dagger M)}{\mathrm{Tr}(M^\dagger M)} .
\]

For a real unit vector \(\mathbf e\), the fraction of transition strength along it is \(\mathbf e^\top R\mathbf e\). Only this normalized, linearly polarized response is calculated. For \(p>0\) the symmetry prediction has \(R_{ii}=1/3\) and \(R_{ij}=-n_i n_j/(2p)\) for distinct indices. Along [111] this gives two equal transverse fractions of one half and a longitudinal fraction of zero. The symmetry check permits an absolute error of \(10^{-5}\) in a tensor entry and a relative error of \(10^{-5}\) in the gap slope.

```python
import numpy as np
from kane3d.observables.gamma import gamma_response

result = gamma_response(2.5, (1, 1, 1))
u = np.ones(3) / np.sqrt(3)
R = np.array(result['normalized_tensor'])
assert result['passed']
assert abs(u @ R @ u) < 1e-6
print(result['gap_slope_eV'], np.linalg.eigvalsh(R))
```

## Trace the approximation

The six neck diameters are 2.2, 2.4, 2.5, 2.8, 3.0 and 3.2 nm. The atomistic cells have 12 conventional lattice periods per side, 5.4 nm dots and signed 15 eV passivation shifts. Each projected block comes from a separate gapped spectral window bounded by electron counts. Its source hash and parent wheel identifier are included. The matrices were extracted with the previous release candidate and are held fixed for this replay. The installed package verifies the compact matrix file on first use. The companion research archive contains the full extraction scripts and rank records.

Velocity uses the physical bond displacement, including the orbital centres. The model omits independent intra-atomic dipoles, exciton corrections, occupation factors and linewidths. A calculation along a single momentum direction is not a bulk absorption experiment. Changing a mask, strain, surface potential or material requires a new projection. The wheel provides no interpolation between masks.
