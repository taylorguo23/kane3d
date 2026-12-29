# A displaced valence edge in a periodic HgTe array

A scan that visits only symmetry points can miss a small splitting. At the zone-boundary point \(M=(1/2,1/2,0)\), a spinful time-reversal symmetry gives a Kramers pair. Moving away from \(M\) allows the two levels to separate. The upper one may initially rise even when the pair's mean bends down.

## Prediction before the extra solves

Let \(q\) denote a displacement in fractional reciprocal coordinates. A translation by the integer cell vector \(R\) contributes the phase \(\exp(2\pi i k\cdot R)\). The benchmark differentiates each such phase before any fitting. In the doublet basis the effective Hamiltonian through second order is

\[
 H_{\rm eff}=E_M I+\sum_i q_i A_i+\sum_{ij}q_iq_j B_{ij}.
\]

The matrix \(A_i\) projects the first derivative into the doublet. The quadratic coefficient contains half the projected second derivative and a virtual transition through the orthogonal subspace. The script solves the latter equation after projecting out both partners. It checks the original equation after removing the auxiliary shift.

Along a ray with opposite slopes \(\pm\alpha\) and common curvature coefficient \(-\beta\), the model predicts a rise \(\alpha^2/(4\beta)\) at radius \(\alpha/(2\beta)\) when both coefficients are positive. The test fixes the radius from the negative \(y\) direction. It checks two other directions in the same plane, reversal, a perpendicular direction and two flanking radii. A local increase alone says nothing about other parts of the Brillouin zone.

## Reproducing the calculation

Use the extracted source archive with its matching wheel installed. The optional layer solver requires a SciPy build exposing the complex Hermitian [LAPACK solve](https://docs.scipy.org/doc/scipy-1.15.3/reference/linalg.lapack.html). The response extra requests SciPy 1.15.3 or later. A CUDA installation also needs the GPU extra. Each factorization can retain more than a gigabyte. Use a fresh run folder and one CPU process. The small deterministic test below checks counts, solves and the projected quadratic coefficient.

~~~console
python -m pytest -q tests/test_bloch_doublet.py
~~~

The following Bash example assumes that the wheel is in the current directory. Set `WHEEL_SHA256` to the verified checksum from the accompanying manifest. Select the matching tier. The example uses an RTX 4060. A CPU can compute the anchors with `cpu-ci`. Omit the independent GPU step in a CPU-only run.

~~~bash
set -eu
wheel=kane3d-2.6.1rc1-py3-none-any.whl
digest=${WHEEL_SHA256:?set the wheel digest from the release manifest}
bench=benchmarks/release_26
root=runs/edge
tier=local-rtx4060-smoke
python "$bench/hgte_bloch.py" "$wheel" "$digest" "$root/k" "$tier" neck25 neck30 --path corners
python "$bench/bloch_response.py" "$wheel" "$digest" "$root/k" "$root/response" neck25 neck30 --modes Mv
python "$bench/off_m.py" lock "$wheel" "$digest" "$root/plan.json" "$root/response"
~~~

Retain the digest printed next to the number of planned solves. Record it before computing the displaced points. Set `PLAN_SHA256` to that digest.

~~~bash
seal=${PLAN_SHA256:?set the recorded plan digest}
python "$bench/off_m.py" cpu "$wheel" "$digest" "$root/plan.json" "$root/cpu" --sha "$seal"
python "$bench/check_off_m.py" "$root/plan.json" "$seal" "$root/cpu" "$root/cpu_report.json"
python "$bench/off_m.py" gpu "$wheel" "$digest" "$root/plan.json" "$root/gpu" --sha "$seal" --tier "$tier"
python "$bench/check_off_m.py" "$root/plan.json" "$seal" "$root/cpu" "$root/report.json" --gpu "$root/gpu"
~~~

For both geometries, the CPU routine counts levels on either side of a bracket and checks the residuals of its two eigenvectors. The GPU routine solves the original stencil independently. The checker verifies the levels and counts before comparing predictions. The primary tolerance is 5 µeV on the upper level's rise at each of six points. Reversal, perpendicular splitting and CPU–GPU agreement have separate 1 µeV checks. See `compared_gpu` in the report to determine whether the last comparison ran. The calculation represents a particular empirical Hamiltonian and surface prescription. The numerical tolerance cannot quantify the accuracy of those inputs.

## Sparse velocity assembly

The separate multiscale example builds a 160,000-dimensional matrix from 10,000 synthetic dots. It is a software scaling test. Realistic downfolding errors require a separate comparison with atomistic states.

An implicit 3D grid treats the dimer as longitudinal. Component zero of the dimer hopping and of its two onsite corrections points along the same grid bond. Monomer components remain Cartesian. Supply explicit edges to retain three Cartesian dimer components. If an exact callback supplies no velocity for one term, the implementation inserts zero. Missing microscopic velocities can affect transport even when the assembled matrices are Hermitian.

~~~console
python -m pytest -q tests/test_sparse_block_assembly.py
python -m pytest -q -s tests/test_wannier_patch_and_lora.py::test_4_ten_thousand_qd_superlattice_scale_benchmark
~~~

The five-second timing check depends on host, memory pressure and concurrent jobs. Preserve the timing and symmetry errors for each run. For repeatable comparisons use the same BLAS thread count and the same seed.
