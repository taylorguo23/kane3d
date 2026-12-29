# Reading the A2 prediction audit

The A2 example tests a hypothesis about valley interference in PbSe and PbS. It has three independent outcomes. A run can produce a valid expression and conserve current while missing its prediction target.

| Question | Evidence |
| --- | --- |
| Is the simulated column admissible? | Configuration checks, numerical residuals and the recorded probe and precision choices |
| Does the expression obey the search rules? | Parsed primitives, units, closure and physical boundary checks |
| Does it predict other cases? | Log-scale R² of at least 0.50 and median relative error of at most 0.50 on a specified separate sample |

## Reproduce the software checks

Use a new environment with the development dependencies, from the source directory.

```console
python -m pytest -q tests/test_training_order.py tests/test_discovery_hunter_and_mdl.py
python -m kane3d discover --zone A2 --lz 6 --seed 101 --tier cpu-ci --skip-minimax --json --out a2.json
python -m kane3d paired --material PbSe --lz 6 --nx 2 --ny 2 --seed 101 --stream discover --out same-column
```

The first line exercises the two-generation integration test and the deterministic ordering checks. The other two commands evaluate a separate fixed preset. Compare the discovery quantum conductance with the odd member's initial estimate, then read the refined value and its grid checks. A single prediction error has no holdout R². The field `prediction_audit` identifies this case.

## Keep the population fixed

`distill_mdl_laws(rows)` fits the supplied records. The optional `sample_near_peak=True` selects the largest anomaly and launches a separate local calculation. This replaces the population used for both training and evaluation. Selection of that peak may already have used the original held-out cases. A local evaluation cannot certify transfer back to the original population. `filter_inactive=True` is a separate selection on channel activity. The default is off for both options.

Inspect `sampling_audit` for the supplied population, the replacement flag, any removed rows, and the actual train and holdout case hashes. Several rows may share a structural disorder stream. Keep them together. Use the counts of distinct streams to assess independence. Inspect `predictive_audit` for unrounded observations, predictions and reasons for undefined scores. A nonpositive prediction on a positive target lies outside the log domain. A group with a constant target has zero log variance. Neither can pass the predictive check. Fitting an expression again after observing these cases requires another independent sample for confirmation.

## What is reproducible

The covariance sampler uses its symmetric square root for new searches, so flipping the sign of an eigenvector or rotating a repeated eigenspace has no effect in exact arithmetic. Earlier checkpoints retain their recorded sampling convention. A training-error reserve is considered only if all shortlisted candidates fail. The same eligibility tests apply to both lists.

RC9 also orders near-tied training scores using a comparison key. Raw and logarithmic absolute correlations are invariant under a positive scale factor in exact arithmetic. Differences in floating-point sums once selected different representatives of the same proportional family. We round scores of magnitude at most one to ten decimal places for ordering and larger scores to ten significant digits. The remaining ties use primitive count and expression text. No key is used to alter the measurements or decide whether a threshold was met.

This ordering reduces sensitivity to a last-bit change. Quantization boundaries, a different random generator, or a real change of training population can still change a selected formula. Record the package version, inputs, split and expression. Replaying a historical expression on fixed data differs from fitting a new expression.
