# Geometry, Bloch phases and boundary elimination for CQD arrays

Standalone review code and raw CPU controls, 14 December 2026. These scripts are proposed for evaluation by Carbon. No production gate, source branch, manuscript or external service has been changed. No laboratory measurements are included.

## Replay the checks on the saved arrays

Run from the extracted directory with Python 3.12. The command uses only the standard library.

    python gate.py

A zero exit means the historical geometry regression has been reproduced and the specified numerical controls pass. It does not approve the old geometry or grant permission to publish. An inconsistent assertion signals BLOCK (1). Incomplete evidence signals UNKNOWN (2). The hashes in SHA256SUMS refer to the delivered copies before any reruns. For a separate rerun use a fresh copy.

## Repeat the CPU experiments

Use the original kane3d v2.2.1 source tree on the host. Its source archive SHA-256 is 65e533d2dfd8da2b2b6c180288a3f8ef1f54bdade85d5125e4c8ab09e9c9498a. The source itself is excluded. Keep the archive separate from any public test package. Dependencies in the review environment were Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and the project dependencies. No GPU is required.

    export PYTHONPATH=/path/to/kane3d-2.2.1/src
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python geometry.py
    python migration.py
    python gauge.py
    python spectrum.py
    python occupancy.py
    python reduction.py
    python plotdata.py
    python gate.py
    python make_report.py

The archived CPU review used one BLAS thread for sparse solves, two for dense eigenvalues and three for boundary reconstruction. Floating point tails can vary. The report generator draws from the saved arrays and also includes fixed text and historical numbers. It reproduces this review only. Update the prose and run new approvals before adapting it to another version.

## Interpretation and boundaries

* geometry.py builds the selected nearest-neighbor mask graphs from Cartesian positions under minimum-image periodic boundaries. It records graph rank per component. The label "legacy" in geometry.py and gauge.py refers to the old 12 × 12 × 6 cell dimensions with the current contact default. Only migration.py explicitly invokes legacy_cylinder. Two deliberately too-thin slabs in network.json record the out-of-plane rejections. The graph routine is for the specified first-neighbor cards. It is not generic for long-range hopping, small cells with multiple images of the same edge, or arbitrary orientations.
* migration.py compares explicit mode variants against the original eight entries in benchmarks/v2_1_outputs/track_a3_multimaterial_qd_and_chebfd.json. Archived widths are not recomputed. A count match is not full proof of historical identity.
* gauge.py tests one complex probe in three independent directions. Numerical gauge residuals are a secondary check. The periodic cycle rank supplies the proof for disconnected components.
* spectrum.py uses the project's local onsite and hopping tables with an independent cKDTree coordinate-pair assembly. It compares against the real matrix-free CPU stencil. The eight small probes and six ARPACK solves are stored in control/spectrum.json. The old solver is not invoked as an independent physical model.
* occupancy.py diagonalizes all eigenvalues for the same six matrices and evaluates the project's ionic occupation convention. The supplied occupation counts are for this model. They do not certify chemical neutrality or surface chemistry.
* reduction.py partitions the connected 197-atom PbSe model by crossing bonds. It reuses the dense interior Schur term over 31 path samples at each of two energies. The full matrices are assembled for testing at every k. The script checks reconstructed actions against the stencil and eight solutions against dense LAPACK. The boundary LDOS is not a tunneling measurement. No speedup is claimed.
* plotdata.py exports the exact projected coordinates. make_report.py generates the illustrated response. The release should keep code, benchmark and claim hashes separate. No report artifact here should be used to bypass the public-source review.

## Recommended integration tests

Count the expected failure of the old zero-rank array as a successful negative control. The corrected candidate must independently meet its own requested connectivity, not the old counts. Never make the production gate require a broken design. Bind the realized edge list, model and basis to every claim. The included fixture uses a fixed nonzero residual only for the known positive examples, not as a universal criterion of connectivity.
