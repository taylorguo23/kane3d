# What the release candidate verifies

## Model and numerical limits

The eight-band periodic HgTe/CdTe calculation, ten-orbital HgTe neck and four-valley PbSe/PbS transport calculation use distinct Hamiltonians. Specify basis, geometry, strain, contact potentials, quadrature and precision when reporting any result.

| Operation | Check | Limit |
| --- | --- | --- |
| Block-sparse rocksalt | Compare compact and uncompressed operators on the same small periodic mask. Exercise vacancies, Bloch phases, velocity and both neighbor shells. | A small test cannot establish the memory, throughput or index range of a production grid. |
| Contact filtering | Check directed flux balance, finite real inputs and response identities. See the [eight-dot example](contact_response.md). | The denominator is voltage-probe conductance at fixed internal field. A thermal probe does not determine a phonon scattering rate. |
| PbS prediction | Compare against held-out samples, sample parity and [refined integration](refined_transport.md). | The fitted A2 expression failed the prediction test. The odd-step sign is qualitative and the magnitude depends on leakage and the floor. |
| Two-terminal phonons | Reject contact-decoupled poles and test the zero-coupling limit. | Withhold quantitative nonzero-coupling predictions pending convergence. |
| Optical export | Check the declared physical domain, spectrum, local sampling error and file digests. | The package does not simulate or calibrate a detector from the file pair. |

## Test a wheel

Use a clean Python environment with the [documented prerequisites](installation.md). From the repository root install the wheel and the optional development dependencies. Run the supplied verifier with a trusted digest and a fresh output directory.

```console
python scripts/verify_kane3d.py kane3d-2.6.1rc3-py3-none-any.whl WHEEL_SHA256 --out runs/verify
```

Use the complete source checkout for the test suite. Linux with a C++ compiler and a CUDA host exercise different paths. Keep the per-host pytest reports. A skipped test contributes no evidence until the same test ID passes on a suitable host. Use the release manifest to check the expected number of tests. A partial report needs reconciliation across hosts using the verified test IDs. The repository includes CPU references for the compact stencil and four optional native CUDA tests.

## File exchange

Run `python -m kane3d export-handoff --help` for the CLI. The JSON input contains `meta`, `optical_kubo`, `transport_miniband`, `provenance` and optional `vibrational` sections. Provide the four real one-dimensional vectors `omega_eV`, `sigma_re_S_m`, `sigma_re_stderr_S_m` and `alpha_cm1` in an `arrays` object or through `--arrays spectra.npz`. A synthetic fixture in `tests/test_handoff_regression.py` illustrates each field.

Use the producer's refractive index. If absent the writer assumes the square root of the optical permittivity. The absorption coefficient in inverse centimetres equals the conductivity in S/m divided by 100 times the speed of light, vacuum permittivity and refractive index. A negative conductivity must be within both 0.5% of the positive peak and two local standard errors. Retain accepted estimates unchanged. A zero uncertainty cannot justify a negative estimate. A dense exact trace may record zero KPM moments. Stochastic runs require positive moment counts and explicit sampling errors.

Use a new filename stem. The JSON is the commit marker. Disregard an NPZ without its JSON after an interruption. Check both the NPZ digest and the canonical JSON digest against a trusted record. The writer validates the syntax of supplied commit and wheel IDs. Independently verify their origin and the association between optical and transport samples, especially when solver objects omit sample metadata. Supply the physical box atom count explicitly. Basis dimension and padded storage are unsuitable substitutes.

## Finite magnetic field

The earlier real, diagonal PbS and PbSe valley splitting did not reverse under complex conjugation. The revised model uses a purely imaginary Hermitian generator in the two transverse valley combinations. Reversing the field conjugates the orbital blocks while leaving disorder fixed. This is a model choice. The magnitude still needs physical calibration.

For the weakly grounded PbSe regression at 0.7889 T, unconditional positive elimination at all 149 screening nodes gave 7.369053353329197 × 10⁻¹² and 7.369053353329199 × 10⁻¹² in units of G₀ for the axial and symmetric gauges. The earlier model gave 7.410764469445705 × 10⁻¹². The gauge test uses an unchanged relative tolerance. It checks consistency on that grid. It cannot certify quadrature convergence.

In a second regression at 0.4461 T the voltage probes were also solved by a separate Levenberg–Marquardt calculation using the same directed transmissions. The maximum difference in potential was 6.78 × 10⁻¹⁵ eV. Across the four combinations of integration grid and fitted potential the maximum absolute conductance difference was below 8.2 × 10⁻¹⁹ G₀. The 149-node and refined 1,336-node conductances were 1.49936 × 10⁻⁶ and 8.72573 × 10⁻⁶ G₀. Agreement between solvers on each grid does not remove this integration error. Bases up to 64 use the same nodes. Use the refined calculation where supported.
