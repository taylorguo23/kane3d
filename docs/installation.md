# Install and verify Kane3D 2.6.1rc3

Use Python 3.11 or newer. The candidate is distributed as a local wheel and source archive. Start in the folder containing the wheel. Verify its SHA-256 against the supplied release manifest.

## Windows PowerShell

```powershell
Get-FileHash -Algorithm SHA256 .\kane3d-2.6.1rc3-py3-none-any.whl
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\kane3d-2.6.1rc3-py3-none-any.whl
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m kane3d --version
```

The examples below use `python` for this environment's interpreter. On Windows you can continue to use its full executable path, including in a directory with spaces. Use `python -m kane3d` to avoid picking up an older executable on PATH.

## Linux and WSL

```bash
sha256sum kane3d-2.6.1rc3-py3-none-any.whl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./kane3d-2.6.1rc3-py3-none-any.whl
python -m pip check
python -m kane3d --version
```

The command should identify `2.6.1rc3`. Use a separate environment when testing an installation from the source archive.

## Source tests

From the extracted source folder, install the optional testing and documentation dependencies.

```console
python -m pip install ".[dev,jax,io,docs,response]"
python -m pytest -q -ra --junitxml=runs/tests.xml
python -m mkdocs build --strict
```

An installed-wheel regression run needs the same test dependencies. Set `KANE3D_TEST_INSTALLED=1`, remove source overlays from `PYTHONPATH`, and check the installed package with `scripts/verify_candidate.py`. Use `--help` to see the options for comparing a wheel and a source archive against independent SHA-256 values. The verifier checks the version, citation files, package bytes, notebook and wheel contents. Its optional JUnit check rejects missing test identifiers, unpaired skips and any failure.

Some CPU comparisons compile C++ with g++. A full test run in Ubuntu or WSL covers these on a Windows host without that compiler. Set `KANE3D_RUN_SLOW_N12=1` for the large three-geometry CPU test if there is no compatible GPU. A skip is unresolved until the same test passes on another host. Preserve each report when a timing test fails, record the machine load and repeat it in isolation.

## CUDA on Windows

Install one CuPy distribution compatible with the runtime. The optional `gpu` extra targets CUDA 12. The Windows runs used the CUB path because the default CuPy 14.3.0 and nvmath 1.1 FFT combination terminated a full test process on the validation host. Use the included launcher in an activated environment.

```powershell
.\scripts\windows_gpu.ps1 -m pytest -q -ra --junitxml=runs/windows-gpu.xml
```

For interactive use set `$env:CUPY_ACCELERATORS = 'cub'` before importing CuPy. The launcher restores the caller's settings. Check the backend recorded in each result. A policy named after a GPU describes arithmetic permissions and does not establish that an operation ran on that device.

## Colab and restart

Open `notebooks/kane3d_neoai_anomaly_colab_campaign.ipynb` and provide the exact wheel named in the notebook. The tutorial checks the wheel digest and installed files, calculates a CPU pair, interrupts a small screening task at a checkpoint and verifies the resumed arrays against a clean run. It does not mount Drive or allocate a runtime. Keep checkpoints on persistent storage if the runtime may be reclaimed. File contents and index digests must both survive. A screen restart says nothing about an independent production campaign.
