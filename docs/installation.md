# Install and verify Kane3D 2.6.1rc3

## Start from a GitHub checkout

Use Python 3.11 or 3.12 for the combinations tested on GitHub. The package requires Python 3.11 or newer. Start from the repository root, where `pyproject.toml` lives. If you downloaded the source ZIP, extract it first. Git users can get the code with the following commands.

```console
git clone https://github.com/taylorguo23/kane3d.git
cd kane3d
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m kane3d --version
.\.venv\Scripts\python.exe -m kane3d studio --device cpu
```

### Linux and WSL

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m pip check
python -m kane3d --version
python -m kane3d studio --device cpu
```

The version command should report `2.6.1rc3`. Studio includes the compiled interface. You need a WebGL 2 browser, and you can use the CPU without CUDA or a Node.js installation. [Try the Studio walkthrough](studio.md). If WSL cannot launch a browser, open the address printed by the command in your Windows browser.

For the command-line examples, close the server with **Ctrl+C** or open a second terminal. The examples use `python` for the interpreter in your virtual environment. On Windows substitute `.\.venv\Scripts\python.exe` or activate the environment with `.\.venv\Scripts\Activate.ps1`.

## Install from a wheel

If you already have `kane3d-2.6.1rc3-py3-none-any.whl`, start in its directory with a clean virtual environment. Verify the file before installing. The wheel used for the example notebook has this SHA-256 digest.

```text
ed67e227ecca6a5f55610776078afa153230c9e979b3479e25b008602e1d256d
```

Windows PowerShell

```powershell
Get-FileHash -Algorithm SHA256 .\kane3d-2.6.1rc3-py3-none-any.whl
```

Linux and WSL

```bash
sha256sum kane3d-2.6.1rc3-py3-none-any.whl
```

If the digest matches, install the wheel and verify the environment.

```console
python -m pip install ./kane3d-2.6.1rc3-py3-none-any.whl
python -m pip check
python -m kane3d --version
```

## Run the CPU examples

Use one BLAS thread per process for the small dense solves. In PowerShell, set the following variables in the current terminal before running the examples.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
```

In Bash use the following command.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

See the [worked examples](tutorials.md) and the [v1 migration guide](migration.md). For v1 workflows, keep the companion package in a separate directory as described in that guide.


## Source tests

From the extracted source folder, install the optional testing and documentation dependencies.

```console
python -m pip install ".[dev,jax,io,docs,response]"
python -m pytest -q -ra --junitxml=runs/tests.xml
python -m mkdocs build --strict
```

An installed-wheel regression run needs the same test dependencies. Set `KANE3D_TEST_INSTALLED=1`, remove source overlays from `PYTHONPATH`, and check the installed package with `scripts/verify_candidate.py`. Use `--help` to see the options for comparing a wheel and a source archive against independent SHA-256 values. The verifier checks the version, citation files, package bytes, notebook and wheel contents. Its optional JUnit check rejects missing test identifiers, unpaired skips and any failure.

Some CPU comparisons compile C++ with g++. A full test run in Ubuntu or WSL covers these on a Windows host without that compiler. Set `KANE3D_RUN_SLOW_N12=1` for the large three-geometry CPU test if there is no compatible GPU. A skip is unresolved until the same test passes on another host. Preserve each report when a timing test fails, record the machine load and repeat it in isolation.

## A slow first import on Windows

For CPU examples, use a fresh environment with the base package. If a separate CuPy installation is present, importing the transport module may probe CUDA and try to compile a kernel. On a locked-down machine, a read-only cache can stall this step. In a new PowerShell window, the following settings keep this session on the CPU and direct the cache to a writable folder.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:CUPY_CACHE_DIR = Join-Path $env:TEMP 'kane3d-cupy'
New-Item -ItemType Directory -Force $env:CUPY_CACHE_DIR | Out-Null
```

Close that window before returning to GPU work.

## CUDA on Windows

Install one CuPy distribution compatible with the runtime. The optional `gpu` extra targets CUDA 12. The Windows runs used the CUB path because the default CuPy 14.3.0 and nvmath 1.1 FFT combination terminated a full test process on the validation host. Use the included launcher in an activated environment.

```powershell
.\scripts\windows_gpu.ps1 -m pytest -q -ra --junitxml=runs/windows-gpu.xml
```

For interactive use set `$env:CUPY_ACCELERATORS = 'cub'` before importing CuPy. The launcher restores the caller's settings. Check the backend recorded in each result. A policy named after a GPU describes arithmetic permissions and does not establish that an operation ran on that device.

## Colab and restart

Open `notebooks/kane3d_neoai_anomaly_colab_campaign.ipynb` and provide the exact wheel named in the notebook. The tutorial checks the wheel digest and installed files, calculates a CPU pair, interrupts a small screening task at a checkpoint and verifies the resumed arrays against a clean run. It does not mount Drive or allocate a runtime. Keep checkpoints on persistent storage if the runtime may be reclaimed. File contents and index digests must both survive. A screen restart says nothing about an independent production campaign.
