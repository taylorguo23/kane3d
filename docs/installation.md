# `kane3d` (`v1.0.0`) Installation

`kane3d` requires Python `3.11` or newer (`3.11` and `3.12` are continuously tested in CI).

## Core CPU installation

### Using `uv` (recommended)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,docs]"
```

For a non-editable wheel install from a local checkout or release archive:

```bash
uv pip install "kane3d==1.0.0"
```

### Using `pip`

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Verify the installation:

```bash
python -c "import kane3d; print(kane3d.__version__)"
kane3d --help
kane3d presets
```

## Optional dependency extras

`pyproject.toml` defines modular optional extras so CPU-only environments stay lightweight:

| Extra | Packages | Purpose |
| :--- | :--- | :--- |
| `[gpu]` | `cupy-cuda12x>=13.0` | Live CUDA GPU execution for matrix-free Path P2 stencils, `Pos-KB2` KPM regional LDOS, `ChebFD`, and `complex128` Kubo optics (`examples/03_*.py`–`05_*.py --mode live-gpu`). |
| `[jax]` | `jax>=0.4.30` | Differentiable 3D continuum 8-band Kane inverse design (`safe_eigh`) and `jax.vmap` wavevector acceleration. |
| `[web]` | `streamlit>=1.38`, `plotly>=5.24` | Interactive Streamlit + Plotly workbench (`kane3d ui`). Note that `kane3d studio` uses the Python standard library HTTP server and requires zero extra packages. |
| `[docs]` | `mkdocs>=1.6`, `mkdocs-material>=9.5`, `mkdocstrings[python]>=0.26` | Building and serving the documentation site (`mkdocs build --strict`). |
| `[io]` | `h5py>=3.11` | Optional HDF5 array export and import utilities. |
| `[dev]` | `pytest>=8.0`, `openpyxl>=3.1` | Running the 1,697-test verification suite. |

### Installing CuPy CUDA 12 (`[gpu]`) on Google Colab or Linux workstations

Ensure a CUDA 12 compatible NVIDIA driver is installed, then run:

```bash
uv pip install -e ".[gpu]"
# or with pip on Google Colab (NVIDIA L4 / T4 / A100):
python -m pip install -e ".[gpu]"
```

### Installing JAX with CUDA 12

```bash
uv pip install "jax[cuda12]>=0.4.30"
# or CPU-only JAX:
uv pip install -e ".[jax]"
```

## Docker usage

```dockerfile
FROM python:3.12-slim
WORKDIR /opt/kane3d
COPY . .
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN pip install --no-cache-dir .
ENTRYPOINT ["kane3d"]
```

Build and run:

```bash
docker build -t kane3d:1.0.0 .
docker run --rm -it -v "$PWD":/work -w /work kane3d:1.0.0 presets
```

For GPU containers, start from an NVIDIA CUDA 12 runtime image, install `.[gpu]`, and pass `--gpus all` to `docker run`.

## BLAS thread pinning

Always pin BLAS threads to `1` before starting multi-worker wavevector or disorder sweeps so OpenBLAS/MKL threads do not contend with Python `ProcessPoolExecutor` workers:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```
