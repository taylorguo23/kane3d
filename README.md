# `kane3d` — Connectivity-Certified 3D Tight-Binding, Quality Phase Diagrams, and Zero-Fit Literature Auditing for Infrared Colloidal Quantum-Dot Superlattices

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![Release](https://img.shields.io/badge/release-v1.0.0-blue)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-1%2C697%20passed-brightgreen)](.github/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-CuPy%20CUDA%20%2B%20JAX-purple)](src/kane3d/gpu_tb/)
[![Docs](https://img.shields.io/badge/docs-MkDocs-blue)](mkdocs.yml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## What is `kane3d`?

`kane3d` (`v1.0.0`) is an open-source Python, SciPy, JAX, and CuPy simulation and verification framework for three-dimensional colloidal quantum dots (CQDs), core/shell nanocrystals, and epitaxially fused 2D/3D quantum-dot superlattices (CQDSLs).

It connects atomic-scale epitaxial neck fusion, surface passivation, and relativistic or multi-valley band structure (`HgTe`, `PbSe`, `PbS`, core/shell quantum dots, and cubic $Pm\bar{3}m$ halide perovskites across 19 primary-literature Slater–Koster parameter cards) directly to three-dimensional disordered mesoscopic transport, `cqd-ir-sim` Tier-2 drift-diffusion photodiode coupling (`calibration_profile="literature_uncalibrated"`), and zero-curve-fit literature envelope and Pecunia-2025 BLIP photodetector auditing.

Instead of relying on unverified periodic bounding boxes, fixed isolated-monomer basis projections, or single-device parameter fitting, `kane3d` binds every geometry and material-quality configuration to topological hopping-graph certification (`HoppingGraphCertificate`), Sylvester inertia or kernel-positivity guarantees, and SHA-256 provenance digests.

---

## Architecture at a Glance

| Layer / Solver Path | Primary Modules | Physical Scope & Numerical Guarantees |
| :--- | :--- | :--- |
| **`RealizedCrystalSpec` & `HoppingGraphCertificate`** | `kane3d.schema.crystal_contract`, `kane3d.hamiltonians.materials_library` | 19 DOI-cited bulk Slater–Koster cards (13 Zincblende with two-anion core/shell support, 3 IV-VI Rocksalt, 3 cubic $Pm\bar{3}m$ halide perovskites); pre-solve topological cycle-space periodic winding rank (`[0]`, `[2]`, `3`), gauged Bloch null-residual check (`< 1e-12`), and spin–orbit symmetry audit. |
| **Continuum 8-Band Kane $\mathbf{k}\cdot\mathbf{p}$** | `kane3d.hamiltonians.kane8_pw`, `kane3d.mechanics.elasticity`, `kane3d.solvers.pw_mffft_gpu`, `kane3d.jax_backend` | Spurious-free 3D plane-wave Burt–Foreman operator ordering with $\kappa$ interface commutators, Vepřek–Steiger–Witzigmann ellipticity verification, 3D FFT Khachaturyan–Eshelby Pikus–Bir strain, matrix-free 3D-FFT bulk preconditioning, and Kramers-safe JAX autodiff (`safe_eigh`). |
| **Path P1 — Sparse Contact Block Reduction & Sylvester Inertia** | `kane3d.solvers.contact_slicing`, `kane3d.solvers.energy_diagram_mvp` | Exact interior/boundary partitioning ($H_{II}, H_{IB}, H_{BB}$) for periodic $E(\mathbf{k})$ miniband diagrams, paired with exact Sylvester $LDL^H$ inertia eigenvalue counting (`WindowCountCertificate`, `count_match == True`). |
| **Path P2 — Matrix-Free GPU/CPU `Pos-KB2` KPM, `ChebFD`, & `complex128` Kubo** | `kane3d.gpu_tb`, `kane3d.solvers.atomistic_optical_extractor` | Zero-matrix 2-bit and $B=4$ block-sparse CUDA/CPU stencils, non-negative `Pos-KB2` KPM regional LDOS (disjoint dot-center, bridge-only neck, and surface masks with jackknife uncertainty), stoichiometric `ChebFD` (`OF-RR`), and unclipped `complex128` multi-$\mathbf{k}$ Kubo–Greenwood and `Hutch++` optical/DC response. |
| **Path P3 — 6-Pivot Bordered Schur, 3D Defect Cells, & 3D FFT Poisson** | `kane3d.multiscale`, `kane3d.electrostatics.poisson_3d` | Multi-pivot Krylov-bordered Wannier–Schur reduction, `ResolventNSAOperator` resonant neck-trap promotion on 3D periodic defect supercells, self-consistent 3D FFT Poisson–Schrödinger electrostatics, and blind Hybrid QTT + sparse defect compression. |
| **3D Mesoscopic Quality Phase Maps & Zero-Fit Literature Audit** | `kane3d.solvers.cqd_superlattice_transport`, `kane3d.solvers.literature_envelope_audit` | Coupled 3D position-gauge Peierls tight-binding ($f$-sum `< 1e-4`) and Kirchhoff Miller–Abrahams percolation networks (`KCL < 1e-13 A`), Bruggeman local-field IR optics, `cqd-ir-sim` Tier-2 handoff payloads, and zero-fit mobility-envelope + Pecunia-2025 Planck BLIP auditing across published studies. |

---

## Installation

`kane3d` requires Python `3.11` or newer. Always pin BLAS threads before running multi-worker wavevector or disorder sweeps to prevent CPU thread oversubscription.

### Using `uv` (recommended)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate

# Core CPU solver + test and documentation extras
uv pip install -e ".[dev,docs]"

# Optional extras:
#   [gpu]  -> CuPy CUDA 12 (cupy-cuda12x>=13.0) for live CUDA GPU tight-binding
#   [jax]  -> JAX autodiff and vmap k-path acceleration
#   [web]  -> Streamlit + Plotly interactive workbench
#   [io]   -> HDF5 interoperability (h5py)
```

### Using `pip`

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

# On Google Colab with an NVIDIA L4 / T4 / A100 GPU:
python -m pip install -e ".[gpu]"
```

### BLAS Thread Pinning

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

---

## Working Examples (`examples/`)

All six standalone examples in [`examples/`](examples/README.md) enforce self-checking physics assertions and write structured JSON summaries to `examples/reference_outputs/`. GPU examples (`03`–`05`) support `--mode live-gpu` on CUDA GPUs (such as an NVIDIA L4 on Google Colab), `--mode archived` for offline CPU hopping-graph and SHA-256 verification against bundled GPU outputs, and `--mode auto` (default).

| Script | Compute Tier | Physics & Verified Invariants |
| :--- | :--- | :--- |
| [`examples/01_continuum_kane8_strained_qd.py`](examples/01_continuum_kane8_strained_qd.py) | CPU (`~9 s`) | Strained 14 nm `{100}` `HgTe/CdTe` cage (`dim = 2,056`): Burt–Foreman ellipticity, 3D Eshelby strain (`< 1e-12`), Kramers `< 1e-11 eV`, outer-$k$ `0.38%`, $\Gamma$ Kubo optics. |
| [`examples/02_certified_minibands_and_3d_defect_cpu.py`](examples/02_certified_minibands_and_3d_defect_cpu.py) | CPU (`~19 s`) | **Path P1**: $4\times 4\times 4$ `PbSe` isolated (`[0]`, `< 1e-9 meV`) vs. epitaxial (`[2]`, Sylvester $LDL^H$ `count_match == True`). **Path P3**: 3D `(2,2,2)` `24`-edge defect torus (`winding == 3` vs. open-cube `0`), resonant neck trap & 6-pivot Schur. |
| [`examples/03_gpu_pbse_rocksalt_superlattice.py`](examples/03_gpu_pbse_rocksalt_superlattice.py) | Colab GPU / CPU `--mode archived` | $10\times 10\times 10$ rock-salt `PbSe` truncated-cube superlattice (`5,333` atoms, `106,660` spin-orbitals, winding `[2]`): disjoint dot-center vs. bridge-neck `Pos-KB2` KPM LDOS & multi-$\mathbf{k}$ Kubo optics (`z = 30.1`, `0` `>2 sigma` negatives). |
| [`examples/04_gpu_hgte_inverted_superlattice.py`](examples/04_gpu_hgte_inverted_superlattice.py) | Colab GPU / CPU `--mode archived` | $8\times 8\times 8$ zincblende inverted-gap `HgTe` superlattice (`32,370` spin-orbitals, winding `[2]`): passivated `1.111 eV` gap (`> 249,000 cm^-1` Kubo peak) vs. unpassivated dangling-bond collapse (`56.2x` KPM leakage floor). |
| [`examples/05_gpu_epitaxial_neck_pinching_ablation.py`](examples/05_gpu_epitaxial_neck_pinching_ablation.py) | Colab GPU / CPU `--mode archived` | Epitaxial neck-ratio sweep (`0.30 D -> 0.50 D -> 0.72 D`; `77,660 -> 79,900 -> 88,700` spin-orbitals for `PbS`): bridge-neck confinement widening ($\Delta E_{\mathrm{bridge}} > 0$) and monotonic Kubo peak rise. |
| [`examples/06_bonus_3d_disordered_transport_devsim_and_audit.py`](examples/06_bonus_3d_disordered_transport_devsim_and_audit.py) | CPU (`~20 s`) | 3D simple-cubic `HgTe` (`200 K`) & `PbS` (`300 K`) disordered transport (Peierls $f$-sum `< 1e-4`, Kirchhoff KCL `< 1e-13 A`), `cqd-ir-sim` Tier-2 handoff (`literature_uncalibrated`), and zero-fit 20-paper audit (`5/1/7/4/3/0/0`, `0` super-BLIP violations). |

### Run All 6 Examples Locally on CPU

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

python examples/01_continuum_kane8_strained_qd.py
python examples/02_certified_minibands_and_3d_defect_cpu.py
python examples/03_gpu_pbse_rocksalt_superlattice.py --mode archived
python examples/04_gpu_hgte_inverted_superlattice.py --mode archived
python examples/05_gpu_epitaxial_neck_pinching_ablation.py --mode archived --material PbS
python examples/06_bonus_3d_disordered_transport_devsim_and_audit.py
```

### Run Atomistic Superlattices Live on Google Colab NVIDIA L4 GPU

```bash
pip install -e ".[gpu]"

python examples/03_gpu_pbse_rocksalt_superlattice.py --mode live-gpu
python examples/04_gpu_hgte_inverted_superlattice.py --mode live-gpu
python examples/05_gpu_epitaxial_neck_pinching_ablation.py --mode live-gpu --material PbS
```

---

## CLI & Local 3D Studio

`kane3d` provides a lazy-loading command-line interface covering continuum $\mathbf{k}\cdot\mathbf{p}$, connectivity-certified miniband diagrams, 3D disordered superlattice transport, zero-fit literature auditing, and a hardware-governed local 3D Studio:

```bash
# Inspect built-in DOI-cited material presets and Burt-Foreman ellipticity margins
kane3d presets

# Run a declarative continuum 8-band Kane simulation and audit its SHA-256 bundle
kane3d run examples/configs/hgte_cdte_14nm_cage.yaml --out runs/cage_14nm
kane3d audit runs/cage_14nm

# Compute and export a Sylvester-certified Path P1 band-energy diagram
kane3d energy-diagram --config path/to/energy_diagram.yaml --out-dir runs/pbse_diagram

# Predict 3D disordered CQD superlattice transport, IR optics, and cqd-ir-sim handoff
kane3d predict-superlattice --material HgTe --topology simple_cubic_3d \
  --core-diameter-nm 8.4 --neck-diameter-nm 3.7 --polydispersity 0.05 \
  --broken-neck-fraction 0.14 --trap-density-cm3 1e16 --temperature-k 200 \
  --handoff-json runs/hgte_handoff.json

# Run the zero-curve-fit 20-paper literature envelope and Pecunia-2025 BLIP audit
kane3d audit-literature \
  --input benchmarks/results/quality_maps_and_audit/literature_20_extracted.json

# Inspect probed hardware budgets or launch the local stdlib HTTP 3D Studio
kane3d studio --print-limits-only
kane3d studio --host 127.0.0.1 --port 8502 --device auto
```

---

## Reproducibility, Verification & Citation

- **Automated Test Suite (`1,697 passed`):**
  ```bash
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q
  ```
- **Deterministic Release Verification Gates:**
  ```bash
  python scripts/verify_release_gates.py --worktree . --gate all
  ```
- **Manuscript & Figure Reproduction:**
  - SciPost Physics Codebases manuscript source: [`paper/scipost_codebases/main.tex`](paper/scipost_codebases/main.tex)
  - Regenerate manuscript figures from locked benchmark artifacts: `python scripts/reproduce_paper.py`
- **Interactive Notebooks & Documentation:**
  - Google Colab GPU quickstart: [`notebooks/kane3d_colab_gpu_quickstart.ipynb`](notebooks/kane3d_colab_gpu_quickstart.ipynb)
  - Superlattice energy-diagram workflow: [`notebooks/kane3d_superlattice_energy_diagram.ipynb`](notebooks/kane3d_superlattice_energy_diagram.ipynb)
  - Strict API and theory documentation: `mkdocs build --strict` (see [`docs/`](docs/index.md))

### Citation

If you use `kane3d` in academic research, please cite [`CITATION.cff`](CITATION.cff) / [`.zenodo.json`](.zenodo.json):

```bibtex
@software{guo2026kane3d,
  author  = {Guo, Tianle},
  title   = {{kane3d}: Connectivity-Certified 3D Tight-Binding, Quality-Conditioned Phase Diagrams, and Zero-Fit Literature Envelope Auditing for Infrared Colloidal Quantum-Dot Superlattices},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/taylorguo23/kane3d},
  license = {MIT}
}
```
