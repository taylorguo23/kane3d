# `kane3d` Runnable Examples Suite

This directory provides six standalone, self-verifying physics workflows spanning every solver path in `kane3d`:

- **CPU-First Continuum & Certified Tight-Binding Workflows** (`01`, `02`): Run deterministically on a standard laptop or CI CPU in `< 20 s` each.
- **Colab GPU-Heavy Atomistic Superlattice Workflows** (`03`, `04`, `05`): Execute matrix-free `complex128` CuPy/CUDA `Pos-KB2` Chebyshev KPM regional LDOS and unclipped multi-$k$ (`Gamma + X`) Kubo–Greenwood optical absorption on `32,370` to `106,660` spin-orbitals (`--mode live-gpu`), while providing instant CPU hopping-graph cross-verification and archived GPU metric replay (`--mode archived`, or automatic detection via `--mode auto`).
- **Bonus Multiscale Transport, `cqd-ir-sim` Coupling, & 20-Paper Literature Audit** (`06`): Runs 3D disordered superlattice transport, emits `cqd-ir-sim` Tier-2 photodiode handoff payloads (`calibration_profile="literature_uncalibrated"`), and audits 20 published CQD transport and photodetector papers without curve-fitting.

## Directory Layout

```text
examples/
├── README.md
├── configs/
│   └── hgte_cdte_14nm_cage.yaml
├── 01_continuum_kane8_strained_qd.py
├── 02_certified_minibands_and_3d_defect_cpu.py
├── 03_gpu_pbse_rocksalt_superlattice.py
├── 04_gpu_hgte_inverted_superlattice.py
├── 05_gpu_epitaxial_neck_pinching_ablation.py
├── 06_bonus_3d_disordered_transport_devsim_and_audit.py
└── reference_outputs/
    ├── ex01_kane8_strained_qd.json
    ├── ex02_certified_minibands_and_3d_defect.json
    ├── ex03_pbse_superlattice_colab_gpu.json
    ├── ex04_hgte_superlattice_colab_gpu.json
    ├── ex05_neck_pinching_colab_gpu.json
    └── ex06_transport_handoff_and_audit.json
```

---

## Summary of the 6 Working Examples

| Script | Compute Tier | Physics & Solver Path | Default Reference Output |
| :--- | :--- | :--- | :--- |
| `01_continuum_kane8_strained_qd.py` | CPU (`< 10 s`) | Burt–Foreman ellipticity audit, 3D Fourier Khachaturyan–Eshelby strain, spurious-free plane-wave 8-band Kane eigenstates (`c64_ritz128`), Kramers degeneracy (`< 1e-11 eV`), Gamma Kubo optics | `reference_outputs/ex01_kane8_strained_qd.json` |
| `02_certified_minibands_and_3d_defect_cpu.py` | CPU (`< 20 s`) | **Path P1**: $4\times 4\times 4$ `PbSe` `isolated_cluster` (`[0]`, `< 1e-9 meV`) vs. `epitaxial_contact` (`[2]`, Sylvester $LDL^H$ `count_match == True`). **Path P3**: 3D `(2,2,2)` `24`-edge defect torus (`winding == 3` vs. open-cube `0`), resonant neck trap & 6-pivot bordered Schur | `reference_outputs/ex02_certified_minibands_and_3d_defect.json` |
| `03_gpu_pbse_rocksalt_superlattice.py` | Colab CUDA GPU / CPU `--mode archived` | $10\times 10\times 10$ rock-salt `PbSe` truncated-cube superlattice (`5,333` atoms, `106,660` spin-orbitals, winding `[2]`): disjoint dot-center vs. bridge-only neck `Pos-KB2` KPM LDOS & unclipped multi-$k$ Kubo optics (`z > 10`, `0` `>2 sigma` negatives) | `reference_outputs/ex03_pbse_superlattice_colab_gpu.json` |
| `04_gpu_hgte_inverted_superlattice.py` | Colab CUDA GPU / CPU `--mode archived` | $8\times 8\times 8$ zincblende inverted-gap `HgTe` superlattice (`32,370` spin-orbitals, winding `[2]`): passivated open gap (`~1.11 eV`, Kubo peak `> 200,000 cm^-1`) vs. unpassivated dangling-bond sub-gap flooding (`> 40x` KPM leakage floor, `full_gap_resolved == False`) | `reference_outputs/ex04_hgte_superlattice_colab_gpu.json` |
| `05_gpu_epitaxial_neck_pinching_ablation.py` | Colab CUDA GPU / CPU `--mode archived` | Epitaxial neck-ratio sweep (`0.30 D -> 0.50 D -> 0.72 D`; `77,660 -> 79,900 -> 88,700` spin-orbitals for `PbS`): quantum-confinement bridge-neck widening ($\Delta E_{\mathrm{bridge}} > 0$) and peak optical absorption rise with wider necks | `reference_outputs/ex05_neck_pinching_colab_gpu.json` |
| `06_bonus_3d_disordered_transport_devsim_and_audit.py` | CPU (`< 25 s`) | 3D simple-cubic `HgTe` (`200 K`) & `PbS` (`300 K`) disordered transport (Peierls $f$-sum `< 1e-4`, Kirchhoff KCL `< 1e-13 A`), `cqd-ir-sim` Tier-2 handoff (`literature_uncalibrated`), and zero-fit 20-paper literature audit (`5/1/7/4/3/0/0`, `0` super-BLIP violations) | `reference_outputs/ex06_transport_handoff_and_audit.json` |

---

## Quickstart: Local CPU Verification (Zero GPU Required)

All six scripts run cleanly on a CPU-only machine (or with `CUDA_VISIBLE_DEVICES=""`):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

# 1. Continuum 8-band Kane strained 14 nm {100} HgTe/CdTe QD cage (optional: --m-cutoff 3 or 5)
python examples/01_continuum_kane8_strained_qd.py

# 2. Path P1 connectivity-certified PbSe minibands + Path P3 3D (2,2,2) defect cell
python examples/02_certified_minibands_and_3d_defect_cpu.py

# 3-5. Replay & verify archived Colab GPU outputs against live CPU hopping-graph certificates
python examples/03_gpu_pbse_rocksalt_superlattice.py --mode archived
python examples/04_gpu_hgte_inverted_superlattice.py --mode archived
python examples/05_gpu_epitaxial_neck_pinching_ablation.py --mode archived --material PbS

# 6. Bonus 3D disordered transport, cqd-ir-sim Tier-2 handoff, & 20-paper literature audit
python examples/06_bonus_3d_disordered_transport_devsim_and_audit.py
```

---

## Live CUDA GPU Execution (Google Colab NVIDIA L4 / Workstation GPU)

On a CUDA-enabled runtime with `cupy` installed (such as an **NVIDIA L4** 22.5 GiB GPU on Google Colab), run Examples `03`–`05` in `--mode live-gpu` to execute full `complex128` matrix-free Chebyshev KPM and multi-$k$ Kubo–Greenwood calculations from scratch and refresh `examples/reference_outputs/`:

```bash
# Install kane3d with CuPy CUDA support on Google Colab
pip install -e ".[gpu]"

# Run all 3 GPU-heavy atomistic superlattice examples live on NVIDIA L4 (< 8-10 min total)
python examples/03_gpu_pbse_rocksalt_superlattice.py --mode live-gpu
python examples/04_gpu_hgte_inverted_superlattice.py --mode live-gpu
python examples/05_gpu_epitaxial_neck_pinching_ablation.py --mode live-gpu --material PbS
```

Pass `--fast` to any of Examples `03`–`05` for a quicker exploratory GPU sweep (`~5 min` total across all three scripts on NVIDIA L4), or customize `--kpm-moments`, `--kpm-probes`, `--kubo-batches`, `--kubo-probes-per-k`, and `--kubo-broadening-ev` directly via CLI flags.
