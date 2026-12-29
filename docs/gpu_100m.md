# Single-GPU Tight-Binding Engine Beyond 100M-262M Atoms (`kane3d` v2.1.0)

!!! note "Historical design note"
    This chapter describes the v2.1 benchmark set. Its hardware figures, method comparisons and command examples refer to that version. See the [current tutorials](tutorials.md) for the new validation cases.

`kane3d` v2.1.0 provides a zero-matrix **Two-Track Multi-Material GPU Tight-Binding Architecture** (`kane3d.gpu_tb` + `kane3d.multiscale`) scaling from single `1.8-10 nm` nanocrystals to **`262.14M` box-equivalent atoms (`40.06M` active crystal atoms, `2.621B` box-equivalent spin-orbitals)** on a single GPU, spanning **three crystal symmetries** and **19 DOI-verified bulk Slater-Koster cards** (`kane3d.hamiltonians.materials_library`, plus custom `from_dict`/`from_json` ingestion):

- **Zincblende (4-NN tetrahedral):** `HgTe`, `CdTe`, `HgSe`, `CdSe`, `ZnSe`, `ZnS`, `InAs`, `GaAs` across `sp3s*`, `sp3d5s*`, `sp3d5` + SOC, with **true 2-anion core/shell GPU stencils** (`CdSe/ZnS` CSR parity `1.98e-16`), bipolar passivation, and `int8` analytic Eshelby radial strain.
- **Rocksalt IV-VI (6-NN octahedral + optional 12-NNN):** `PbS`, `PbSe`, `PbTe` (direct $L$-point gaps, `PbS` CSR parity `2.11e-16`, `PbTe` with `(-4,+4) eV` surface passivation `3.05e-16`).
- **Cubic $Pm\bar{3}m$ Halide Perovskite (6-NN octahedral `B-X3`):** `CsPbBr3`, `CsPbI3`, `CsPbCl3` (20-orbital `sp3d5s*+SOC`, Nestoklon et al. Nano Lett. 2023, `CsPbBr3` CSR parity `8.61e-17` matvec / `1.25e-16` velocity).

All Track A benchmarks below were executed live on single NVIDIA GPUs (**NVIDIA A100-SXM4-40GB** for Track A1 >100M-262M physics and Track A3 large QDs / multi-million Trap-QD `ChebFD`; **NVIDIA L4** for `p1_cuda_parity_v21.json` and `P3A/P3B` `FFT-VCA`; **NVIDIA Tesla T4** for Track A2 `Hutch++` / adjoints and small Track A3 QDs).

1. **1-Bit / 2-Bit Zincblende, Rocksalt & Perovskite Stencils + $B=4$ Block-Sparse + `int8` Analytic Eshelby Radial Strain + SRAM** (`MatrixFreeZincblendeStencil`, `MatrixFreeRocksaltStencil`, `MatrixFreePerovskiteStencil`, `BlockSparseZincblendeStencil`): archived `3.13e-16` (`c128`) Block-Sparse parity (`1.88e-16` fused/SRAM KPM, `2.73e-15` velocity), **`62.2%-62.6%` VRAM saving** on vacuum-pored core/shell CQD films (`4 B/cell` `int8` continuum Eshelby bond strains, strictly separate from atomistic CPU Keating VFF), **`2.11x-2.59x` step speedup** over dense on A100-40GB, scaling past dense OOM to **`n=320` (`262.14M` box-equiv / `40.06M` active / `97.18M` allocated atoms, `8,000` QDs) in `15.31 GiB` VRAM and `59.63 s` global KPM + `59.65 s` core-LDOS (`M=2048`, `0` negative DOS, `core_ldos_gap = 0.21784 eV`)**.
2. **Fused `float64` Lanczos-KPM DOS & Core-LDOS** (`compute_kpm_dos`, `compute_kpm_multiregion_ldos`): on A100-40GB at `n=256` (`134.22M` active atoms, `1.342B` orbitals), `M=512, R=2` runs in **`31.55 s/vec`** (`63.10 s` total, `115.15 ms/matvec`, `20.60 GiB`), **`0` negative DOS** at every scale (`n=22..256`), verified **`0.00000 eV` pure bulk HgTe negative control** (`is_true_gap = False`), and core-LDOS resolving the `0.45222 eV` ordered QD gap (within `10.2 meV` of exact `0.442 eV`) and `-94.1 meV` Lifshitz polydispersity redshift (`0.35811 eV`).
3. **Batched GPU Chebyshev Filter Diagonalization (`ChebFD`, `solve_chebfd`, `find_qd_band_edges_stoichiometric`)**: stoichiometric electron-count bracketing converges **`32/32` single QDs**, **`12/12` perovskite nanocubes**, **`7/7` core/shell QDs** (including true 2-anion `CdSe/ZnS`), **`7/7` 3D QDSLs**, and **`4/4` 2D square/honeycomb QDSLs** to `4.25e-10 - 1.98e-7 eV` residuals and `<= 3.46e-11 eV` TRIM Kramers splittings, plus GPU-resident `c128` Trap-QD `ChebFD` up to `16.78M` active atoms (`167.8M` orbitals).
4. **Converged Raw Unclipped 4-Vector TBPM Kubo Optics, $\mathcal{O}(M)$ `Hutch++` Kubo-Bastin DC & Real 3D Atomistic Adjoints** (`compute_kubo_optical_conductivity`, `compute_kubo_bastin_dc`, `verify_optical_f_sum_rule`, `checkpointed_kpm_moments_and_grad`): Gaussian window $W(t_{\max}) \le 9.95\times 10^{-4}$, true $T_{\mathrm{eff}} = 300.0\,\mathrm{K}$ ($\sigma_F = 25.85\,\mathrm{meV}$), raw unclipped negative fraction $\le 0.13\%$ up to **`134.22M` box-equiv atoms (`15.62 GiB`, `597.9 s`)**, **`76.4x` `Hutch++`**, **`12`-decade DC gap + `1S-1P` minigap**, **`0.492%` bandpass optical parity**, **`7.97e-4` $f$-sum**, and **`7.37e-10`** 3D atomistic checkpointed adjoints (`11.38x` tape saving).
5. **Zero-`inv_k` On-the-Fly Schur-Complement `FFT-VCA`** (`OnTheFlyFFTVcaPreconditioner`, `solve_matrixfree_fft_vca`, `solve_matrixfree_fft_vca_feast`): constant **`9,200 B`** GPU table (`2,917,777x` reduction vs. `25.0 GiB` `inv_k` at `n=128`) for exact `c128` shift-invert and complex-contour FEAST solves.

---

## v2.1.0 Memory Wall vs. Zero-Matrix & $B=4$ Block-Sparse Architecture (`sp3s*+SOC`, NVIDIA A100-40GB)

The table below compares explicit nearest-neighbor CSR storage (`19.8` nonzeros/row, mandatory 64-bit indices once $\mathrm{nnz} \ge 2^{31}$ for $n \ge 128$) and stored `inv_k` tables against `kane3d` v2.1.0 fused-`float64` dense stencils (`200_cage`, `M=512, R=2`) and **$B=4$ Block-Sparse + `int8` Analytic Eshelby Radial Strain** (`6.5 nm` vacuum-pored passivated HgTe/CdTe core/shell film, `62.2%-62.6%` VRAM saving) on one **NVIDIA A100-SXM4-40GB**:

| $n$ | Box (nm) | Box-Equiv Atoms | Active / Alloc Atoms (BS) | Pruned CSR (`c128`) | Stored `inv_k` (`c64`) | Dense Fused-`f64` 2-vec KPM (A100) | $B=4$ Block-Sparse + `int8` Eshelby 2-vec / 4-vec (A100) | Cheb Step: Dense vs. BS+Eshelby (A100) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 22 | 14.22 | 85,184 | - | 0.30 GiB | 0.13 GiB | 0.52 GiB (`0.074 s`) | - | - |
| 64 | 41.35 | 2,097,152 | 0.32M / 0.78M | 7.80 GiB | 3.13 GiB | 0.91 GiB (`0.904 s`) | 0.12 / 0.24 GiB (`1.49 MiB` strain) | `0.89 ms` vs. `0.42 ms` (`2.11x`) |
| 128 | 82.71 | 16,777,216 | 2.55M / 6.19M | 75.5 GiB | 25.0 GiB | 3.10 GiB (`7.40 s`) | 0.94 / 1.86 GiB (`11.81 MiB` strain) | `6.96 ms` vs. `2.95 ms` (`2.36x`) |
| 233 | 150.55 | 101,194,696 | - | 455.4 GiB | 150.8 GiB | 15.68 GiB (`47.55 s`) | - | - |
| 256 | 165.41 | 134,217,728 | 20.57M / 49.94M | 604.0 GiB | 200.0 GiB | 20.60 GiB (`63.10 s`, `31.55 s/vec`) | 7.56 / 15.00 GiB (`95.26 MiB` strain, `62.3%` saved) | `48.64 ms` vs. `18.76 ms` (**`2.59x`**) |
| 288 | 186.09 | 191,102,976 | 29.19M / 70.89M | 860.0 GiB | 284.8 GiB | - | 10.72 / 21.29 GiB (`135.22 MiB` strain, `62.4%` saved) | `65.65 ms` vs. `26.66 ms` (**`2.46x`**) |
| **320** | **206.77** | **262,144,000** | **40.06M / 97.18M** | **1,179.7 GiB** | **390.6 GiB** | **OOM (`>39.5 GiB`)** | **14.70 GiB 2-vec (`15.31 GiB` peak KPM, `59.63 s` + `59.65 s` core-LDOS)** | **OOM vs. `44.23 ms` (`40.19 ms` SRAM)** |

### Verified v2.1.0 Multi-Material, Optical, DC & Multi-Million-Atom `ChebFD` Milestones

| Benchmark Workload | Material / Lattice | Scale (Box / Active) | GPU | Peak VRAM | Wall Time | Key Verified Observable / Gate |
|---|---|---:|---|---:|---:|---|
| Pure bulk negative control | `HgTe` (`sp3s*`) | `2.10M / 2.10M` at (`n=64`) | A100-40GB | `0.91 GiB` | - | `gap = 0.00000 eV`, `is_true_gap = False`, `0` neg DOS (`M=2048`) |
| 134.2M Disordered CQD DOS + Core-LDOS | `HgTe/CdTe` (`32^3` QDs) | `134.2M / 134.2M` at (`n=256`) | A100-40GB | `20.60 GiB` | `238.1-239.7 s` | `M=2048, R=2`, core-LDOS `0.4522 -> 0.3581 eV` (`-94.1 meV` Lifshitz), `0` neg |
| 134.2M Block-Sparse 4-Vec Kubo | `HgTe/CdTe` (`16^3` Eshelby QDs) | `134.2M / 20.57M` at (`n=256`) | A100-40GB | `15.62 GiB` | `597.9 s` | `W(tmax) = 9.95e-4`, `T_eff = 300 K`, `0.00%` neg, peak $\alpha = 51{,}264\,\mathrm{cm}^{-1}$ |
| 56.6M Matrix 4-Vec Kubo (3 regimes) | `HgTe/CdTe` (`32^3` QDs) | `56.6M / 56.6M` at (`n=192`) | A100-40GB | `17.46 GiB` | `515.1-516.6 s` | `W = 9.82e-4`, `<= 0.03%` neg, onset `0.44 eV`, $E_U = 47.6 \to 66.0 \to 77.5\,\mathrm{meV}$ |
| Rocksalt >100M KPM DOS | `PbTe` (`sp3+SOC`, `(-4,+4)`) | `134.2M / 21.51M` at (`n=256`) | A100-40GB | `16.70 GiB` | `118.8 s` | `1.074B` box-equiv orb, `M=2048`, `gap = 1.0025 eV` |
| Rocksalt `sp3d5s*` DOS + Kubo | `PbS` (`sp3d5s*+SOC`, 20 orb) | `16.78M / 3.51M` at (`n=128`) | A100-40GB | `5.66 / 10.62 GiB` | `31.4 / 983.7 s` | `gap = 1.0031 eV`, `W = 9.92e-4`, `0.13%` neg, peak $\alpha = 99{,}992\,\mathrm{cm}^{-1}$ |
| Perovskite >100M KPM DOS | `CsPbBr3` ($Pm\bar{3}m$, `36^3` cubes) | `119.44M / 45.71M` ABX3 (`39.34M` BX3) | A100-40GB | `29.14 GiB` | `77.3 s` | `1.910B` alloc / `787M` active orb, `M=1024`, `gap = 3.2265 eV`, `0` neg |
| Trap-QD Multi-Million `ChebFD` (`c128`) | `HgTe/CdTe` (`3^3..16^3` QDs) | `111k -> 2.10M -> 16.78M` at | A100-40GB | `1.99 / 15.22 / 33.50 GiB` | `10.1 / 146.7 / 776.2 s` | `6` trap states, `93.7%` hole vs. `74.3%` electron, `res = 3.15e-7 eV`, `kr = 1.31e-13 eV` |
| `Hutch++` Kubo-Bastin DC & $f$-sum | `HgTe/CdTe` QDSL (`n=8`) | `4,096` atoms (`40,960` dim) | Tesla T4 | `< 0.5 GiB` | `9.2-10.6 s/pt` | `76.4x` `Hutch++`, `12`-decade gap + `1S-1P` minigap, `0.492%` opt, `7.97e-4` $f$-sum |

---

## Runnable v2.1.0 GPU / CPU Examples

All examples below use `backend="auto"` (dispatching to CuPy CUDA kernels when a GPU is present and falling back cleanly to CPU otherwise).

### 1. $B=4$ Block-Sparse Void-Skipping + `int8` Analytic Eshelby Radial Strain + Core-LDOS KPM

```python
from kane3d.gpu_tb import (
    BlockSparseZincblendeStencil,
    build_analytic_radial_strain_q,
    build_disordered_cqd_supercrystal_mask,
    compute_kpm_dos,
)
from kane3d.hamiltonians.materials_library import get_material_card

# Build a disordered vacuum-pored 6.5 nm HgTe/CdTe core/shell CQD film.
# Use (n=16, n_dots_per_axis=1) on CPU, (n=64, 4) for quick GPU checks,
# (n=256, 16) for 134.2M box-equiv atoms (7.56 GiB 2-vec), or
# (n=320, 20) for 262.1M box-equiv atoms / 40.06M active atoms (15.31 GiB peak).
hgte = get_material_card("HgTe")
mask = build_disordered_cqd_supercrystal_mask(
    n=64,
    n_dots_per_axis=4,
    core_diameter_nm=5.3,
    shell_thickness_nm=0.6,
    neck_diameter_nm=1.8,
    polydispersity_sigma=0.08,
    neck_prob=0.75,
    vacuum_pores=True,
    a_ref_A=6.4615,
    lattice="zincblende",
    seed=42,
)

bs0 = BlockSparseZincblendeStencil.from_qd_mask(
    mask,
    params=hgte,
    block_size=4,
    passivation_anion_shift_eV=-15.0,
    passivation_cation_shift_eV=+15.0,
)
strain_q, strain_max = build_analytic_radial_strain_q(
    bs0, qd_mask=mask, mismatch_eps=-0.015, neck_strain_eps=0.012
)
stencil = BlockSparseZincblendeStencil.from_qd_mask(
    mask,
    params=hgte,
    block_size=4,
    passivation_anion_shift_eV=-15.0,
    passivation_cation_shift_eV=+15.0,
    bond_strain_q=strain_q,
    strain_scale_max=strain_max,
)
print("VRAM saving (%):", round(stencil.memory_report()["vram_saving_pct"], 2))

kpm = compute_kpm_dos(
    stencil,
    n_moments=2048,
    n_random=2,
    bounds_method="lanczos",
    backend="auto",
    dtype="c64",
    gap_center_eV=0.05,
)
print(
    f"global gap={kpm.estimated_gap_eV:.4f} eV (true_gap={kpm.is_true_gap}), "
    f"res={kpm.kpm_resolution_eV * 1e3:.1f} meV, "
    f"neg_dos={(kpm.dos_normalized < 0.0).sum()}, peak_vram={kpm.peak_vram_gb:.2f} GiB"
)
```

### 2. Cubic $Pm\bar{3}m$ Halide Perovskite (`CsPbBr3`) Nanocube via Stoichiometric `ChebFD`

```python
from kane3d.gpu_tb import (
    MatrixFreePerovskiteStencil,
    build_perovskite_nanocube_mask,
    find_qd_band_edges_stoichiometric,
)
from kane3d.hamiltonians.materials_library import get_material_card

card = get_material_card("CsPbBr3")  # Nestoklon et al. Nano Lett. 23, 8218 (2023)
mask = build_perovskite_nanocube_mask(n_uc=5, pad_uc=1)  # ~2.93 nm nanocube
stencil = MatrixFreePerovskiteStencil.from_mask(mask, params=card)
edges = find_qd_band_edges_stoichiometric(
    stencil,
    backend="auto",
    filter_dtype="c64",
    ritz_dtype="c128",
    tol=1e-6,
)
print(
    f"CsPbBr3 L={5 * card.a0_A / 10:.2f} nm: VBM={edges['vbm_eV']:.4f} eV, "
    f"CBM={edges['cbm_eV']:.4f} eV, Eg={edges['gap_eV']:.4f} eV, "
    f"max_res={edges['max_residual_eV']:.2e} eV"
)
```

### 3. True 2-Anion `CdSe/ZnS` Core/Shell QD & Rocksalt `PbS` Self-Passivating QD

```python
from kane3d.gpu_tb import (
    MatrixFreeRocksaltStencil,
    MatrixFreeZincblendeStencil,
    build_single_qd_mask,
    find_qd_band_edges_stoichiometric,
)
from kane3d.hamiltonians.materials_library import get_material_card

# True 2-anion CdSe/ZnS core/shell (distinct Se core vs. S shell anion parameters)
cdse = get_material_card("CdSe")
zns = get_material_card("ZnS")
mask_cs = build_single_qd_mask(
    shape="sphere",
    core_diameter_nm=3.5,
    shell_thickness_nm=0.8,
    n=12,
    a_ref_A=cdse.a0_A,
    lattice="zincblende",
)
st_cs = MatrixFreeZincblendeStencil.from_2bit_masks(
    repeat=(12, 12, 12),
    anion_codes=mask_cs.anion_codes,
    cation_codes=mask_cs.cation_codes,
    core_params=cdse,
    shell_params=zns,
    vbo_eV=-0.75,
    passivation_anion_shift_eV=-15.0,
    passivation_cation_shift_eV=+15.0,
)
edges_cs = find_qd_band_edges_stoichiometric(st_cs, backend="auto", tol=1e-6)
print("CdSe/ZnS 3.5nm + 0.8nm shell gap (eV):", round(edges_cs["gap_eV"], 4))

# Rocksalt PbS (naturally self-passivating: 0.0 eV shift)
pbs = get_material_card("PbS")
mask_pbs = build_single_qd_mask(
    shape="sphere", core_diameter_nm=3.0, n=8, a_ref_A=pbs.a0_A, lattice="rocksalt"
)
st_pbs = MatrixFreeRocksaltStencil.from_2bit_masks(
    repeat=(8, 8, 8),
    anion_codes=mask_pbs.anion_codes,
    cation_codes=mask_pbs.cation_codes,
    params=pbs.to_gpu_stencil_params(),
    a_ref_A=pbs.a0_A,
    include_nnn=(pbs.nnn_sk is not None),
    passivation_anion_shift_eV=0.0,
    passivation_cation_shift_eV=0.0,
)
edges_pbs = find_qd_band_edges_stoichiometric(st_pbs, backend="auto", tol=1e-6)
print("PbS 3.0nm gap (eV):", round(edges_pbs["gap_eV"], 4))
```

### 4. Converged Raw Unclipped 4-Vector TBPM Kubo-Greenwood Optical Absorption

`compute_kubo_optical_conductivity` automatically chooses `n_time_steps` and `fermi_degree` so the Gaussian time-window cutoff satisfies $W(t_{\max}) \le 10^{-3}$ and $T_{\mathrm{eff}} = 300.0\,\mathrm{K}$ ($\sigma_F = 25.85\,\mathrm{meV}$), reporting the raw unclipped negative spectral fraction (`positivity_gate_passed`):

```python
import numpy as np
from kane3d.gpu_tb import compute_kubo_optical_conductivity

omega = np.linspace(0.0, 2.0, 201, dtype=np.float64)
kubo = compute_kubo_optical_conductivity(
    stencil,
    axis="x",
    fermi_eV=0.05,
    temperature_K=300.0,
    omega_eV=omega,
    broadening_eV=0.04,
    lineshape="gaussian",
    n_random=1,
    refractive_index=3.5,
    backend="auto",
    dtype="c64",
    seed=777,
)
print(
    f"W(tmax)={kubo.window_tmax:.2e}, T_eff={kubo.t_eff_K:.1f} K, "
    f"neg_frac={kubo.max_negative_ratio:.4f}, peak alpha={kubo.peak_alpha_cm1:.1f} cm^-1"
)
```

### 5. Linear-in-$M$ `Hutch++` Kubo-Bastin DC Conductivity & Zero-`inv_k` Schur `FFT-VCA`

```python
from kane3d.gpu_tb import (
    MatrixFreeZincblendeStencil,
    build_qdsl_mask,
    compute_kubo_bastin_dc,
    estimate_spectral_bounds_lanczos,
    solve_matrixfree_fft_vca,
)

# Linear-in-M Hutch++ Kubo-Bastin DC on 3D sp3s*+SOC HgTe/CdTe necked QDSL
mask_dc = build_qdsl_mask(
    geometry="sc_necked",
    n=8,
    core_diameter_nm=3.4,
    neck_diameter_nm=1.4,
    vacuum_pores=False,
    a_ref_A=6.4615,
    lattice="zincblende",
)
st_dc = MatrixFreeZincblendeStencil.from_2bit_masks(
    repeat=(8, 8, 8), anion_codes=mask_dc.anion_codes, cation_codes=mask_dc.cation_codes
)
bounds = estimate_spectral_bounds_lanczos(st_dc, n_steps=32, backend="auto", dtype="c64")
dc = compute_kubo_bastin_dc(
    st_dc, axis="x", fermi_eV=0.45, temperature_K=300.0, broadening_eV=0.035,
    n_hutchpp_probes=18, n_quad=5, bounds=bounds, backend="auto", dtype="c64", seed=42,
)
print(f"sigma_DC={dc.sigma_dc_S_m * 1e-2:.3e} S/cm | tail_ratio={dc.mean_sketch_tail_ratio:.3f}")

# Zero-inv_k Schur-Complement FFT-VCA Shift-Invert (9,200 B GPU table)
st_vca = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=22, xbar=0.25)
res_si = solve_matrixfree_fft_vca(
    st_vca, k_frac=(0.0, 0.0, 0.0), num_bands=4, sigma=0.075, tol=1e-5,
    gmres_tol=1e-6, gmres_restart=30, max_gmres_iter=180,
    c64_precond=True, gmres_c64=False, kernel_variant="register", use_gpu=True,
)
print("Shift-Invert energies (eV):", res_si.energies, "max res:", max(res_si.residuals))
st_vca.free_gpu()
```

To reproduce all v2.1.0 Track A1-A3 and Track B benchmarks and verify all 10 falsifiable predicates (`P1-P10`):

```bash
python benchmarks/bench_kane3d_v2_1_gpu.py --track ALL --out-dir benchmarks/v2_1_outputs
python scripts/verify_v21_predicates.py --outputs-dir benchmarks/v2_1_outputs --strict --quiet
```
