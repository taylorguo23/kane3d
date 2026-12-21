# Matrix-Free GPU Tight-Binding Engine (`kane3d` `v1.0.0`)

`kane3d.gpu_tb` and `kane3d.solvers.atomistic_optical_extractor` implement Path P2 of the `kane3d` (`v1.0.0`) architecture: a zero-matrix GPU and CPU tight-binding engine spanning **three crystal symmetries** and **19 DOI-verified bulk Slater–Koster parameter cards** (`kane3d.hamiltonians.materials_library`):

- **Zincblende (4-NN tetrahedral, `MatrixFreeZincblendeStencil` & `BlockSparseZincblendeStencil`)**: `HgTe`, `CdTe`, `HgSe`, `CdSe`, `ZnSe`, `ZnS`, `InAs`, `GaAs` across `sp3s*`, `sp3d5s*`, and `sp3d5` + SOC, supporting two-anion core/shell heterostructures (`make_zb_heterostructure`), bipolar dangling-bond passivation, $B=4$ block-sparse vacuum-pore skipping, and `int8` quantized analytic Lamé–Eshelby radial bond strains.
- **Rocksalt IV-VI (6-NN octahedral + optional 12-NNN, `MatrixFreeRocksaltStencil`)**: `PbS`, `PbSe`, `PbTe` (direct $L$-point gaps, 20-orbital `sp3d5s*+SOC` and `sp3+SOC` cards, configurable facet surface shifts).
- **Cubic $Pm\bar{3}m$ Halide Perovskite (6-NN octahedral `B-X3`, `MatrixFreePerovskiteStencil`)**: `CsPbBr3`, `CsPbI3`, `CsPbCl3` (20-orbital `sp3d5s*+SOC`, Nestoklon et al., *Nano Lett.* 23, 8218, 2023).

Instead of assembling explicit sparse CSR matrices or pre-storing reciprocal-space preconditioner tables, the stencils encode local species and active/vacuum topology in 2-bit lattice masks and stream Chebyshev, Rayleigh–Ritz, and Kubo recurrences directly on CUDA GPUs (via CuPy) or CPUs (via vectorized NumPy).

---

## 1. `complex128` Colab NVIDIA L4 Superlattice Benchmarks (`examples/03`–`05`)

Every atomistic superlattice geometry is certified prior to GPU kernel execution via `certify_hopping_graph` (`periodic_winding_ranks == [2]`, out-of-plane vacuum isolation, and SHA-256 mask/card digests). Disjoint region projectors (`build_atomistic_region_masks`) isolate dot-center atoms, true bridge-only epitaxial neck atoms, core-interior atoms, and under-coordinated surface atoms.

| Workflow | Material & Repeat Cell | Active Atoms / Spin-Orbitals | `Pos-KB2` KPM Regional LDOS (`M=1536, R=8`, `c128`) | Unclipped Multi-$\mathbf{k}$ (`Gamma + X`) Kubo Optics (`c128`) |
| :--- | :--- | ---: | :--- | :--- |
| **Ex 03**: Rocksalt superlattice | `PbSe` (`10x10x10`, `truncated_cube`, $D=5.7\,\mathrm{nm}$, $d_{\mathrm{neck}}=3.5\,\mathrm{nm}$) | `5,333` / `106,660` | Full `1.0958 +/- 0.0096 eV`; dot `1.0808 eV`; bridge-neck `1.0909 eV` | Onset `1.4323 eV` ($\lambda_c = 0.8657\,\mu\mathrm{m}$), peak `214,528 cm^-1` (`z = 30.1`, `0` `>2 sigma` neg.) |
| **Ex 04(a)**: Inverted-gap passivated | `HgTe` (`8x8x8`, `cube`, $D=4.8\,\mathrm{nm}$, $d_{\mathrm{neck}}=2.4\,\mathrm{nm}$, `+-15 eV`) | `3,237` / `32,370` | Full `1.1112 +/- 0.0085 eV` (`full_gap_resolved = True`) | Onset `1.5735 eV`, peak `249,706 cm^-1` (`z = 44.1`, `0` `>2 sigma` neg.) |
| **Ex 04(b)**: Inverted-gap unpassivated | `HgTe` (`8x8x8`, `cube`, `0 eV` dangling surface) | `3,237` / `32,370` | `full_gap_resolved = False`; sub-gap flooding `56.2x` KPM leakage floor (`35.3x` surf/core) | Sub-gap surface-state flooding closes the electronic bandgap |
| **Ex 05**: Neck pinching sweep | `PbS` (`9x9x9`, `0.30 D -> 0.50 D -> 0.72 D`) | `3,883 -> 3,995 -> 4,435` / `77,660 -> 79,900 -> 88,700` | Bridge-neck widening $\Delta E_{\mathrm{bridge}}(0.30D - 0.72D) = +53.90 \pm 26.28\,\mathrm{meV}$ | Monotonic peak rise: `126,326 -> 142,450 -> 175,228 cm^-1` |

Run these workflows live on Google Colab (`NVIDIA L4` / `T4` / `A100`) or replay and graph-verify them on CPU:

```bash
# Live CUDA GPU execution
python examples/03_gpu_pbse_rocksalt_superlattice.py --mode live-gpu
python examples/04_gpu_hgte_inverted_superlattice.py --mode live-gpu
python examples/05_gpu_epitaxial_neck_pinching_ablation.py --mode live-gpu --material PbS

# CPU hopping-graph & SHA-256 verification against archived GPU outputs
python examples/03_gpu_pbse_rocksalt_superlattice.py --mode archived
python examples/04_gpu_hgte_inverted_superlattice.py --mode archived
python examples/05_gpu_epitaxial_neck_pinching_ablation.py --mode archived --material PbS
```

---

## 2. Positivity-Preserving `Pos-KB2` Regional LDOS & Multi-$\mathbf{k}$ Kubo Optics

```python
import numpy as np
from kane3d.gpu_tb.kpm_and_chefsi import compute_region_projected_ldos
from kane3d.gpu_tb.qd_geometries import build_qdsl_mask
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.schema.crystal_contract import certify_hopping_graph
from kane3d.solvers.atomistic_optical_extractor import (
    build_atomistic_region_masks,
    evaluate_multik_batched_kubo_optics,
    extract_ldos_gap_and_subgap_metrics,
    find_midgap_fermi_eV,
)

card = get_material_card("PbSe")
a0_A = float(card.a0_A["PbSe"] if isinstance(card.a0_A, dict) else card.a0_A)
mask = build_qdsl_mask(
    geometry="square_2d",
    n=(10, 10, 10),
    core_diameter_nm=5.70,
    neck_diameter_nm=3.50,
    dot_shape="truncated_cube",
    truncation_q=0.45,
    neck_mode="epitaxial_contact",
    lattice="rocksalt",
    a_ref_A=a0_A,
    vacuum_z_nm=0.90,
    mark_surface_sites=True,
)
cert = certify_hopping_graph(
    mask, card, expected_periodic_winding_ranks=[2], require_vacuum_isolation=True
)
reg_masks = build_atomistic_region_masks(
    mask, "rocksalt", core_diameter_nm=5.70, neck_diameter_nm=3.50
)

stencil = MatrixFreeRocksaltStencil.from_2bit_masks(
    repeat=mask.repeat,
    anion_codes=mask.anion_codes,
    cation_codes=mask.cation_codes,
    params=card.to_gpu_stencil_params(),
    a_ref_A=mask.a_ref_A,
    include_nnn=False,
    surface_anion_shift_eV=-0.30,
    surface_cation_shift_eV=0.30,
)

# Pos-KB2 regional LDOS (use backend="gpu" on CUDA GPUs, or "auto")
ldos_res = compute_region_projected_ldos(
    stencil,
    reg_masks,
    n_moments=1536,
    n_probes=8,
    kernel="pos_kb2",
    kernel_beta=6.0,
    e_grid=np.linspace(-2.2, 2.4, 921),
    k_points=[(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)],
    k_weights=[0.5, 0.5],
    backend="auto",
    dtype="c128",
    seed=20261217,
)
ef_mid = find_midgap_fermi_eV(
    ldos_res["full"].e_grid, ldos_res["full"].ldos_per_atom, (-0.10, 0.38)
)
metrics = extract_ldos_gap_and_subgap_metrics(
    ldos_res, reg_masks, fermi_reference_eV=ef_mid,
    subgap_window_eV=(ef_mid - 0.25, ef_mid + 0.25),
)
print("Certified spin-orbitals:", cert.active_spin_orbitals)
print("Dot vs bridge-neck gaps (eV):", metrics["dot_center_gap_eV"], metrics["bridge_only_neck_gap_eV"])
```

---

## 3. $B=4$ Block-Sparse Void Skipping & `int8` Analytic Eshelby Radial Strain

For vacuum-pored disordered 3D CQD films scaling beyond $10^7$–$10^8$ atoms on a single GPU, `BlockSparseZincblendeStencil` compacts empty $4\times 4\times 4$ vacuum tiles (saving $>60\%$ VRAM) and embeds quantized `int8` continuum Lamé–Eshelby radial core/shell bond strains in `4 B/cell`:

```python
from kane3d.gpu_tb import (
    BlockSparseZincblendeStencil,
    build_analytic_radial_strain_q,
    build_disordered_cqd_supercrystal_mask,
    compute_kpm_dos,
)
from kane3d.hamiltonians.materials_library import get_material_card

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
    mask, params=hgte, block_size=4,
    passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0,
)
strain_q, strain_max = build_analytic_radial_strain_q(
    bs0, qd_mask=mask, mismatch_eps=-0.015, neck_strain_eps=0.012
)
stencil = BlockSparseZincblendeStencil.from_qd_mask(
    mask, params=hgte, block_size=4,
    passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0,
    bond_strain_q=strain_q, strain_scale_max=strain_max,
)
print("VRAM saving (%):", round(stencil.memory_report()["vram_saving_pct"], 2))

kpm = compute_kpm_dos(
    stencil, n_moments=1024, n_random=2,
    bounds_method="lanczos", backend="auto", dtype="c64", gap_center_eV=0.05,
)
print(f"Estimated gap: {kpm.estimated_gap_eV:.4f} eV | peak VRAM: {kpm.peak_vram_gb:.2f} GiB")
```

---

## 4. Stoichiometric `ChebFD` on Perovskite Nanocubes & Two-Anion Core/Shell QDs

```python
from kane3d.gpu_tb import (
    MatrixFreePerovskiteStencil,
    MatrixFreeZincblendeStencil,
    build_single_qd_mask,
    find_qd_band_edges_stoichiometric,
)
from kane3d.hamiltonians.materials_library import (
    get_material_card,
    make_zb_heterostructure,
)

# 1. Cubic Pm-3m CsPbBr3 nanocube (Nestoklon et al., Nano Lett. 23, 8218, 2023)
cspbbr3 = get_material_card("CsPbBr3")
st_perov = MatrixFreePerovskiteStencil.from_nanocube(
    n_uc_cube=5, params=cspbbr3, pad_cells=1
)
edges_p = find_qd_band_edges_stoichiometric(
    st_perov, backend="auto", filter_dtype="c64", ritz_dtype="c128", tol=1e-6
)
print(f"CsPbBr3 nanocube gap: {edges_p['gap_eV']:.4f} eV (res={edges_p['max_residual_eV']:.2e} eV)")

# 2. Two-anion CdSe/ZnS core/shell quantum dot
cdse_zns = make_zb_heterostructure("CdSe", "ZnS", vbo_eV=-0.75)
mask_cs = build_single_qd_mask(
    shape="sphere", core_diameter_nm=3.5, shell_thickness_nm=0.8,
    n=12, a_ref_A=6.052, lattice="zincblende",
)
st_cs = MatrixFreeZincblendeStencil.from_qd_mask(
    mask_cs, params=cdse_zns,
    core_cation="Cd", barrier_cation="Zn",
    core_anion="Se", barrier_anion="S",
    passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0,
)
edges_cs = find_qd_band_edges_stoichiometric(st_cs, backend="auto", tol=1e-6)
print(f"CdSe/ZnS core/shell gap: {edges_cs['gap_eV']:.4f} eV")
```

---

## 5. `Hutch++` Kubo–Bastin DC Conductivity & Zero-`inv_k` Schur `FFT-VCA`

```python
from kane3d.gpu_tb import (
    MatrixFreeZincblendeStencil,
    build_qdsl_mask,
    compute_kubo_bastin_dc,
    estimate_spectral_bounds_lanczos,
    solve_matrixfree_fft_vca,
)

# Linear-in-M Hutch++ Kubo-Bastin DC conductivity
mask_dc = build_qdsl_mask(
    geometry="sc_necked", n=8, core_diameter_nm=3.4, neck_diameter_nm=1.4,
    vacuum_pores=False, a_ref_A=6.4615, lattice="zincblende",
)
st_dc = MatrixFreeZincblendeStencil.from_2bit_masks(
    repeat=(8, 8, 8), anion_codes=mask_dc.anion_codes, cation_codes=mask_dc.cation_codes
)
bounds = estimate_spectral_bounds_lanczos(st_dc, n_steps=32, backend="auto", dtype="c64")
dc = compute_kubo_bastin_dc(
    st_dc, axis="x", fermi_eV=0.45, temperature_K=300.0, broadening_eV=0.035,
    n_hutchpp_probes=18, n_quad=5, bounds=bounds, backend="auto", dtype="c64", seed=42,
)
print(f"sigma_DC = {dc.sigma_dc_S_m * 1e-2:.3e} S/cm")

# Zero-inv_k Schur-complement FFT-VCA shift-invert (constant 9,200 B preconditioner table)
st_vca = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=6, xbar=0.25)
res_si = solve_matrixfree_fft_vca(
    st_vca, k_frac=(0.0, 0.0, 0.0), num_bands=4, sigma=0.075,
    tol=1e-6, gmres_tol=1e-6, c64_precond=True, gmres_c64=False, use_gpu=False,
)
print("FFT-VCA energies (eV):", res_si.energies)
```
