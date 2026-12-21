# Tutorials and Working Examples (`kane3d` `v1.0.0`)

All examples below match the shipped `kane3d` `v1.0.0` Python API, CLI, and standalone scripts in `examples/`. Always pin BLAS thread counts before running multi-worker wavevector or disorder sweeps:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

---

## 1. Standalone working examples suite (`examples/01_*.py`–`06_*.py`)

The `examples/` directory provides six self-checking workflows with reference JSON outputs in `examples/reference_outputs/`:

```bash
# 1. CPU (~9 s): Continuum 8-band Kane strained 14 nm {100} HgTe/CdTe QD cage
python examples/01_continuum_kane8_strained_qd.py

# 2. CPU (~19 s): Path P1 Sylvester-certified PbSe minibands + Path P3 3D (2,2,2) defect cell
python examples/02_certified_minibands_and_3d_defect_cpu.py

# 3-5. Offline CPU verification of hopping graphs, SHA-256 masks, & archived Colab GPU outputs
python examples/03_gpu_pbse_rocksalt_superlattice.py --mode archived
python examples/04_gpu_hgte_inverted_superlattice.py --mode archived
python examples/05_gpu_epitaxial_neck_pinching_ablation.py --mode archived --material PbS

# 6. CPU (~20 s): 3D disordered transport, cqd-ir-sim Tier-2 handoff, & 20-paper literature audit
python examples/06_bonus_3d_disordered_transport_devsim_and_audit.py
```

On a CUDA-enabled workstation or Google Colab **NVIDIA L4** GPU (`pip install -e ".[gpu]"`), run Examples `03`–`05` live in `complex128` precision (pass `--fast` for a quicker exploratory run):

```bash
python examples/03_gpu_pbse_rocksalt_superlattice.py --mode live-gpu
python examples/04_gpu_hgte_inverted_superlattice.py --mode live-gpu
python examples/05_gpu_epitaxial_neck_pinching_ablation.py --mode live-gpu --material PbS
```

---

## 2. Strained 14 nm `{100}` HgTe/CdTe cage via the YAML CLI

The bundled specification `examples/configs/hgte_cdte_14nm_cage.yaml` configures the Novik et al. (2005) HgTe/CdTe material pair, Burt–Foreman operator ordering, 3D cubic Khachaturyan–Eshelby Pikus–Bir strain, spherical plane-wave cutoff `M = 4` (`257` plane waves, `dim = 2,056`), and mixed-precision `c64_ritz128` diagonalization:

```bash
# Audit built-in material presets against Veprek-Steiger-Witzigmann ellipticity
kane3d presets

# Run the strained 14 nm cage simulation and write a SHA-256 run bundle
kane3d run examples/configs/hgte_cdte_14nm_cage.yaml --out runs/cage_14nm

# Verify dual SHA-256 checksums and Loop-2 numerical gates
kane3d audit runs/cage_14nm --json
```

A passing run bundle contains `manifest.json` and `arrays.npz` and satisfies eigenresidual $\le 10^{-5}\,\mathrm{eV}$, Kramers splitting $\le 10^{-5}\,\mathrm{eV}$, and outer-shell high-$k$ spurious weight $< 2\%$.

---

## 3. Path P1 connectivity-certified superlattice minibands (`run_energy_diagram_mvp`)

Use `run_energy_diagram_mvp` (or `kane3d energy-diagram`) to compute isolated-dot levels alongside periodic $E(\mathbf{k})$ superlattice minibands protected by `HoppingGraphCertificate` (`periodic_winding_ranks == [2]`) and Sylvester $LDL^H$ inertia state counting (`count_match == True`):

```python
from kane3d.solvers.energy_diagram_mvp import run_energy_diagram_mvp

cfg = {
    "units": {"length": "nm", "energy": "eV"},
    "material": {"name": "PbSe", "include_nnn": False},
    "geometry": {
        "kind": "square_2d",
        "n": 4,
        "n_dots_xy": [1, 1],
        "core_diameter_nm": 1.9,
        "neck_diameter_nm": 1.0,
        "neck_mode": "epitaxial_contact",
        "dot_shape": "truncated_cube",
        "truncation_q": 0.45,
        "facet_orientation": "[001]",
        "lattice": "rocksalt",
        "a_ref_A": 6.12,
        "padding_nm": 0.6,
        "vacuum_z_nm": 0.8,
    },
    "energy_reference": {"convention": "isolated_dot_midgap"},
    "solver": {"window_eV": [-0.60, 0.92], "sigma_eV": 0.16, "allow_shift_nudge": True},
    "k_path": {
        "set": [
            {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
            {"label": "X", "k_frac": [0.5, 0.0, 0.0]},
            {"label": "M", "k_frac": [0.5, 0.5, 0.0]},
            {"label": "Gamma", "k_frac": [0.0, 0.0, 0.0]},
        ]
    },
}
res = run_energy_diagram_mvp(cfg)
assert list(res.periodic_graph_certificate["periodic_winding_ranks"]) == [2]
assert all(c["count_match"] for c in res.periodic_window_certificates)
print(
    f"Direct gap = {res.direct_gap_eV:.4f} eV | "
    f"BW_v = {1e3 * res.valence_bandwidth_eV:.2f} meV | "
    f"BW_c = {1e3 * res.conduction_bandwidth_eV:.2f} meV"
)
```

For an interactive walkthrough including model-uncertainty resolution checks (`gap_status`), open `notebooks/kane3d_superlattice_energy_diagram.ipynb`.

---

## 4. Continuum 8-band Kane band structure and high-cutoff matrix-free 3D-FFT (`M >= 5`)

```python
from kane3d.geometry.fields import generate_composition_field
from kane3d.hamiltonians.kane8_pw import PlaneWaveKane8
from kane3d.materials.database import get_material_pair
from kane3d.schema.spec import GeometrySpec, SolverSpec
from kane3d.solvers.pw_mffft_gpu import solve_pw_mffft_gpu_k
from kane3d.solvers.pw_solvers import solve_k_path

core, wall = get_material_pair("hgte_cdte_novik_2005")
comp = generate_composition_field(
    GeometrySpec(morphology="200_cage", a_nm=14.0, xbar=0.25, w_inter_nm=0.6, grid_n=48)
)

# Standard M=4 k-path solve (c64_ritz128)
model_m4 = PlaneWaveKane8(
    comp, core, wall, M=4, ordering="burt_foreman",
    include_strain=True, strain_mode="eshelby_3d",
)
res_path = solve_k_path(
    model_m4,
    k_frac_list=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]],
    spec=SolverSpec(num_bands=16, sigma_eV=0.07, precision="c64_ritz128"),
)
print("M=4 max residual (eV):", float(res_path.residuals.max()))

# High-cutoff M=6 matrix-free 3D-FFT bulk-preconditioned solve (GPU or CPU)
model_m6 = PlaneWaveKane8(
    comp, core, wall, M=6, ordering="burt_foreman",
    include_strain=True, strain_mode="eshelby_3d",
)
res_mf = solve_pw_mffft_gpu_k(
    model_m6, (0.0, 0.0, 0.0), num_bands=16, sigma=0.05,
    backend="auto", dtype="c64", tol=1e-7, gmres_rtol=1e-7,
)
print(f"M=6 dim={model_m6.dim}, max_res={res_mf.max_residual:.2e} eV")
```

---

## 5. 3D disordered superlattice transport, `cqd-ir-sim` handoff, and literature audit

```python
from kane3d.solvers.cqd_superlattice_transport import (
    SuperlatticeQualitySpec,
    solve_cqd_superlattice_transport,
)
from kane3d.solvers.literature_envelope_audit import (
    load_literature_records,
    run_literature_audit_suite,
)

report = solve_cqd_superlattice_transport(
    SuperlatticeQualitySpec(
        material="HgTe",
        lattice_topology="simple_cubic_3d",
        core_diameter_nm=8.4,
        size_polydispersity_frac=0.05,
        neck_diameter_nm=3.696,
        ligand_length_nm=0.45,
        broken_neck_fraction=0.14,
        trap_density_cm3=1.0e16,
        doping_cm3=5.0e16,
        kappa_matrix=2.8,
        temperature_K=200.0,
        supercell_shape=(3, 3, 3),
        n_disorder_realizations=3,
        n_k_twist=2,
        seed=42,
    )
)
assert report.peierls_f_sum.rel_err < 1e-4
assert report.kirchhoff_max_kcl_residual_A < 1e-13
handoff = report.to_cqd_ir_sim_handoff()
print(
    f"mu_eff={report.effective_mobility_cm2_Vs:.2f} cm^2/Vs, "
    f"lambda_c={report.cutoff_wavelength_um:.3f} um"
)

records = load_literature_records(
    "benchmarks/results/quality_maps_and_audit/literature_20_extracted.json"
)
audit = run_literature_audit_suite(records)["report"]
print("Monotonic envelopes:", audit["all_envelopes_monotonic"])
print("20-paper counts:", audit["classification_counts"])
```

---

## 6. Reproducing release verification gates and manuscript figures

```bash
# Run the full 1,697-test verification suite
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q

# Execute all deterministic v1.0.0 release verification gates (Gate 0 and G1-G6)
python scripts/verify_release_gates.py --worktree . --gate all

# Regenerate the SciPost Physics Codebases vector figures from locked benchmarks
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/reproduce_paper.py
```
