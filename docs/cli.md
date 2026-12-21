# `kane3d` CLI Reference (`v1.0.0`)

## Synopsis

```text
kane3d <command> [options]
```

All physics and solver backends are imported lazily inside each subcommand so lightweight commands (`presets`, `audit`, `studio --print-limits-only`) execute immediately.

| Subcommand | Purpose |
| :--- | :--- |
| `run` | Run a declarative YAML or JSON `SimulationSpec` (`examples/configs/hgte_cdte_14nm_cage.yaml`). |
| `audit` | Audit SHA-256 digests and Loop-2 numerical gates of a saved run bundle. |
| `benchmark` | Run the built-in 14 nm `{100}` HgTe/CdTe cage Burt–Foreman benchmark. |
| `presets` | Print built-in DOI-cited material presets and Vepřek–Steiger–Witzigmann ellipticity margins. |
| `energy-diagram` | Compute and export a connectivity- and Sylvester-certified Path P1 band-energy diagram. |
| `predict-superlattice` | Predict 3D/2D disordered CQD superlattice DC transport, IR optics, and `cqd-ir-sim` handoff. |
| `audit-literature` | Run the zero-curve-fit 20-paper literature quality-envelope and Pecunia-2025 BLIP audit. |
| `studio` | Launch the local stdlib HTTP 3D Studio server and hardware governor API. |
| `ui` | Launch the optional Streamlit + Plotly interactive web workbench (`kane3d[web]`). |

---

## `kane3d run`

```text
kane3d run <spec.yaml|json> [--out DIR]
```

| Argument / Flag | Type | Default | Description |
| :--- | :--- | ---: | :--- |
| `spec` | positional path | required | Path to a YAML or JSON `SimulationSpec` file (for example `examples/configs/hgte_cdte_14nm_cage.yaml`). |
| `--out DIR` | string | `None` | Optional output directory override for the SHA-256 run bundle (`manifest.json` + `arrays.npz`). |

Loads `SimulationSpec.from_file(spec)`, solves the 3D continuum 8-band Kane Hamiltonian along the configured Brillouin-zone path, evaluates band character, spatial localization, DOS, optional Gamma-point Kubo optical absorption, and optional TRIM inversion parity, saves and audits the run bundle when an output directory is present, and exits `0` when all three Loop-2 gates pass (`max_residual <= res_gate`, `max_kramers_splitting_eV <= 1e-5`, `max_spurious_weight < max_spurious_weight_gate`) or `1` otherwise.

---

## `kane3d audit`

```text
kane3d audit <bundle_dir> [--json]
```

| Argument / Flag | Type | Default | Description |
| :--- | :--- | ---: | :--- |
| `bundle_dir` | positional path | required | Path to a saved `kane3d` run bundle directory. |
| `--json` | flag | `false` | Emit machine-readable sorted JSON audit report. |

Verifies both `arrays.npz` and `manifest.json` SHA-256 digests and re-checks the stored Loop-2 residual, Kramers degeneracy, and high-$k$ spurious-weight gates. Exits `0` on `PASS` and `1` on `FAIL`.

---

## `kane3d benchmark`

```text
kane3d benchmark [--M 3|4] [--strain|--no-strain] [--precision c64_ritz128|c128] [--out DIR]
```

| Flag | Type | Default | Description |
| :--- | :--- | ---: | :--- |
| `--M` | integer (`3` or `4`) | `4` | Spherical plane-wave cutoff (`3` $\Rightarrow$ 123 PWs, `4` $\Rightarrow$ 257 PWs / `dim = 2,056`). |
| `--strain` / `--no-strain` | boolean flag | `--strain` | Enable or disable 3D Khachaturyan–Eshelby Pikus–Bir strain coupling. |
| `--precision` | `c64_ritz128` or `c128` | `c64_ritz128` | Dense eigensolver precision mode. |
| `--out DIR` | string | `None` | Optional output directory for saving a verified benchmark bundle. |

---

## `kane3d presets`

```text
kane3d presets [--ordering burt_foreman|symmetric]
```

Prints all built-in DOI-cited continuum material presets (`hgte_cdte_novik_2005`, etc.) and audits core and barrier cards via `check_ellipticity`. Exits `0` if every audited preset is elliptic and `1` otherwise.

---

## `kane3d energy-diagram`

```text
kane3d energy-diagram --config <yaml_path> --out-dir <dir> [--json]
```

| Flag | Type | Default | Description |
| :--- | :--- | ---: | :--- |
| `--config` | path | required | Path to the Path P1 energy-diagram YAML configuration. |
| `--out-dir` | path | required | Output directory for exported band-diagram SVG/PDF/CSV/JSON artifacts. |
| `--json` | flag | `false` | Print the structured solver payload as JSON to standard output. |

Invokes `run_energy_diagram_mvp(config, out_dir=out_dir)`, verifies Sylvester $LDL^H$ window state-count certificates (`count_match == True`) across both isolated-monomer and periodic wavevector windows, and exits `0` when all window certificates pass (`1` if uncertified, `2` on invalid input/file error).

---

## `kane3d predict-superlattice`

```text
kane3d predict-superlattice [--spec <yaml|json>] [--material HgTe|PbSe|PbS] [options]
```

Predicts disordered 2D or 3D CQD superlattice minibands, hybrid coherent + Kirchhoff percolative DC transport, Bruggeman local-field infrared absorption, and `cqd-ir-sim` device coupling payloads via `solve_cqd_superlattice_transport`.

| Flag | Type | Default | Description |
| :--- | :--- | ---: | :--- |
| `--spec` | path | `None` | Optional base YAML or JSON `SuperlatticeQualitySpec` file. |
| `--material` | string | `HgTe` | CQD material family: `HgTe`, `PbSe`, or `PbS`. |
| `--topology` | string | `simple_cubic_3d` | Superlattice topology: `square_2d`, `honeycomb_2d`, or `simple_cubic_3d`. |
| `--core-diameter-nm` | float | spec default | Core quantum-dot diameter $D$ [nm]. |
| `--polydispersity` | float | spec default | Fractional size polydispersity $\sigma_D/D$. |
| `--neck-diameter-nm` | float | spec default | Epitaxial neck diameter $d_{\mathrm{neck}}$ [nm] (`0` for pure ligand coupling). |
| `--ligand-length-nm` | float | spec default | Inter-dot ligand spacing [nm]. |
| `--ligand-barrier-ev` | float | spec default | Ligand tunnel barrier height [eV]. |
| `--broken-neck-fraction` | float | spec default | Broken-neck bond fraction $p_{\mathrm{broken}} \in [0, 1]$. |
| `--neck-disorder` | float | spec default | Fractional neck-width disorder. |
| `--trap-density-cm3` | float | spec default | Mid-gap trap concentration $N_{\mathrm{trap}}$ [$\mathrm{cm}^{-3}$]. |
| `--trap-depth-frac` | float | spec default | Trap depth below CBM as a fraction of the effective gap. |
| `--doping-cm3` | float | spec default | Net doping concentration [$\mathrm{cm}^{-3}$] ($+n$, $-p$). |
| `--kappa-matrix` | float | spec default | Surrounding ligand/matrix relative permittivity $\kappa_{\mathrm{matrix}}$. |
| `--temperature-k` | float | spec default | Operating temperature $T$ [K]. |
| `--scattering-time-fs` | float | `None` | Optional carrier scattering-time override [fs]. |
| `--supercell NX NY NZ` | 3 integers | spec default | Disorder supercell repeat shape $(N_x, N_y, N_z)$. |
| `--realizations` | integer | spec default | Number of disorder realizations to ensemble-average. |
| `--n-k-twist` | integer | spec default | Boundary-twist wavevector grid per periodic axis. |
| `--seed` | integer | spec default | Deterministic random-number generator seed. |
| `--out-json` | path | `None` | Write full `SuperlatticeTransportReport` JSON to file. |
| `--handoff-json` | path | `None` | Write `kane3d.cqd_ir_sim_handoff.v1.0.0` device coupling JSON to file. |
| `--json` | flag | `false` | Print the `cqd-ir-sim` handoff JSON payload to standard output. |

Exits `0` when the Peierls lattice optical $f$-sum conservation check passes (`1` on conservation gate failure, `2` on invalid specification).

---

## `kane3d audit-literature`

```text
kane3d audit-literature [input] [--input <json>] [--paper-id ID ...] [--out-json <path>] [--handoff-json <path>] [--json]
```

| Argument / Flag | Type | Default | Description |
| :--- | :--- | ---: | :--- |
| `input` / `--input` | path | `benchmarks/results/quality_maps_and_audit/literature_20_extracted.json` | Path to the extracted literature dataset JSON. |
| `--paper-id` | repeatable string | `None` (all papers) | Filter evaluation to one or more paper IDs (for example `--paper-id P07`). |
| `--out-json` | path | `None` | Save the full structured literature audit report JSON. |
| `--handoff-json` | path | `None` | Save the `cqd-ir-sim` photodetector operating-point batch JSON. |
| `--json` | flag | `false` | Emit the structured JSON report to standard output. |

Evaluates monotonic `[pessimistic, nominal, clean_ceiling]` quality envelopes without parameter fitting alongside Pecunia-2025 operating-condition and SI Planck $300\,\mathrm{K}$ $D^*_{\mathrm{BLIP}}$ checks. Exits `0` when `all_envelopes_monotonic` holds across all audited records.

---

## `kane3d studio`

```text
kane3d studio [--host 127.0.0.1] [--port 8502] [--device auto|cpu|cuda:N] [--print-limits-only]
```

| Flag | Type | Default | Description |
| :--- | :--- | ---: | :--- |
| `--host` | string | `127.0.0.1` | Local bind address for the standard-library HTTP Studio server. |
| `--port` | integer (`0..65535`) | `8502` | TCP port for the Studio server. |
| `--device` | string | `auto` | Target compute device (`auto`, `cpu`, or `cuda:N`). |
| `--print-limits-only` | flag | `false` | Probe host RAM/CPU/VRAM and print hardware-governed simulation budget limits as JSON, then exit `0`. |

---

## `kane3d ui`

```text
kane3d ui [--port 8501] [--host localhost] [--headless]
```

Launches the optional Streamlit + Plotly interactive workbench (`src/kane3d/web/app.py`). Requires `pip install -e ".[web]"` (exits `2` with installation instructions if `streamlit` or `plotly` is not installed).
