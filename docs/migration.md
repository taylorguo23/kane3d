# Migrating from Kane3D 1.0.0 to 2.6.1rc4

Kane3D 2.6.1rc4 follows a separate development line. Keep the [public 1.0.0 checkout](https://github.com/taylorguo23/kane3d/tree/84ac8463e5d1d2410fcfc3f1623b430d25c18d7f) in its own environment for existing studies. Install the 2.6.1rc4 wheel in a fresh environment and run `python -m kane3d --version` before porting scripts. Both versions use the same package and command names.

## Command line

| Change | Commands and options |
| --- | --- |
| Retained | `run`, `benchmark`, `audit`, `presets`, `ui`, `studio` retain their v1 option names. |
| Forwarded to v1 | `energy-diagram`, `predict-superlattice`, `audit-literature`. Install the companion once using the instructions below. |
| New calculations | `discover` screens models, `paired` compares matched PbSe or PbS columns, and `gamma` checks directional HgTe gaps and polarization. |
| New export | `export-handoff --input INPUT.json --out DIR` validates and writes a `kane3d.atom_to_pixel.v1` bundle. Use `--arrays` for an external NPZ and `--stem` for the output name. |
| New options | `--version`, `ui --studio`, `studio --no-browser`. Studio still defaults to port 8502. Studio accepts ports 0 through 65535. |

The new commands cover different tasks from the three v1 commands. Check inputs and output schemas before reusing automation. Run `python -m kane3d --help` to see the installed commands.

## Optional v1 installation

Use an activated virtual environment with the 2.6.1rc4 wheel. Install the public 1.0.0 wheel into a separate directory under its prefix. These commands work in PowerShell and Bash. Use an empty target and a trusted copy of the [public baseline](https://github.com/taylorguo23/kane3d/commit/84ac8463e5d1d2410fcfc3f1623b430d25c18d7f).

~~~console
python -m pip install --no-deps --target "$(python -c 'import sys;print(sys.prefix)')/kane3d-v1" ./kane3d-1.0.0-py3-none-any.whl
python -m kane3d predict-superlattice --help
python -m kane3d energy-diagram --help
python -m kane3d audit-literature --input literature_20_extracted.json --json
python -m kane3d v1 existing_script.py
python -m kane3d v1 --run existing_spec.json --out runs/legacy
~~~

Alternatively set `KANE3D_V1_ROOT` to the absolute path of the trusted v1 checkout's `src` directory. The three forwarded commands and the script runner use the original 1.0.0 package in a child interpreter with the current environment's dependencies. Normal v2 imports never load that tree. On Windows the child uses psutil for the peak-memory query that v1 makes through the Unix resource module. The launcher checks the path and package version. Verify the wheel digest separately.

Pass the original input files to v1, including the literature dataset. Relative paths resolve from your working directory. Use a fresh output directory and report the producer version as 1.0.0 for these workflows. The script runner ignores the caller's PYTHONPATH and supplies the companion path to ordinary Python subprocesses. Subprocesses started with isolated mode or a replacement environment must configure their own package path. Install optional dependencies in the current environment. This is a compatibility path for trusted Python scripts, not a sandbox.

## Existing simulation files and devices

The v2 reader uses v1 defaults for top-level JSON or YAML nulls, including enabled optics. For a file with `geometry.neck_mode` use `python -m kane3d v1 --run existing_spec.json`. The v2 command exits with code 2 so a legacy geometry cannot silently change. Use the pinned v1 checkout for commit provenance. When using a companion wheel, record its SHA-256 separately because v1 can report the enclosing checkout's Git revision.

Device selection uses the CUDA devices visible to CuPy. A driver inventory alone cannot enable a GPU. GPUDeviceInfo uses `total_mib` and `free_mib` in MiB. For v2 profiles use `profile.is_gpu` and `dataclasses.asdict(profile)`. Use the companion for scripts that need the old device schema.

## Python imports

All 23 names in `kane3d.__all__` remain. The 33 retained crystal and transport names are restored at both import paths. Run scripts using the other 100 v1 names with `python -m kane3d v1 SCRIPT.py`.

```python
from kane3d.schema.crystal_contract import RealizedCrystalSpec
from kane3d.solvers.cqd_superlattice_transport import SuperlatticeQualitySpec
```

The inventories compare v1 package `__all__` lists with the 2.6.1rc4 wheel. The first two lists group former package exports by their original modules. All 33 direct imports were checked. Matching names do not guarantee identical results.

<details>
<summary>33 names restored in both namespaces</summary>
<ul>
<li><strong><code>kane3d.schema.crystal_contract</code></strong> (12) <code>CRYSTAL_CONTRACT_NECK_MODES</code>, <code>HoppingGraphCertificate</code>, <code>ObservableTarget</code>, <code>RealizedCrystalSpec</code>, <code>VALID_CRYSTAL_LATTICES</code>, <code>VALID_FACET_ORIENTATIONS</code>, <code>VALID_OBSERVABLE_KINDS</code>, <code>certify_hopping_graph</code>, <code>compute_mask_sha256</code>, <code>compute_material_card_sha256</code>, <code>normalize_contract_neck_mode</code>, <code>normalize_facet_orientation</code></li>
<li><strong><code>kane3d.solvers.cqd_superlattice_transport</code></strong> (21) <code>CQDMaterialBaseline</code>, <code>KirchhoffPercolationReport</code>, <code>PeierlsFSumReport</code>, <code>SUPPORTED_CQD_MATERIALS</code>, <code>SUPPORTED_CQD_TOPOLOGIES</code>, <code>SupercellBond</code>, <code>SupercellTBInstance</code>, <code>SuperlatticeQualitySpec</code>, <code>SuperlatticeTransportReport</code>, <code>TRANSPORT_REGIMES</code>, <code>assemble_disordered_superlattice_tb</code>, <code>canonicalize_cqd_material</code>, <code>compute_cqd_scattering_time_fs</code>, <code>compute_interdot_couplings</code>, <code>compute_single_dot_band_edges</code>, <code>compute_spherical_local_field_factor_sq</code>, <code>get_cqd_material_baseline</code>, <code>solve_bruggeman_dielectric</code>, <code>solve_cqd_superlattice_transport</code>, <code>solve_kirchhoff_miller_abrahams_network</code>, <code>verify_peierls_optical_f_sum_rule</code></li>
</ul>
</details>

<details>
<summary>100 names available in the separate v1 runtime</summary>
<ul>
<li><strong><code>kane3d.electrostatics.poisson_3d</code></strong> (1) <code>PoissonBackendMetadata</code></li>
<li><strong><code>kane3d.gpu_tb.kpm_and_chefsi</code></strong> (7) <code>CSRMatrixFreeStencilAdapter</code>, <code>RegionProjectedLDOSResult</code>, <code>compute_region_projected_ldos</code>, <code>extract_locked_ldos_onset_gap</code>, <code>pos_kb2_effective_sigma_eV</code>, <code>pos_kb2_kernel</code>, <code>reconstruct_exact_eigenpair_region_ldos</code></li>
<li><strong><code>kane3d.hamiltonians.layer0_symmetry</code></strong> (21) <code>CanonicalHoppingTable</code>, <code>MultipletTransition</code>, <code>OverlapTrackedBands</code>, <code>axis_angle_to_so3</code>, <code>bond_frame_so3</code>, <code>build_atomic_soc_for_orbitals</code>, <code>build_canonical_hopping_table_from_mask</code>, <code>build_spin_orbital_angular_momentum</code>, <code>cylindrical_bond_twist_so3</code>, <code>default_orbital_shells_for_modes</code>, <code>group_degenerate_multiplets</code>, <code>multiplet_oscillator_strengths</code>, <code>rocksalt_csr_to_stencil_map</code>, <code>so3_to_axis_angle</code>, <code>subspace_projector</code>, <code>track_bands_by_overlap</code>, <code>wigner_d_bond_frame_batched</code>, <code>wigner_d_orbital</code>, <code>wigner_d_orbital_from_shells</code>, <code>wigner_d_spin_half</code>, <code>wigner_d_spin_orbital</code></li>
<li><strong><code>kane3d.multiscale.lora_dimer_tb</code></strong> (13) <code>ActiveLearningResult</code>, <code>ActiveLearningStepRecord</code>, <code>ConformalAssemblyResult</code>, <code>ConformalGateStats</code>, <code>ConformalSpeculativeDecoder</code>, <code>ConformalSpeculativeGateConfig</code>, <code>LEARNED_STAGE_ACTIVE</code>, <code>LEARNED_STAGE_PRUNED</code>, <code>LearnedBreakEvenAnalysis</code>, <code>PathP3MultiscaleRouter</code>, <code>PathP3RouteResult</code>, <code>VerifiableOracleActiveLearner</code>, <code>compute_learned_breakeven</code></li>
<li><strong><code>kane3d.multiscale.wannier_patch</code></strong> (10) <code>MultiPivotBorderedSchur</code>, <code>MultiPivotBorderedSchurResult</code>, <code>MultipoleElectrostaticCoupling</code>, <code>ResolventNSAOperator</code>, <code>ResolventNSAResult</code>, <code>ResolventRemainderDiagnostic</code>, <code>SinkRankingRecord</code>, <code>compute_resolvent_remainder_diagnostic</code>, <code>multi_pivot_bordered_schur</code>, <code>verify_multipivot_against_reference</code></li>
<li><strong><code>kane3d.solvers.atomistic_optical_extractor</code></strong> (15) <code>CheckpointProvenanceMismatchError</code>, <code>build_atomistic_region_masks</code>, <code>compute_file_sha256</code>, <code>compute_provenance_sha256</code>, <code>compute_subgap_ldos_contrast</code>, <code>estimate_kpm_subgap_leakage_floor</code>, <code>evaluate_multik_batched_kubo_optics</code>, <code>extract_ldos_gap_and_subgap_metrics</code>, <code>extract_unclipped_optical_metrics</code>, <code>find_midgap_fermi_eV</code>, <code>integrate_window_ldos</code>, <code>plan_nominal_first_ablation_order</code>, <code>run_kubo_precision_parity_check</code>, <code>summarize_region_mask_counts</code>, <code>validate_checkpoint_provenance</code></li>
<li><strong><code>kane3d.solvers.contact_slicing</code></strong> (11) <code>ContactBlockSystem</code>, <code>ContactSlicingKResult</code>, <code>ContactSlicingResult</code>, <code>NestedDissectionSymbolic</code>, <code>ShiftInertiaSlice</code>, <code>ShiftRefusedError</code>, <code>SparseHermitianLDL</code>, <code>WindowCountCertificate</code>, <code>count_eigenvalues_below_shift_cbr</code>, <code>factor_hermitian_dense_ldl</code>, <code>solve_contact_slicing</code></li>
<li><strong><code>kane3d.solvers.energy_diagram_mvp</code></strong> (2) <code>EnergyDiagramMVPResult</code>, <code>run_energy_diagram_mvp</code></li>
<li><strong><code>kane3d.solvers.literature_envelope_audit</code></strong> (13) <code>AUDIT_CLASSIFICATIONS</code>, <code>AntiHeroAuditResult</code>, <code>LiteraturePaperRecord</code>, <code>SCENARIO_ORDER</code>, <code>VALID_PAPER_CATEGORIES</code>, <code>VALID_PAPER_MATERIALS</code>, <code>audit_literature_paper</code>, <code>compute_blackbody_photon_flux_cm2_s</code>, <code>compute_blip_detectivity_jones</code>, <code>evaluate_pecunia_2025_and_blip</code>, <code>infer_core_diameter_from_optical_gap_nm</code>, <code>load_literature_records</code>, <code>run_literature_audit_suite</code></li>
<li><strong><code>kane3d.system.hardware_governor</code></strong> (7) <code>SimulationBudgetLimits</code>, <code>VALID_SOLVER_BACKENDS</code>, <code>clamp_workbench_params</code>, <code>compute_simulation_limits</code>, <code>compute_tiled_cell_count</code>, <code>mount_compute_device</code>, <code>parse_nvidia_smi_csv</code></li>
</ul>
</details>

<details>
<summary>11 v1-only modules and their additional top-level names without a leading underscore</summary>
<ul>
<li><strong><code>kane3d.gpu_tb.qd_geometries_necked</code></strong> (5) <code>EpitaxialNeckDiagnostics</code>, <code>TOPOLOGY_BOND_VECTORS</code>, <code>VALID_NECK_MODES</code>, <code>evaluate_epitaxial_bond_sdf_nm</code>, <code>resolve_epitaxial_qdsl_geometry</code></li>
<li><strong><code>kane3d.hamiltonians.layer0_symmetry</code></strong> (1) <code>check_patch_j_representation_closure</code></li>
<li><strong><code>kane3d.solvers.atomistic_optical_extractor</code></strong> (2) <code>CONDUCTANCE_QUANTUM_E2_OVER_H_S</code>, <code>HC_EV_UM</code></li>
<li><strong><code>kane3d.solvers.block_separator</code></strong> (1) <code>block_fiedler_order</code></li>
<li><strong><code>kane3d.solvers.bz_lipschitz</code></strong> (6) <code>AmortizedContactEdgeEvaluator</code>, <code>FullBZBracketResult</code>, <code>bracket_full_bz_band_edges</code>, <code>compute_canonical_table_lipschitz_bound</code>, <code>compute_tight_binding_lipschitz_bound</code>, <code>extract_contact_gauge_real_space_blocks</code></li>
<li><strong><code>kane3d.solvers.contact_slicing</code></strong> (5) <code>DEFAULT_LARGE_SCALE_INTERIOR_THRESHOLD</code>, <code>DEFAULT_ORTHOGONALITY_TOL</code>, <code>DEFAULT_RCOND_MIN</code>, <code>DEFAULT_RESIDUAL_TOL_EV</code>, <code>DEFAULT_Z_CACHE_MAX_BYTES</code></li>
<li><strong><code>kane3d.solvers.coupled_equilibrium_diagram</code></strong> (9) <code>CoupledCQDBandHandoff</code>, <code>EPS0_E_PER_V_NM</code>, <code>EquilibriumStackResult</code>, <code>KB_EV_PER_K</code>, <code>build_variable_epsilon_poisson_1d</code>, <code>build_variable_epsilon_poisson_3d</code>, <code>solve_coupled_equilibrium_1d</code>, <code>solve_coupled_equilibrium_3d</code>, <code>solve_quantum_tb_poisson_1d</code></li>
<li><code>kane3d.solvers.energy_diagram_mvp</code> (all names listed above)</li>
<li><strong><code>kane3d.solvers.literature_envelope_audit</code></strong> (11) <code>BLIP_MAX_FLOAT64_XC</code>, <code>C_LIGHT_M_PER_S</code>, <code>DETECTOR_AUDIT_CLASSIFICATIONS</code>, <code>ENSEMBLE_UNCERTAINTY_SEEDS</code>, <code>H_PLANCK_J_S</code>, <code>KB_J_K</code>, <code>REQUIRED_METRIC_KEYS</code>, <code>REQUIRED_QUALITY_KEYS</code>, <code>compute_blackbody_photon_flux_detailed</code>, <code>compute_blip_detectivity_detailed</code>, <code>extract_paper_claims</code></li>
<li><strong><code>kane3d.web.structure_parsers</code></strong> (2) <code>ParsedStructure</code>, <code>parse_atomic_structure_text</code></li>
<li><strong><code>kane3d.web.studio_audit</code></strong> (3) <code>MATERIAL_CARDS_META</code>, <code>VALID_STUDIO_TOPOLOGIES</code>, <code>evaluate_studio_scene_and_audit</code></li>
</ul>
</details>

<details>
<summary>Other top-level definitions removed from retained modules</summary>
<ul>
<li><strong><code>kane3d.gpu_tb.qd_geometries</code></strong> (4) <code>SUPPORTED_FACET_ORIENTATIONS</code>, <code>build_commensurate_honeycomb_qdsl_mask</code>, <code>commensurate_honeycomb_repeat</code>, <code>crystal_to_slab_rotation_matrix</code></li>
<li><strong><code>kane3d.schema.spec</code></strong> (4) <code>VALID_NECK_MODES</code>, <code>VALID_SOLVER_BACKENDS</code>, <code>normalize_compute_device</code>, <code>normalize_neck_mode</code></li>
<li><strong><code>kane3d.web.studio_server</code></strong> (3) <code>MAX_REQUEST_BODY_BYTES</code>, <code>StudioRequestHandler</code>, <code>main</code></li>
</ul>
</details>

## Check these changes before comparing results

- **Geometry.** `GeometrySpec` and `generate_composition_field` no longer take `neck_mode`. The separate `build_qdsl_mask` function now defaults to `legacy_cylinder`. Pass `neck_mode="epitaxial_contact"` explicitly for the former choice where supported. Recheck the mask and connectivity. The gap parameter now uses angstroms in `max_meniscus_gap_A` instead of unit cells.
- **Transport export.** Use `SuperlatticeTransportReport.to_photodiode_tcad_handoff()` for `kane3d.photodiode_tcad_handoff.v1.0.0`. Check that the consumer accepts this schema. The CLI atom-to-pixel export has its own schema.
- **Hardware and Studio.** Recheck JSON readers against `kane3d studio --print-limits-only`. Studio accepts the old third positional argument or `default_device` and the new `device` keyword. Use one spelling per call. The probe accepts `requested_device` and `override_host_params` or their current counterparts `requested` and `host`.

<details>
<summary>Changed parameters on 12 retained module-level functions</summary>
<ul>
<li><code>build_cqd_superlattice_hamiltonian</code> drops <code>defect_dv_eV</code>, <code>defect_site_idx</code>.</li>
<li><code>solve_poisson_3d_fft</code> drops <code>return_info</code>.</li>
<li><code>solve_self_consistent_poisson_schrodinger</code> drops <code>compensating_background</code>, <code>periodic_charge_neutrality_tol_e</code> and adds <code>probe_workers</code>.</li>
<li><code>generate_composition_field</code> drops <code>neck_mode</code>.</li>
<li><code>solve_chebfd</code> drops <code>allow_c128_filter_upgrade</code>, <code>k_frac</code>, <code>rayleigh_ritz_mode</code>.</li>
<li><code>reconstruct_kpm_dos</code> drops <code>kernel_beta</code>.</li>
<li><code>build_2d_qdsl_mask</code> drops <code>facet_orientation</code>, <code>max_meniscus_gap_uc</code>, <code>neck_mode</code>.</li>
<li><code>build_qdsl_mask</code> drops <code>facet_orientation</code>, <code>max_meniscus_gap_uc</code> and adds <code>max_meniscus_gap_A</code>.</li>
<li><code>build_single_qd_mask</code> drops <code>facet_orientation</code>, <code>truncation_q</code>.</li>
<li><code>build_synthetic_quaternion_dimer_dataset</code> drops <code>card_sha256</code>.</li>
<li><code>build_spinor_cqd_chain_or_grid</code> drops <code>retain_periodic_images</code>.</li>
<li><code>compute_optical_absorption</code> drops <code>degeneracy_tol_eV</code>.</li>
</ul>
</details>

## Upgrading transport workflows from 2.6.0

The transport report method is now <code>to_photodiode_tcad_handoff()</code> and returns the <code>kane3d.photodiode_tcad_handoff.v1.0.0</code> schema. Match the consumer to the schema before replacing an earlier exporter. The optical file pair produced by <code>export-handoff</code> has a different schema. See [file exchange](validation.md#file-exchange).

Use a fresh cache for PbS and PbSe calculations with nonzero field. The orbital moment changed to enforce field reversal. Previously verified conductances at a fixed Hamiltonian and results from regenerating that Hamiltonian from material and geometry inputs need separate records.
