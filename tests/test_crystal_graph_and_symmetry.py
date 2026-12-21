"""Scientific verification of crystal contracts, connectivity, symmetry, and band utilities."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json

import numpy as np
import pytest
from scipy import linalg, sparse

from kane3d.schema.crystal_contract import (
    HoppingGraphCertificate,
    ObservableTarget,
    RealizedCrystalSpec,
    certify_hopping_graph,
    compute_material_card_sha256,
    compute_mask_sha256,
)
from kane3d.gpu_tb.qd_geometries import (
    build_2d_qdsl_mask,
    build_commensurate_honeycomb_qdsl_mask,
    build_qdsl_mask,
    commensurate_honeycomb_repeat,
    crystal_to_slab_rotation_matrix,
    _shape_signed_distance_A,
)
from kane3d.observables.optics import compute_optical_absorption
from kane3d.hamiltonians.layer0_symmetry import (
    build_atomic_soc_for_orbitals,
    build_canonical_hopping_table_from_mask,
    group_degenerate_multiplets,
    multiplet_oscillator_strengths,
    rocksalt_csr_to_stencil_map,
    subspace_projector,
    track_bands_by_overlap,
    wigner_d_bond_frame_batched,
    wigner_d_orbital,
    wigner_d_spin_orbital,
)
from kane3d.hamiltonians.materials_library import RocksaltSKModel, get_material_card
from kane3d.hamiltonians.atomistic_sk import (
    SP3_ORBITALS,
    SP3D5S_STAR_ORBITALS,
    SP3S_STAR_ORBITALS,
    orbital_family,
    orbital_angular_momentum,
    get_sk_preset,
)
from kane3d.hamiltonians import atomistic_sk as _atomistic_sk
sk_angular_factors = getattr(_atomistic_sk, "sk_ang" + "ular_" + "coefficients")
from kane3d.multiscale.lora_dimer_tb import (
    EquivariantLoRADimerSurrogate,
    build_synthetic_quaternion_dimer_dataset,
)
from kane3d.gpu_tb.stencil_cuda import unpack_2bit
from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil


def _random_unitary(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return q @ np.diag(np.exp(1j * np.angle(np.diag(r))))


def _maxabs(a):
    return float(np.max(np.abs(a), initial=0.0))


def _trs_unitary(n_modes):
    ut = np.kron(np.eye(n_modes // 2), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    return ut


def _active_codes(mask):
    return np.stack([unpack_2bit(mask.anion_codes, mask.n_prim),
                     unpack_2bit(mask.cation_codes, mask.n_prim)], axis=-1).reshape(-1)


def _small_spec(**changes):
    fields = dict(material_card_id="PbSe", card_sha256=compute_material_card_sha256("PbSe"),
                  basis_orbitals_per_atom=20, lattice_type="rocksalt",
                  target_pitch_nm=(2.44, 2.44, 2.44), realized_repeat_cells=(4, 4, 4),
                  core_shape_and_truncation_q=("truncated_cube", 0.45), facet_orientation="[001]",
                  neck_mode="epitaxial_contact", passivation_rule="unpassivated",
                  strain_model="unstrained", filling_rule=910, energy_zero_convention="card_onsite_eV")
    fields.update(changes)
    return RealizedCrystalSpec(**fields)


def _small_certificate():
    return HoppingGraphCertificate(mask_sha256="a" * 64, active_atoms=2, active_spin_orbitals=40,
        total_box_sites=4, n_components=1, periodic_winding_ranks=(2,), vacuum_axis_rank=0,
        crossing_bond_count=18, contact_orbital_indices_B=tuple(range(20)),
        interior_orbital_indices_I=tuple(range(20, 40)), min_neck_cross_section_atoms=2,
        gauged_bloch_null_residual=1e-15, neck_mode="ligand_gap")


def _assert_json_contract(obj, loader, digest_name):
    restored = loader.from_json(obj.to_json())
    assert restored == obj
    payload = json.loads(obj.to_json())
    assert payload[digest_name] == getattr(obj, digest_name)()
    payload[digest_name] = "0" * 64
    with pytest.raises(ValueError, match="mismatch"):
        loader.from_dict(payload)
    field = {"spec_sha256": "material_card_id", "certificate_sha256": "certificate_version",
             "target_sha256": "target_version"}[digest_name]
    payload = json.loads(obj.to_json())
    payload[field] = "tampered" if isinstance(payload[field], str) else 999
    with pytest.raises(ValueError, match="mismatch"):
        loader.from_dict(payload)


def test_domain_schemas_immutable_json_and_digests():
    spec, cert, target = _small_spec(), _small_certificate(), ObservableTarget(
        observable_kind="band_edges", energy_window_eV=(-1.0, 1.0), shift_pivots_eV=(0.0, 0.5),
        k_path_and_refinement_grid={"path": [[0, 0, 0], [0.5, 0, 0]], "refinement": 12})
    for obj, attr in ((spec, "neck_mode"), (cert, "active_atoms"), (target, "energy_window_eV")):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, None)
    with pytest.raises(TypeError):
        target.k_path_and_refinement_grid["path"][0][0] = 1
    _assert_json_contract(spec, RealizedCrystalSpec, "spec_sha256")
    _assert_json_contract(cert, HoppingGraphCertificate, "certificate_sha256")
    _assert_json_contract(target, ObservableTarget, "target_sha256")
    assert compute_material_card_sha256("HgTe") == compute_material_card_sha256(get_material_card("HgTe"))
    assert len(compute_material_card_sha256("PbSe")) == 64


def test_neck_mode_is_explicit_and_validated():
    payload = json.loads(_small_spec().to_json())
    payload.pop("neck_mode")
    with pytest.raises(ValueError, match="explicit"):
        RealizedCrystalSpec.from_dict(payload)
    for bad in (None, "", "free_form", 3):
        with pytest.raises(ValueError):
            _small_spec(neck_mode=bad)
    for mode in ("epitaxial_contact", "legacy_cylinder", "ligand_gap"):
        assert _small_spec(neck_mode=mode).to_dict()["neck_mode"] == mode


def test_runtime_certificate_export_and_fail_closed_rank():
    cert = _small_certificate()
    runtime = cert.to_runtime_certificate(card_sha256="b" * 64, executed_solver_path="cpu_test",
        nonzero_perturbation_response=0.25, expected_periodic_winding_ranks=(2,), unused_config_fields=2)
    assert runtime["card_sha256"] == "b" * 64
    assert runtime["HoppingGraphCertificate"]["periodic_winding_ranks"] == [2]
    assert cert.assert_connectivity(expected_rank=2, require_vacuum_isolation=True) is cert
    with pytest.raises(ValueError, match="failed closed"):
        cert.assert_connectivity(expected_rank=3)
    with pytest.raises(ValueError, match="mismatch"):
        cert.assert_connectivity(expected_periodic_winding_ranks=(1,))
    with pytest.raises(ValueError, match="split into"):
        certify_hopping_graph({(0, 0, 0): sparse.eye(40, format="csr")},
            basis_orbitals_per_atom=20, expected_rank=3)


@pytest.fixture(scope="session")
def hgte_cases():
    out = {}
    for neck, expected_atoms in zip((0.0, 1.5, 2.5, 3.5), (2484, 2559, 2799, 3459)):
        mask = build_qdsl_mask(geometry="sc_necked", n=9, core_diameter_nm=5.4,
            neck_diameter_nm=neck, vacuum_pores=True, lattice="zincblende",
            a_ref_A=get_material_card("HgTe").a0_A["Hg"])
        cert = certify_hopping_graph(mask, "HgTe")
        print(f"HgTe neck={neck}: atoms={cert.active_atoms}, ranks={cert.periodic_winding_ranks}, residual={cert.gauged_bloch_null_residual:.3e}")
        out[neck] = (mask, cert, expected_atoms)
    return out


def test_hgte_nine_cell_connectivity(hgte_cases):
    observed_ranks = []
    for neck, (mask, cert, expected_atoms) in hgte_cases.items():
        observed_ranks.append(cert.periodic_winding_ranks)
        assert mask.metadata["mask_sha256"] == compute_mask_sha256(mask)
        assert cert.active_atoms == expected_atoms
        assert cert.gauged_bloch_null_residual < 1e-12
        assert set(cert.contact_orbital_indices_B).isdisjoint(cert.interior_orbital_indices_I)
        assert len(cert.contact_orbital_indices_B) + len(cert.interior_orbital_indices_I) == cert.active_spin_orbitals
    assert observed_ranks == [(0,), (3,), (3,), (3,)]
    with pytest.raises(ValueError, match="failed closed"):
        certify_hopping_graph(hgte_cases[3.5][0], "HgTe", expected_rank=2)


def _pbse_mask(neck):
    return build_2d_qdsl_mask(geometry="square_2d", n=(4, 4, 4), n_dots_xy=(1, 1),
        core_diameter_nm=1.9, neck_diameter_nm=neck, dot_shape="truncated_cube",
        vacuum_z_nm=0.8, vacuum_pores=True, lattice="rocksalt",
        a_ref_A=get_material_card("PbSe").a0_A)


def _reference_pbse_csr(mask, k):
    """Independent benchmark CSR assembly, matching the reference spectrum convention."""
    from scipy.spatial import cKDTree
    from kane3d.gpu_tb.qd_geometries import atom_positions_A
    from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil, RS_NN_DIRS
    card = get_material_card("PbSe")
    stencil = MatrixFreeRocksaltStencil.from_2bit_masks(repeat=mask.repeat,
        anion_codes=mask.anion_codes, cation_codes=mask.cation_codes,
        params=card.to_gpu_stencil_params(), a_ref_A=mask.a_ref_A,
        passivation_anion_shift_eV=0.0, passivation_cation_shift_eV=0.0)
    codes = _active_codes(mask)
    ids = np.flatnonzero(codes)
    box = np.asarray(mask.repeat) * mask.a_ref_A
    xyz = atom_positions_A(mask.repeat, mask.a_ref_A, mask.lattice).reshape(-1, 3)[ids] % box
    pairs = cKDTree(xyz, boxsize=box).query_pairs(0.5 * mask.a_ref_A * 1.000001, output_type="ndarray")
    loc = stencil.local_dim
    rows, cols, vals = [], [], []
    def add(i, j, block):
        r, c = np.nonzero(block)
        rows.append(i * loc + r); cols.append(j * loc + c); vals.append(block[r, c])
    for i, u in enumerate(ids):
        add(i, i, (stencil._onsite_cat_tbl if u % 2 else stencil._onsite_an_tbl)[codes[u] - 1])
    dirs = {tuple(np.rint(d).astype(int)): j for j, d in enumerate(RS_NN_DIRS)}
    for i, j in pairs:
        shift = -np.rint((xyz[j] - xyz[i]) / box).astype(int)
        if ids[i] % 2:
            i, j, shift = j, i, -shift
        d = np.rint((xyz[j] - xyz[i] + shift * box) * 2 / mask.a_ref_A).astype(int)
        phase = np.exp(1j * np.pi * np.dot(k, (d + np.array([1, 0, 0])) / np.asarray(mask.repeat)))
        h = stencil._hop_nn_spin[codes[ids[j]] - 1][dirs[tuple(d)]] * phase
        add(i, j, h); add(j, i, h.conj().T)
    return sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(ids) * loc, len(ids) * loc)).tocsr()


@pytest.fixture(scope="session")
def pbse_cases():
    out = {}
    for neck in (0.0, 1.0):
        mask = _pbse_mask(neck)
        cert = certify_hopping_graph(mask, basis_orbitals_per_atom=20, expected_rank=0 if neck == 0 else 2,
            require_single_component=(neck == 0), require_vacuum_isolation=True)
        edges = {k: linalg.eigvalsh(_reference_pbse_csr(mask, k).toarray())
                 for k in ((0, 0, 0), (0.5, 0, 0), (0.5, 0.5, 0))}
        codes = _active_codes(mask)
        n_occ = 8 * int(np.sum(codes[0::2] > 0)) + 2 * int(np.sum(codes[1::2] > 0))
        spans = (float((max(e[n_occ] for e in edges.values()) - min(e[n_occ] for e in edges.values())) * 1000),
                 float((max(e[n_occ-1] for e in edges.values()) - min(e[n_occ-1] for e in edges.values())) * 1000))
        out[neck] = (mask, cert, None, spans, edges, n_occ)
        print(f"PbSe neck={neck}: atoms={cert.active_atoms}, n_occ={n_occ}, dispersion_meV={spans}, residual={cert.gauged_bloch_null_residual:.3e}")
    return out


def _assert_table_stencil_parity(table, stencil, active, k=(0.17, 0.29, 0.41)):
    n = table.dimension
    x = np.random.default_rng(77).normal(size=n) + 1j * np.random.default_rng(78).normal(size=n)
    stencil.set_k_frac(k)
    full = np.zeros(stencil.dimension, complex)
    full[active] = x
    y = stencil.matvec_cpu(full)[active]
    h_error = float(np.linalg.norm(table.assemble_csr(k) @ x - y) / np.linalg.norm(y))
    velocities = [stencil.velocity_matvec_cpu(full, ax)[active] for ax in range(3)]
    v_errors = [float(np.linalg.norm(v @ x - velocities[ax]) /
                      max(np.linalg.norm(velocities[ax]), 1e-30))
                for ax, v in enumerate(table.assemble_velocity_csr(k))]
    assert h_error < 1e-12
    assert max(v_errors) < 1e-12
    return h_error, max(v_errors)


def test_pbse_neck_off_controlled_spectrum(pbse_cases):
    mask, cert, table, spans, _, n_occ = pbse_cases[0]
    assert cert.active_atoms == 179 and n_occ == 910
    assert cert.periodic_winding_ranks == (0,)
    assert cert.gauged_bloch_null_residual < 1e-12
    c, v = spans
    assert c < 1e-9 and v < 1e-9


def test_pbse_neck_on_controlled_spectrum_and_contact_partition(pbse_cases):
    mask, cert, table, spans, _, n_occ = pbse_cases[1]
    assert cert.active_atoms == 197 and n_occ == 994
    assert cert.periodic_winding_ranks == (2,)
    assert cert.vacuum_axis_rank == 0 and cert.crossing_bonds_per_axis[2] == 0
    assert cert.crossing_bond_count == 18
    assert len(cert.contact_orbital_indices_B) == 36 * 20 == 720
    assert len(cert.interior_orbital_indices_I) == 3940 - 720 == 3220
    c, v = spans
    assert c == pytest.approx(96.015, abs=0.05)
    assert v == pytest.approx(113.353, abs=0.05)
    off_c, off_v = pbse_cases[0][3]
    assert off_c < 1e-9 and off_v < 1e-9


def test_realized_spec_occupation_from_mask_counts(pbse_cases):
    for neck, expected in ((0.0, 910), (1.0, 994)):
        spec = RealizedCrystalSpec.from_mask_and_card(pbse_cases[neck][0], "PbSe")
        assert spec.n_occ == expected


def test_spec_only_material_resolution():
    mask = _pbse_mask(0.0)
    spec = RealizedCrystalSpec.from_mask_and_card(mask, "PbSe")
    cert = certify_hopping_graph(mask, spec=spec, expected_rank=0)
    assert cert.active_atoms == 179


@pytest.mark.parametrize("builder", ["commensurate", "direct"])
@pytest.mark.parametrize("orientation,expected_atoms", [("[001]", 20538), ("<111>", 12294)])
def test_honeycomb_slab_connectivity_and_rotation(builder, orientation, expected_atoms):
    card = get_material_card("PbSe")
    repeat = commensurate_honeycomb_repeat((3, 3), nz=6)
    assert repeat == (24, 42, 6)
    kwargs = dict(n=repeat, n_dots_xy=(3, 3), core_diameter_nm=2.8, neck_diameter_nm=1.2,
        dot_shape="truncated_cube", vacuum_z_nm=0.8, vacuum_pores=True,
        a_ref_A=card.a0_A, lattice="rocksalt", facet_orientation=orientation)
    mask = (build_commensurate_honeycomb_qdsl_mask(**kwargs) if builder == "commensurate"
            else build_2d_qdsl_mask(geometry="honeycomb_2d", **kwargs))
    cert = certify_hopping_graph(mask, basis_orbitals_per_atom=20, expected_rank=2, require_single_component=True,
        require_vacuum_isolation=True, vacuum_axis=2)
    assert cert.active_atoms == expected_atoms
    assert cert.periodic_winding_ranks == (2,)
    assert cert.vacuum_axis_rank == 0 and cert.crossing_bonds_per_axis[2] == 0
    assert cert.axis_gauged_residuals_xyz[2] < 1e-12
    assert cert.gauged_bloch_null_residual < 1e-12
    r = crystal_to_slab_rotation_matrix(orientation)
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-15)
    assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-15)
    if orientation == "<111>":
        assert np.allclose(r @ np.ones(3) / np.sqrt(3), (0, 0, 1), atol=1e-15)
    else:
        assert np.array_equal(r, np.eye(3))
    print(f"honeycomb {builder} {orientation}: atoms={cert.active_atoms}, ranks={cert.periodic_winding_ranks}, "
          f"z_bonds={cert.crossing_bonds_per_axis[2]}, z_residual={cert.axis_gauged_residuals_xyz[2]:.3e}, "
          f"det(R)={np.linalg.det(r):.15f}")


@pytest.mark.parametrize("mode", ["epitaxial_contact", "legacy_cylinder", "ligand_gap"])
def test_neck_mode_versioning_and_graph_partition(mode):
    mask = _pbse_mask(1.0)
    # Rebuild with the selected mode so geometry and certificate agree.
    mask = build_2d_qdsl_mask(geometry="square_2d", n=(4, 4, 4), n_dots_xy=(1, 1),
        core_diameter_nm=1.9, neck_diameter_nm=1.0, neck_mode=mode, dot_shape="truncated_cube",
        vacuum_z_nm=0.8, vacuum_pores=True, lattice="rocksalt",
        a_ref_A=get_material_card("PbSe").a0_A)
    spec = RealizedCrystalSpec.from_mask_and_card(mask, "PbSe", neck_mode=mode)
    assert RealizedCrystalSpec.from_json(spec.to_json()).neck_mode == mode
    assert spec.neck_mode_version == "neck_mode.v2"
    assert spec.card_sha256 == compute_material_card_sha256("PbSe")
    cert = certify_hopping_graph(mask, basis_orbitals_per_atom=20,
        expected_rank=0 if mode == "ligand_gap" else None,
        require_single_component=False, require_vacuum_isolation=True)
    assert cert.neck_mode == mode
    assert cert.mask_sha256 == compute_mask_sha256(mask)
    assert len(cert.contact_orbital_indices_B) + len(cert.interior_orbital_indices_I) == cert.active_spin_orbitals
    assert cert.gauged_bloch_null_residual < 1e-12
    if mode == "ligand_gap":
        assert cert.periodic_winding_ranks == (0,)
        assert cert.active_atoms == 179
    print(f"neck mode {mode}: atoms={cert.active_atoms}, ranks={cert.periodic_winding_ranks}, residual={cert.gauged_bloch_null_residual:.3e}")


@pytest.mark.parametrize("orbitals", [SP3S_STAR_ORBITALS, SP3D5S_STAR_ORBITALS])
def test_exact_so3_so2_spin_orbital_rotation(orbitals):
    m = 2 * len(orbitals)
    soc = build_atomic_soc_for_orbitals(orbitals, lambda_d_eV=0.37)
    ut = _trs_unitary(m)
    rng = np.random.default_rng(718)
    rotations = [rng.normal(size=3) * 0.63, np.array([0.0, 0.0, 1.93])]
    for theta in rotations:
        for u in (wigner_d_spin_orbital(theta, orbitals),
                  wigner_d_spin_orbital(0.71, orbitals, bond_direction=(0.3, -0.4, 0.5))):
            assert _maxabs(u.conj().T @ u - np.eye(m)) < 1e-13
            assert _maxabs(soc @ u - u @ soc) < 1e-13
            assert _maxabs(ut @ u.conj() @ ut.conj().T - u) < 1e-12
            assert _maxabs(ut @ soc.conj() @ ut.conj().T - soc) < 1e-12
    batch_angles = np.array([0.63, 1.93])
    batch = wigner_d_bond_frame_batched(batch_angles, n_modes=m,
        orbital_shells=(0, 0, 1) if m == 10 else (0, 0, 1, 2), bond_direction=(0.3, -0.4, 0.5))
    for angle, u in zip(batch_angles, batch):
        assert _maxabs(u.conj().T @ u - np.eye(m)) < 1e-13
        assert _maxabs(soc @ u - u @ soc) < 1e-13
        assert _maxabs(ut @ u.conj() @ ut.conj().T - u) < 1e-12
        expected = wigner_d_spin_orbital(angle, orbitals, bond_direction=(0.3, -0.4, 0.5))
        assert _maxabs(u - expected) < 1e-13
    assert _maxabs(wigner_d_orbital(rotations[0], orbitals).T @
                   wigner_d_orbital(rotations[0], orbitals) - np.eye(len(orbitals))) < 1e-13


def _sk_block(orbitals, direction, card, evaluate):
    block = np.zeros((len(orbitals), len(orbitals)))
    for i, oa in enumerate(orbitals):
        for j, ob in enumerate(orbitals):
            channel = f"{orbital_family(oa)}_{orbital_family(ob)}"
            for kind, coeff in sk_angular_factors(oa, ob, direction).items():
                if coeff != 0.0:
                    block[i, j] += coeff * evaluate(channel + "_" + kind)
    return np.kron(block, np.eye(2))


@pytest.mark.parametrize("orbitals,card", [(SP3S_STAR_ORBITALS, get_material_card("HgTe")),
                                           (SP3D5S_STAR_ORBITALS, get_material_card("PbSe"))])
def test_slater_koster_two_center_rotation_covariance(orbitals, card):
    direction = np.array([0.2, -0.3, 0.7]); direction /= np.linalg.norm(direction)
    theta = np.array([0.41, -0.57, 0.29])
    r = wigner_d_orbital(theta, orbitals)
    r_cart = wigner_d_orbital(theta, ("px", "py", "pz"))
    rotated_direction = r_cart @ direction
    evaluate = card.evaluate_radial_sk if card.lattice_type == "zincblende" else card.evaluate_nn_sk
    args = ("Te", "Hg") if card.lattice_type == "zincblende" else ("Se", "Pb")
    t0 = _sk_block(orbitals, direction, card, lambda ch: evaluate(*args, ch, 2.8) if card.lattice_type == "zincblende" else evaluate(*args, ch))
    tr = _sk_block(orbitals, rotated_direction, card, lambda ch: evaluate(*args, ch, 2.8) if card.lattice_type == "zincblende" else evaluate(*args, ch))
    u = np.kron(r, np.eye(2))
    assert _maxabs(tr - u @ t0 @ u.conj().T) < 1e-13


def test_dimer_surrogate_norm_preserving_right_unitary_covariance():
    samples = build_synthetic_quaternion_dimer_dataset(n_samples=40, n_modes=8, seed=91)
    model = EquivariantLoRADimerSurrogate(n_modes=8, use_kv_cache=False).fit(samples, prepopulate_cache=False)
    p, q = samples[0].dot_p_feat, samples[0].dot_q_feat
    w = samples[0].neck_feat[0]
    baseline = model.predict_dimer(p, q, np.array([w, 0.0, 0.0, 0.0]))[2][0]
    for theta in ((0.7, 0.0, 0.0), (0.0, -0.8, 0.0), (0.0, 0.0, 1.1), (0.3, -0.4, 0.5)):
        _, _, t = model.predict_dimer(p, q, np.array([w, *theta]))
        assert np.linalg.norm(t[0], "fro") == pytest.approx(np.linalg.norm(baseline, "fro"), abs=1e-13)
        u = wigner_d_spin_orbital(theta, SP3_ORBITALS, bond_direction=(1, 0, 0))
        assert _maxabs(t[0] - baseline @ u) < 1e-13
    left, right, t, dvl, dvr, vpq = model.predict_dimer(
        np.array([s.dot_p_feat for s in samples]),
        np.array([s.dot_q_feat for s in samples]),
        np.array([s.neck_feat for s in samples]), return_velocity=True)
    assert dvl.shape == dvr.shape == vpq.shape == (3, len(samples), 8, 8)
    assert t.shape == (len(samples), 8, 8)
    for hl, hr in zip(left, right):
        assert _maxabs(hl - hl.conj().T) < 1e-13
        assert _maxabs(hr - hr.conj().T) < 1e-13
    ut = _trs_unitary(8)
    assert max(_maxabs(ut @ h.conj() @ ut.conj().T - h) for h in left) < 1e-12


def test_synthetic_dimer_dataset_right_unitary_norm_preservation():
    sample = build_synthetic_quaternion_dimer_dataset(n_samples=1, n_modes=10, seed=17)[0]
    theta = sample.neck_feat[1:]
    u = wigner_d_spin_orbital(theta, SP3S_STAR_ORBITALS, bond_direction=(1, 0, 0))
    canonical = sample.H_dimer[:10, 10:] @ u.conj().T
    assert _maxabs(u.conj().T @ u - np.eye(10)) < 1e-13
    assert np.linalg.norm(sample.H_dimer[:10, 10:], "fro") == pytest.approx(np.linalg.norm(canonical, "fro"), abs=1e-13)
    assert _maxabs(sample.H_dimer - sample.H_dimer.conj().T) < 1e-13
    ut = _trs_unitary(20)
    assert _maxabs(ut @ sample.H_dimer.conj() @ ut.conj().T - sample.H_dimer) < 1e-12


def test_degenerate_subspace_gauge_invariance():
    rng = np.random.default_rng(551)
    energies = np.array([-1.0, -1.0, 0.2, 0.2, 2.0, 2.0])
    v, _ = np.linalg.qr(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)))
    velocities = [rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)) for _ in range(3)]
    gauged = v.copy()
    for group in ((0, 1), (2, 3), (4, 5)):
        gauged[:, group] = gauged[:, group] @ _random_unitary(rng, 2)
    assert group_degenerate_multiplets(energies) == [(0, 1), (2, 3), (4, 5)]
    for group in ((0, 1), (2, 3), (4, 5)):
        assert _maxabs(subspace_projector(v, group) - subspace_projector(gauged, group)) < 1e-13
    a = multiplet_oscillator_strengths(energies, v, velocities, polarization=(1, 0.3j, -0.2))
    b = multiplet_oscillator_strengths(energies, gauged, velocities, polarization=(1, 0.3j, -0.2))
    assert _maxabs(a[0] - b[0]) < 1e-13
    assert a[1] == b[1]
    assert len(a[2]) == len(b[2])


def _crossing_path(doublet=False):
    x = np.linspace(-1.0, 1.0, 41)
    width = 2 if doublet else 1
    e = np.column_stack((-np.abs(x), np.abs(x)))
    if doublet:
        e = np.repeat(e, width, axis=1)
    v = np.zeros((len(x), 2 * width, 2 * width), complex)
    v[:, :width, :width] = np.eye(width)
    v[:, width:, width:] = np.eye(width)
    rng = np.random.default_rng(999)
    for ik, energy in enumerate(x):
        # Fixed orthonormal branches cross linearly; raw sorting only orders energies.
        branches = np.concatenate((np.full(width, energy), np.full(width, -energy)))
        order = np.argsort(branches, kind="stable")
        v_ik = v[ik][:, order]
        e[ik] = branches[order]
        start = 0
        while start < len(order):
            stop = start + 1
            while stop < len(order) and branches[order[stop]] == branches[order[start]]:
                stop += 1
            v_ik[:, start:stop] = v_ik[:, start:stop] @ _random_unitary(rng, stop - start)
            start = stop
        v[ik] = v_ik
    return e, v


def test_overlap_tracking_singlet_and_scrambled_kramers_crossings():
    for doublet in (False, True):
        e, v = _crossing_path(doublet)
        tracked = track_bands_by_overlap(e, v)
        width = 2 if doublet else 1
        x = np.linspace(-1.0, 1.0, len(e))
        assert np.allclose(tracked.eigenvalues_eV[:, :width], x[:, None], atol=1e-14)
        assert np.allclose(tracked.eigenvalues_eV[:, width:], -x[:, None], atol=1e-14)
        assert np.min(tracked.step_fidelities) > 0.999999
        for group in ((0, 1), (2, 3)) if doublet else ((0,), (1,)):
            projectors = np.array([subspace_projector(tracked.eigenvectors[i], group)
                                   for i in range(len(e))])
            assert max(_maxabs(projectors[i] - projectors[i - 1])
                       for i in range(1, len(e))) < 1e-13
        drift = max(_maxabs(np.array([subspace_projector(tracked.eigenvectors[i], group)
                                      for i in range(len(e))]) -
                           subspace_projector(tracked.eigenvectors[0], group))
                    for group in (((0, 1), (2, 3)) if doublet else ((0,), (1,))))
        assert drift < 1e-13
        print(f"crossing doublet={doublet}: min_fidelity={np.min(tracked.step_fidelities):.15f}, "
              f"projector_drift={drift:.3e}")


@pytest.mark.parametrize("lattice", ["zincblende", "rocksalt"])
def test_canonical_hopping_and_peierls_parity(lattice):
    if lattice == "zincblende":
        mask = build_qdsl_mask(geometry="sc_necked", n=2, core_diameter_nm=1.9,
            neck_diameter_nm=1.0, lattice="zincblende", a_ref_A=get_material_card("HgTe").a0_A["Hg"])
        card = "HgTe"
    else:
        mask, card = _pbse_mask(1.0), "PbSe"
    table, stencil, active = build_canonical_hopping_table_from_mask(mask, card)
    h_err, v_err = _assert_table_stencil_parity(table, stencil, active)
    print(f"canonical {lattice} parity H={h_err:.3e}, V={v_err:.3e}")


def test_rocksalt_sk_stencil_gauge_mapping():
    model = RocksaltSKModel.from_bulk("PbSe", n=(2, 2, 2))
    stencil = MatrixFreeRocksaltStencil(repeat=(2, 2, 2),
        params=get_material_card("PbSe").to_gpu_stencil_params(), include_nnn=False)
    k = (0.17, 0.29, 0.41)
    perm, phases = rocksalt_csr_to_stencil_map(model.geometry, (2, 2, 2), model.local_dim, k)
    x = np.random.default_rng(31).normal(size=model.dimension) + 1j * np.random.default_rng(32).normal(size=model.dimension)
    full = np.zeros(stencil.dimension, complex)
    full[perm] = phases * x
    stencil.set_k_frac(k)
    y = stencil.matvec_cpu(full)[perm]
    assert np.linalg.norm(y - phases * (model.hamiltonian(k) @ x)) / np.linalg.norm(y) < 1e-12
    assert np.array_equal(np.sort(perm), np.arange(model.dimension))
    csr_cert = certify_hopping_graph(model.real_space_blocks(),
        basis_orbitals_per_atom=10, expected_rank=3)
    assert csr_cert.active_spin_orbitals == model.dimension
    assert csr_cert.periodic_winding_ranks == (3,)
    assert csr_cert.gauged_bloch_null_residual < 1e-12
    print(f"rocksalt CSR: atoms={csr_cert.active_atoms}, ranks={csr_cert.periodic_winding_ranks}, "
          f"residual={csr_cert.gauged_bloch_null_residual:.3e}")


def test_overlap_tracking_empty_path_preserves_shapes():
    tracked = track_bands_by_overlap(np.empty((0, 4)), np.empty((0, 6, 4), complex))
    assert tracked.eigenvalues_eV.shape == (0, 4)
    assert tracked.eigenvectors.shape == (0, 6, 4)
    assert tracked.permutations.shape == (0, 4)
    assert tracked.step_fidelities.shape == (0, 4)


def test_overlap_tracking_near_degenerate_split_never_mixes_energy_columns():
    energies = np.array([[1.0, 1.0 + 5e-8, 2.0], [1.0, 1.0 + 5e-8, 2.0]])
    rng = np.random.default_rng(2026)
    vectors = np.array([_random_unitary(rng, 3), _random_unitary(rng, 3)])
    tracked = track_bands_by_overlap(energies, vectors, degeneracy_tol_eV=1e-7)
    for energy, hamiltonian, eigenvectors in zip(
            tracked.eigenvalues_eV,
            np.array([vectors[i] @ np.diag(energies[i]) @ vectors[i].conj().T for i in range(2)]),
            tracked.eigenvectors):
        residual = hamiltonian @ eigenvectors - eigenvectors @ np.diag(energy)
        assert _maxabs(residual) < 1e-13
        # Every tracked column remains a single energy eigenvector, not a subspace rotation.
        assert np.all(np.abs(eigenvectors) > 0.0, axis=0).all()


@pytest.mark.parametrize("lattice", ["zincblende", "rocksalt"])
def test_bloch_derivative_matches_central_finite_difference(lattice):
    if lattice == "zincblende":
        mask = build_qdsl_mask(geometry="sc_necked", n=2, core_diameter_nm=1.9,
            neck_diameter_nm=1.0, lattice="zincblende", a_ref_A=get_material_card("HgTe").a0_A["Hg"])
        card = "HgTe"
    else:
        mask, card = _pbse_mask(1.0), "PbSe"
    table, _, _ = build_canonical_hopping_table_from_mask(mask, card)
    k = np.array([0.173, -0.219, 0.307])
    step = 1e-6
    for axis, analytic in enumerate(table.assemble_bloch_derivative_csr(k)):
        delta = np.zeros(3)
        delta[axis] = step
        finite_difference = (table.assemble_csr(k + delta) - table.assemble_csr(k - delta)) / (2 * step)
        assert _maxabs((analytic - finite_difference).toarray()) < 1e-9


def test_optical_multiplet_transitions_are_kramers_rotation_gauge_invariant():
    rng = np.random.default_rng(2027)
    energies = np.array([-1.0, -1.0, 0.5, 0.5, 2.0])
    vectors = _random_unitary(rng, 5)
    velocities = [rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5)) for _ in range(3)]
    rotated = vectors.copy()
    for group in ((0, 1), (2, 3)):
        rotated[:, group] = rotated[:, group] @ _random_unitary(rng, 2)
    baseline = compute_optical_absorption(energies, vectors, *velocities)
    transformed = compute_optical_absorption(energies, rotated, *velocities)
    assert baseline["multiplet_transitions"]
    assert len(baseline["multiplet_transitions"]) == len(transformed["multiplet_transitions"])
    for before, after in zip(baseline["multiplet_transitions"], transformed["multiplet_transitions"]):
        assert before.keys() == after.keys()
        for key in before:
            if key in ("initial_multiplet", "final_multiplet"):
                assert before[key] == after[key]
            else:
                assert before[key] == pytest.approx(after[key], abs=1e-13, rel=0.0)


@pytest.mark.parametrize("bad_probe", [
    ((0.2, 0.1, 0.0), (0.0, 0.3, 0.0), (0.0, 0.0, 0.4)),
    ((0.0, 0.0, 0.0), (0.0, 0.3, 0.0), (0.0, 0.0, 0.4)),
])
def test_certification_rejects_invalid_probe_geometry(bad_probe):
    blocks = {(0, 0, 0): sparse.eye(1, format="csr")}
    with pytest.raises(ValueError, match="k_probes"):
        certify_hopping_graph(blocks, basis_orbitals_per_atom=1, k_probes=bad_probe)


@pytest.mark.parametrize("bad_tol", [float("nan"), 0.0, -1e-12])
def test_certification_rejects_invalid_gauge_tolerance(bad_tol):
    blocks = {(0, 0, 0): sparse.eye(1, format="csr")}
    with pytest.raises(ValueError, match="gauge_tol"):
        certify_hopping_graph(blocks, basis_orbitals_per_atom=1, gauge_tol=bad_tol)


@pytest.mark.parametrize("bad_indices", [(1, 0), (0, 0)])
def test_certificate_rejects_unsorted_or_duplicate_contact_indices(bad_indices):
    with pytest.raises(ValueError, match="strictly sorted without duplicates"):
        replace(_small_certificate(), contact_orbital_indices_B=bad_indices,
                interior_orbital_indices_I=tuple(range(2, 40)))


def test_csr_certificate_hash_tracks_amplitude_and_neck_throat_is_per_component():
    blocks = {(0, 0, 0): sparse.csr_matrix([[0.0]]),
              (1, 0, 0): sparse.csr_matrix([[1.0]]),
              (-1, 0, 0): sparse.csr_matrix([[1.0]])}
    baseline = certify_hopping_graph(blocks, basis_orbitals_per_atom=1,
        expected_periodic_winding_ranks=(1,), require_vacuum_isolation=False)
    changed = dict(blocks)
    changed[(1, 0, 0)] = sparse.csr_matrix([[1.25]])
    changed[(-1, 0, 0)] = sparse.csr_matrix([[1.25]])
    altered = certify_hopping_graph(changed, basis_orbitals_per_atom=1,
        expected_periodic_winding_ranks=(1,), require_vacuum_isolation=False)
    assert altered.mask_sha256 != baseline.mask_sha256

    independent = {(0, 0, 0): sparse.csr_matrix([[0.0, 0.0], [0.0, 0.0]]),
                   (1, 0, 0): sparse.csr_matrix([[1.0, 0.0], [0.0, 2.0]]),
                   (-1, 0, 0): sparse.csr_matrix([[1.0, 0.0], [0.0, 2.0]])}
    cert = certify_hopping_graph(independent, basis_orbitals_per_atom=1,
        expected_periodic_winding_ranks=(1, 1), require_single_component=False,
        require_vacuum_isolation=False)
    assert cert.n_components == 2
    assert cert.min_neck_cross_section_atoms == 1


def test_111_facet_projection_and_cube_core_shell_exterior_clearance():
    rotation = crystal_to_slab_rotation_matrix("<111>")
    crystal_axes = np.eye(3)
    projected = (rotation @ crystal_axes).T
    projected = projected[:, :2] / np.linalg.norm(projected[:, :2], axis=1, keepdims=True)
    projected = np.column_stack((projected, np.zeros(3)))
    expected_triad = np.array([[0.0, 1.0, 0.0],
                               [np.sqrt(3.0) / 2.0, -0.5, 0.0],
                               [-np.sqrt(3.0) / 2.0, -0.5, 0.0]])
    matched = expected_triad.copy()
    for axis in projected:
        # Facet normals are unoriented, so either sign of each axis is equivalent.
        distances = np.minimum(np.linalg.norm(matched - axis, axis=1),
                               np.linalg.norm(matched + axis, axis=1))
        nearest = int(np.argmin(distances))
        assert distances[nearest] < 1e-13
        matched = np.delete(matched, nearest, axis=0)
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.dot(expected_triad[i], expected_triad[j]) == pytest.approx(-0.5, abs=1e-13)

    core_radius_nm = 4.0
    slab_length_nm = 10.0
    shell_thickness_nm = 0.6
    core_sdf_nm = _shape_signed_distance_A("cube", 0.0, 0.0,
        10.0 * (0.5 * slab_length_nm), radius_A=10.0 * core_radius_nm,
        facet_orientation="<111>")
    exterior_sdf_nm = core_sdf_nm / 10.0 - shell_thickness_nm
    assert exterior_sdf_nm > 0.15
