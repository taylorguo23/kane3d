"""Physics & regression tests for Milestone R2 (PbSe Kavrik ablation & HgTe isolated->superlattice transfer)."""
from __future__ import annotations

import numpy as np

from kane3d.gpu_tb.qd_geometries import build_qdsl_mask, build_single_qd_mask
from kane3d.hamiltonians.layer0_symmetry import build_canonical_hopping_table_from_mask
from kane3d.hamiltonians.materials_library import get_material_card
from kane3d.schema.crystal_contract import certify_hopping_graph


def test_r2_pbse_surface_onsite_shift_preserves_band_gap_without_pb6s_intrusion():
    """Verify surface_anion/cation_shift_eV keeps PbSe sp3d5s* clean (unlike sp-hybrid passivation_shift)."""
    from kane3d.gpu_tb.kpm_and_chefsi import compute_region_projected_ldos, extract_locked_ldos_onset_gap
    from kane3d.gpu_tb.stencil_rocksalt_cuda import MatrixFreeRocksaltStencil

    card = get_material_card("PbSe")
    mask = build_qdsl_mask(
        geometry="square_2d",
        n=(4, 4, 4),
        core_diameter_nm=1.9,
        neck_diameter_nm=1.0,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        neck_mode="epitaxial_contact",
        lattice="rocksalt",
        a_ref_A=float(card.a0_A),
        vacuum_z_nm=0.8,
        mark_surface_sites=True,
    )
    active = np.asarray(mask.region_mask("active"), dtype=bool).reshape(-1)
    st = MatrixFreeRocksaltStencil.from_2bit_masks(
        repeat=mask.repeat,
        anion_codes=mask.anion_codes,
        cation_codes=mask.cation_codes,
        params=card.to_gpu_stencil_params(),
        a_ref_A=mask.a_ref_A,
        k_frac=(0.0, 0.0, 0.0),
        include_nnn=False,
        passivation_anion_shift_eV=0.0,
        passivation_cation_shift_eV=0.0,
        surface_anion_shift_eV=-0.30,
        surface_cation_shift_eV=+0.30,
    )
    e_grid = np.linspace(-2.0, 2.2, 421)
    res = compute_region_projected_ldos(
        st,
        {"full": active},
        n_moments=256,
        n_probes=4,
        kernel="pos_kb2",
        e_grid=e_grid,
        backend="cpu",
        seed=42,
    )["full"]
    ext = extract_locked_ldos_onset_gap(res.e_grid, res.ldos_per_atom, fermi_reference_eV=0.1073, alpha_threshold=0.10)
    assert ext["E_gap_eV"] > 0.30


def test_r2_hgte_passivation_opens_clean_gap_and_2d_superlattice_connects():
    """Verify HgTe isolated dot opens clean gap under (-15,+15) passivation and 2D superlattice certifies rank=2."""
    from scipy.sparse.linalg import eigsh

    card = get_material_card("HgTe")
    a0 = float(next(iter(card.a0_A.values())))
    m_iso = build_single_qd_mask(
        shape="sphere", core_diameter_nm=2.0, padding_nm=0.6, a_ref_A=a0, lattice="zincblende", mark_surface_sites=True
    )
    t_unpass, _, _ = build_canonical_hopping_table_from_mask(m_iso, card, include_nnn=False, passivation_anion_shift_eV=0.0, passivation_cation_shift_eV=0.0)
    t_pass, _, _ = build_canonical_hopping_table_from_mask(m_iso, card, include_nnn=False, passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0)
    ev_u = np.sort(np.real(eigsh(t_unpass.assemble_csr((0, 0, 0)).tocsc(), k=12, sigma=0.0, which="LM")[0]))
    ev_p = np.sort(np.real(eigsh(t_pass.assemble_csr((0, 0, 0)).tocsc(), k=12, sigma=0.0, which="LM")[0]))
    gap_u = float(np.max(np.diff(ev_u)))
    gap_p = float(np.max(np.diff(ev_p)))
    assert gap_p > 1.0
    assert gap_p > gap_u + 0.5

    m_sl = build_qdsl_mask(
        geometry="square_2d",
        n=(4, 4, 4),
        core_diameter_nm=2.0,
        neck_diameter_nm=1.1,
        dot_shape="truncated_cube",
        truncation_q=0.45,
        neck_mode="epitaxial_contact",
        lattice="zincblende",
        a_ref_A=a0,
        vacuum_z_nm=0.7,
        mark_surface_sites=True,
    )
    cert = certify_hopping_graph(m_sl, card, expected_periodic_winding_ranks=[2], require_vacuum_isolation=True)
    assert tuple(cert.periodic_winding_ranks) == (2,)
    t_sl, _, _ = build_canonical_hopping_table_from_mask(m_sl, card, include_nnn=False, passivation_anion_shift_eV=-15.0, passivation_cation_shift_eV=+15.0)
    ev_sl = np.sort(np.real(eigsh(t_sl.assemble_csr((0, 0, 0)).tocsc(), k=12, sigma=0.0, which="LM")[0]))
    gap_sl = float(np.max(np.diff(ev_sl)))
    # Coupling across epitaxial necks must red-shift the gap relative to the isolated 2.0 nm dot
    assert 0.5 < gap_sl < gap_p - 0.1
