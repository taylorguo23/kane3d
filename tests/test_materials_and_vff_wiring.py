"""Comprehensive tests for primary-source ZB/Rocksalt material library & VFF/passivation wiring."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import pytest
import numpy as np

from kane3d.hamiltonians.atomistic_sk import (
    HALASZ_BALENTS_2012_SP3S_STAR,
    HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE,
    PAULI_MATRICES,
    AtomisticSKModel,
    ZincblendeSKParams,
    _hopping_orbital_block,
    _vectorized_hopping_orbital_blocks,
    build_zincblende_supercell,
    bulk_gamma_diagnostics,
    bulk_primitive_hamiltonian,
)
from kane3d.hamiltonians.materials_library import (
    ALL_MATERIAL_CARDS,
    ROCKSALT_MATERIAL_CARDS,
    ZINCBLENDE_MATERIAL_CARDS,
    ZINCBLENDE_VARIANT_CARDS,
    RocksaltSKModel,
    RocksaltSKParams,
    bulk_rocksalt_hamiltonian,
    get_material_card,
    get_rocksalt_card,
    get_zb_card,
    list_material_cards,
    make_zb_heterostructure,
    verify_bulk_bands,
)
from kane3d.mechanics.vff_and_ligands import (
    apply_facet_ligand_passivation,
    keating_vff_relax,
)


# ---------------------------------------------------------------------------
# 1. Exact bulk band verification for ALL Zincblende & Rocksalt cards
# ---------------------------------------------------------------------------

_CORE_ZB_NAMES = ("HgTe", "CdTe", "HgSe", "CdSe", "ZnSe", "ZnS", "InAs", "GaAs")
_VARIANT_ZB_NAMES = tuple(ZINCBLENDE_VARIANT_CARDS.keys())
_CORE_RS_NAMES = ("PbS", "PbSe", "PbTe")


def test_material_registries_complete() -> None:
    zb_list = set(list_material_cards(lattice_type="zincblende"))
    rs_list = set(list_material_cards(lattice_type="rocksalt"))
    assert set(_CORE_ZB_NAMES).issubset(zb_list)
    assert set(_CORE_RS_NAMES) == rs_list
    assert get_zb_card("hgte").name == ZINCBLENDE_MATERIAL_CARDS["HgTe"].name
    assert get_rocksalt_card("pbse").name == ROCKSALT_MATERIAL_CARDS["PbSe"].name
    assert get_zb_card("HgTe", basis="sp3d5s*").basis == "sp3d5s*"


@pytest.mark.parametrize("name", _CORE_ZB_NAMES + _VARIANT_ZB_NAMES)
def test_bulk_bands_all_zincblende_cards(name: str) -> None:
    card = get_material_card(name)
    assert isinstance(card, ZincblendeSKParams)
    res = verify_bulk_bands(card)

    assert res["passed"] is True, f"{name} failed bulk verification: {res}"
    assert res["lattice_type"] == "zincblende"
    assert res["band_edge_location"] == "Gamma"
    assert res["hermitian_err_eV"] < 1e-15
    assert res["trs_err_eV"] < 1e-15
    assert res["kramers_err_eV"] < 1e-14
    assert card.doi, f"{name} must carry a primary literature DOI"

    # Inverted vs normal ordering
    expected_inverted = name.startswith(("HgTe", "HgSe"))
    assert res["inverted"] is expected_inverted
    if expected_inverted:
        assert res["eg_eV"] < 0.0
        assert "inverted" in res["valence_conduction_ordering"]
    else:
        assert res["eg_eV"] > 0.0
        assert "normal" in res["valence_conduction_ordering"]

    # Exact parity with published reference Eg and Delta_SO
    assert card.reference_eg_eV is not None
    assert card.reference_delta_so_eV is not None
    assert abs(res["eg_eV"] - card.reference_eg_eV) <= 2e-3
    assert abs(res["delta_so_eV"] - card.reference_delta_so_eV) <= 2e-3


@pytest.mark.parametrize("name", _CORE_RS_NAMES)
def test_bulk_bands_all_rocksalt_cards(name: str) -> None:
    card = get_rocksalt_card(name)
    assert isinstance(card, RocksaltSKParams)

    # Verify all required attributes for GPU stencil interoperability
    for attr in (
        "name",
        "lattice_type",
        "basis",
        "orbitals",
        "a0_A",
        "anion",
        "cations",
        "onsite",
        "soc",
        "nn_sk",
        "nnn_sk",
        "provenance_doi",
        "reference_eg_eV",
        "reference_delta_so_eV",
    ):
        assert hasattr(card, attr), f"Missing required RocksaltSKParams attribute '{attr}'"
    assert card.lattice_type == "rocksalt"
    assert isinstance(card.a0_A, float) and card.a0_A > 0.0
    assert all(isinstance(v, float) for v in card.soc.values())
    assert card.provenance_doi

    res = verify_bulk_bands(card)
    assert res["passed"] is True, f"{name} failed bulk verification: {res}"
    assert res["lattice_type"] == "rocksalt"
    assert res["band_edge_location"] == "L"
    assert res["inverted"] is False
    assert res["eg_eV"] > 0.0 and res["eg_eV"] < 0.5
    assert res["points"]["L"]["gap_eV"] < res["points"]["Gamma"]["gap_eV"]
    assert res["points"]["L"]["gap_eV"] < res["points"]["X"]["gap_eV"]
    assert res["hermitian_err_eV"] < 1e-15
    assert res["trs_err_eV"] < 1e-15
    assert res["kramers_err_eV"] < 1e-14
    assert abs(res["eg_eV"] - card.reference_eg_eV) <= 2e-3
    assert abs(res["delta_so_eV"] - card.reference_delta_so_eV) <= 2e-3


# ---------------------------------------------------------------------------
# 2. Zincblende Heterostructure Builder (HgTe/CdTe, HgSe/CdSe, CdSe/ZnS, InAs/GaAs)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "core,shell,vbo,basis",
    [
        ("HgTe", "CdTe", -0.57, None),
        ("HgTe", "CdTe", -0.57, "sp3d5s*"),
        ("HgSe", "CdSe", -0.50, None),
        ("CdSe", "ZnS", -0.60, None),
        ("InAs", "GaAs", -0.21, None),
    ],
)
def test_make_zb_heterostructure_vbo_and_supercell(
    core: str, shell: str, vbo: float, basis: str | None
) -> None:
    het = make_zb_heterostructure(core, shell, vbo_eV=vbo, basis=basis)
    c_card = get_zb_card(core, basis=basis)
    s_card = get_zb_card(shell, basis=c_card.basis) if basis is not None else get_zb_card(shell)
    if s_card.orbitals != c_card.orbitals:
        s_card = get_zb_card(f"{shell}_sapra2002")

    d_core = bulk_gamma_diagnostics(het, c_card.cations[0], anion=c_card.anion)
    d_shell = bulk_gamma_diagnostics(het, s_card.cations[0], anion=s_card.anion)
    d_core_ref = bulk_gamma_diagnostics(c_card, c_card.cations[0])
    d_shell_ref = bulk_gamma_diagnostics(s_card, s_card.cations[0])

    assert abs(d_core["e_gamma8_eV"]) < 1e-12
    assert abs((d_shell["e_gamma8_eV"] - d_core["e_gamma8_eV"]) - vbo) < 1e-12
    assert abs(d_core["eg_eV"] - d_core_ref["eg_eV"]) < 1e-12
    assert abs(d_shell["eg_eV"] - d_shell_ref["eg_eV"]) < 1e-12
    assert abs(d_core["delta_so_eV"] - d_core_ref["delta_so_eV"]) < 1e-12
    assert abs(d_shell["delta_so_eV"] - d_shell_ref["delta_so_eV"]) < 1e-12

    # Build actual 200_cage supercell and verify Hermiticity + Kramers degeneracy
    model = AtomisticSKModel.from_morphology("200_cage", n=2, params=het, xbar=0.25)
    H = model.hamiltonian((0.0, 0.0, 0.0), sparse=False)
    assert float(np.max(np.abs(H - H.conj().T))) < 1e-14
    evals = np.linalg.eigvalsh(H)
    kram_norm = float(np.max(np.abs(evals[1::2] - evals[0::2]))) / max(1.0, float(np.max(np.abs(evals))))
    assert kram_norm < 1e-13


# ---------------------------------------------------------------------------
# 3. Custom to_dict / from_dict / to_json / from_json Round-Trip (ZB & RS)
# ---------------------------------------------------------------------------

def test_json_and_dict_roundtrip_zb_and_rs(tmp_path: Path) -> None:
    # Zincblende binary + heterostructure (with pair_sk and anion_onsite_by_cation)
    for zb_card in (
        get_zb_card("GaAs"),
        make_zb_heterostructure("CdSe", "ZnS", vbo_eV=-0.60),
        make_zb_heterostructure("InAs", "GaAs", vbo_eV=-0.21),
    ):
        rt_dict = ZincblendeSKParams.from_dict(zb_card.to_dict())
        json_str = zb_card.to_json()
        rt_str = ZincblendeSKParams.from_json(json_str)
        jpath = tmp_path / f"{zb_card.name}.json"
        zb_card.to_json(jpath)
        rt_file = ZincblendeSKParams.from_json(jpath)

        H_orig = bulk_primitive_hamiltonian(zb_card, zb_card.cations[0], (0.2, 0.3, 0.1))
        for rt in (rt_dict, rt_str, rt_file):
            H_rt = bulk_primitive_hamiltonian(rt, rt.cations[0], (0.2, 0.3, 0.1))
            assert float(np.max(np.abs(H_rt - H_orig))) == 0.0
            assert rt.doi == zb_card.doi

    # Rocksalt (both 6-NN PbS and 6-NN + 12-NNN PbTe)
    for rs_name in ("PbS", "PbTe"):
        rs_card = get_rocksalt_card(rs_name)
        rt_dict = RocksaltSKParams.from_dict(rs_card.to_dict())
        json_str = rs_card.to_json()
        rt_str = RocksaltSKParams.from_json(json_str)
        jpath = tmp_path / f"{rs_card.name}.json"
        rs_card.to_json(jpath)
        rt_file = RocksaltSKParams.from_json(jpath)

        H_orig = bulk_rocksalt_hamiltonian(rs_card, (0.5, 0.5, 0.5))
        for rt in (rt_dict, rt_str, rt_file):
            H_rt = bulk_rocksalt_hamiltonian(rt, (0.5, 0.5, 0.5))
            assert float(np.max(np.abs(H_rt - H_orig))) == 0.0
            assert rt.provenance_doi == rs_card.provenance_doi
            assert rt.reference_eg_eV == rs_card.reference_eg_eV

    # Strict validation: asymmetric NNN integral must fail (Hermiticity guard)
    bad_pbte = get_rocksalt_card("PbTe").to_dict()
    bad_pbte["nnn_sk"]["Pb|Pb"]["s_p_sigma"] = 0.999
    with pytest.raises(ValueError, match="symmetric"):
        RocksaltSKParams.from_dict(bad_pbte)


# ---------------------------------------------------------------------------
# 4. VFF-Wiring Proof (Defect #3 Fix) + Vectorized Hopping Parity
# ---------------------------------------------------------------------------

def test_vectorized_hopping_matches_scalar_sp3s_and_sp3d5s() -> None:
    rng = np.random.default_rng(42)
    dv = rng.normal(size=(16, 3))
    dv = dv / np.linalg.norm(dv, axis=1, keepdims=True) * rng.uniform(2.55, 2.95, size=(16, 1))
    dist = np.linalg.norm(dv, axis=1)

    for params, eta_ov in (
        (HALASZ_BALENTS_2012_SP3S_STAR, 2.0),
        (HGTE_CDTE_SP3D5S_STAR_JANCU_STYLE, None),
    ):
        batch = _vectorized_hopping_orbital_blocks(
            params, "Te", "Hg", dv, dist, use_harrison_scaling=True, eta_override=eta_ov
        )
        for m in range(len(dist)):
            scalar = _hopping_orbital_block(
                params, "Te", "Hg", dv[m], float(dist[m]), use_harrison_scaling=True, eta_override=eta_ov
            )
            assert float(np.max(np.abs(batch[m] - scalar))) < 1e-14


@pytest.mark.parametrize("morphology,xbar", [("200_cage", 0.25), ("spherical_qd", 0.50)])
def test_vff_relaxed_coords_wired_into_atomistic_sk(morphology: str, xbar: float) -> None:
    geom = build_zincblende_supercell(morphology, n=2, xbar=xbar)
    vff = keating_vff_relax(geom)
    assert vff["converged"] is True

    geom_rel = deepcopy(geom)
    geom_rel.frac = vff["frac_relaxed"]

    model_unrelaxed = AtomisticSKModel(geom)
    model_relaxed = AtomisticSKModel(geom_rel)
    model_coords = AtomisticSKModel(geom, coords_A=vff["coords_relaxed_A"])
    model_forced_ideal = AtomisticSKModel(geom_rel, use_relaxed_coords=False)

    assert model_unrelaxed.use_relaxed_coords is False
    assert model_relaxed.use_relaxed_coords is True
    assert model_coords.use_relaxed_coords is True
    assert model_forced_ideal.use_relaxed_coords is False
    assert model_relaxed.max_coord_deviation_A > 1e-4

    H_unrel = model_unrelaxed.hamiltonian((0.0, 0.0, 0.0), sparse=False)
    H_rel = model_relaxed.hamiltonian((0.0, 0.0, 0.0), sparse=False)
    H_coords = model_coords.hamiltonian((0.0, 0.0, 0.0), sparse=False)
    H_forced = model_forced_ideal.hamiltonian((0.0, 0.0, 0.0), sparse=False)

    # Defect #3 dead: relaxed coordinates visibly modify H by > 1e-4 eV!
    delta_H_vff = float(np.max(np.abs(H_rel - H_unrel)))
    assert delta_H_vff > 1e-4, f"Expected VFF delta-H > 1e-4 eV, got {delta_H_vff:.3e}"

    # Bit-identical backwards compatibility when unrelaxed or use_relaxed_coords=False
    assert float(np.max(np.abs(H_forced - H_unrel))) == 0.0
    # Passing coords_A directly matches passing frac_relaxed to machine precision
    assert float(np.max(np.abs(H_coords - H_rel))) < 1e-13

    # Hermiticity & Kramers symmetry of strained Hamiltonian at Gamma and general k
    assert float(np.max(np.abs(H_rel - H_rel.conj().T))) < 1e-14
    evals_g = np.linalg.eigvalsh(H_rel)
    kram_g = float(np.max(np.abs(evals_g[1::2] - evals_g[0::2]))) / max(1.0, float(np.max(np.abs(evals_g))))
    assert kram_g < 1e-13

    # Exact Bloch gauge invariance at non-zero k despite frac_relaxed wrapping!
    k_test = (0.17, 0.23, 0.31)
    H_rel_k = model_relaxed.hamiltonian(k_test, sparse=False)
    H_coords_k = model_coords.hamiltonian(k_test, sparse=False)
    assert float(np.max(np.abs(H_rel_k - H_rel_k.conj().T))) < 1e-14
    ev_rel_k = np.linalg.eigvalsh(H_rel_k)
    ev_coords_k = np.linalg.eigvalsh(H_coords_k)
    assert float(np.max(np.abs(ev_rel_k - ev_coords_k))) < 1e-13


# ---------------------------------------------------------------------------
# 5. Finite Vacuum QD (periodic=(False, False, False)) + Ligand Passivation
# ---------------------------------------------------------------------------

def test_finite_vacuum_qd_and_ligand_passivation_clears_gap() -> None:
    cdse = get_zb_card("CdSe")
    qd_geom = build_zincblende_supercell(
        "spherical_qd",
        n=2,
        a_ref_A=cdse.a0_A["Cd"],
        qd_diameter_A=10.5,
        anion="Se",
        core_cation="Cd",
        barrier_cation="Cd",
    )

    m_unpass = AtomisticSKModel(
        qd_geom,
        cdse,
        periodic=(False, False, False),
        active_atoms=qd_geom.core_mask,
    )
    m_pass = AtomisticSKModel(
        qd_geom,
        cdse,
        periodic=(False, False, False),
        vacuum_mask=~qd_geom.core_mask,
        ligand="thiol",
    )
    # Also verify passing precomputed apply_facet_ligand_passivation result directly
    pass_res = apply_facet_ligand_passivation(
        qd_geom,
        orbitals=cdse.orbitals,
        spin=True,
        cutoff_A=cdse.cutoff_A,
        ligand="thiol",
        extract_core=True,
    )
    m_pass_explicit = AtomisticSKModel(
        qd_geom,
        cdse,
        periodic=(False, False, False),
        active_atoms=qd_geom.core_mask,
        passivation=pass_res,
    )

    # Open boundaries: ONLY R=(0, 0, 0) block exists, zero boundary hopping
    assert list(m_unpass.real_space_blocks().keys()) == [(0, 0, 0)]
    assert list(m_pass.real_space_blocks().keys()) == [(0, 0, 0)]
    assert m_pass.n_atoms == int(np.count_nonzero(qd_geom.core_mask))
    assert len(m_pass.basis_labels()) == m_pass.dimension

    H_u = m_unpass.hamiltonian(sparse=False)
    H_p = m_pass.hamiltonian(sparse=False)
    H_pe = m_pass_explicit.hamiltonian(sparse=False)

    assert float(np.max(np.abs(H_p - H_pe))) < 1e-14
    assert float(np.max(np.abs(H_p - H_p.conj().T))) < 1e-14

    ev_u = np.linalg.eigvalsh(H_u)
    ev_p = np.linalg.eigvalsh(H_p)
    # Kramers degeneracy of passivated finite QD
    kram_p = float(np.max(np.abs(ev_p[1::2] - ev_p[0::2]))) / max(1.0, float(np.max(np.abs(ev_p))))
    assert kram_p < 1e-13

    # Bulk CdSe gap is (0.121, 1.899) eV; surface dangling bonds pollute gap when unpassivated
    # and are cleanly swept out of the gap when thiol-passivated!
    in_gap_unpass = int(np.count_nonzero((ev_u > 0.25) & (ev_u < 1.80)))
    in_gap_pass = int(np.count_nonzero((ev_p > 0.25) & (ev_p < 1.80)))
    assert in_gap_unpass >= 4, f"Expected mid-gap surface states without passivation, got {in_gap_unpass}"
    assert in_gap_pass == 0, f"Expected 0 mid-gap states after thiol passivation, got {in_gap_pass}"


def test_mixed_periodicity_2d_slab_with_passivation() -> None:
    cdse = get_zb_card("CdSe")
    geom = build_zincblende_supercell(
        "bulk", n=(1, 1, 2), a_ref_A=cdse.a0_A["Cd"], anion="Se", bulk_cation="Cd"
    )
    slab = AtomisticSKModel(geom, cdse, periodic=(True, True, False), ligand="thiol")
    blocks = slab.real_space_blocks()
    assert all(R[2] == 0 for R in blocks.keys())
    assert any(R[0] != 0 or R[1] != 0 for R in blocks.keys())
    H_k = slab.hamiltonian((0.25, 0.15, 0.0), sparse=False)
    assert float(np.max(np.abs(H_k - H_k.conj().T))) < 1e-14


# ---------------------------------------------------------------------------
# 6. RocksaltSKModel Explicit CSR Supercell: Hermiticity, Kramers & L-Folding
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", _CORE_RS_NAMES)
def test_rocksalt_sk_model_hermiticity_kramers_and_L_folding(name: str) -> None:
    card = get_rocksalt_card(name)
    # 1x1x1 conventional cell (8 atoms = 4 primitive cells): at k=(0.5,0.5,0.5) folds all 4 L valleys!
    model_n1 = RocksaltSKModel.from_bulk(card, n=1)
    H_L = model_n1.hamiltonian((0.5, 0.5, 0.5), sparse=False)
    assert float(np.max(np.abs(H_L - H_L.conj().T))) < 1e-15

    # Exact TRS operator check at L
    U_tr = np.kron(np.eye(H_L.shape[0] // 2, dtype=np.complex128), -1j * PAULI_MATRICES[1])
    assert float(np.max(np.abs(U_tr @ H_L.conj() @ U_tr.conj().T - H_L))) < 1e-14

    ev_sc = np.linalg.eigvalsh(H_L)
    kram_norm = float(np.max(np.abs(ev_sc[1::2] - ev_sc[0::2]))) / max(1.0, float(np.max(np.abs(ev_sc))))
    assert kram_norm < 1e-14

    # Exact band-folding parity against the 4 primitive L valleys
    L_valleys = (
        (0.5, 0.5, 0.5),
        (-0.5, 0.5, 0.5),
        (0.5, -0.5, 0.5),
        (0.5, 0.5, -0.5),
    )
    ev_bulk_folded = np.sort(
        np.concatenate([np.linalg.eigvalsh(bulk_rocksalt_hamiltonian(card, q)) for q in L_valleys])
    )
    assert float(np.max(np.abs(ev_sc - ev_bulk_folded))) < 1e-13

    # Supercell fundamental gap at L matches bulk Eg(L) to < 1e-13 eV (40 occupied spin-orbitals in 4 prim cells)
    n_occ_conv = 4 * 10
    eg_sc_L = float(ev_sc[n_occ_conv] - ev_sc[n_occ_conv - 1])
    eg_bulk_L = verify_bulk_bands(card)["eg_eV"]
    assert abs(eg_sc_L - eg_bulk_L) < 1e-13

    # 2x2x2 supercell (64 atoms = 32 primitive cells) at Gamma=(0,0,0) folds L onto Gamma!
    model_n2 = RocksaltSKModel.from_bulk(card, n=2)
    H_n2_G = model_n2.hamiltonian((0.0, 0.0, 0.0), sparse=False)
    assert float(np.max(np.abs(H_n2_G - H_n2_G.conj().T))) < 1e-15
    ev_n2 = np.linalg.eigvalsh(H_n2_G)
    n_occ_n2 = 32 * 10
    eg_n2_G = float(ev_n2[n_occ_n2] - ev_n2[n_occ_n2 - 1])
    assert abs(eg_n2_G - eg_bulk_L) < 5e-13


@pytest.mark.parametrize("name", _CORE_RS_NAMES)
def test_rocksalt_gpu_stencil_params_parity(name: str) -> None:
    from kane3d.gpu_tb.stencil_rocksalt_cuda import bulk_rocksalt_hamiltonian as gpu_bulk_rs

    card = get_rocksalt_card(name)
    gpu_params = card.to_gpu_stencil_params()
    ev_lib = np.linalg.eigvalsh(bulk_rocksalt_hamiltonian(card, (0.5, 0.5, 0.5)))
    ev_gpu = np.linalg.eigvalsh(gpu_bulk_rs(gpu_params, "Pb", (0.5, 0.5, 0.5)))
    assert float(np.max(np.abs(ev_lib - ev_gpu))) < 1e-13
