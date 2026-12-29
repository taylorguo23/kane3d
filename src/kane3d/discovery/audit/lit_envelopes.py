"""Zero-fit physical parameter envelopes, dynamic mechanism bounds, and Pecunia-2025 BLIP physics.

All numerical bounds in this module are strictly zero-fit values extracted from:
1. ``kane3d`` v2.5.0 RC38 20-Paper Zero-Fit Literature Vault (``P01``--``P20``) and
   atomistic + DEVSIM anchors,
2. ``kane3d`` v2.3 multi-physics reference suites (HgTe 10-mode QDSL FET, Rocksalt PbS
   Debye-Gruneisen/Huang-Rhys polaron crossover, CsPbBr3 4-level dyadic collective optics),
3. DOI- and arXiv-verified primary literature (Machta & Sethna 2013, Raino et al. 2018,
   Ackerman et al. 2018, Melnychuk & Guyot-Sionnest 2018/2019, Tang et al. 2019,
   Lan et al. 2020, Liu et al. 2014, De Roo et al. 2016, Pecunia et al. 2025,
   Shaw et al. arXiv:2509.22445, Ghosh et al. arXiv:2511.02678, Gladkij et al. arXiv:2511.03600).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

# Exact CODATA-2018 SI constants (identical to kane3d v2.5.0 solvers)
E_CHARGE_C: float = 1.602176634e-19
H_PLANCK_SI: float = 6.62607015e-34
HBAR_SI: float = H_PLANCK_SI / (2.0 * math.pi)
KB_SI: float = 1.380649e-23
KB_EV_K: float = KB_SI / E_CHARGE_C
C_LIGHT_M_S: float = 299792458.0
BLIP_MAX_FLOAT64_XC: float = 700.0


@dataclass(frozen=True)
class LiteratureAnchor:
    """Verified primary literature citation grounding a zero-fit physical envelope."""

    key: str
    authors: str
    year: int
    title: str
    venue: str
    url: str
    doi: str | None = None
    arxiv_id: str | None = None
    q_hat: float = 0.90
    verified_via: str = "kane3d_v250_vault+openalex+arxiv"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Also expose direct explorer interval aliases for zero-friction interoperability
        d.update(
            {
                "dot_diameter_nm": self.dot_diameter_nm_bounds,
                "neck_ratio": self.neck_ratio_bounds,
                "sigma_e_eV": self.sigma_e_eV_bounds,
                "p_intact": self.p_intact_bounds,
                "polaron_reorg_eV": self.polaron_reorg_eV_bounds,
                "throat_trap_fraction": self.throat_trap_fraction_bounds,
                "throat_trap_energy_eV": self.throat_trap_energy_eV_bounds,
                "unpassivated_surface_fraction": self.unpassivated_surface_fraction_bounds,
                "temperature_K": self.temperature_K_bounds,
                "bias_V": self.bias_V_bounds,
                "magnetic_field_T": self.magnetic_field_T_bounds,
                "fluence_uJ_cm2": self.fluence_uJ_cm2_bounds,
            }
        )
        return d


@dataclass(frozen=True)
class MaterialPhysicalEnvelope:
    """Zero-fit physical parameter envelope for a CQD material platform."""

    material: str
    crystal_structure: str
    lattice_constant_a0_nm: float
    bulk_gap_300K_eV: float
    hbar_omega_lo_eV: float
    eps_inf: float
    eps_static: float
    valley_degeneracy: int
    spin_degeneracy: int
    # Allowed Path A exploration boxes (min, max)
    dot_diameter_nm_bounds: tuple[float, float]
    neck_ratio_bounds: tuple[float, float]  # d_neck / D in [0.30, 0.72]
    sigma_e_eV_bounds: tuple[float, float]  # Anderson site/energetic disorder
    p_intact_bounds: tuple[float, float]  # 1 - p_broken
    polaron_reorg_eV_bounds: tuple[float, float]  # E_p = S_HR * hbar * omega_LO
    throat_trap_fraction_bounds: tuple[float, float]
    throat_trap_energy_eV_bounds: tuple[float, float]
    unpassivated_surface_fraction_bounds: tuple[float, float]
    temperature_K_bounds: tuple[float, float]
    bias_V_bounds: tuple[float, float]
    magnetic_field_T_bounds: tuple[float, float]
    fluence_uJ_cm2_bounds: tuple[float, float]
    lz_bounds: tuple[int, int]
    lateral_n_bounds: tuple[int, int]
    # Dynamical lifetimes & coupling scales for stiff-manifold coordinates Pi_*
    single_neck_hopping_t_eV_bounds: tuple[float, float]
    exciton_binding_eV_bounds: tuple[float, float]
    auger_lifetime_ps_bounds: tuple[float, float]
    nonrad_lifetime_ps_bounds: tuple[float, float]
    rad_lifetime_ns_bounds: tuple[float, float]
    primary_citations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Also expose direct explorer interval aliases for zero-friction interoperability
        d.update(
            {
                "dot_diameter_nm": self.dot_diameter_nm_bounds,
                "neck_ratio": self.neck_ratio_bounds,
                "sigma_e_eV": self.sigma_e_eV_bounds,
                "p_intact": self.p_intact_bounds,
                "polaron_reorg_eV": self.polaron_reorg_eV_bounds,
                "throat_trap_fraction": self.throat_trap_fraction_bounds,
                "throat_trap_energy_eV": self.throat_trap_energy_eV_bounds,
                "unpassivated_surface_fraction": self.unpassivated_surface_fraction_bounds,
                "temperature_K": self.temperature_K_bounds,
                "bias_V": self.bias_V_bounds,
                "magnetic_field_T": self.magnetic_field_T_bounds,
                "fluence_uJ_cm2": self.fluence_uJ_cm2_bounds,
            }
        )
        return d


@dataclass(frozen=True)
class LigandTelegraphNoiseEnvelope:
    """Zero-fit bounds for Dynamic Q7 ligand binding/unbinding 1/f noise vs coherent shot noise."""

    attempt_period_tau0_s_bounds: tuple[float, float]
    desorption_barrier_eV_bounds: tuple[float, float]
    residence_time_s_bounds_77_to_300K: tuple[float, float]
    lorentzian_corner_freq_hz_bounds: tuple[float, float]
    flicker_exponent_beta_bounds: tuple[float, float]
    hooge_alpha_H_bounds: tuple[float, float]
    coherent_resonant_fano_bounds: tuple[float, float]
    classical_poisson_shunt_fano: float
    primary_citations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Also expose direct explorer interval aliases for zero-friction interoperability
        d.update(
            {
                "dot_diameter_nm": self.dot_diameter_nm_bounds,
                "neck_ratio": self.neck_ratio_bounds,
                "sigma_e_eV": self.sigma_e_eV_bounds,
                "p_intact": self.p_intact_bounds,
                "polaron_reorg_eV": self.polaron_reorg_eV_bounds,
                "throat_trap_fraction": self.throat_trap_fraction_bounds,
                "throat_trap_energy_eV": self.throat_trap_energy_eV_bounds,
                "unpassivated_surface_fraction": self.unpassivated_surface_fraction_bounds,
                "temperature_K": self.temperature_K_bounds,
                "bias_V": self.bias_V_bounds,
                "magnetic_field_T": self.magnetic_field_T_bounds,
                "fluence_uJ_cm2": self.fluence_uJ_cm2_bounds,
            }
        )
        return d


@dataclass(frozen=True)
class DirtBoundsSpec:
    """Pre-registered structural/electrical nuisance parameter bound in A_phys."""

    name: str
    bounds: tuple[float, float]
    units: str
    physical_meaning: str
    measurement_grounding: str
    citations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Also expose direct explorer interval aliases for zero-friction interoperability
        d.update(
            {
                "dot_diameter_nm": self.dot_diameter_nm_bounds,
                "neck_ratio": self.neck_ratio_bounds,
                "sigma_e_eV": self.sigma_e_eV_bounds,
                "p_intact": self.p_intact_bounds,
                "polaron_reorg_eV": self.polaron_reorg_eV_bounds,
                "throat_trap_fraction": self.throat_trap_fraction_bounds,
                "throat_trap_energy_eV": self.throat_trap_energy_eV_bounds,
                "unpassivated_surface_fraction": self.unpassivated_surface_fraction_bounds,
                "temperature_K": self.temperature_K_bounds,
                "bias_V": self.bias_V_bounds,
                "magnetic_field_T": self.magnetic_field_T_bounds,
                "fluence_uJ_cm2": self.fluence_uJ_cm2_bounds,
            }
        )
        return d


MATERIAL_ENVELOPES: dict[str, MaterialPhysicalEnvelope] = {
    "HgTe": MaterialPhysicalEnvelope(
        material="HgTe",
        crystal_structure="zincblende_inverted",
        lattice_constant_a0_nm=0.64615,
        bulk_gap_300K_eV=-0.159,
        hbar_omega_lo_eV=0.0172,
        eps_inf=15.2,
        eps_static=21.0,
        valley_degeneracy=1,
        spin_degeneracy=2,
        dot_diameter_nm_bounds=(4.0, 16.0),
        neck_ratio_bounds=(0.30, 0.72),
        sigma_e_eV_bounds=(0.005, 0.120),
        p_intact_bounds=(0.40, 1.00),
        polaron_reorg_eV_bounds=(0.0, 0.025),
        throat_trap_fraction_bounds=(0.0, 0.35),
        throat_trap_energy_eV_bounds=(-0.45, 0.45),
        unpassivated_surface_fraction_bounds=(0.0, 1.0),
        temperature_K_bounds=(4.0, 350.0),
        bias_V_bounds=(-2.0, 2.0),
        magnetic_field_T_bounds=(0.0, 12.0),
        fluence_uJ_cm2_bounds=(0.01, 500.0),
        lz_bounds=(1, 20),
        lateral_n_bounds=(1, 22),
        single_neck_hopping_t_eV_bounds=(0.002, 0.085),
        exciton_binding_eV_bounds=(0.008, 0.065),
        auger_lifetime_ps_bounds=(20.0, 5000.0),
        nonrad_lifetime_ps_bounds=(50.0, 50000.0),
        rad_lifetime_ns_bounds=(10.0, 1500.0),
        primary_citations=(
            "Lan2020_P07",
            "Beugeling2015_P15",
            "Chu2021_P17",
            "Qin2023_P18",
            "Ackerman2018",
            "Tang2019",
            "Melnychuk2018_Auger",
            "HageDelerue2026_PRB",
        ),
    ),
    "PbSe": MaterialPhysicalEnvelope(
        material="PbSe",
        crystal_structure="rocksalt_multivalley",
        lattice_constant_a0_nm=0.61000,
        bulk_gap_300K_eV=0.278,
        hbar_omega_lo_eV=0.0165,
        eps_inf=22.9,
        eps_static=210.0,
        valley_degeneracy=4,
        spin_degeneracy=2,
        dot_diameter_nm_bounds=(3.5, 10.0),
        neck_ratio_bounds=(0.30, 0.72),
        sigma_e_eV_bounds=(0.005, 0.130),
        p_intact_bounds=(0.40, 1.00),
        polaron_reorg_eV_bounds=(0.0, 0.065),
        throat_trap_fraction_bounds=(0.0, 0.35),
        throat_trap_energy_eV_bounds=(-0.45, 0.45),
        unpassivated_surface_fraction_bounds=(0.0, 1.0),
        temperature_K_bounds=(4.0, 350.0),
        bias_V_bounds=(-2.0, 2.0),
        magnetic_field_T_bounds=(0.0, 12.0),
        fluence_uJ_cm2_bounds=(0.01, 500.0),
        lz_bounds=(1, 20),
        lateral_n_bounds=(1, 22),
        single_neck_hopping_t_eV_bounds=(0.002, 0.075),
        exciton_binding_eV_bounds=(0.010, 0.080),
        auger_lifetime_ps_bounds=(20.0, 1000.0),
        nonrad_lifetime_ps_bounds=(100.0, 100000.0),
        rad_lifetime_ns_bounds=(100.0, 3000.0),
        primary_citations=(
            "Boneschanscher2014_P01",
            "Evers2015_P03",
            "Whitham2016_P04",
            "Abelson2020_P06",
            "Kavrik2022_P09",
            "Talapin2005_P12",
        ),
    ),
    "PbS": MaterialPhysicalEnvelope(
        material="PbS",
        crystal_structure="rocksalt_multivalley",
        lattice_constant_a0_nm=0.59000,
        bulk_gap_300K_eV=0.410,
        hbar_omega_lo_eV=0.0260,
        eps_inf=17.2,
        eps_static=169.0,
        valley_degeneracy=4,
        spin_degeneracy=2,
        dot_diameter_nm_bounds=(2.8, 9.5),
        neck_ratio_bounds=(0.30, 0.72),
        sigma_e_eV_bounds=(0.008, 0.150),
        p_intact_bounds=(0.40, 1.00),
        polaron_reorg_eV_bounds=(0.0, 0.095),
        throat_trap_fraction_bounds=(0.0, 0.35),
        throat_trap_energy_eV_bounds=(-0.45, 0.45),
        unpassivated_surface_fraction_bounds=(0.0, 1.0),
        temperature_K_bounds=(4.0, 350.0),
        bias_V_bounds=(-2.0, 2.0),
        magnetic_field_T_bounds=(0.0, 12.0),
        fluence_uJ_cm2_bounds=(0.01, 500.0),
        lz_bounds=(1, 20),
        lateral_n_bounds=(1, 22),
        single_neck_hopping_t_eV_bounds=(0.001, 0.065),
        exciton_binding_eV_bounds=(0.015, 0.120),
        auger_lifetime_ps_bounds=(15.0, 900.0),
        nonrad_lifetime_ps_bounds=(100.0, 200000.0),
        rad_lifetime_ns_bounds=(100.0, 4000.0),
        primary_citations=(
            "Yazdani2020_P08",
            "Septianto2023",
            "Pinna2025",
            "Konstantatos2006",
            "Zhitomirsky2014_P14",
            "Balazs2017_P16",
            "Mandal2026",
            "Hou2019_Auger",
        ),
    ),
    "CsPbBr3": MaterialPhysicalEnvelope(
        material="CsPbBr3",
        crystal_structure="perovskite_bright_triplet",
        lattice_constant_a0_nm=0.587,
        bulk_gap_300K_eV=2.360,
        hbar_omega_lo_eV=0.0190,
        eps_inf=4.8,
        eps_static=22.0,
        valley_degeneracy=1,
        spin_degeneracy=3,  # J=1 bright triplet {|X>, |Y>, |Z>} (+ isolated J=0 dark singlet)
        dot_diameter_nm_bounds=(6.0, 14.0),
        neck_ratio_bounds=(0.30, 0.72),
        sigma_e_eV_bounds=(0.002, 0.050),
        p_intact_bounds=(0.40, 1.00),
        polaron_reorg_eV_bounds=(0.0, 0.085),
        throat_trap_fraction_bounds=(0.0, 0.35),
        throat_trap_energy_eV_bounds=(-0.45, 0.45),
        unpassivated_surface_fraction_bounds=(0.0, 1.0),
        temperature_K_bounds=(4.0, 350.0),
        bias_V_bounds=(-2.0, 2.0),
        magnetic_field_T_bounds=(0.0, 12.0),
        fluence_uJ_cm2_bounds=(0.01, 500.0),
        lz_bounds=(1, 20),
        lateral_n_bounds=(1, 22),
        single_neck_hopping_t_eV_bounds=(0.0002, 0.030),
        exciton_binding_eV_bounds=(0.030, 0.120),
        auger_lifetime_ps_bounds=(15.0, 400.0),
        nonrad_lifetime_ps_bounds=(8.0, 50000.0),
        rad_lifetime_ns_bounds=(0.15, 15.0),
        primary_citations=(
            "Raino2018",
            "Ghosh2025_arXiv2511.02678",
            "Gladkij2026_PRB_arXiv2511.03600",
            "Gladkij2026_arXiv2609.08513",
        ),
    ),
}


Q7_LIGAND_NOISE_ENVELOPE = LigandTelegraphNoiseEnvelope(
    attempt_period_tau0_s_bounds=(1.0e-13, 1.0e-10),
    desorption_barrier_eV_bounds=(0.15, 0.75),
    residence_time_s_bounds_77_to_300K=(1.6e-6, 16.0),
    lorentzian_corner_freq_hz_bounds=(1.0e-2, 1.0e5),
    flicker_exponent_beta_bounds=(0.85, 1.25),
    hooge_alpha_H_bounds=(1.0e-4, 1.0e2),
    coherent_resonant_fano_bounds=(0.05, 4.50),  # sub-Poissonian F < 1 or resonant bridge F > 1
    classical_poisson_shunt_fano=1.0,
    primary_citations=(
        "LiuGuyotSionnest2014_JAP",
        "DeRoo2016_ChemMater",
        "Lan2020_P07",
        "Chu2021_P17",
        "Mandal2026",
    ),
)


ADMISSIBLE_DIRT_SPECS: dict[str, DirtBoundsSpec] = {
    "xi_def_nm": DirtBoundsSpec(
        name="xi_def_nm",
        bounds=(15.0, 450.0),
        units="nm",
        physical_meaning="Correlated drying-crack / tear spatial correlation length xi_def",
        measurement_grounding="HAADF-STEM, SEM, and GISAXS crack/domain correlation lengths",
        citations=("Evers2015_P03", "Whitham2016_P04", "Abelson2020_P06", "Lan2020_P07", "Pinna2025"),
    ),
    "rho_shunt_um2": DirtBoundsSpec(
        name="rho_shunt_um2",
        bounds=(1.0e-5, 2.0e-2),
        units="um^-2",
        physical_meaning="Poisson-distributed Schottky pinhole / vertical shunt areal density",
        measurement_grounding="Multi-mesa wafer yield & dark-current bimodal survival exp(-rho*A_pix)",
        citations=("Ackerman2018", "Tang2019", "Qin2023_P18", "Mandal2026"),
    ),
    "g_pinhole_S": DirtBoundsSpec(
        name="g_pinhole_S",
        bounds=(1.0e-10, 2.0e-6),
        units="S",
        physical_meaning="Single-pinhole / conductive crack-filament shunt conductance",
        measurement_grounding="Reverse-bias ohmic shunt floor vs R0A = 28.6 Ohm*cm^2..2.88 MOhm*cm^2",
        citations=("Mandal2026", "Qin2023_P18", "Ackerman2018"),
    ),
    "phi_pinhole_eV": DirtBoundsSpec(
        name="phi_pinhole_eV",
        bounds=(0.015, 0.160),
        units="eV",
        physical_meaning="Schottky micro-shunt / defective throat barrier height",
        measurement_grounding="Cryogenic dark I-V non-ohmic pinhole activation (15..160 meV)",
        citations=("Ackerman2018", "Tang2019", "Mandal2026"),
    ),
    "r_series_ohm_cm2": DirtBoundsSpec(
        name="r_series_ohm_cm2",
        bounds=(0.05, 50.0),
        units="Ohm*cm^2",
        physical_meaning="Specific contact + electrode sheet series resistance R_s * A_pix",
        measurement_grounding="4-terminal vs 2-terminal TLM & forward-bias photodiode roll-off",
        citations=("Septianto2023", "Mandal2026", "Park2026"),
    ),
    "dead_zone_fraction": DirtBoundsSpec(
        name="dead_zone_fraction",
        bounds=(0.0, 0.45),
        units="dimensionless",
        physical_meaning="Inactive crack / void / delaminated dead-zone fill-factor loss",
        measurement_grounding="TEM/SEM coverage (93.3%..99.3% in 2D SLs; up to 45% in cracked films)",
        citations=("Whitham2016_P04", "Kavrik2022_P09", "Pinna2025"),
    ),
    "sigma_r_frac": DirtBoundsSpec(
        name="sigma_r_frac",
        bounds=(0.015, 0.140),
        units="dimensionless",
        physical_meaning="Size polydispersity sigma_R / R (static inhomogeneous broadening)",
        measurement_grounding="TEM >1000-particle histograms, SAXS, and excitonic FWHM (1.5%..14%)",
        citations=("Whitham2016_P04", "Talapin2005_P12", "Lan2020_P07", "kane3d_v250_transport"),
    ),
    "n_trap_cm3": DirtBoundsSpec(
        name="n_trap_cm3",
        bounds=(1.0e14, 1.0e18),
        units="cm^-3",
        physical_meaning="Extrinsic mid-gap SRH / surface trap volume density",
        measurement_grounding="Mott-Schottky C-V, FET subthreshold swing, and DEVSIM sweeps",
        citations=("Zhitomirsky2014_P14", "Mandal2026", "Park2026", "kane3d_v250_transport"),
    ),
    "tau_gr_s": DirtBoundsSpec(
        name="tau_gr_s",
        bounds=(1.0e-6, 1.0e-2),
        units="s",
        physical_meaning="Classical SRH trap generation-recombination carrier lifetime",
        measurement_grounding="Transient photocurrent & G-R Lorentzian plateau (1 us..10 ms)",
        citations=("Konstantatos2006", "Chu2021_P17", "Park2026"),
    ),
    "e_bind_q7_eV": DirtBoundsSpec(
        name="e_bind_q7_eV",
        bounds=(0.18, 0.55),
        units="eV",
        physical_meaning="Dynamic Q7 surface-ligand coordination binding/unbinding activation barrier",
        measurement_grounding="2D-NOESY/DOSY dynamic NMR ligand desorption & telegraph corner T-shift",
        citations=("DeRoo2016_ChemMater", "Lan2020_P07", "Chu2021_P17"),
    ),
    "alpha_q7_telegraph": DirtBoundsSpec(
        name="alpha_q7_telegraph",
        bounds=(1.0e-6, 5.0e-3),
        units="dimensionless",
        physical_meaning="Dynamic Q7 ligand-telegraph / Hooge normalized 1/f noise coupling weight",
        measurement_grounding="Low-frequency 1/f current PSD S_I(f)/I^2 across CQD arrays",
        citations=("LiuGuyotSionnest2014_JAP", "Lan2020_P07", "Chu2021_P17", "Mandal2026"),
    ),
}

# Direct (lo, hi) mapping across all 11 canonical Path B DirtParameters coordinates
ADMISSIBLE_DIRT_BOUNDS: dict[str, tuple[float, float]] = {
    k: v.bounds for k, v in ADMISSIBLE_DIRT_SPECS.items()
}
A_PHYS_BOUNDS: dict[str, tuple[float, float]] = dict(ADMISSIBLE_DIRT_BOUNDS)


# Per-observable realistic laboratory 1-sigma measurement noise floors
EXPERIMENTAL_SIGMA_MEAS: dict[str, float] = {
    "log10_j_dark_dex": 0.06,  # ~14% relative DC current repeatability on one mesa/wafer
    "weibull_lower_envelope_log10_j_dex": 0.08,  # 5th/10th-pct lower envelope over >=32 5-um mesas
    "arrhenius_slope_eV": 0.008,  # 8 meV local d(ln J)/d(1/kT) uncertainty across cryo T sweep
    "fano_factor": 0.05,  # Shot-noise Fano S_I/(2eI) uncertainty (DLPCA-200 + MFLI/SR780 calibrated)
    "vrs_reciprocity_log_ratio": 0.08,  # Same-pixel FTIR absorption vs EL van Roosbroeck-Shockley residual
    "fluence_log_slope": 0.07,  # Single-spot d(ln I_peak)/d(ln Phi) cooperative slope uncertainty
    "delay_log_slope": 0.08,  # Single-spot superfluorescent/superabsorption delay scaling slope
}


# Pre-registered scalar 1-sigma noise floors for whitened dimensionless/log protocol feature vectors O_E
PROTOCOL_SIGMA_MEAS: dict[str, float] = {
    "naive_single_mesa_dc": 0.15,  # Single unscreened mesa DC log-current + wafer baseline drift
    "B1_weibull_mesa": 0.12,  # Multi-mesa [5^2..200^2 um^2] Weibull lower-envelope + bimodal split
    "B2_conjugate_pixel": 0.10,  # Same-pixel paired (Arrhenius norm, Fano F, VRS reciprocity) 1-sigma
    "B1_B2_combined": 0.10,  # Joint B1 multi-mesa Weibull + B2 same-pixel conjugate-observable 1-sigma
    "B3_fluence": 0.10,  # Single-spot pump-fluence cooperative slope & delay scaling 1-sigma
}


KANE3D_V250_PAPER_VAULT_SUMMARY: dict[str, Any] = {
    "source_json": "benchmarks/v250_wave2_outputs/literature_20_extracted.json",
    "source_archive": "kane3d_v2.5.0_github_release_kit.zip",
    "source_sha256": "8a942e8c1d7c105f8fd73340ae78c44afe65aa3dc631e60301648b5c34e9cee8",
    "paper_count": 20,
    "verified_verbatim_quote_count": 343,
    "all_envelopes_monotonic": True,
    "envelope_classification_counts": {
        "CONSISTENT_WITH_REPORTED_QUALITY": 5,
        "REQUIRES_UNSTATED_HIGH_QUALITY": 1,
        "UNTESTABLE_INSUFFICIENT_SPEC": 7,
        "THEORY_OR_REVIEW_REFERENCE": 4,
        "OUTSIDE_MODEL_DOMAIN": 3,
        "BELOW_PESSIMISTIC_ENVELOPE": 0,
        "EXCEEDS_CLEAN_CEILING": 0,
    },
    "detector_classification_counts": {
        "NOT_A_DETECTOR_CLAIM": 14,
        "MEASURED_NOISE_WITH_METADATA_GAPS": 4,
        "GAIN_AMPLIFIED_EQE_AND_METADATA_CAVEAT": 1,
        "NON_SIMULTANEOUS_CONDITION_SPLICING_RISK": 1,
        "MODELED_OR_SHOT_NOISE_DSTAR_SHORTCUT": 0,
        "DEMONSTRATED_PHYSICAL_BLIP_CONFLICT": 0,
    },
}


VERIFIED_LITERATURE_ANCHORS: dict[str, LiteratureAnchor] = {
    "Shaw2026_arXiv2509.22445": LiteratureAnchor(
        key="Shaw2026_arXiv2509.22445",
        authors="P. Shaw, J. Cohan, J. Eisenstein, K. Toutanova",
        year=2026,
        title="Bridging Kolmogorov Complexity and Deep Learning: Asymptotically Optimal Description Length Objectives for Transformers",
        venue="ICLR 2026 / arXiv:2509.22445v3",
        url="https://arxiv.org/abs/2509.22445",
        arxiv_id="2509.22445v3",
        verified_via="literature-search-arxiv",
    ),
    "MachtaSethna2013": LiteratureAnchor(
        key="MachtaSethna2013",
        authors="B. B. Machta, R. Chachra, M. K. Transtrum, J. P. Sethna",
        year=2013,
        title="Parameter Space Compression Underlies Emergent Theories and Predictive Models",
        venue="Science 342, 604-607 (2013)",
        url="https://doi.org/10.1126/science.1238723",
        doi="10.1126/science.1238723",
        verified_via="literature-search-openalex",
    ),
    "Ghosh2025_arXiv2511.02678": LiteratureAnchor(
        key="Ghosh2025_arXiv2511.02678",
        authors="A. Ghosh, P. Brosseau, D. N. Dirin, M. V. Kovalenko, P. Kambhampati",
        year=2025,
        title="Time-Reversed Superfluorescence in a Polaronic Quantum Material",
        venue="arXiv:2511.02678v1",
        url="https://arxiv.org/abs/2511.02678",
        arxiv_id="2511.02678v1",
        verified_via="literature-search-arxiv",
    ),
    "Gladkij2026_PRB_arXiv2511.03600": LiteratureAnchor(
        key="Gladkij2026_PRB_arXiv2511.03600",
        authors="A. A. Gladkij, N. A. Veretenov, N. N. Rosanov, B. A. Malomed, V. A. Osipov, B. D. Fainberg",
        year=2026,
        title="Stability of the Quantum Coherent Superradiant States in Relation to Exciton-Phonon Interactions and the Fundamental Soliton in Hybrid Perovskites",
        venue="Phys. Rev. B 113, 195439 (2026) / arXiv:2511.03600v2",
        url="https://arxiv.org/abs/2511.03600",
        arxiv_id="2511.03600v2",
        verified_via="literature-search-arxiv",
    ),
    "Gladkij2026_arXiv2609.08513": LiteratureAnchor(
        key="Gladkij2026_arXiv2609.08513",
        authors="A. A. Gladkij, N. N. Rosanov, B. D. Fainberg",
        year=2026,
        title="Breathers in solitonic room-temperature superlattice-induced superfluorescence in quasi-2D perovskites",
        venue="arXiv:2609.08513v1",
        url="https://arxiv.org/abs/2609.08513",
        arxiv_id="2609.08513v1",
        verified_via="literature-search-arxiv",
    ),
    "Tang2026_arXiv2604.24204": LiteratureAnchor(
        key="Tang2026_arXiv2604.24204",
        authors="H. Tang, H. Barkaoui, C. Huang et al.",
        year=2026,
        title="Bound state in the continuum induced room-temperature superfluorescence",
        venue="arXiv:2604.24204v1",
        url="https://arxiv.org/abs/2604.24204",
        arxiv_id="2604.24204v1",
        verified_via="literature-search-arxiv",
    ),
    "Gao2026_arXiv2609.26554": LiteratureAnchor(
        key="Gao2026_arXiv2609.26554",
        authors="C. Gao, D. Sandner, T. R. Estevez, M. Kemerink, F. Deschler",
        year=2026,
        title="Superfluorescence as a cooperative amplifier of hidden anisotropy in a ferroelectric hybrid perovskite",
        venue="arXiv:2609.26554v1",
        url="https://arxiv.org/abs/2609.26554",
        arxiv_id="2609.26554v1",
        verified_via="literature-search-arxiv",
    ),
    "Taher2026_arXiv2612.27389": LiteratureAnchor(
        key="Taher2026_arXiv2612.27389",
        authors="J. I. Taher, M. Asaduzzaman, I. Svedberg, A. F. Kemper",
        year=2026,
        title="Open collective light-matter and phonon interactions on hybrid CV-DV quantum simulator",
        venue="arXiv:2612.27389v1",
        url="https://arxiv.org/abs/2612.27389",
        arxiv_id="2612.27389v1",
        verified_via="literature-search-arxiv",
    ),
    "Hu2019_arXiv1903.00804": LiteratureAnchor(
        key="Hu2019_arXiv1903.00804",
        authors="H.-Y. Hu, S.-H. Li, L. Wang, Y.-Z. You",
        year=2019,
        title="Machine Learning Holographic Mapping by Neural Network Renormalization Group",
        venue="arXiv:1903.00804v3",
        url="https://arxiv.org/abs/1903.00804",
        arxiv_id="1903.00804v3",
        verified_via="literature-search-arxiv",
    ),
    "Raino2018": LiteratureAnchor(
        key="Raino2018",
        authors="G. Raino, M. A. Becker, M. I. Boehme, R. F. Mahrt, M. V. Kovalenko et al.",
        year=2018,
        title="Superfluorescence from lead halide perovskite quantum dot superlattices",
        venue="Nature 563, 671-675 (2018)",
        url="https://doi.org/10.1038/s41586-018-0683-0",
        doi="10.1038/s41586-018-0683-0",
        verified_via="literature-search-openalex",
    ),
    "Lan2020_P07": LiteratureAnchor(
        key="Lan2020_P07",
        authors="X. Lan, M. Chen, M. H. Hudson, P. Guyot-Sionnest et al.",
        year=2020,
        title="Quantum dot solids showing state-resolved band-like transport",
        venue="Nature Materials 19, 323-329 (2020)",
        url="https://doi.org/10.1038/s41563-019-0582-2",
        doi="10.1038/s41563-019-0582-2",
        verified_via="kane3d_v250_vault+openalex",
    ),
    "Ackerman2018": LiteratureAnchor(
        key="Ackerman2018",
        authors="M. M. Ackerman, X. Tang, P. Guyot-Sionnest",
        year=2018,
        title="Fast and Sensitive Colloidal Quantum Dot Mid-Wave Infrared Photodetectors",
        venue="ACS Nano 12, 7264-7271 (2018)",
        url="https://doi.org/10.1021/acsnano.8b03425",
        doi="10.1021/acsnano.8b03425",
        q_hat=0.90,
        verified_via="cqd_kb_search+openalex",
    ),
    "Tang2019": LiteratureAnchor(
        key="Tang2019",
        authors="X. Tang, M. M. Ackerman, M. Chen, P. Guyot-Sionnest",
        year=2019,
        title="Dual-band infrared imaging using stacked colloidal quantum dot photodiodes",
        venue="Nature Photonics 13, 277-282 (2019)",
        url="https://doi.org/10.1038/s41566-019-0362-1",
        doi="10.1038/s41566-019-0362-1",
        q_hat=0.90,
        verified_via="cqd_kb_search+openalex",
    ),
    "LiuGuyotSionnest2014_JAP": LiteratureAnchor(
        key="LiuGuyotSionnest2014_JAP",
        authors="H. Liu, A. Pourret, P. Guyot-Sionnest",
        year=2014,
        title="1/f noise in semiconductor and metal nanocrystal solids",
        venue="J. Appl. Phys. 115, 154309 (2014)",
        url="https://doi.org/10.1063/1.4871682",
        doi="10.1063/1.4871682",
        q_hat=0.90,
        verified_via="cqd_kb_search+openalex",
    ),
    "Melnychuk2018_Auger": LiteratureAnchor(
        key="Melnychuk2018_Auger",
        authors="C. Melnychuk, P. Guyot-Sionnest",
        year=2018,
        title="Slow Auger Relaxation in HgTe Colloidal Quantum Dots",
        venue="J. Phys. Chem. Lett. 9, 2208-2211 (2018)",
        url="https://doi.org/10.1021/acs.jpclett.8b00750",
        doi="10.1021/acs.jpclett.8b00750",
        q_hat=0.90,
        verified_via="cqd_kb_search+openalex",
    ),
    "Hou2019_Auger": LiteratureAnchor(
        key="Hou2019_Auger",
        authors="B. Hou et al.",
        year=2019,
        title="Engineering Auger recombination in colloidal quantum dots via dielectric screening",
        venue="Nature Communications 10, 1750 (2019)",
        url="https://doi.org/10.1038/s41467-019-09737-2",
        doi="10.1038/s41467-019-09737-2",
        q_hat=0.90,
        verified_via="cqd_kb_search+openalex",
    ),
    "DeRoo2016_ChemMater": LiteratureAnchor(
        key="DeRoo2016_ChemMater",
        authors="J. De Roo, I. Van Driessche, J. C. Martins, Z. Hens",
        year=2016,
        title="Binding Dynamics of Phosphonic Acid Ligands to Colloidal Nanocrystals",
        venue="Chem. Mater. 28, 1076-1086 (2016)",
        url="https://doi.org/10.1021/acs.chemmater.5b04437",
        doi="10.1021/acs.chemmater.5b04437",
        verified_via="literature-search-openalex",
    ),
    "Pecunia2025": LiteratureAnchor(
        key="Pecunia2025",
        authors="V. Pecunia et al.",
        year=2025,
        title="Guidelines for accurate evaluation of photodetectors based on emerging semiconductor technologies",
        venue="Nature Photonics (2025)",
        url="https://doi.org/10.1038/s41566-025-01759-1",
        doi="10.1038/s41566-025-01759-1",
        verified_via="kane3d_v250_vault+openalex",
    ),
    "HageDelerue2026_PRB": LiteratureAnchor(
        key="HageDelerue2026_PRB",
        authors="A. Hage, C. Delerue",
        year=2026,
        title="Unusual optoelectronic and topological properties of HgTe nanocrystals",
        venue="Phys. Rev. B 113, 205430 (2026)",
        url="https://doi.org/10.1103/2qkl-ph1n",
        doi="10.1103/2qkl-ph1n",
        verified_via="kane3d_doi_verified_literature_vault",
    ),
}


def get_material_envelope(material: str) -> MaterialPhysicalEnvelope:
    """Return the frozen zero-fit physical parameter envelope for a material."""
    if not isinstance(material, str):
        raise ValueError(f"material must be a string, got {type(material).__name__}")
    lookup = {k.lower(): v for k, v in MATERIAL_ENVELOPES.items()}
    key = material.strip().lower()
    if key not in lookup:
        raise ValueError(
            f"Unsupported CQD material {material!r}; expected one of {tuple(MATERIAL_ENVELOPES.keys())}"
        )
    return lookup[key]


def get_explorer_parameter_bounds(material: str) -> dict[str, tuple[float, float]]:
    """Return Path A ColumnDisorderConfig search box for ``@anomaly-hunter``."""
    env = get_material_envelope(material)
    return {
        "dot_diameter_nm": env.dot_diameter_nm_bounds,
        "neck_ratio": env.neck_ratio_bounds,
        "sigma_e_eV": env.sigma_e_eV_bounds,
        "p_intact": env.p_intact_bounds,
        "polaron_reorg_eV": env.polaron_reorg_eV_bounds,
        "throat_trap_fraction": env.throat_trap_fraction_bounds,
        "throat_trap_energy_eV": env.throat_trap_energy_eV_bounds,
        "unpassivated_surface_fraction": env.unpassivated_surface_fraction_bounds,
        "temperature_K": env.temperature_K_bounds,
        "bias_V": env.bias_V_bounds,
        "magnetic_field_T": env.magnetic_field_T_bounds,
        "fluence_uJ_cm2": env.fluence_uJ_cm2_bounds,
    }


MATERIAL_PARAMETER_ENVELOPES: dict[str, dict[str, tuple[float, float]]] = {
    mat: get_explorer_parameter_bounds(mat) for mat in MATERIAL_ENVELOPES
}


def get_admissible_dirt_bounds(
    material: str | None = None,
) -> dict[str, tuple[float, float]]:
    """Return pre-registered (min, max) A_phys bounds dictionary for ``@minimax-critic``."""
    if material is not None:
        _ = get_material_envelope(material)
    return dict(ADMISSIBLE_DIRT_BOUNDS)


def get_admissible_dirt_bounds_dict(
    keys: tuple[str, ...] | list[str] | None = None,
) -> dict[str, tuple[float, float]]:
    """Return pre-registered (min, max) A_phys bounds dictionary (filtered if keys provided)."""
    if keys is None:
        return dict(ADMISSIBLE_DIRT_BOUNDS)
    out: dict[str, tuple[float, float]] = {}
    for k in keys:
        if k not in ADMISSIBLE_DIRT_BOUNDS:
            raise KeyError(
                f"Unknown dirt parameter {k!r}; pre-registered keys: {tuple(ADMISSIBLE_DIRT_BOUNDS)}"
            )
        out[k] = ADMISSIBLE_DIRT_BOUNDS[k]
    return out


get_dirt_bounds = get_admissible_dirt_bounds
get_a_phys_bounds = get_admissible_dirt_bounds


def get_protocol_sigma_meas(protocol_id: str) -> float:
    """Return the pre-registered experimental 1-sigma measurement noise floor for a protocol."""
    if protocol_id not in PROTOCOL_SIGMA_MEAS:
        raise KeyError(
            f"Unknown protocol_id {protocol_id!r}; supported protocols: {tuple(PROTOCOL_SIGMA_MEAS)}"
        )
    return PROTOCOL_SIGMA_MEAS[protocol_id]


def _bose_einstein_x2_tail_integral(x_c: float) -> float:
    """Evaluate integral_{x_c}^{inf} x^2 / (exp(x) - 1) dx in double precision."""
    if x_c <= 0.0 or not math.isfinite(x_c):
        raise ValueError(f"Dimensionless cutoff x_c must be finite and > 0, got {x_c!r}")
    if x_c >= BLIP_MAX_FLOAT64_XC:
        return 0.0
    if x_c >= 0.05:
        total = 0.0
        max_terms = max(64, int(math.ceil(45.0 / x_c)) + 16)
        for m in range(1, max_terms + 1):
            mx = m * x_c
            if mx > 705.0:
                break
            inv_m = 1.0 / float(m)
            term = math.exp(-mx) * (
                (x_c * x_c) * inv_m + 2.0 * x_c * (inv_m * inv_m) + 2.0 * (inv_m**3)
            )
            total += term
            if term <= 1.0e-16 * max(total, 1.0e-300):
                break
        return float(total)

    two_zeta3 = 2.4041138063191885
    nodes, weights = np.polynomial.legendre.leggauss(32)
    half = 0.5 * x_c
    pts = half * (nodes + 1.0)
    vals = (pts * pts) / np.expm1(pts)
    sub = float(half * np.sum(weights * vals))
    return max(0.0, two_zeta3 - sub)


def compute_blackbody_photon_flux_cm2_s(
    cutoff_um: float,
    T_bg_K: float = 300.0,
    fov_deg: float = 180.0,
) -> float:
    """Compute exact CODATA-2018 Planck blackbody photon irradiance [photons / (cm^2 s)]."""
    if cutoff_um <= 0.0 or not math.isfinite(cutoff_um):
        raise ValueError(f"cutoff_um must be finite and > 0, got {cutoff_um!r}")
    if T_bg_K <= 0.0 or not math.isfinite(T_bg_K):
        raise ValueError(f"T_bg_K must be finite and > 0, got {T_bg_K!r}")
    if fov_deg <= 0.0 or fov_deg > 180.0 or not math.isfinite(fov_deg):
        raise ValueError(f"fov_deg must lie in (0, 180], got {fov_deg!r}")

    lam_m = float(cutoff_um) * 1.0e-6
    x_c = (H_PLANCK_SI * C_LIGHT_M_S) / (lam_m * KB_SI * float(T_bg_K))
    if x_c >= BLIP_MAX_FLOAT64_XC:
        return 0.0
    sin_half_sq = math.sin(math.radians(0.5 * float(fov_deg))) ** 2
    tail_int = _bose_einstein_x2_tail_integral(x_c)
    prefactor_m2_s = (
        2.0
        * math.pi
        * ((KB_SI * float(T_bg_K)) ** 3)
        / ((H_PLANCK_SI**3) * (C_LIGHT_M_S**2))
    )
    return float(1.0e-4 * prefactor_m2_s * sin_half_sq * tail_int)


def compute_blip_detectivity_jones(
    cutoff_um: float,
    T_bg_K: float = 300.0,
    fov_deg: float = 180.0,
    quantum_efficiency: float = 1.0,
    mode: str = "photovoltaic",
    *,
    signal_wavelength_um: float | None = None,
) -> float | None:
    """Compute exact step-response background-limited detectivity D*_BLIP in Jones."""
    if quantum_efficiency <= 0.0 or quantum_efficiency > 1.0 or not math.isfinite(quantum_efficiency):
        raise ValueError(f"Primary quantum_efficiency must lie in (0, 1], got {quantum_efficiency!r}")
    norm_mode = mode.strip().lower()
    if norm_mode not in ("photovoltaic", "photoconductive"):
        raise ValueError(f"mode must be 'photovoltaic' or 'photoconductive', got {mode!r}")
    lam_sig_um = float(cutoff_um) if signal_wavelength_um is None else float(signal_wavelength_um)
    if lam_sig_um <= 0.0 or lam_sig_um > float(cutoff_um) * (1.0 + 1.0e-12):
        raise ValueError(
            f"signal_wavelength_um ({lam_sig_um}) must lie in (0, cutoff_um={cutoff_um}]"
        )
    phi_bg = compute_blackbody_photon_flux_cm2_s(cutoff_um, T_bg_K=T_bg_K, fov_deg=fov_deg)
    if phi_bg <= 0.0:
        return None
    b_factor = 2.0 if norm_mode == "photovoltaic" else 4.0
    lam_sig_m = min(lam_sig_um, float(cutoff_um)) * 1.0e-6
    return float(
        (lam_sig_m / (H_PLANCK_SI * C_LIGHT_M_S))
        * math.sqrt(float(quantum_efficiency) / (b_factor * phi_bg))
    )
