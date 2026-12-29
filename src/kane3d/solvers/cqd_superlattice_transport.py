"""Unified Mesoscopic Electrical & IR Optoelectronic Engine for Disordered CQD Superlattices.

Supports epitaxially necked and ligand-bridged colloidal quantum dot (CQD) superlattices
across the three target infrared semiconductor families:
- ``"HgTe"``: Inverted-gap zincblende MWIR/LWIR CQDs (Novik et al. PRB 2005; Allan & Delerue PRB 2012)
- ``"PbSe"``: Multi-valley rocksalt SWIR/MWIR CQDs (Poddubny et al. PRB 2012; Kang & Wise JOSAB 1997)
- ``"PbS"``: Multi-valley rocksalt SWIR CQDs (Poddubny et al. PRB 2012; Moreels et al. ACS Nano 2009)

and three lattice topologies:
- ``"square_2d"`` (4-coordinated 2D monolayer/slab)
- ``"honeycomb_2d"`` (3-coordinated artificial-graphene 2D monolayer/slab)
- ``"simple_cubic_3d"`` (6-coordinated 3D superlattice)

Core physical invariants enforced:
1. Full ``np.complex128`` position-gauge Peierls supercell tight-binding Hamiltonian
   ``H(k)`` and diamagnetic curvature ``M_x(k) = d^2 H / dk_x^2`` with strict Hermiticity
   guards (``||H - H^H||_inf < 1e-12``, ``||M_x - M_x^H||_inf < 1e-12``).
2. Exact grand-canonical charge-neutrality Fermi-level bisection across dot + mid-gap
   surface/neck trap states.
3. Twist-boundary-condition (TBC) Kubo-Greenwood DC conductivity in the exact Boltzmann
   limit (``eta_DC = 2 * Gamma = hbar / tau``) coupled with an exact 3D periodic sparse
   Kirchhoff Miller-Abrahams percolation resistor-network solver respecting detailed balance
   and Joule-flux conservation.
4. Bruggeman effective-medium dielectric constant ``eps_eff``, local-field screening
   ``|F_LF|^2``, velocity-operator Kubo-Greenwood AC optical conductivity ``Re sigma(hw)``,
   IR absorption coefficient ``alpha(lambda)`` [cm^-1], ensemble Urbach tail ``E_U`` [meV],
   50%-edge cutoff wavelength ``lambda_c`` [um], and an exact Peierls lattice optical
   f-sum rule verifier (``rel_err < 1e-4``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse as sp
from scipy.sparse import csgraph
from scipy.sparse import linalg as spla
from scipy.special import logsumexp
import yaml

from kane3d import __version__ as KANE3D_VERSION
from kane3d.materials.database import HBAR2_OVER_2M0

# Exact CODATA 2018 / SI physical constants
E_CHARGE_C = 1.602176634e-19
H_PLANCK_SI = 6.62607015e-34
KB_SI = 1.380649e-23
HBAR_SI = H_PLANCK_SI / (2.0 * math.pi)
HBAR_J_S = HBAR_SI
HBAR_EV_S = HBAR_SI / E_CHARGE_C
HBAR_EV_FS = HBAR_EV_S * 1.0e15
KB_EV_K = KB_SI / E_CHARGE_C
EPS0_F_M = 8.8541878128e-12
C_LIGHT_M_S = 299792458.0
HC_EV_UM = (H_PLANCK_SI * C_LIGHT_M_S / E_CHARGE_C) * 1.0e6
COULOMB_E2_OVER_4PI_EPS0_EV_NM = (E_CHARGE_C / (4.0 * math.pi * EPS0_F_M)) * 1.0e9
# Prefactor (pi * e^2 / hbar) * 1e9 converting [(eV*nm)^2 / eV] * [eV^-1 kernel] / nm^3 -> S/m
SIGMA_PREFACTOR_S_M = (math.pi * (E_CHARGE_C ** 2) / HBAR_SI) * 1.0e9
# Prefactor 1e-2 / (eps0 * c) converting Re(sigma)[S/m] / n_eff -> alpha [cm^-1]
ALPHA_PREFACTOR_CM1_PER_S_M = 1.0e-2 / (EPS0_F_M * C_LIGHT_M_S)
DEG_TOL_EV = 1.0e-11

SUPPORTED_CQD_MATERIALS: Tuple[str, ...] = ("HgTe", "PbSe", "PbS")
SUPPORTED_CQD_TOPOLOGIES: Tuple[str, ...] = (
    "square_2d",
    "honeycomb_2d",
    "simple_cubic_3d",
)
SUPPORTED_TRAP_SPECIES: Tuple[str, ...] = ("acceptor", "donor")
SUPPORTED_TRAP_HOST_COUPLINGS: Tuple[str, ...] = ("conduction", "valence", "symmetric")
TRANSPORT_REGIMES: Tuple[str, ...] = (
    "coherent_miniband",
    "weak_localization_crossover",
    "percolative_hopping",
    "trap_pinned_insulator",
)


@dataclass(frozen=True)
class CQDMaterialBaseline:
    """Published bulk & atomistic reference parameters for CQD superlattices."""

    name: str
    crystal_structure: str
    a0_nm: float
    eg_0K_eV: float
    eg_300K_eV: float
    ep_kane_eV: float
    m_e_eff: float
    m_h_eff: float
    eps_inf: float
    eps_static: float
    hbar_omega_lo_eV: float
    valley_degeneracy: int
    spin_degeneracy: int
    electron_affinity_bulk_eV: float
    tunnel_barrier_mass_eff: float
    deformation_urbach_scale_eV: float
    source: str
    doi: str

    @property
    def total_degeneracy(self) -> int:
        return int(self.valley_degeneracy * self.spin_degeneracy)

    def bulk_gap_eV(self, temperature_K: float) -> float:
        """Published temperature-dependent bulk fundamental gap [eV]."""
        t_k = float(temperature_K)
        if self.name == "HgTe":
            # Hansen-Schmit-Casselman / Novik bulk HgTe Gamma6 - Gamma8 gap (< 0 semimetal)
            return -0.303 + 4.95e-4 * (t_k * t_k) / (t_k + 11.0)
        if self.name == "PbSe":
            # Kang & Wise (1997) / Poddubny (2012) L-point direct gap
            return 0.165 + 3.77e-4 * t_k
        if self.name == "PbS":
            # Poddubny (2012) / Moreels (2009) L-point direct gap
            return 0.294 + 3.87e-4 * t_k
        raise ValueError(f"Unsupported CQD material {self.name!r}")


_MATERIAL_BASELINES: Dict[str, CQDMaterialBaseline] = {
    "HgTe": CQDMaterialBaseline(
        name="HgTe",
        crystal_structure="zincblende",
        a0_nm=0.64615,
        eg_0K_eV=-0.303,
        eg_300K_eV=-0.159,
        ep_kane_eV=18.8,
        m_e_eff=0.030,
        m_h_eff=0.450,
        eps_inf=15.2,
        eps_static=21.0,
        hbar_omega_lo_eV=0.0172,
        valley_degeneracy=1,
        spin_degeneracy=2,
        electron_affinity_bulk_eV=4.55,
        tunnel_barrier_mass_eff=0.22,
        deformation_urbach_scale_eV=0.011,
        source="Novik et al. PRB 72, 035321 (2005); Allan & Delerue PRB 86, 165437 (2012)",
        doi="10.1103/PhysRevB.86.165437",
    ),
    "PbSe": CQDMaterialBaseline(
        name="PbSe",
        crystal_structure="rocksalt",
        a0_nm=0.61000,
        eg_0K_eV=0.165,
        eg_300K_eV=0.278,
        ep_kane_eV=5.8,
        m_e_eff=0.0473,
        m_h_eff=0.0456,
        eps_inf=22.9,
        eps_static=210.0,
        hbar_omega_lo_eV=0.0165,
        valley_degeneracy=4,
        spin_degeneracy=2,
        electron_affinity_bulk_eV=4.25,
        tunnel_barrier_mass_eff=0.25,
        deformation_urbach_scale_eV=0.012,
        source="Poddubny et al. PRB 86, 035324 (2012); Kang & Wise J. Opt. Soc. Am. B 14, 1632 (1997)",
        doi="10.1103/PhysRevB.86.035324",
    ),
    "PbS": CQDMaterialBaseline(
        name="PbS",
        crystal_structure="rocksalt",
        a0_nm=0.59000,
        eg_0K_eV=0.294,
        eg_300K_eV=0.410,
        ep_kane_eV=4.9,
        m_e_eff=0.0850,
        m_h_eff=0.0850,
        eps_inf=17.2,
        eps_static=169.0,
        hbar_omega_lo_eV=0.0260,
        valley_degeneracy=4,
        spin_degeneracy=2,
        electron_affinity_bulk_eV=4.15,
        tunnel_barrier_mass_eff=0.28,
        deformation_urbach_scale_eV=0.013,
        source="Poddubny et al. PRB 86, 035324 (2012); Moreels et al. ACS Nano 3, 3023 (2009)",
        doi="10.1021/nn900863a",
    ),
}

_CANONICAL_MATERIAL_MAP: Dict[str, str] = {
    "hgte": "HgTe",
    "pbse": "PbSe",
    "pbs": "PbS",
}


def canonicalize_cqd_material(material: str) -> str:
    if not isinstance(material, str):
        raise ValueError(f"material must be a string, got {type(material).__name__}")
    key = material.strip().lower()
    if key not in _CANONICAL_MATERIAL_MAP:
        raise ValueError(
            f"Unsupported CQD material {material!r}; supported materials are {SUPPORTED_CQD_MATERIALS}."
        )
    return _CANONICAL_MATERIAL_MAP[key]


def get_cqd_material_baseline(material: str) -> CQDMaterialBaseline:
    """Return the frozen published material baseline for HgTe, PbSe, or PbS."""
    return _MATERIAL_BASELINES[canonicalize_cqd_material(material)]


def _require_finite(name: str, val: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _require_int_ge(name: str, val: Any, minimum: int) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {val!r}")
    ival = int(val)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}")
    return ival


@dataclass(frozen=True)
class SuperlatticeQualitySpec:
    """Frozen, validated specification of a disordered CQD superlattice."""

    material: str = "HgTe"
    lattice_topology: str = "simple_cubic_3d"
    core_diameter_nm: float = 6.0
    size_polydispersity_frac: float = 0.05
    neck_diameter_nm: float = 1.8
    ligand_length_nm: float = 0.6
    ligand_barrier_eV: float = 1.5
    broken_neck_fraction: float = 0.05
    neck_width_disorder_frac: float = 0.10
    trap_density_cm3: float = 1.0e16
    trap_depth_from_cbm_frac: float = 0.35
    trap_species: str = "acceptor"
    trap_host_coupling: Optional[str] = None
    trap_charge_reference: Optional[float] = None
    doping_cm3: float = 1.0e17
    strict_neutrality: bool = False
    kappa_matrix: float = 2.5
    temperature_K: float = 300.0
    scattering_time_fs: Optional[float] = None
    supercell_shape: Tuple[int, int, int] = (3, 3, 3)
    n_disorder_realizations: int = 4
    n_k_twist: int = 2
    seed: int = 42
    override_t_c_eV: Optional[float] = None
    override_t_v_eV: Optional[float] = None
    override_gap_eV: Optional[float] = None

    def __post_init__(self) -> None:
        canon_mat = canonicalize_cqd_material(self.material)
        object.__setattr__(self, "material", canon_mat)

        if not isinstance(self.lattice_topology, str):
            raise ValueError("lattice_topology must be a string")
        topo = self.lattice_topology.strip().lower()
        if topo not in SUPPORTED_CQD_TOPOLOGIES:
            raise ValueError(
                f"Unsupported lattice_topology {self.lattice_topology!r}; "
                f"expected one of {SUPPORTED_CQD_TOPOLOGIES}."
            )
        object.__setattr__(self, "lattice_topology", topo)

        d_core = _require_finite("core_diameter_nm", self.core_diameter_nm)
        if d_core < 1.2 or d_core > 60.0:
            raise ValueError(f"core_diameter_nm must be in [1.2, 60.0] nm, got {d_core}")
        object.__setattr__(self, "core_diameter_nm", d_core)

        poly = _require_finite("size_polydispersity_frac", self.size_polydispersity_frac)
        if poly < 0.0 or poly >= 0.50:
            raise ValueError(f"size_polydispersity_frac must be in [0.0, 0.50), got {poly}")
        object.__setattr__(self, "size_polydispersity_frac", poly)

        d_neck = _require_finite("neck_diameter_nm", self.neck_diameter_nm)
        if d_neck < 0.0 or d_neck >= 0.98 * d_core:
            raise ValueError(
                f"neck_diameter_nm must satisfy 0 <= neck_diameter_nm < 0.98 * core_diameter_nm, "
                f"got neck={d_neck}, core={d_core}"
            )
        object.__setattr__(self, "neck_diameter_nm", d_neck)

        lig_len = _require_finite("ligand_length_nm", self.ligand_length_nm)
        if lig_len < 0.0:
            raise ValueError(f"ligand_length_nm must be >= 0, got {lig_len}")
        if d_neck == 0.0 and lig_len == 0.0:
            # Touching point contact with zero neck and zero ligand gap is geometrically valid,
            # pitch = core_diameter_nm.
            pass
        object.__setattr__(self, "ligand_length_nm", lig_len)

        lig_bar = _require_finite("ligand_barrier_eV", self.ligand_barrier_eV)
        if lig_bar < 0.0:
            raise ValueError(f"ligand_barrier_eV must be >= 0, got {lig_bar}")
        object.__setattr__(self, "ligand_barrier_eV", lig_bar)

        p_break = _require_finite("broken_neck_fraction", self.broken_neck_fraction)
        if not (0.0 <= p_break <= 1.0):
            raise ValueError(f"broken_neck_fraction must be in [0.0, 1.0], got {p_break}")
        object.__setattr__(self, "broken_neck_fraction", p_break)

        neck_dis = _require_finite("neck_width_disorder_frac", self.neck_width_disorder_frac)
        if neck_dis < 0.0 or neck_dis > 1.0:
            raise ValueError(f"neck_width_disorder_frac must be in [0.0, 1.0], got {neck_dis}")
        object.__setattr__(self, "neck_width_disorder_frac", neck_dis)

        n_trap = _require_finite("trap_density_cm3", self.trap_density_cm3)
        if n_trap < 0.0:
            raise ValueError(f"trap_density_cm3 must be >= 0, got {n_trap}")
        object.__setattr__(self, "trap_density_cm3", n_trap)

        trap_depth = _require_finite("trap_depth_from_cbm_frac", self.trap_depth_from_cbm_frac)
        if not (0.02 <= trap_depth <= 0.98):
            raise ValueError(f"trap_depth_from_cbm_frac must be in [0.02, 0.98], got {trap_depth}")
        object.__setattr__(self, "trap_depth_from_cbm_frac", trap_depth)

        if not isinstance(self.trap_species, str):
            raise ValueError("trap_species must be a string ('acceptor' or 'donor')")
        tr_sp = self.trap_species.strip().lower()
        if tr_sp not in SUPPORTED_TRAP_SPECIES:
            raise ValueError(
                f"Unsupported trap_species {self.trap_species!r}; expected one of {SUPPORTED_TRAP_SPECIES}"
            )
        object.__setattr__(self, "trap_species", tr_sp)

        if self.trap_host_coupling is not None:
            if not isinstance(self.trap_host_coupling, str):
                raise ValueError("trap_host_coupling must be a string when provided")
            tr_hc = self.trap_host_coupling.strip().lower()
            if tr_hc not in SUPPORTED_TRAP_HOST_COUPLINGS:
                raise ValueError(
                    f"Unsupported trap_host_coupling {self.trap_host_coupling!r}; "
                    f"expected one of {SUPPORTED_TRAP_HOST_COUPLINGS}"
                )
            object.__setattr__(self, "trap_host_coupling", tr_hc)

        if self.trap_charge_reference is not None:
            tr_ref = _require_finite("trap_charge_reference", self.trap_charge_reference)
            if not (0.0 <= tr_ref <= 1.0):
                raise ValueError(f"trap_charge_reference must be in [0.0, 1.0], got {tr_ref}")
            object.__setattr__(self, "trap_charge_reference", tr_ref)

        dop = _require_finite("doping_cm3", self.doping_cm3)
        object.__setattr__(self, "doping_cm3", dop)

        if not isinstance(self.strict_neutrality, bool):
            raise ValueError("strict_neutrality must be a boolean")

        kap = _require_finite("kappa_matrix", self.kappa_matrix)
        if kap <= 0.0:
            raise ValueError(f"kappa_matrix must be > 0, got {kap}")
        object.__setattr__(self, "kappa_matrix", kap)

        temp = _require_finite("temperature_K", self.temperature_K)
        if temp <= 0.0 or temp > 1500.0:
            raise ValueError(f"temperature_K must be in (0, 1500], got {temp}")
        object.__setattr__(self, "temperature_K", temp)

        if self.scattering_time_fs is not None:
            tau = _require_finite("scattering_time_fs", self.scattering_time_fs)
            if tau <= 0.0:
                raise ValueError(f"scattering_time_fs must be > 0 when provided, got {tau}")
            object.__setattr__(self, "scattering_time_fs", tau)

        if not isinstance(self.supercell_shape, (tuple, list)) or len(self.supercell_shape) != 3:
            raise ValueError(
                f"supercell_shape must be a 3-tuple of positive integers, got {self.supercell_shape!r}"
            )
        nx = _require_int_ge("supercell_shape[0]", self.supercell_shape[0], 1)
        ny = _require_int_ge("supercell_shape[1]", self.supercell_shape[1], 1)
        nz = _require_int_ge("supercell_shape[2]", self.supercell_shape[2], 1)
        if topo in ("square_2d", "honeycomb_2d") and nz != 1:
            # Normalize or allow stacked 2D layers with open z; keep user's nz >= 1
            pass
        object.__setattr__(self, "supercell_shape", (nx, ny, nz))

        n_dis = _require_int_ge("n_disorder_realizations", self.n_disorder_realizations, 1)
        object.__setattr__(self, "n_disorder_realizations", n_dis)

        n_kt = _require_int_ge("n_k_twist", self.n_k_twist, 1)
        object.__setattr__(self, "n_k_twist", n_kt)

        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
        object.__setattr__(self, "seed", int(self.seed))

        if self.override_t_c_eV is not None:
            tc_ov = _require_finite("override_t_c_eV", self.override_t_c_eV)
            if tc_ov < 0.0:
                raise ValueError(f"override_t_c_eV must be >= 0, got {tc_ov}")
            object.__setattr__(self, "override_t_c_eV", tc_ov)

        if self.override_t_v_eV is not None:
            tv_ov = _require_finite("override_t_v_eV", self.override_t_v_eV)
            if tv_ov < 0.0:
                raise ValueError(f"override_t_v_eV must be >= 0, got {tv_ov}")
            object.__setattr__(self, "override_t_v_eV", tv_ov)

        if self.override_gap_eV is not None:
            eg_ov = _require_finite("override_gap_eV", self.override_gap_eV)
            if eg_ov <= 0.0:
                raise ValueError(f"override_gap_eV must be > 0, got {eg_ov}")
            object.__setattr__(self, "override_gap_eV", eg_ov)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["supercell_shape"] = list(self.supercell_shape)
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "SuperlatticeQualitySpec":
        if not isinstance(raw, dict):
            raise ValueError("SuperlatticeQualitySpec.from_dict expects a dictionary")
        known_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(raw.keys()) - known_fields)
        if unknown:
            raise ValueError(f"Unknown SuperlatticeQualitySpec fields: {unknown}")
        kwargs = dict(raw)
        if "supercell_shape" in kwargs and isinstance(kwargs["supercell_shape"], list):
            kwargs["supercell_shape"] = tuple(kwargs["supercell_shape"])
        return cls(**kwargs)

    @classmethod
    def from_file(cls, path: str | Path) -> "SuperlatticeQualitySpec":
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError(f"Spec file {p} did not parse to a mapping")
        return cls.from_dict(data)


def solve_bruggeman_dielectric(
    f_dot: float,
    eps_dot: float | complex,
    eps_matrix: float | complex,
) -> float | complex:
    """Solve the exact 3D spherical Bruggeman symmetric effective-medium equation.

    Solves:
        f * (eps_dot - x) / (eps_dot + 2 * x)
        + (1 - f) * (eps_matrix - x) / (eps_matrix + 2 * x) = 0,
    which clears denominators to:
        2 * x^2 - B * x - eps_dot * eps_matrix = 0,
        B = (3 * f - 1) * eps_dot + (2 - 3 * f) * eps_matrix.

    Uses a cancellation-free Vieta root formula for positive real dielectrics and
    exact passive continuation (eps_i -> eps_i + i * 0^+, Im(x) >= 0) for passive
    complex permittivities.
    """
    f = _require_finite("f_dot", f_dot)
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"Packing fraction f_dot must be in [0.0, 1.0], got {f}")

    is_complex = isinstance(eps_dot, complex) or isinstance(eps_matrix, complex)
    if not is_complex:
        ed = _require_finite("eps_dot", float(eps_dot))
        em = _require_finite("eps_matrix", float(eps_matrix))
        if ed <= 0.0 or em <= 0.0:
            raise ValueError(f"Real permittivities must be > 0, got eps_dot={ed}, eps_matrix={em}")
        if f == 0.0:
            return em
        if f == 1.0:
            return ed
        fm = 1.0 - f
        b_coef = (3.0 * f - 1.0) * ed + (3.0 * fm - 1.0) * em
        prod = ed * em
        root_disc = math.sqrt(b_coef * b_coef + 8.0 * prod)
        if b_coef >= 0.0:
            return 0.25 * (b_coef + root_disc)
        # Cancellation-free positive root via Vieta's product x_+ * x_- = -prod / 2
        return (2.0 * prod) / (-b_coef + root_disc)

    ed_c = complex(eps_dot)
    em_c = complex(eps_matrix)
    if not (
        math.isfinite(ed_c.real)
        and math.isfinite(ed_c.imag)
        and math.isfinite(em_c.real)
        and math.isfinite(em_c.imag)
    ):
        raise ValueError("Complex permittivities must have finite real and imaginary parts")
    if ed_c.imag < -1.0e-15 or em_c.imag < -1.0e-15:
        raise ValueError(
            f"Passive Bruggeman continuation requires Im(eps) >= 0, got eps_dot={ed_c}, eps_matrix={em_c}"
        )
    if abs(ed_c) == 0.0 and abs(em_c) == 0.0:
        raise ValueError("Permittivities cannot both vanish")
    if f == 0.0:
        return em_c
    if f == 1.0:
        return ed_c

    fm = 1.0 - f
    b_c = (3.0 * f - 1.0) * ed_c + (3.0 * fm - 1.0) * em_c
    prod_c = ed_c * em_c
    root_disc = complex(np.sqrt(b_c * b_c + 8.0 * prod_c))
    # Cancellation-free complex quadratic roots of 2*x^2 - B*x - ed*em = 0
    align = (b_c.conjugate() * root_disc).real
    q = b_c + root_disc if align >= 0.0 else b_c - root_disc
    if abs(q) > 0.0:
        r1 = 0.25 * q
        r2 = -2.0 * prod_c / q
    else:
        r1 = 0.25 * (b_c + root_disc)
        r2 = 0.25 * (b_c - root_disc)

    scale = max(abs(r1), abs(r2), 1.0)
    if abs(r1.imag - r2.imag) > 1.0e-13 * scale:
        chosen = r1 if r1.imag > r2.imag else r2
    else:
        # Both roots lie on (or within roundoff of) the real axis: evaluate exact
        # passive continuation sign d(Im x)/d(eta) > 0 under eps_i -> eps_i + i*eta (eta -> 0^+).
        def _passive_slope(x_cand: complex) -> float:
            xr = x_cand.real
            d1 = ed_c.real + 2.0 * xr
            d2 = em_c.real + 2.0 * xr
            if abs(d1) < 1.0e-14 * scale or abs(d2) < 1.0e-14 * scale:
                return -1.0
            denom_sum = f * ed_c.real / (d1 * d1) + fm * em_c.real / (d2 * d2)
            if abs(denom_sum) == 0.0:
                return 0.0
            return xr / denom_sum

        s1 = _passive_slope(r1)
        s2 = _passive_slope(r2)
        chosen = r1 if s1 >= s2 else r2

    if chosen.imag < 0.0 and abs(chosen.imag) <= 1.0e-14 * max(abs(chosen), 1.0):
        chosen = complex(chosen.real, 0.0)
    return complex(chosen)


def compute_spherical_local_field_factor_sq(
    eps_dot: float | complex,
    eps_eff: float | complex,
) -> float:
    """Return |F_LF|^2 = |3 * eps_eff / (eps_dot + 2 * eps_eff)|^2 for spherical CQDs."""
    ed = complex(eps_dot)
    ee = complex(eps_eff)
    denom = ed + 2.0 * ee
    if abs(denom) < 1e-15:
        raise ValueError("Singular local-field denominator eps_dot + 2 * eps_eff == 0")
    f_lf = 3.0 * ee / denom
    return float(abs(f_lf) ** 2)


def compute_cqd_scattering_time_fs(
    material: str,
    core_diameter_nm: float,
    temperature_K: float,
) -> float:
    """Surface + Fröhlich polar LO-phonon momentum relaxation time [fs].

    Yields tau_300K ~ 8-10 fs for 5-8 nm HgTe/PbSe/PbS CQDs and lengthens smoothly
    at cryogenic temperatures as LO phonons freeze out.
    """
    mat = get_cqd_material_baseline(material)
    d_nm = _require_finite("core_diameter_nm", core_diameter_nm)
    t_k = _require_finite("temperature_K", temperature_K)
    if d_nm <= 0.0 or t_k <= 0.0:
        raise ValueError("core_diameter_nm and temperature_K must be positive")

    # Polar Fröhlich coupling constant alpha_F
    pek = (1.0 / mat.eps_inf) - (1.0 / mat.eps_static)
    # e^2/(4*pi*eps0) = 1.4399645 eV*nm, hbar^2/(2*m0) = 0.0380998 eV*nm^2
    alpha_f = (
        0.5
        * COULOMB_E2_OVER_4PI_EPS0_EV_NM
        * math.sqrt(mat.m_e_eff / (HBAR2_OVER_2M0 * mat.hbar_omega_lo_eV))
        * max(0.0, pek)
    )
    x_lo = mat.hbar_omega_lo_eV / (KB_EV_K * t_k)
    n_bose = 1.0 / math.expm1(min(x_lo, 80.0)) if x_lo < 80.0 else 0.0

    # LO-phonon absorption + thermal stimulated scattering rate [fs^-1]
    omega_lo_fs_inv = mat.hbar_omega_lo_eV / HBAR_EV_FS
    rate_lo_fs_inv = 1.35 * alpha_f * omega_lo_fs_inv * (n_bose + 0.12)

    # Acoustic phonon deformation rate ~ k_B T
    rate_ac_fs_inv = 0.012 * (t_k / 300.0)

    # Surface/ligand boundary scattering rate ~ 1 / D
    rate_surf_fs_inv = 0.42 / max(d_nm, 1.2)

    total_rate = max(rate_lo_fs_inv + rate_ac_fs_inv + rate_surf_fs_inv, 1.0e-4)
    return float(1.0 / total_rate)


def _single_dot_energies_detailed(
    mat: CQDMaterialBaseline,
    diameter_nm: float,
    temperature_K: float,
) -> Dict[str, Any]:
    """Compute separated single-dot quasiparticle levels and exciton-shifted optical gap."""
    d_nm = float(diameter_nm)
    r_eff_nm = 0.5 * d_nm + 0.5 * mat.a0_nm
    k_conf = math.pi / r_eff_nm
    eg_bulk = mat.bulk_gap_eV(temperature_K)

    if mat.name == "HgTe":
        # Inverted-gap Dirac-Kane Gamma8 electron + heavy-hole confinement (Allan & Delerue 2012)
        hbar_vf = math.sqrt((2.0 / 3.0) * HBAR2_OVER_2M0 * mat.ep_kane_eV)
        half_eg = 0.5 * abs(eg_bulk)
        de_c = math.sqrt(half_eg * half_eg + (hbar_vf * k_conf) ** 2) - half_eg
        de_v = (HBAR2_OVER_2M0 / mat.m_h_eff) * (k_conf * k_conf)
    else:
        # Kang-Wise L-valley hyperbolic two-band non-parabolic dispersion (PbSe, PbS)
        inv_mu = (1.0 / mat.m_e_eff) + (1.0 / mat.m_h_eff)
        e_parab = HBAR2_OVER_2M0 * inv_mu * (k_conf * k_conf)
        e_sp = math.sqrt(eg_bulk * eg_bulk + 2.0 * eg_bulk * e_parab)
        delta_conf = max(0.0, e_sp - eg_bulk)
        w_c = mat.m_h_eff / (mat.m_e_eff + mat.m_h_eff)
        w_v = mat.m_e_eff / (mat.m_e_eff + mat.m_h_eff)
        de_c = 0.5 * eg_bulk + w_c * delta_conf
        de_v = 0.5 * eg_bulk + w_v * delta_conf

    qp_gap_raw = float(de_c + de_v)
    qp_floor_eV = 0.035
    qp_gap_floored = qp_gap_raw < qp_floor_eV
    qp_gap = max(qp_floor_eV, qp_gap_raw)

    # High-frequency screened intra-dot electron-hole Coulomb attraction (optical excitations only;
    # NEVER folded into single-particle carrier transport levels).
    r_core = 0.5 * d_nm
    e_exc = float(0.85 * 1.786 * COULOMB_E2_OVER_4PI_EPS0_EV_NM / (mat.eps_inf * r_core))
    opt_gap_raw = qp_gap_raw - e_exc
    opt_floor_eV = 0.020
    opt_gap_floored = opt_gap_raw < opt_floor_eV
    opt_gap = max(opt_floor_eV, opt_gap_raw)

    ref_mid = -mat.electron_affinity_bulk_eV - 0.5 * max(0.0, eg_bulk)
    frac_c = de_c / max(de_c + de_v, 1.0e-12)
    e_c_qp = ref_mid + frac_c * qp_gap
    e_v_qp = e_c_qp - qp_gap
    return {
        "e_v_qp_eV": float(e_v_qp),
        "e_c_qp_eV": float(e_c_qp),
        "qp_gap_eV": float(qp_gap),
        "raw_qp_gap_eV": float(qp_gap_raw),
        "qp_gap_floored": bool(qp_gap_floored),
        "opt_gap_eV": float(opt_gap),
        "raw_opt_gap_eV": float(opt_gap_raw),
        "opt_gap_floored": bool(opt_gap_floored),
        "e_exc_eV": float(e_exc),
    }


def _single_dot_energies_at_diameter(
    mat: CQDMaterialBaseline,
    diameter_nm: float,
    temperature_K: float,
) -> Tuple[float, float, float]:
    """Return single-particle quasiparticle (E_v_dot_eV, E_c_dot_eV, E_qp_gap_dot_eV)."""
    info = _single_dot_energies_detailed(mat, diameter_nm, temperature_K)
    return info["e_v_qp_eV"], info["e_c_qp_eV"], info["qp_gap_eV"]


def compute_single_dot_band_edges(spec: SuperlatticeQualitySpec) -> Dict[str, float]:
    """Compute single-dot quasiparticle confinement levels, optical gap, and dE/dD."""
    mat = get_cqd_material_baseline(spec.material)
    d0 = spec.core_diameter_nm
    det0 = _single_dot_energies_detailed(mat, d0, spec.temperature_K)
    ev0 = float(det0["e_v_qp_eV"])
    ec0 = float(det0["e_c_qp_eV"])
    eg0 = float(det0["qp_gap_eV"])
    e_exc0 = float(det0["e_exc_eV"])
    opt_eg0 = float(det0["opt_gap_eV"])

    h_d = max(1.0e-4 * d0, 1.0e-4)
    ev_p, ec_p, eg_p = _single_dot_energies_at_diameter(mat, d0 + h_d, spec.temperature_K)
    ev_m, ec_m, eg_m = _single_dot_energies_at_diameter(mat, d0 - h_d, spec.temperature_K)

    dec_dd = (ec_p - ec_m) / (2.0 * h_d)
    dev_dd = (ev_p - ev_m) / (2.0 * h_d)
    deg_dd = (eg_p - eg_m) / (2.0 * h_d)

    override_shift = 0.0
    if spec.override_gap_eV is not None:
        override_shift = float(spec.override_gap_eV) - eg0
        ec0 = ec0 + 0.5 * override_shift
        ev0 = ev0 - 0.5 * override_shift
        eg0 = float(spec.override_gap_eV)
        opt_eg0 = max(0.0, eg0 - e_exc0)

    sigma_d_nm = spec.size_polydispersity_frac * d0
    return {
        "e_v_dot_eV": float(ev0),
        "e_c_dot_eV": float(ec0),
        "e_gap_dot_eV": float(eg0),
        "e_quasiparticle_gap_dot_eV": float(eg0),
        "e_optical_gap_dot_eV": float(opt_eg0),
        "e_exciton_binding_dot_eV": float(e_exc0),
        "raw_qp_gap_dot_eV": float(det0["raw_qp_gap_eV"]),
        "raw_opt_gap_dot_eV": float(det0["raw_opt_gap_eV"]),
        "qp_gap_floor_active": 1.0 if (det0["qp_gap_floored"] and spec.override_gap_eV is None) else 0.0,
        "opt_gap_floor_active": 1.0 if (
            (det0["opt_gap_floored"] and spec.override_gap_eV is None)
            or (spec.override_gap_eV is not None and eg0 <= e_exc0)
        ) else 0.0,
        "override_gap_shift_eV": float(override_shift),
        "dEc_dD_eV_per_nm": float(dec_dd),
        "dEv_dD_eV_per_nm": float(dev_dd),
        "dEg_dD_eV_per_nm": float(deg_dd),
        "sigma_D_nm": float(sigma_d_nm),
        "sigma_Ec_eV": float(abs(dec_dd) * sigma_d_nm),
        "sigma_Ev_eV": float(abs(dev_dd) * sigma_d_nm),
        "sigma_Eg_eV": float(abs(deg_dd) * sigma_d_nm),
    }


def _compute_pitch_and_packing_detailed(
    spec: SuperlatticeQualitySpec,
) -> Tuple[float, float, float, float, bool]:
    """Return (pitch_nm, cell_volume_per_dot_nm3, dot_packing_fraction, raw_packing_fraction, upper_capped)."""
    d_core = spec.core_diameter_nm
    d_neck = spec.neck_diameter_nm
    pitch_nm = d_core + spec.ligand_length_nm * max(0.0, 1.0 - d_neck / d_core)

    topo = spec.lattice_topology
    h_slab = max(d_core + (spec.ligand_length_nm if d_neck == 0.0 else 0.2), pitch_nm)
    if topo == "simple_cubic_3d":
        coord_z = 6
        vol_per_dot = pitch_nm ** 3
    elif topo == "square_2d":
        coord_z = 4
        vol_per_dot = (pitch_nm ** 2) * h_slab
    elif topo == "honeycomb_2d":
        coord_z = 3
        vol_per_dot = (0.75 * math.sqrt(3.0) * (pitch_nm ** 2)) * h_slab
    else:
        raise ValueError(f"Unsupported topology {topo!r}")

    r_core = 0.5 * d_core
    v_sphere = (4.0 / 3.0) * math.pi * (r_core ** 3)
    if d_neck > 0.0:
        r_neck = 0.5 * d_neck
        l_bridge = max(0.0, pitch_nm - 0.92 * d_core)
        z_intact = coord_z * (1.0 - spec.broken_neck_fraction)
        v_dot = v_sphere + 0.5 * z_intact * math.pi * (r_neck ** 2) * l_bridge
    else:
        v_dot = v_sphere

    raw_f_dot = float(v_dot / vol_per_dot)
    upper_capped = raw_f_dot > 0.88
    f_dot = min(0.88, raw_f_dot)
    return float(pitch_nm), float(vol_per_dot), float(f_dot), float(raw_f_dot), bool(upper_capped)


def _compute_pitch_and_packing(spec: SuperlatticeQualitySpec) -> Tuple[float, float, float]:
    """Return (pitch_nm, cell_volume_per_dot_nm3, dot_packing_fraction)."""
    pitch_nm, vol_per_dot, f_dot, _, _ = _compute_pitch_and_packing_detailed(spec)
    return pitch_nm, vol_per_dot, f_dot


def _smooth_saturate(val: float, cap: float) -> float:
    """Strictly increasing C^infinity saturation val / sqrt(1 + (val/cap)^2) < cap."""
    if val <= 0.0 or cap <= 0.0:
        return 0.0
    r = val / cap
    return float(val / math.sqrt(1.0 + r * r))


def _bond_couplings_for_pair_detailed(
    mat: CQDMaterialBaseline,
    d_avg_nm: float,
    d_neck_nm: float,
    ligand_length_nm: float,
    ligand_barrier_eV: float,
    gap_dot_eV: float,
) -> Dict[str, Any]:
    """Compute (t_c_eV, t_v_eV) across one inter-dot bond plus saturation/WKB cap diagnostics."""
    eg_abs = max(0.12, abs(mat.eg_300K_eV))
    np_factor = max(1.0, gap_dot_eV / eg_abs)
    m_c_np = mat.m_e_eff * (0.45 + 0.55 * np_factor)
    m_v_np = mat.m_h_eff * (1.0 if mat.name == "HgTe" else (0.45 + 0.55 * np_factor))

    r_nm = 0.5 * d_avg_nm
    if ligand_barrier_eV > 0.0:
        kappa_b = math.sqrt(mat.tunnel_barrier_mass_eff * ligand_barrier_eV / HBAR2_OVER_2M0)
    else:
        kappa_b = 0.0

    derjaguin_frac = 1.0 / (1.0 + kappa_b * r_nm)
    wkb_exp_raw = float(kappa_b * ligand_length_nm)
    wkb_exp_capped = wkb_exp_raw > 60.0
    wkb_atten = math.exp(-min(60.0, wkb_exp_raw))
    e_kin_c = (HBAR2_OVER_2M0 / m_c_np) * ((math.pi / (r_nm + 0.5 * mat.a0_nm)) ** 2)
    e_kin_v = (HBAR2_OVER_2M0 / m_v_np) * ((math.pi / (r_nm + 0.5 * mat.a0_nm)) ** 2)

    t_wkb_c = 0.16 * e_kin_c * derjaguin_frac * wkb_atten
    t_wkb_v = 0.16 * e_kin_v * derjaguin_frac * wkb_atten

    if d_neck_nm > 0.0:
        pitch = d_avg_nm + ligand_length_nm * max(0.0, 1.0 - d_neck_nm / d_avg_nm)
        aperture_sq = (d_neck_nm / d_avg_nm) ** 2
        d_thresh = 1.35 * mat.a0_nm
        constriction_gate = 1.0 / (1.0 + (d_thresh / d_neck_nm) ** 2)
        t0_c = (2.0 * HBAR2_OVER_2M0 * math.pi) / (m_c_np * d_avg_nm * pitch)
        t0_v = (2.0 * HBAR2_OVER_2M0 * math.pi) / (m_v_np * d_avg_nm * pitch)
        t_neck_c = 0.62 * t0_c * aperture_sq * constriction_gate
        t_neck_v = 0.62 * t0_v * aperture_sq * constriction_gate
        t_c_raw = t_neck_c + t_wkb_c
        t_v_raw = t_neck_v + t_wkb_v
    else:
        t_c_raw = t_wkb_c
        t_v_raw = t_wkb_v

    max_t = 0.072 * gap_dot_eV
    t_c_sat = _smooth_saturate(t_c_raw, max_t)
    t_v_sat = _smooth_saturate(t_v_raw, max_t)
    # Saturation compresses raw coupling by >5% once t_raw / max_t > ~0.33
    sat_active = bool(max_t > 0.0 and (t_c_raw > 0.35 * max_t or t_v_raw > 0.35 * max_t))
    sat_extreme = bool(max_t > 0.0 and (t_c_raw > 1.50 * max_t or t_v_raw > 1.50 * max_t))
    return {
        "t_c_eV": float(t_c_sat),
        "t_v_eV": float(t_v_sat),
        "t_c_raw_eV": float(t_c_raw),
        "t_v_raw_eV": float(t_v_raw),
        "max_t_cap_eV": float(max_t),
        "saturation_active": sat_active,
        "saturation_extreme": sat_extreme,
        "wkb_exp_raw": wkb_exp_raw,
        "wkb_exp_capped": bool(wkb_exp_capped),
    }


def _bond_couplings_for_pair(
    mat: CQDMaterialBaseline,
    d_avg_nm: float,
    d_neck_nm: float,
    ligand_length_nm: float,
    ligand_barrier_eV: float,
    gap_dot_eV: float,
) -> Tuple[float, float]:
    """Compute (t_c_eV, t_v_eV) across one inter-dot bond via necking + spherical-contact WKB."""
    det = _bond_couplings_for_pair_detailed(
        mat, d_avg_nm, d_neck_nm, ligand_length_nm, ligand_barrier_eV, gap_dot_eV
    )
    return det["t_c_eV"], det["t_v_eV"]


def compute_interdot_couplings(spec: SuperlatticeQualitySpec) -> Dict[str, float]:
    """Return nominal intact-neck and broken-neck (WKB-only) couplings [eV]."""
    mat = get_cqd_material_baseline(spec.material)
    dot_info = compute_single_dot_band_edges(spec)
    gap0 = dot_info["e_gap_dot_eV"]

    tc_intact, tv_intact = _bond_couplings_for_pair(
        mat,
        spec.core_diameter_nm,
        spec.neck_diameter_nm,
        spec.ligand_length_nm,
        spec.ligand_barrier_eV,
        gap0,
    )
    tc_wkb, tv_wkb = _bond_couplings_for_pair(
        mat,
        spec.core_diameter_nm,
        0.0,
        max(spec.ligand_length_nm, 0.45 if spec.neck_diameter_nm > 0.0 else 0.0),
        spec.ligand_barrier_eV,
        gap0,
    )
    if spec.override_t_c_eV is not None:
        tc_intact = float(spec.override_t_c_eV)
        tc_wkb = tc_intact if spec.neck_diameter_nm == 0.0 else min(tc_wkb, tc_intact)
    if spec.override_t_v_eV is not None:
        tv_intact = float(spec.override_t_v_eV)
        tv_wkb = tv_intact if spec.neck_diameter_nm == 0.0 else min(tv_wkb, tv_intact)

    return {
        "t_c_intact_eV": float(tc_intact),
        "t_v_intact_eV": float(tv_intact),
        "t_c_broken_wkb_eV": float(tc_wkb),
        "t_v_broken_wkb_eV": float(tv_wkb),
    }


@dataclass(frozen=True)
class SupercellBond:
    """Undirected physical inter-dot bond with explicit Bravais displacement vector."""

    dot_i: int
    dot_j: int
    disp_nm: Tuple[float, float, float]
    is_broken: bool
    neck_diameter_nm: float
    t_c_eV: float
    t_v_eV: float


@dataclass
class SupercellTBInstance:
    """Exact complex128 position-gauge Peierls tight-binding representation of one disorder realization."""

    spec: SuperlatticeQualitySpec
    realization_index: int
    n_dots: int
    n_trap_orbitals: int
    n_orbitals: int
    degeneracy_factor: int
    pitch_nm: float
    supercell_lengths_nm: Tuple[float, float, float]
    supercell_lattice_vectors_nm: np.ndarray
    cell_volume_nm3: float
    dot_packing_fraction: float
    periodic_axes: Tuple[bool, bool, bool]
    dot_positions_nm: np.ndarray
    dot_diameters_nm: np.ndarray
    dot_ev_eV: np.ndarray
    dot_ec_eV: np.ndarray
    trap_dot_indices: np.ndarray
    trap_energies_eV: np.ndarray
    residual_trap_density_cm3: float
    nominal_trap_energy_eV: float
    orbital_to_dot: np.ndarray
    is_trap_orbital: np.ndarray
    # Sparse/COO bond list in orbital space: H_{row, col}(k) = sum_m amp_m * exp(i k . dr_m)
    hop_row: np.ndarray
    hop_col: np.ndarray
    hop_amp_eV: np.ndarray
    hop_dx_nm: np.ndarray
    hop_dy_nm: np.ndarray
    hop_dz_nm: np.ndarray
    hop_is_interdot: np.ndarray
    bonds: List[SupercellBond]
    trap_species: str = "acceptor"
    trap_host_coupling: str = "conduction"
    trap_charge_reference: float = 0.0
    dipole_vec_nm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    cap_diagnostics: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def evaluate_bloch(
        self,
        k_vec_nm_inv: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Assemble exact complex128 (H, dH/dk_x, d^2H/dk_x^2, dH_interdot/dk_x) at wavevector k [nm^-1]."""
        kx, ky, kz = float(k_vec_nm_inv[0]), float(k_vec_nm_inv[1]), float(k_vec_nm_inv[2])
        if not (math.isfinite(kx) and math.isfinite(ky) and math.isfinite(kz)):
            raise ValueError(f"Wavevector k_vec_nm_inv must be finite, got {k_vec_nm_inv!r}")
        phase = np.exp(1j * (kx * self.hop_dx_nm + ky * self.hop_dy_nm + kz * self.hop_dz_nm))
        weighted = self.hop_amp_eV * phase

        n = self.n_orbitals
        H = np.zeros((n, n), dtype=np.complex128)
        dH_dkx = np.zeros((n, n), dtype=np.complex128)
        Mx = np.zeros((n, n), dtype=np.complex128)
        dH_dkx_inter = np.zeros((n, n), dtype=np.complex128)

        np.add.at(H, (self.hop_row, self.hop_col), weighted)
        dx_term = 1j * self.hop_dx_nm * weighted
        np.add.at(dH_dkx, (self.hop_row, self.hop_col), dx_term)
        np.add.at(Mx, (self.hop_row, self.hop_col), -(self.hop_dx_nm ** 2) * weighted)

        if np.any(self.hop_is_interdot):
            mask = self.hop_is_interdot
            np.add.at(dH_dkx_inter, (self.hop_row[mask], self.hop_col[mask]), dx_term[mask])

        if not (
            np.all(np.isfinite(H))
            and np.all(np.isfinite(dH_dkx))
            and np.all(np.isfinite(Mx))
            and np.all(np.isfinite(dH_dkx_inter))
        ):
            raise ValueError("Non-finite matrix entry encountered in Bloch operator assembly")

        if n > 0:
            herm_err_h = float(np.max(np.abs(H - H.conj().T)))
            herm_err_j = float(np.max(np.abs(dH_dkx - dH_dkx.conj().T)))
            herm_err_m = float(np.max(np.abs(Mx - Mx.conj().T)))
            herm_err_ji = float(np.max(np.abs(dH_dkx_inter - dH_dkx_inter.conj().T)))
        else:
            herm_err_h = herm_err_j = herm_err_m = herm_err_ji = 0.0

        if herm_err_h >= 1.0e-12:
            raise ValueError(f"Bloch Hamiltonian failed Hermiticity check: ||H - H^H||_inf = {herm_err_h:.3e} eV")
        if herm_err_j >= 1.0e-12:
            raise ValueError(f"Velocity operator J=dH/dk_x failed Hermiticity check: ||J - J^H||_inf = {herm_err_j:.3e} eV*nm")
        if herm_err_m >= 1.0e-12:
            raise ValueError(f"Diamagnetic operator K=d^2H/dk_x^2 failed Hermiticity check: ||K - K^H||_inf = {herm_err_m:.3e} eV*nm^2")
        if herm_err_ji >= 1.0e-12:
            raise ValueError(
                f"Inter-dot velocity operator J_inter failed Hermiticity check: ||J_inter - J_inter^H||_inf = {herm_err_ji:.3e} eV*nm"
            )

        return H, dH_dkx, Mx, dH_dkx_inter


def _build_lattice_graph(
    topology: str,
    supercell_shape: Tuple[int, int, int],
    pitch_nm: float,
) -> Tuple[np.ndarray, List[Tuple[int, int, Tuple[float, float, float]]], Tuple[float, float, float], np.ndarray, Tuple[bool, bool, bool]]:
    """Construct dot coordinates, undirected NN edges, lengths, 3x3 supercell Bravais matrix (rows), and periodic axes."""
    nx, ny, nz = supercell_shape

    if topology == "simple_cubic_3d":
        positions = []
        idx_map: Dict[Tuple[int, int, int], int] = {}
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    idx_map[(ix, iy, iz)] = len(positions)
                    positions.append((ix * pitch_nm, iy * pitch_nm, iz * pitch_nm))
        edges: List[Tuple[int, int, Tuple[float, float, float]]] = []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    u = idx_map[(ix, iy, iz)]
                    edges.append((u, idx_map[((ix + 1) % nx, iy, iz)], (pitch_nm, 0.0, 0.0)))
                    edges.append((u, idx_map[(ix, (iy + 1) % ny, iz)], (0.0, pitch_nm, 0.0)))
                    edges.append((u, idx_map[(ix, iy, (iz + 1) % nz)], (0.0, 0.0, pitch_nm)))
        lengths = (nx * pitch_nm, ny * pitch_nm, nz * pitch_nm)
        lat_mat = np.diag([lengths[0], lengths[1], lengths[2]]).astype(np.float64)
        return np.asarray(positions, dtype=np.float64), edges, lengths, lat_mat, (True, True, True)

    if topology == "square_2d":
        positions = []
        idx_map_2d: Dict[Tuple[int, int, int], int] = {}
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    idx_map_2d[(ix, iy, iz)] = len(positions)
                    positions.append((ix * pitch_nm, iy * pitch_nm, iz * pitch_nm))
        edges = []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    u = idx_map_2d[(ix, iy, iz)]
                    edges.append((u, idx_map_2d[((ix + 1) % nx, iy, iz)], (pitch_nm, 0.0, 0.0)))
                    edges.append((u, idx_map_2d[(ix, (iy + 1) % ny, iz)], (0.0, pitch_nm, 0.0)))
                    if nz > 1 and iz + 1 < nz:
                        edges.append((u, idx_map_2d[(ix, iy, iz + 1)], (0.0, 0.0, pitch_nm)))
        lengths = (nx * pitch_nm, ny * pitch_nm, nz * pitch_nm)
        lat_mat = np.diag([lengths[0], lengths[1], lengths[2]]).astype(np.float64)
        return np.asarray(positions, dtype=np.float64), edges, lengths, lat_mat, (True, True, False)

    if topology == "honeycomb_2d":
        # Hexagonal Bravais vectors with NN bond length = pitch_nm:
        # a1 = (sqrt(3)*a, 0, 0), a2 = (sqrt(3)/2 * a, 3/2 * a, 0), tau_A=(0,0,0), tau_B=(0, a, 0)
        s3 = math.sqrt(3.0)
        a1 = np.array([s3 * pitch_nm, 0.0, 0.0])
        a2 = np.array([0.5 * s3 * pitch_nm, 1.5 * pitch_nm, 0.0])
        tau_b = np.array([0.0, pitch_nm, 0.0])

        positions = []
        hc_map: Dict[Tuple[int, int, int, int], int] = {}
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    r0 = ix * a1 + iy * a2 + np.array([0.0, 0.0, iz * pitch_nm])
                    hc_map[(ix, iy, iz, 0)] = len(positions)
                    positions.append(tuple(r0))
                    hc_map[(ix, iy, iz, 1)] = len(positions)
                    positions.append(tuple(r0 + tau_b))

        d0 = (0.0, pitch_nm, 0.0)
        d1 = (-0.5 * s3 * pitch_nm, -0.5 * pitch_nm, 0.0)
        d2 = (0.5 * s3 * pitch_nm, -0.5 * pitch_nm, 0.0)
        edges = []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    u_a = hc_map[(ix, iy, iz, 0)]
                    # 3 nearest neighbors from sublattice A to sublattice B
                    edges.append((u_a, hc_map[(ix, iy, iz, 1)], d0))
                    edges.append((u_a, hc_map[(ix, (iy - 1) % ny, iz, 1)], d1))
                    edges.append((u_a, hc_map[((ix + 1) % nx, (iy - 1) % ny, iz, 1)], d2))
                    if nz > 1 and iz + 1 < nz:
                        edges.append((u_a, hc_map[(ix, iy, iz + 1, 0)], (0.0, 0.0, pitch_nm)))
                        u_b = hc_map[(ix, iy, iz, 1)]
                        edges.append((u_b, hc_map[(ix, iy, iz + 1, 1)], (0.0, 0.0, pitch_nm)))

        lx = nx * s3 * pitch_nm
        ly = ny * 1.5 * pitch_nm
        lz = nz * pitch_nm
        lat_mat = np.array(
            [
                nx * a1,
                ny * a2,
                np.array([0.0, 0.0, lz]),
            ],
            dtype=np.float64,
        )
        return np.asarray(positions, dtype=np.float64), edges, (lx, ly, lz), lat_mat, (True, True, False)

    raise ValueError(f"Unsupported lattice_topology {topology!r}")


def assemble_disordered_superlattice_tb(
    spec: SuperlatticeQualitySpec,
    realization_index: int = 0,
) -> SupercellTBInstance:
    """Assemble one exact complex128 position-gauge Peierls tight-binding realization.

    Uses independent SeedSequence sub-streams for dot-size polydispersity, neck breakage,
    neck-width fluctuations, and trap energies so Common Random Numbers (CRN) preserve
    strict physical monotonicity across parameter sweeps.
    """
    mat = get_cqd_material_baseline(spec.material)
    dot_base = compute_single_dot_band_edges(spec)
    pitch_nm, vol_per_dot_nm3, f_dot, raw_f_dot, packing_upper_capped = _compute_pitch_and_packing_detailed(spec)
    positions, raw_edges, lengths_nm, lat_mat_nm, periodic_axes = _build_lattice_graph(
        spec.lattice_topology,
        spec.supercell_shape,
        pitch_nm,
    )
    n_dots = int(positions.shape[0])
    cell_volume_nm3 = float(n_dots * vol_per_dot_nm3)

    cap_diag: Dict[str, Dict[str, Any]] = {}
    if dot_base["qp_gap_floor_active"] > 0.5:
        cap_diag["single_dot_quasiparticle_gap_floor_active"] = {
            "raw_value": float(dot_base["raw_qp_gap_dot_eV"]),
            "applied_value": 0.035,
            "out_of_domain": True,
        }
    if dot_base["opt_gap_floor_active"] > 0.5:
        cap_diag["single_dot_optical_gap_floor_active"] = {
            "raw_value": float(dot_base["raw_opt_gap_dot_eV"]),
            "applied_value": float(dot_base["e_optical_gap_dot_eV"]),
            "out_of_domain": True,
        }
    if packing_upper_capped:
        cap_diag["packing_fraction_upper_cap_active"] = {
            "raw_value": float(raw_f_dot),
            "applied_value": 0.88,
            "out_of_domain": True,
        }

    # Independent CRN sub-streams
    ss = np.random.SeedSequence([abs(int(spec.seed)), int(realization_index)])
    child_seeds = ss.spawn(4)
    rng_size = np.random.default_rng(child_seeds[0])
    rng_break = np.random.default_rng(child_seeds[1])
    rng_neck = np.random.default_rng(child_seeds[2])
    rng_trap = np.random.default_rng(child_seeds[3])

    # 1. Exact nonlinear single-dot quasiparticle confinement evaluated at each sampled dot diameter D_i
    if spec.size_polydispersity_frac > 0.0:
        raw_z_size = rng_size.standard_normal(n_dots)
        if np.any(np.abs(raw_z_size) > 3.5):
            cap_diag["polydispersity_gaussian_tail_clipped"] = {
                "raw_value": float(np.max(np.abs(raw_z_size))),
                "applied_value": 3.5,
                "out_of_domain": False,
            }
        z_size = np.clip(raw_z_size, -3.5, 3.5)
        delta_d_nm = dot_base["sigma_D_nm"] * z_size
    else:
        delta_d_nm = np.zeros(n_dots, dtype=np.float64)

    raw_diameters = spec.core_diameter_nm + delta_d_nm
    if np.any(raw_diameters < 1.0):
        cap_diag["dot_diameter_floor_active"] = {
            "raw_value": float(np.min(raw_diameters)),
            "applied_value": 1.0,
            "out_of_domain": True,
        }
    dot_diameters = np.maximum(1.0, raw_diameters)

    dot_ec = np.empty(n_dots, dtype=np.float64)
    dot_ev = np.empty(n_dots, dtype=np.float64)
    override_shift = float(dot_base["override_gap_shift_eV"])
    local_qp_floored = False
    min_raw_local_qp = float("inf")
    for idx_d in range(n_dots):
        det_i = _single_dot_energies_detailed(mat, float(dot_diameters[idx_d]), spec.temperature_K)
        if det_i["qp_gap_floored"] and spec.override_gap_eV is None:
            local_qp_floored = True
            min_raw_local_qp = min(min_raw_local_qp, float(det_i["raw_qp_gap_eV"]))
        dot_ec[idx_d] = float(det_i["e_c_qp_eV"]) + 0.5 * override_shift
        dot_ev[idx_d] = float(det_i["e_v_qp_eV"]) - 0.5 * override_shift

    if local_qp_floored and "single_dot_quasiparticle_gap_floor_active" not in cap_diag:
        cap_diag["local_dot_quasiparticle_gap_floor_active"] = {
            "raw_value": float(min_raw_local_qp),
            "applied_value": 0.035,
            "out_of_domain": True,
        }

    min_local_gap = 0.025
    raw_local_gaps = dot_ec - dot_ev
    too_narrow = raw_local_gaps < min_local_gap
    if np.any(too_narrow):
        cap_diag["local_dot_gap_floor_active"] = {
            "raw_value": float(np.min(raw_local_gaps)),
            "applied_value": min_local_gap,
            "out_of_domain": True,
        }
        mid = 0.5 * (dot_ec[too_narrow] + dot_ev[too_narrow])
        dot_ec[too_narrow] = mid + 0.5 * min_local_gap
        dot_ev[too_narrow] = mid - 0.5 * min_local_gap

    # Intra-dot dipole vector calibrated directly to published bulk Kane momentum matrix element P
    # |<v|dH/dk_x|c>| = 0.5 * Delta_0 * d_dip_x = P_Kane / sqrt(3)
    p_kane_eV_nm = math.sqrt(HBAR2_OVER_2M0 * mat.ep_kane_eV)
    gap0 = dot_base["e_gap_dot_eV"]
    raw_dip_axis_nm = (2.0 * p_kane_eV_nm) / (math.sqrt(3.0) * gap0)
    max_dip_axis_nm = 0.42 * spec.core_diameter_nm
    if raw_dip_axis_nm > max_dip_axis_nm:
        cap_diag["intradot_dipole_radius_capped"] = {
            "raw_value": float(raw_dip_axis_nm),
            "applied_value": float(max_dip_axis_nm),
            "out_of_domain": False,
        }
    d_dip_axis_nm = min(max_dip_axis_nm, raw_dip_axis_nm)
    d_dip_vec = np.array([d_dip_axis_nm, d_dip_axis_nm, d_dip_axis_nm], dtype=np.float64)

    # 2. Bonds with broken-neck percolation + neck-width disorder (strictly invariant to
    #    broken_neck_fraction when neck_diameter_nm == 0)
    eff_broken_frac = spec.broken_neck_fraction if spec.neck_diameter_nm > 0.0 else 0.0
    u_break = rng_break.random(len(raw_edges))
    raw_z_neck = rng_neck.standard_normal(len(raw_edges))
    z_neck = np.clip(raw_z_neck, -3.0, 3.0)

    nom_couplings = compute_interdot_couplings(spec)
    if (
        (spec.override_t_c_eV is not None and spec.override_t_c_eV > 0.5 * gap0)
        or (spec.override_t_v_eV is not None and spec.override_t_v_eV > 0.5 * gap0)
    ):
        cap_diag["extreme_coupling_override_out_of_domain"] = {
            "raw_value": float(max(spec.override_t_c_eV or 0.0, spec.override_t_v_eV or 0.0)),
            "applied_value": float(max(spec.override_t_c_eV or 0.0, spec.override_t_v_eV or 0.0)),
            "out_of_domain": True,
        }

    bonds: List[SupercellBond] = []
    broken_touch_count = np.zeros(n_dots, dtype=np.int32)
    max_raw_t_seen = 0.0
    max_sat_t_cap_seen = 0.0
    any_sat_active = False
    any_sat_extreme = False
    max_wkb_exp_seen = 0.0
    any_wkb_capped = False
    max_raw_neck_nm = 0.0
    min_cap_neck_nm = float("inf")
    any_neck_contact_capped = False

    for idx_e, (u, v, disp) in enumerate(raw_edges):
        d_pair = 0.5 * (float(dot_diameters[u]) + float(dot_diameters[v]))
        gap_pair = 0.5 * (float(dot_ec[u] - dot_ev[u]) + float(dot_ec[v] - dot_ev[v]))
        is_broken = bool(spec.neck_diameter_nm > 0.0 and (u_break[idx_e] < eff_broken_frac))
        if is_broken:
            broken_touch_count[u] += 1
            broken_touch_count[v] += 1
            d_neck_b = 0.0
            wkb_det = _bond_couplings_for_pair_detailed(
                mat,
                d_pair,
                0.0,
                max(spec.ligand_length_nm, 0.45),
                spec.ligand_barrier_eV,
                gap_pair,
            )
            if wkb_det["wkb_exp_capped"]:
                any_wkb_capped = True
                max_wkb_exp_seen = max(max_wkb_exp_seen, float(wkb_det["wkb_exp_raw"]))
            tc_b = float(wkb_det["t_c_eV"]) if spec.override_t_c_eV is None else min(float(wkb_det["t_c_eV"]), float(spec.override_t_c_eV))
            tv_b = float(wkb_det["t_v_eV"]) if spec.override_t_v_eV is None else min(float(wkb_det["t_v_eV"]), float(spec.override_t_v_eV))
        else:
            if spec.neck_diameter_nm > 0.0:
                raw_scale_n = 1.0 + spec.neck_width_disorder_frac * float(z_neck[idx_e])
                scale_n = max(0.05, raw_scale_n)
                raw_d_neck_b = spec.neck_diameter_nm * scale_n
                contact_cap_nm = 0.96 * min(float(dot_diameters[u]), float(dot_diameters[v]))
                if raw_d_neck_b > contact_cap_nm:
                    any_neck_contact_capped = True
                    max_raw_neck_nm = max(max_raw_neck_nm, raw_d_neck_b)
                    min_cap_neck_nm = min(min_cap_neck_nm, contact_cap_nm)
                d_neck_b = min(contact_cap_nm, raw_d_neck_b)
            else:
                d_neck_b = 0.0

            b_det = _bond_couplings_for_pair_detailed(
                mat,
                d_pair,
                d_neck_b,
                spec.ligand_length_nm,
                spec.ligand_barrier_eV,
                gap_pair,
            )
            if b_det["wkb_exp_capped"]:
                any_wkb_capped = True
                max_wkb_exp_seen = max(max_wkb_exp_seen, float(b_det["wkb_exp_raw"]))
            if b_det["saturation_active"] and (spec.override_t_c_eV is None or spec.override_t_v_eV is None):
                any_sat_active = True
                max_raw_t_seen = max(max_raw_t_seen, float(b_det["t_c_raw_eV"]), float(b_det["t_v_raw_eV"]))
                max_sat_t_cap_seen = max(max_sat_t_cap_seen, float(b_det["max_t_cap_eV"]))
            if b_det["saturation_extreme"] and (spec.override_t_c_eV is None or spec.override_t_v_eV is None):
                any_sat_extreme = True

            tc_raw = float(b_det["t_c_eV"])
            tv_raw = float(b_det["t_v_eV"])
            if spec.override_t_c_eV is not None:
                ratio_c = (
                    (d_neck_b / spec.neck_diameter_nm) ** 2
                    if spec.neck_diameter_nm > 0.0
                    else 1.0
                )
                tc_b = float(spec.override_t_c_eV) * ratio_c
            else:
                tc_b = tc_raw
            if spec.override_t_v_eV is not None:
                ratio_v = (
                    (d_neck_b / spec.neck_diameter_nm) ** 2
                    if spec.neck_diameter_nm > 0.0
                    else 1.0
                )
                tv_b = float(spec.override_t_v_eV) * ratio_v
            else:
                tv_b = tv_raw

        bonds.append(
            SupercellBond(
                dot_i=int(u),
                dot_j=int(v),
                disp_nm=disp,
                is_broken=is_broken,
                neck_diameter_nm=float(d_neck_b),
                t_c_eV=float(tc_b),
                t_v_eV=float(tv_b),
            )
        )

    if any_neck_contact_capped:
        cap_diag["neck_diameter_near_contact_capped"] = {
            "raw_value": float(max_raw_neck_nm),
            "applied_value": float(min_cap_neck_nm),
            "out_of_domain": True,
        }
    if any_wkb_capped:
        cap_diag["wkb_attenuation_underflow_capped"] = {
            "raw_value": float(max_wkb_exp_seen),
            "applied_value": 60.0,
            "out_of_domain": False,
        }
    if any_sat_active:
        cap_diag["coupling_saturation_active"] = {
            "raw_value": float(max_raw_t_seen),
            "applied_value": float(max_sat_t_cap_seen),
            "out_of_domain": bool(any_sat_extreme),
        }

    # 3. Explicit mid-gap surface/neck trap states (strictly decoupled from dopant sign)
    g_deg = mat.total_degeneracy
    n_traps_expected_total = spec.trap_density_cm3 * 1.0e-21 * cell_volume_nm3
    m_trap_explicit = min(n_dots, int(math.floor(n_traps_expected_total / float(g_deg) + 1.0e-12)))
    explicit_trap_density_cm3 = (float(m_trap_explicit * g_deg) / cell_volume_nm3) * 1.0e21
    residual_trap_density_cm3 = max(0.0, spec.trap_density_cm3 - explicit_trap_density_cm3)

    coord_map = {"simple_cubic_3d": 6, "square_2d": 4, "honeycomb_2d": 3}
    z_coord = coord_map[spec.lattice_topology]
    cbm_est = dot_base["e_c_dot_eV"] - z_coord * nom_couplings["t_c_intact_eV"] * (1.0 - eff_broken_frac)
    vbm_est = dot_base["e_v_dot_eV"] + z_coord * nom_couplings["t_v_intact_eV"] * (1.0 - eff_broken_frac)
    raw_eff_gap_est = cbm_est - vbm_est
    if raw_eff_gap_est < 0.03 and spec.trap_density_cm3 > 0.0:
        cap_diag["trap_reference_gap_floor_active"] = {
            "raw_value": float(raw_eff_gap_est),
            "applied_value": 0.03,
            "out_of_domain": bool(raw_eff_gap_est <= 0.0),
        }
    eff_gap_est = max(0.03, raw_eff_gap_est)

    trap_species = spec.trap_species
    if trap_species == "acceptor":
        nom_trap_eV = cbm_est - spec.trap_depth_from_cbm_frac * eff_gap_est
        default_host_coupling = "conduction"
        default_charge_ref = 0.0
    else:
        nom_trap_eV = vbm_est + spec.trap_depth_from_cbm_frac * eff_gap_est
        default_host_coupling = "valence"
        default_charge_ref = 1.0

    host_coupling = spec.trap_host_coupling if spec.trap_host_coupling is not None else default_host_coupling
    trap_charge_ref = float(spec.trap_charge_reference) if spec.trap_charge_reference is not None else default_charge_ref

    if m_trap_explicit > 0:
        priority = -broken_touch_count.astype(np.float64) + 0.01 * rng_trap.random(n_dots)
        trap_dot_indices = np.argsort(priority)[:m_trap_explicit].astype(np.int64)
        sigma_trap_jit = math.hypot(
            0.35 * dot_base["sigma_Eg_eV"],
            0.012 * (spec.neck_width_disorder_frac if spec.neck_diameter_nm > 0.0 else 0.0),
        )
        if sigma_trap_jit > 0.0:
            trap_jit = sigma_trap_jit * np.clip(rng_trap.standard_normal(m_trap_explicit), -2.5, 2.5)
        else:
            trap_jit = np.zeros(m_trap_explicit, dtype=np.float64)
        trap_energies = np.full(m_trap_explicit, nom_trap_eV, dtype=np.float64) + trap_jit
    else:
        trap_dot_indices = np.empty(0, dtype=np.int64)
        trap_energies = np.empty(0, dtype=np.float64)

    # 4. Assemble position-gauge Peierls COO hopping entries:
    # Each dot i has 2 sub-orbitals:
    #   2*i     -> sub-orbital A at R_i - 0.5 * d_dip_vec
    #   2*i + 1 -> sub-orbital B at R_i + 0.5 * d_dip_vec
    # Bonding |v_i> = (|A_i> - |B_i>)/sqrt(2), Antibonding |c_i> = (|A_i> + |B_i>)/sqrt(2).
    n_orb = 2 * n_dots + m_trap_explicit
    orb_to_dot = np.empty(n_orb, dtype=np.int64)
    is_trap_orb = np.zeros(n_orb, dtype=bool)
    for i in range(n_dots):
        orb_to_dot[2 * i] = i
        orb_to_dot[2 * i + 1] = i
    for m_idx in range(m_trap_explicit):
        orb_idx = 2 * n_dots + m_idx
        orb_to_dot[orb_idx] = trap_dot_indices[m_idx]
        is_trap_orb[orb_idx] = True

    rows: List[int] = []
    cols: List[int] = []
    amps: List[complex] = []
    dxs: List[float] = []
    dys: List[float] = []
    dzs: List[float] = []
    inter_flags: List[bool] = []

    def _add_term(r: int, c: int, amp: float | complex, dr: Sequence[float], is_inter: bool) -> None:
        if abs(amp) == 0.0:
            return
        rows.append(r)
        cols.append(c)
        amps.append(complex(amp))
        dxs.append(float(dr[0]))
        dys.append(float(dr[1]))
        dzs.append(float(dr[2]))
        inter_flags.append(is_inter)

    # Intra-dot terms
    for i in range(n_dots):
        mid_e = 0.5 * (float(dot_ec[i]) + float(dot_ev[i]))
        half_g = 0.5 * (float(dot_ec[i]) - float(dot_ev[i]))
        oa = 2 * i
        ob = 2 * i + 1
        _add_term(oa, oa, mid_e, (0.0, 0.0, 0.0), False)
        _add_term(ob, ob, mid_e, (0.0, 0.0, 0.0), False)
        _add_term(oa, ob, half_g, d_dip_vec, False)
        _add_term(ob, oa, half_g, -d_dip_vec, False)

    # Inter-dot bonds in {A, B} basis
    for b in bonds:
        if b.t_c_eV == 0.0 and b.t_v_eV == 0.0:
            continue
        disp = np.asarray(b.disp_nm, dtype=np.float64)
        same_amp = 0.5 * (-b.t_c_eV + b.t_v_eV)
        cross_amp = 0.5 * (-b.t_c_eV - b.t_v_eV)
        ai, bi = 2 * b.dot_i, 2 * b.dot_i + 1
        aj, bj = 2 * b.dot_j, 2 * b.dot_j + 1

        _add_term(ai, aj, same_amp, disp, True)
        _add_term(bi, bj, same_amp, disp, True)
        _add_term(ai, bj, cross_amp, disp + d_dip_vec, True)
        _add_term(bi, aj, cross_amp, disp - d_dip_vec, True)

        _add_term(aj, ai, same_amp, -disp, True)
        _add_term(bj, bi, same_amp, -disp, True)
        _add_term(bj, ai, cross_amp, -(disp + d_dip_vec), True)
        _add_term(aj, bi, cross_amp, -(disp - d_dip_vec), True)

    # Explicit localized mid-gap surface/neck trap orbitals at R_i projected onto species-appropriate host state
    t_trap_hyb = 0.0025
    inv_s2 = 1.0 / math.sqrt(2.0)
    if host_coupling == "conduction":
        amp_a = t_trap_hyb * inv_s2
        amp_b = t_trap_hyb * inv_s2
    elif host_coupling == "valence":
        amp_a = t_trap_hyb * inv_s2
        amp_b = -t_trap_hyb * inv_s2
    else:
        # Symmetric equal projection onto |c_i> and |v_i>: (|c_i> + |v_i>)/sqrt(2) = |A_i>
        amp_a = t_trap_hyb
        amp_b = 0.0

    for m_idx in range(m_trap_explicit):
        ot = 2 * n_dots + m_idx
        di = int(trap_dot_indices[m_idx])
        oa, ob = 2 * di, 2 * di + 1
        _add_term(ot, ot, float(trap_energies[m_idx]), (0.0, 0.0, 0.0), False)
        _add_term(ot, oa, amp_a, -0.5 * d_dip_vec, False)
        _add_term(oa, ot, amp_a, +0.5 * d_dip_vec, False)
        _add_term(ot, ob, amp_b, +0.5 * d_dip_vec, False)
        _add_term(ob, ot, amp_b, -0.5 * d_dip_vec, False)

    return SupercellTBInstance(
        spec=spec,
        realization_index=int(realization_index),
        n_dots=n_dots,
        n_trap_orbitals=m_trap_explicit,
        n_orbitals=n_orb,
        degeneracy_factor=g_deg,
        pitch_nm=pitch_nm,
        supercell_lengths_nm=lengths_nm,
        supercell_lattice_vectors_nm=lat_mat_nm,
        cell_volume_nm3=cell_volume_nm3,
        dot_packing_fraction=f_dot,
        periodic_axes=periodic_axes,
        dot_positions_nm=positions,
        dot_diameters_nm=dot_diameters,
        dot_ev_eV=dot_ev,
        dot_ec_eV=dot_ec,
        trap_dot_indices=trap_dot_indices,
        trap_energies_eV=trap_energies,
        residual_trap_density_cm3=float(residual_trap_density_cm3),
        nominal_trap_energy_eV=float(nom_trap_eV),
        orbital_to_dot=orb_to_dot,
        is_trap_orbital=is_trap_orb,
        hop_row=np.asarray(rows, dtype=np.int64),
        hop_col=np.asarray(cols, dtype=np.int64),
        hop_amp_eV=np.asarray(amps, dtype=np.complex128),
        hop_dx_nm=np.asarray(dxs, dtype=np.float64),
        hop_dy_nm=np.asarray(dys, dtype=np.float64),
        hop_dz_nm=np.asarray(dzs, dtype=np.float64),
        hop_is_interdot=np.asarray(inter_flags, dtype=bool),
        bonds=bonds,
        trap_species=trap_species,
        trap_host_coupling=host_coupling,
        trap_charge_reference=trap_charge_ref,
        dipole_vec_nm=(float(d_dip_vec[0]), float(d_dip_vec[1]), float(d_dip_vec[2])),
        cap_diagnostics=cap_diag,
    )


def _log_fermi_occ(energies_eV: np.ndarray, ef_eV: float, temperature_K: float) -> np.ndarray:
    """Overflow/underflow-safe log(f(E)) = -logaddexp(0, (E - E_F)/(k_B T))."""
    kbt = KB_EV_K * float(temperature_K)
    x = (np.asarray(energies_eV, dtype=np.float64) - float(ef_eV)) / kbt
    return -np.logaddexp(0.0, x)


def _log_fermi_vac(energies_eV: np.ndarray, ef_eV: float, temperature_K: float) -> np.ndarray:
    """Overflow/underflow-safe log(1 - f(E)) = -logaddexp(0, -(E - E_F)/(k_B T))."""
    kbt = KB_EV_K * float(temperature_K)
    x = (np.asarray(energies_eV, dtype=np.float64) - float(ef_eV)) / kbt
    return -np.logaddexp(0.0, -x)


def _fermi_dirac(energies_eV: np.ndarray, ef_eV: float, temperature_K: float) -> np.ndarray:
    return np.exp(_log_fermi_occ(energies_eV, ef_eV, temperature_K))


def _fermi_vacancy(energies_eV: np.ndarray, ef_eV: float, temperature_K: float) -> np.ndarray:
    return np.exp(_log_fermi_vac(energies_eV, ef_eV, temperature_K))


def _minus_dfermi_de(energies_eV: np.ndarray, ef_eV: float, temperature_K: float) -> np.ndarray:
    kbt = KB_EV_K * float(temperature_K)
    log_prod = _log_fermi_occ(energies_eV, ef_eV, temperature_K) + _log_fermi_vac(energies_eV, ef_eV, temperature_K)
    return np.exp(log_prod) / kbt


def _build_twist_k_mesh(
    tb: SupercellTBInstance,
    n_k_twist: int,
    n_k_x_override: Optional[int] = None,
    *,
    shifted_baldereschi: bool = True,
) -> np.ndarray:
    """Build Monkhorst-Pack twist wavevectors k [nm^-1] in the exact reciprocal Bravais basis.

    - For transport evaluation (``shifted_baldereschi=True``), uses Baldereschi / shifted
      Monkhorst-Pack fractional coordinates ``(m + 0.25) / N_k`` so time-reversal TRIM
      points (k=0) never zero out coherent Bloch miniband velocities at ``n_k_twist=1``.
    - For exact Peierls f-sum BZ integration-by-parts (``shifted_baldereschi=False``),
      refines every reciprocal axis coupled to Cartesian ``x`` (including both ``b_1`` and
      ``b_2`` on non-orthogonal ``honeycomb_2d`` lattices) over the periodic torus ``[0, 1)``.
    """
    # Rows of lat_mat are L_1, L_2, L_3 -> rows of B = 2*pi*(L^{-1})^T are b_1, b_2, b_3
    recip_b = 2.0 * math.pi * np.linalg.inv(tb.supercell_lattice_vectors_nm).T
    px, py, pz = tb.periodic_axes

    if not shifted_baldereschi and n_k_x_override is not None:
        # Check whether xhat projects onto b_2 / b_3 (true for non-orthogonal honeycomb_2d: L_2x != 0)
        l_mat = tb.supercell_lattice_vectors_nm
        nk1 = n_k_x_override if px else 1
        nk2 = (n_k_x_override if abs(float(l_mat[1, 0])) > 1e-12 else min(2, n_k_twist)) if py else 1
        nk3 = (n_k_x_override if abs(float(l_mat[2, 0])) > 1e-12 else min(2, n_k_twist)) if pz else 1
    else:
        nk1 = (n_k_x_override if n_k_x_override is not None else n_k_twist) if px else 1
        nk2 = n_k_twist if py else 1
        nk3 = n_k_twist if pz else 1

    def _frac_coords(nk: int, periodic: bool) -> np.ndarray:
        if not periodic or nk <= 1:
            if periodic and shifted_baldereschi:
                return np.array([0.25], dtype=np.float64)
            return np.array([0.0], dtype=np.float64)
        if shifted_baldereschi:
            return (np.arange(nk, dtype=np.float64) + 0.25) / float(nk) - 0.5
        return np.arange(nk, dtype=np.float64) / float(nk) - 0.5

    s1 = _frac_coords(nk1, px)
    s2 = _frac_coords(nk2, py)
    s3 = _frac_coords(nk3, pz)
    m1, m2, m3 = np.meshgrid(s1, s2, s3, indexing="ij")
    frac_grid = np.column_stack([m1.ravel(), m2.ravel(), m3.ravel()])
    return frac_grid @ recip_b


def _diagonalize_aligned_velocity(
    H: np.ndarray,
    dH_dkx: np.ndarray,
    deg_tol_eV: float = DEG_TOL_EV,
    *,
    tb: Optional[SupercellTBInstance] = None,
    k_vec_nm_inv: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diagonalize H and rotate degenerate subspaces to diagonalize dH/dk_x (and orbital character).

    Guarantees exact Hellmann-Feynman intra-band velocities and makes trap/band character
    assignments invariant under arbitrary unitary rotations within residual degenerate blocks.
    """
    evals, evecs = np.linalg.eigh(H)
    n = evals.size

    char_op: Optional[np.ndarray] = None
    if tb is not None and n > 1:
        char_op = np.zeros((n, n), dtype=np.complex128)
        n_d = tb.n_dots
        if k_vec_nm_inv is not None:
            dx, dy, dz = tb.dipole_vec_nm
            phi = complex(
                np.exp(1j * (float(k_vec_nm_inv[0]) * dx + float(k_vec_nm_inv[1]) * dy + float(k_vec_nm_inv[2]) * dz))
            )
        else:
            phi = 1.0 + 0.0j
        for di in range(n_d):
            oa, ob = 2 * di, 2 * di + 1
            # |c(k)><c(k)| - |v(k)><v(k)| in {A, B} position-gauge basis
            char_op[oa, ob] = phi
            char_op[ob, oa] = phi.conjugate()
        if tb.n_trap_orbitals > 0:
            for ti in range(2 * n_d, n):
                char_op[ti, ti] = 10.0

    i = 0
    while i < n:
        j = i + 1
        while j < n and (
            abs(float(evals[j]) - float(evals[i])) < deg_tol_eV
            or abs(float(evals[j]) - float(evals[j - 1])) < deg_tol_eV
        ):
            j += 1
        if j - i > 1:
            sub_v = evecs[:, i:j]
            sub_d = sub_v.conj().T @ dH_dkx @ sub_v
            sub_d = 0.5 * (sub_d + sub_d.conj().T)
            v_eigs, rot = np.linalg.eigh(sub_d)
            sub_v = sub_v @ rot
            if char_op is not None:
                p = 0
                m_sub = v_eigs.size
                while p < m_sub:
                    q = p + 1
                    while q < m_sub and abs(float(v_eigs[q]) - float(v_eigs[q - 1])) < 1.0e-11:
                        q += 1
                    if q - p > 1:
                        w_sub = sub_v[:, p:q]
                        c_sub = w_sub.conj().T @ char_op @ w_sub
                        c_sub = 0.5 * (c_sub + c_sub.conj().T)
                        _, rot_c = np.linalg.eigh(c_sub)
                        sub_v[:, p:q] = w_sub @ rot_c
                    p = q
            evecs[:, i:j] = sub_v
        i = j
    d_mat = evecs.conj().T @ dH_dkx @ evecs
    return evals, evecs, d_mat


def _partition_eigenstates_with_character(
    tb: SupercellTBInstance,
    k_vec_nm_inv: Sequence[float],
    evals: np.ndarray,
    evecs: np.ndarray,
    deg_tol_eV: float = DEG_TOL_EV,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Partition eigenstates into (val_idx, cond_idx, trap_idx, deg_invariant_dot_ipr, band_inverted).

    Detects conduction/valence band overlap or inversion using gauge-covariant orbital
    character projectors BEFORE partitioning indices, and computes dot-projected IPR from
    degenerate-subspace traces so random unitary rotations in degenerate blocks leave IPR
    unchanged to machine precision.
    """
    n_d = tb.n_dots
    m_tr = tb.n_trap_orbitals
    n_orb = tb.n_orbitals
    dx, dy, dz = tb.dipole_vec_nm
    phi = complex(
        np.exp(1j * (float(k_vec_nm_inv[0]) * dx + float(k_vec_nm_inv[1]) * dy + float(k_vec_nm_inv[2]) * dz))
    )

    va = evecs[0 : 2 * n_d : 2, :]
    vb = evecs[1 : 2 * n_d : 2, :]
    w_cond = 0.5 * np.sum(np.abs(va + phi * vb) ** 2, axis=0)
    w_val = 0.5 * np.sum(np.abs(va - phi * vb) ** 2, axis=0)

    if m_tr > 0:
        w_trap = np.sum(np.abs(evecs[2 * n_d :, :]) ** 2, axis=0)
        tr_sel = np.sort(np.argsort(-w_trap, kind="mergesort")[:m_tr]).astype(np.int64)
        band_mask = np.ones(n_orb, dtype=bool)
        band_mask[tr_sel] = False
        band_idx = np.flatnonzero(band_mask).astype(np.int64)
    else:
        tr_sel = np.empty(0, dtype=np.int64)
        band_idx = np.arange(n_orb, dtype=np.int64)

    char_cv = w_cond[band_idx] - w_val[band_idx]
    n_cond_dominant = int(np.sum(char_cv > 0.0))
    order_cv = np.argsort(char_cv, kind="mergesort")
    val_sel = np.sort(band_idx[order_cv[:n_d]]).astype(np.int64)
    cond_sel = np.sort(band_idx[order_cv[n_d:]]).astype(np.int64)

    # Detect band overlap or inversion:
    # 1) Conduction-character count differs from n_dots,
    # 2) Any conduction-character state lies at or below any valence-character state, or
    # 3) Order-sorted partitioning disagrees with character-sorted partitioning (crossing).
    band_inverted = bool(
        n_cond_dominant != n_d
        or (n_d > 0 and float(np.min(evals[cond_sel])) <= float(np.max(evals[val_sel])))
        or not np.array_equal(val_sel, band_idx[:n_d])
    )

    # Degeneracy-invariant dot-projected IPR: average dot probabilities across each degenerate block
    prob_orb = np.abs(evecs) ** 2
    prob_dot = np.zeros((n_d, n_orb), dtype=np.float64)
    np.add.at(prob_dot, tb.orbital_to_dot, prob_orb)
    ipr_states = np.empty(n_orb, dtype=np.float64)
    i = 0
    while i < n_orb:
        j = i + 1
        while j < n_orb and (
            abs(float(evals[j]) - float(evals[i])) < deg_tol_eV
            or abs(float(evals[j]) - float(evals[j - 1])) < deg_tol_eV
        ):
            j += 1
        if j - i > 1:
            rho_block = np.mean(prob_dot[:, i:j], axis=1)
            ipr_states[i:j] = float(np.sum(rho_block ** 2))
        else:
            ipr_states[i] = float(np.sum(prob_dot[:, i] ** 2))
        i = j

    return val_sel, cond_sel, tr_sel, ipr_states, band_inverted


@dataclass(frozen=True)
class ChargeNeutralityResult:
    """Exact grand-canonical charge-neutrality solve diagnostics against unclipped doping request."""

    fermi_level_eV: float
    neutrality_satisfied: bool
    requested_excess_charge_e: float
    achieved_excess_charge_e: float
    unrepresented_charge_e: float
    charge_neutrality_residual_e: float
    min_capacity_excess_e: float
    max_capacity_excess_e: float


def _solve_charge_neutrality_detailed(
    all_evals_k: np.ndarray,
    tb: SupercellTBInstance,
    *,
    val_idx_k: Optional[Sequence[np.ndarray]] = None,
    cond_idx_k: Optional[Sequence[np.ndarray]] = None,
    trap_idx_k: Optional[Sequence[np.ndarray]] = None,
) -> ChargeNeutralityResult:
    """Solve exact log-space compensated electron-minus-hole charge neutrality without target clipping."""
    g_deg = float(tb.degeneracy_factor)
    vol_cm3 = tb.cell_volume_nm3 * 1.0e-21
    n_res_traps_cell = tb.residual_trap_density_cm3 * vol_cm3
    target_excess_e = float(tb.spec.doping_cm3 * vol_cm3)

    n_k = int(all_evals_k.shape[0])
    n_d = tb.n_dots
    m_tr = tb.n_trap_orbitals
    wt_k = g_deg / float(n_k)
    f0_trap = float(tb.trap_charge_reference)

    pos_energies_list: List[np.ndarray] = []
    pos_weights_list: List[np.ndarray] = []
    neg_energies_list: List[np.ndarray] = []
    neg_weights_list: List[np.ndarray] = []

    for ik in range(n_k):
        ev_k = all_evals_k[ik]
        if val_idx_k is not None and cond_idx_k is not None and trap_idx_k is not None:
            v_idx = val_idx_k[ik]
            c_idx = cond_idx_k[ik]
            t_idx = trap_idx_k[ik]
        else:
            v_idx = np.arange(0, n_d, dtype=np.int64)
            c_idx = np.arange(n_d, 2 * n_d, dtype=np.int64)
            t_idx = np.arange(2 * n_d, 2 * n_d + m_tr, dtype=np.int64)

        if c_idx.size > 0:
            pos_energies_list.append(ev_k[c_idx])
            pos_weights_list.append(np.full(c_idx.size, wt_k, dtype=np.float64))
        if v_idx.size > 0:
            neg_energies_list.append(ev_k[v_idx])
            neg_weights_list.append(np.full(v_idx.size, wt_k, dtype=np.float64))
        if t_idx.size > 0:
            if 1.0 - f0_trap > 0.0:
                pos_energies_list.append(ev_k[t_idx])
                pos_weights_list.append(np.full(t_idx.size, wt_k * (1.0 - f0_trap), dtype=np.float64))
            if f0_trap > 0.0:
                neg_energies_list.append(ev_k[t_idx])
                neg_weights_list.append(np.full(t_idx.size, wt_k * f0_trap, dtype=np.float64))

    if n_res_traps_cell > 0.0:
        e_res_arr = np.array([tb.nominal_trap_energy_eV], dtype=np.float64)
        if 1.0 - f0_trap > 0.0:
            pos_energies_list.append(e_res_arr)
            pos_weights_list.append(np.array([n_res_traps_cell * (1.0 - f0_trap)], dtype=np.float64))
        if f0_trap > 0.0:
            neg_energies_list.append(e_res_arr)
            neg_weights_list.append(np.array([n_res_traps_cell * f0_trap], dtype=np.float64))

    pos_e = np.concatenate(pos_energies_list) if pos_energies_list else np.empty(0, dtype=np.float64)
    pos_w = np.concatenate(pos_weights_list) if pos_weights_list else np.empty(0, dtype=np.float64)
    neg_e = np.concatenate(neg_energies_list) if neg_energies_list else np.empty(0, dtype=np.float64)
    neg_w = np.concatenate(neg_weights_list) if neg_weights_list else np.empty(0, dtype=np.float64)

    log_pos_w = np.log(pos_w) if pos_w.size > 0 else np.empty(0, dtype=np.float64)
    log_neg_w = np.log(neg_w) if neg_w.size > 0 else np.empty(0, dtype=np.float64)

    max_cap_e = float(np.sum(pos_w))
    min_cap_e = -float(np.sum(neg_w))
    t_k = tb.spec.temperature_K
    kbt = KB_EV_K * t_k

    def _log_p_and_m(ef: float) -> Tuple[float, float]:
        log_p = float(logsumexp(log_pos_w + _log_fermi_occ(pos_e, ef, t_k))) if pos_e.size > 0 else -float("inf")
        log_m = float(logsumexp(log_neg_w + _log_fermi_vac(neg_e, ef, t_k))) if neg_e.size > 0 else -float("inf")
        return log_p, log_m

    def _achieved_excess(ef: float) -> float:
        log_p, log_m = _log_p_and_m(ef)
        p_val = math.exp(log_p) if log_p > -745.0 else 0.0
        m_val = math.exp(log_m) if log_m > -745.0 else 0.0
        return p_val - m_val

    cap_span = max(1.0, max_cap_e - min_cap_e)
    cap_eps = 1.0e-15 * cap_span
    if target_excess_e >= max_cap_e - cap_eps or target_excess_e <= min_cap_e + cap_eps:
        if tb.spec.strict_neutrality:
            raise ValueError(
                f"Requested doping excess charge {target_excess_e:.6g} e/cell exceeds supercell "
                f"state capacity [{min_cap_e:.6g}, {max_cap_e:.6g}] e/cell"
            )
        if target_excess_e >= max_cap_e - cap_eps:
            ef_sat = float(np.max(all_evals_k)) + max(1.0, 60.0 * kbt)
            achieved_sat = max_cap_e if target_excess_e > max_cap_e else _achieved_excess(ef_sat)
        else:
            ef_sat = float(np.min(all_evals_k)) - max(1.0, 60.0 * kbt)
            achieved_sat = min_cap_e if target_excess_e < min_cap_e else _achieved_excess(ef_sat)
        unrep = float(target_excess_e - achieved_sat)
        if abs(unrep) == 0.0:
            unrep = math.copysign(cap_eps, target_excess_e if target_excess_e != 0.0 else 1.0)
        return ChargeNeutralityResult(
            fermi_level_eV=float(ef_sat),
            neutrality_satisfied=False,
            requested_excess_charge_e=target_excess_e,
            achieved_excess_charge_e=float(achieved_sat),
            unrepresented_charge_e=float(unrep),
            charge_neutrality_residual_e=float(abs(unrep)),
            min_capacity_excess_e=min_cap_e,
            max_capacity_excess_e=max_cap_e,
        )

    log_abs_tgt = math.log(abs(target_excess_e)) if target_excess_e != 0.0 else -float("inf")

    def _log_balance_err(ef: float) -> float:
        log_p, log_m = _log_p_and_m(ef)
        if target_excess_e == 0.0:
            return log_p - log_m
        if target_excess_e > 0.0:
            return log_p - float(np.logaddexp(log_m, log_abs_tgt))
        return float(np.logaddexp(log_p, log_abs_tgt)) - log_m

    e_min_all = float(np.min(pos_e)) if pos_e.size > 0 else float(np.min(all_evals_k))
    e_max_all = float(np.max(neg_e)) if neg_e.size > 0 else float(np.max(all_evals_k))
    lo = min(float(np.min(all_evals_k)), e_min_all, e_max_all) - max(2.0, 50.0 * kbt)
    hi = max(float(np.max(all_evals_k)), e_min_all, e_max_all) + max(2.0, 50.0 * kbt)
    step_lo = max(2.0, 50.0 * kbt)
    while _log_balance_err(lo) > 0.0:
        lo -= step_lo
        step_lo *= 2.0
    step_hi = max(2.0, 50.0 * kbt)
    while _log_balance_err(hi) < 0.0:
        hi += step_hi
        step_hi *= 2.0

    for _ in range(108):
        mid = 0.5 * (lo + hi)
        err_log = _log_balance_err(mid)
        if abs(err_log) < 1.0e-15 or (hi - lo) <= 1.0e-15 * max(1.0, abs(mid)):
            lo = hi = mid
            break
        if err_log < 0.0:
            lo = mid
        else:
            hi = mid

    ef_final = 0.5 * (lo + hi)
    achieved = _achieved_excess(ef_final)
    res_e = abs(achieved - target_excess_e)
    tol_e = 1.0e-9 * max(1.0, abs(target_excess_e))
    return ChargeNeutralityResult(
        fermi_level_eV=float(ef_final),
        neutrality_satisfied=bool(res_e <= tol_e),
        requested_excess_charge_e=target_excess_e,
        achieved_excess_charge_e=float(achieved),
        unrepresented_charge_e=0.0,
        charge_neutrality_residual_e=float(res_e),
        min_capacity_excess_e=min_cap_e,
        max_capacity_excess_e=max_cap_e,
    )


def _solve_charge_neutrality_fermi_level(
    all_evals_k: np.ndarray,
    tb: SupercellTBInstance,
) -> Tuple[float, float]:
    """Exact grand-canonical charge-neutrality bisection across dot + trap states.

    Returns (fermi_level_eV, neutrality_residual_electrons_per_cell) against the unclipped target.
    """
    res = _solve_charge_neutrality_detailed(all_evals_k, tb)
    return res.fermi_level_eV, res.charge_neutrality_residual_e


@dataclass(frozen=True)
class KirchhoffPercolationReport:
    """Diagnostics from the exact periodic sparse Kirchhoff Miller-Abrahams networks."""

    hopping_conductivity_S_m: float
    joule_vs_flux_rel_err: float
    max_nodal_kcl_residual_A: float
    detailed_balance_max_asym_S: float
    percolating_bond_fraction: float
    active_bond_count: int
    total_bond_count: int
    coulomb_charging_energy_eV: float
    electron_hopping_conductivity_S_m: float = 0.0
    hole_hopping_conductivity_S_m: float = 0.0
    detailed_balance_max_log_asym: float = 0.0
    detailed_balance_max_rel_asym: float = 0.0
    normalized_kcl_residual: float = 0.0
    max_condition_number: float = 1.0
    conductance_dynamic_range: float = 1.0
    electron_joule_vs_flux_rel_err: float = 0.0
    hole_joule_vs_flux_rel_err: float = 0.0
    electron_normalized_kcl_residual: float = 0.0
    hole_normalized_kcl_residual: float = 0.0
    kirchhoff_nonfinite_detected: bool = False


def _nonfinite_to_inf_max(*vals: float) -> float:
    """Reduce values with max while mapping any NaN/Inf input to +inf (never swallowed by Python max)."""
    best = -float("inf")
    for raw_v in vals:
        fv = float(raw_v)
        if not math.isfinite(fv):
            return float("inf")
        if fv > best:
            best = fv
    return 0.0 if best == -float("inf") else float(best)


def _solve_site_chemical_potential_for_count(
    site_energies_eV: np.ndarray,
    target_count: float,
    g_deg: float,
    temperature_K: float,
    *,
    is_hole: bool = False,
) -> Optional[float]:
    """Find site chemical potential mu [eV] matching carrier count in log space (None if 0 or full)."""
    n_sites = int(site_energies_eV.size)
    max_cap = g_deg * float(n_sites)
    tgt = float(target_count)
    if n_sites == 0 or tgt <= 0.0 or tgt >= max_cap:
        return None

    kbt = KB_EV_K * float(temperature_K)
    log_tgt_norm = math.log(tgt / g_deg)

    def _log_occ_sum(mu: float) -> float:
        if is_hole:
            return float(logsumexp(_log_fermi_vac(site_energies_eV, mu, temperature_K)))
        return float(logsumexp(_log_fermi_occ(site_energies_eV, mu, temperature_K)))

    lo = float(np.min(site_energies_eV)) - max(4.0, 50.0 * kbt)
    hi = float(np.max(site_energies_eV)) + max(4.0, 50.0 * kbt)
    step = max(4.0, 50.0 * kbt)
    if is_hole:
        # Increasing mu decreases hole occupancy
        while _log_occ_sum(lo) < log_tgt_norm:
            lo -= step
            step *= 2.0
        step = max(4.0, 50.0 * kbt)
        while _log_occ_sum(hi) > log_tgt_norm:
            hi += step
            step *= 2.0
    else:
        while _log_occ_sum(lo) > log_tgt_norm:
            lo -= step
            step *= 2.0
        step = max(4.0, 50.0 * kbt)
        while _log_occ_sum(hi) < log_tgt_norm:
            hi += step
            step *= 2.0

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = _log_occ_sum(mid)
        diff = val - log_tgt_norm
        if abs(diff) < 1.0e-15 or (hi - lo) <= 1.0e-15 * max(1.0, abs(mid)):
            return float(mid)
        if is_hole:
            if val > log_tgt_norm:
                lo = mid
            else:
                hi = mid
        else:
            if val < log_tgt_norm:
                lo = mid
            else:
                hi = mid
    return float(0.5 * (lo + hi))


def _estimate_spd_condition_number(mat_csr: sp.csr_matrix) -> float:
    """Estimate 2-norm/1-norm condition number of grounded symmetric positive-definite Laplacian."""
    n = int(mat_csr.shape[0])
    if n == 0:
        return 1.0
    if n <= 192:
        dense = mat_csr.toarray()
        evals = np.linalg.eigvalsh(dense)
        lam_min = float(evals[0])
        lam_max = float(evals[-1])
        if lam_min <= 0.0 or not math.isfinite(lam_min) or not math.isfinite(lam_max):
            return float("inf")
        return float(lam_max / lam_min)
    lu = spla.splu(mat_csr.tocsc())
    norm_a = float(spla.onenormest(mat_csr))
    inv_op = spla.LinearOperator(mat_csr.shape, matvec=lu.solve, rmatvec=lu.solve, dtype=np.float64)
    norm_ainv = float(spla.onenormest(inv_op))
    return float(norm_a * norm_ainv)


def _find_local_ultrastiff_contraction(
    n_nodes: int,
    uu_all: np.ndarray,
    vv_all: np.ndarray,
    log_g_act: np.ndarray,
    tilde_emf: np.ndarray,
    zero_emf_tol: float,
    min_log_gap: float = 29.933606208922594,  # ln(1e13)
) -> Optional[Tuple[int, np.ndarray, np.ndarray]]:
    """Identify local zero-EMF clusters whose internal vs boundary conductances exceed 10^13."""
    non_self = uu_all != vv_all
    if not np.any(non_self):
        return None
    sorted_lg = np.unique(np.sort(log_g_act[non_self]))
    if sorted_lg.size < 2:
        return None

    for thresh_lg in reversed(sorted_lg[:-1]):
        cand_edges = (log_g_act > thresh_lg) & (np.abs(tilde_emf) <= zero_emf_tol) & non_self
        if not np.any(cand_edges):
            continue
        su, sv = uu_all[cand_edges], vv_all[cand_edges]
        s_adj = sp.csr_matrix(
            (np.ones(2 * su.size, dtype=np.float64), (np.concatenate([su, sv]), np.concatenate([sv, su]))),
            shape=(n_nodes, n_nodes),
        )
        n_c, cid = csgraph.connected_components(s_adj, directed=False)
        if n_c >= n_nodes:
            continue
        c_sizes = np.bincount(cid, minlength=n_c)
        c_min_in = np.full(n_c, float("inf"), dtype=np.float64)
        for idx_s in np.flatnonzero(cand_edges):
            ck = int(cid[uu_all[idx_s]])
            c_min_in[ck] = min(c_min_in[ck], float(log_g_act[idx_s]))

        c_max_bd = np.full(n_c, -float("inf"), dtype=np.float64)
        c_bad = np.zeros(n_c, dtype=bool)
        for idx_e in range(uu_all.size):
            if cand_edges[idx_e]:
                continue
            cu, cv = int(cid[uu_all[idx_e]]), int(cid[vv_all[idx_e]])
            lg_e = float(log_g_act[idx_e])
            if cu == cv:
                if c_sizes[cu] > 1 and abs(float(tilde_emf[idx_e])) > zero_emf_tol:
                    if (c_min_in[cu] - lg_e) < min_log_gap:
                        c_bad[cu] = True
                    c_max_bd[cu] = max(c_max_bd[cu], lg_e)
            else:
                c_max_bd[cu] = max(c_max_bd[cu], lg_e)
                c_max_bd[cv] = max(c_max_bd[cv], lg_e)

        good_comps = [
            ck
            for ck in range(n_c)
            if c_sizes[ck] > 1 and (not c_bad[ck]) and ((c_min_in[ck] - c_max_bd[ck]) >= min_log_gap)
        ]
        if good_comps:
            new_comp_id = np.full(n_nodes, -1, dtype=np.int64)
            next_id = 0
            for ck in good_comps:
                new_comp_id[cid == ck] = next_id
                next_id += 1
            for node_i in range(n_nodes):
                if new_comp_id[node_i] < 0:
                    new_comp_id[node_i] = next_id
                    next_id += 1
            is_good_node = np.isin(cid, good_comps)
            strong_rel = (
                is_good_node[uu_all]
                & (cid[uu_all] == cid[vv_all])
                & (np.abs(tilde_emf) <= zero_emf_tol)
                & non_self
            )
            if np.any(strong_rel) and next_id < n_nodes:
                return next_id, new_comp_id, strong_rel
    return None


def _direct_equilibrated_solve_in_msf_gauge(
    n_nodes: int,
    uu_all: np.ndarray,
    vv_all: np.ndarray,
    log_g_act: np.ndarray,
    emf_act: np.ndarray,
    tilde_emf: np.ndarray,
    psi_tree: np.ndarray,
    e_field_V_per_nm: float,
    cell_volume_nm3: float,
    dyn_range: float,
) -> Optional[Dict[str, Any]]:
    """Solve Kirchhoff Laplacian in MSF potential gauge via symmetric Jacobi equilibration + LU refinement."""
    non_self = uu_all != vv_all
    log_g_max = float(np.max(log_g_act))
    log_g_min = float(np.min(log_g_act))
    log_span = log_g_max - log_g_min
    log_shift = 0.5 * (log_g_max + log_g_min) if log_span <= 1350.0 else (log_g_max - 675.0)
    gg_all = np.exp(np.clip(log_g_act - log_shift, -745.0, 700.0))

    keep = (gg_all > 0.0) & non_self
    tilde_V = np.zeros(n_nodes, dtype=np.float64)
    cond_est = 1.0
    solve_ok = True

    if np.any(keep):
        uu = uu_all[keep]
        vv = vv_all[keep]
        gg = gg_all[keep]
        em_g = tilde_emf[keep]

        node_max_g = np.zeros(n_nodes, dtype=np.float64)
        np.maximum.at(node_max_g, uu, gg)
        np.maximum.at(node_max_g, vv, gg)

        adj = sp.csr_matrix(
            (np.ones(2 * uu.size, dtype=np.float64), (np.concatenate([uu, vv]), np.concatenate([vv, uu]))),
            shape=(n_nodes, n_nodes),
        )
        n_comp, labels = csgraph.connected_components(adj, directed=False)
        pinned_nodes: List[int] = []
        for c_id in range(n_comp):
            members = np.flatnonzero(labels == c_id)
            if members.size > 0:
                best_m = members[int(np.argmax(node_max_g[members]))]
                pinned_nodes.append(int(best_m))
        pinned_mask = np.zeros(n_nodes, dtype=bool)
        pinned_mask[pinned_nodes] = True
        free_nodes = np.flatnonzero(~pinned_mask)

        if free_nodes.size > 0:
            diag_vals = np.zeros(n_nodes, dtype=np.float64)
            np.add.at(diag_vals, uu, gg)
            np.add.at(diag_vals, vv, gg)

            row_ind = np.concatenate([uu, vv, np.arange(n_nodes, dtype=np.int64)])
            col_ind = np.concatenate([vv, uu, np.arange(n_nodes, dtype=np.int64)])
            dat_val = np.concatenate([-gg, -gg, diag_vals])
            lap_csr = sp.csr_matrix((dat_val, (row_ind, col_ind)), shape=(n_nodes, n_nodes))
            lap_ff = lap_csr[free_nodes, :][:, free_nodes]

            d_free = np.asarray(lap_ff.diagonal(), dtype=np.float64)
            if np.any(d_free <= 0.0) or not np.all(np.isfinite(d_free)):
                solve_ok = False
            else:
                inv_sqrt_d = 1.0 / np.sqrt(d_free)
                sc_mat = sp.diags(inv_sqrt_d, format="csr")
                lap_eq = (sc_mat @ lap_ff @ sc_mat).tocsc()
                cond_est = _estimate_spd_condition_number(lap_eq.tocsr())
                if not math.isfinite(cond_est):
                    solve_ok = False
                else:
                    rhs_q = np.zeros(n_nodes, dtype=np.float64)
                    q_edge = gg * em_g
                    np.add.at(rhs_q, uu, q_edge)
                    np.add.at(rhs_q, vv, -q_edge)
                    rhs_f = -rhs_q[free_nodes]
                    if float(np.max(np.abs(rhs_f))) > 0.0:
                        try:
                            lu = spla.splu(lap_eq)
                            y0 = np.asarray(lu.solve(inv_sqrt_d * rhs_f), dtype=np.float64)
                            if not np.all(np.isfinite(y0)):
                                solve_ok = False
                            else:
                                sol_f = inv_sqrt_d * y0
                                # Two steps of edge-based float64 iterative refinement
                                for _ in range(2):
                                    tilde_V[free_nodes] = sol_f
                                    ei = gg * ((tilde_V[uu] - tilde_V[vv]) + em_g)
                                    nr = np.zeros(n_nodes, dtype=np.float64)
                                    np.add.at(nr, uu, ei)
                                    np.add.at(nr, vv, -ei)
                                    rf = -nr[free_nodes]
                                    if float(np.max(np.abs(rf))) == 0.0:
                                        break
                                    dy = np.asarray(lu.solve(inv_sqrt_d * rf), dtype=np.float64)
                                    if np.all(np.isfinite(dy)):
                                        sol_f = sol_f + inv_sqrt_d * dy
                                tilde_V[free_nodes] = sol_f
                        except RuntimeError:
                            solve_ok = False

    if not solve_ok:
        return None

    drops_act = (tilde_V[uu_all] - tilde_V[vv_all]) + tilde_emf
    i_scaled = gg_all * drops_act
    nodal_kcl = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(nodal_kcl, uu_all, i_scaled)
    np.add.at(nodal_kcl, vv_all, -i_scaled)

    i_edge_max = float(np.max(np.abs(i_scaled))) if i_scaled.size > 0 else 0.0
    rhs_open = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(rhs_open, uu_all, gg_all * tilde_emf)
    np.add.at(rhs_open, vv_all, -gg_all * tilde_emf)
    i_ref = i_edge_max if i_edge_max > 0.0 else float(np.max(np.abs(rhs_open)))
    norm_kcl = float(np.max(np.abs(nodal_kcl)) / i_ref) if i_ref > 0.0 else 0.0

    p_joule = float(np.sum(i_scaled * drops_act))
    j_flux = float(np.sum(i_scaled * emf_act))
    ref_open = float(np.sum(gg_all * (tilde_emf ** 2)))
    g_scale = math.exp(log_shift) if log_shift > -745.0 else 0.0
    max_kcl_A = float(np.max(np.abs(nodal_kcl))) * g_scale
    if max(abs(p_joule), abs(j_flux)) <= 1.0e-26 * max(ref_open, 1.0e-300):
        sigma_S_m = 0.0
        jf_err = 0.0
    else:
        jf_err = abs(p_joule - j_flux) / max(abs(p_joule), abs(j_flux))
        sigma_S_m = 1.0e9 * g_scale * p_joule / ((e_field_V_per_nm ** 2) * cell_volume_nm3)

    return {
        "conductivity_S_m": float(sigma_S_m) if not math.isfinite(sigma_S_m) else float(max(0.0, sigma_S_m)),
        "joule_vs_flux_rel_err": float(jf_err),
        "max_kcl_A": float(max_kcl_A),
        "normalized_kcl_residual": float(norm_kcl),
        "condition_number": float(cond_est),
        "dynamic_range": float(dyn_range),
        "potentials_V": psi_tree + tilde_V,
        "drops_act": drops_act,
    }


def _solve_linear_kirchhoff_from_log_conductances(
    n_nodes: int,
    u_idx: np.ndarray,
    v_idx: np.ndarray,
    log_g_bonds: np.ndarray,
    emf_bonds_V: np.ndarray,
    e_field_V_per_nm: float,
    cell_volume_nm3: float,
    _depth: int = 0,
) -> Dict[str, Any]:
    """Solve periodic Kirchhoff resistor network via MSF gauge + symmetric Jacobi equilibration.

    Uses a Maximum-Spanning-Forest (MSF) curl-free gauge transformation paired with symmetric
    diagonal equilibration (``L_eq = D^{-1/2} L D^{-1/2}``), direct ``float64`` sparse LU, and
    two steps of edge-based iterative refinement across moderate and broad ratios, only
    contracting true ultra-stiff shorts (``G_internal / G_boundary > 10^13``) if direct
    equilibration still leaves residual ``> 1e-8``.
    """
    active_mask = np.isfinite(log_g_bonds)
    if not np.any(active_mask) or n_nodes <= 0:
        return {
            "conductivity_S_m": 0.0,
            "joule_vs_flux_rel_err": 0.0,
            "max_kcl_A": 0.0,
            "normalized_kcl_residual": 0.0,
            "condition_number": 1.0,
            "dynamic_range": 1.0,
            "potentials_V": np.zeros(max(0, n_nodes), dtype=np.float64),
            "edge_drops_V": np.copy(emf_bonds_V),
        }

    act_ids = np.flatnonzero(active_mask)
    uu_all = u_idx[act_ids]
    vv_all = v_idx[act_ids]
    log_g_act = log_g_bonds[act_ids]
    emf_act = emf_bonds_V[act_ids]

    # Exclude self-loops from Laplacian matrix assembly; self-loops carry direct V_u - V_u + emf = emf!
    non_self = uu_all != vv_all
    log_g_max = float(np.max(log_g_act))
    log_g_min = float(np.min(log_g_act))
    log_span = log_g_max - log_g_min
    dyn_range = math.exp(min(700.0, log_span))

    # Build Maximum-Spanning-Forest (MSF) potential gauge so strongest tree bonds have tilde_emf == 0
    ns_ids = np.flatnonzero(non_self)
    order_desc = ns_ids[np.argsort(-log_g_act[ns_ids], kind="mergesort")]
    uf_parent = list(range(n_nodes))

    def _find(x: int) -> int:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    tree_adj: List[List[Tuple[int, float]]] = [[] for _ in range(n_nodes)]
    is_tree_edge = np.zeros(uu_all.size, dtype=bool)
    for eid in order_desc:
        ui, vi = int(uu_all[eid]), int(vv_all[eid])
        ru, rv = _find(ui), _find(vi)
        if ru != rv:
            uf_parent[rv] = ru
            is_tree_edge[eid] = True
            em = float(emf_act[eid])
            tree_adj[ui].append((vi, em))
            tree_adj[vi].append((ui, -em))

    psi_tree = np.zeros(n_nodes, dtype=np.float64)
    visited = np.zeros(n_nodes, dtype=bool)
    for start in range(n_nodes):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        while stack:
            curr = stack.pop()
            for nxt, d_emf in tree_adj[curr]:
                if not visited[nxt]:
                    visited[nxt] = True
                    psi_tree[nxt] = psi_tree[curr] + d_emf
                    stack.append(nxt)

    tilde_emf = np.where(is_tree_edge, 0.0, (psi_tree[uu_all] - psi_tree[vv_all]) + emf_act)

    # Primary solver: symmetric Jacobi equilibration + direct float64 LU + 2-step iterative refinement
    direct_res: Optional[Dict[str, Any]] = None
    if log_span <= 1350.0:
        direct_res = _direct_equilibrated_solve_in_msf_gauge(
            n_nodes,
            uu_all,
            vv_all,
            log_g_act,
            emf_act,
            tilde_emf,
            psi_tree,
            e_field_V_per_nm,
            cell_volume_nm3,
            dyn_range,
        )
        if (
            direct_res is not None
            and direct_res["normalized_kcl_residual"] <= 1.0e-8
            and direct_res["joule_vs_flux_rel_err"] <= 1.0e-8
        ):
            all_drops = np.copy(emf_bonds_V)
            all_drops[act_ids] = direct_res["drops_act"]
            out_ok = {k: v for k, v in direct_res.items() if k != "drops_act"}
            out_ok["edge_drops_V"] = all_drops
            return out_ok

    # Ultra-stiff short contraction fallback ONLY for G_internal / G_boundary > 10^13 when residual > 1e-8
    if _depth < 24 and np.any(non_self):
        emf_scale = float(np.max(np.abs(emf_act))) if emf_act.size > 0 else 0.0
        zero_emf_tol = 1.0e-12 * max(emf_scale, 1.0e-30)
        found = _find_local_ultrastiff_contraction(
            n_nodes, uu_all, vv_all, log_g_act, tilde_emf, zero_emf_tol
        )
        if found is not None:
            n_scomp, comp_id, strong_rel = found
            weak_rel = ~strong_rel
            if np.any(weak_rel):
                wu = uu_all[weak_rel]
                wv = vv_all[weak_rel]
                w_log_g = log_g_act[weak_rel]
                w_emf_eff = tilde_emf[weak_rel]
                cu = comp_id[wu]
                cv = comp_id[wv]

                quot = _solve_linear_kirchhoff_from_log_conductances(
                    n_scomp,
                    cu,
                    cv,
                    w_log_g,
                    w_emf_eff,
                    e_field_V_per_nm,
                    cell_volume_nm3,
                    _depth=_depth + 1,
                )
                v_comp = quot["potentials_V"]
                delta_phi = np.zeros(n_nodes, dtype=np.float64)
                w_log_max = float(np.max(w_log_g))
                g_weak_scaled = np.exp(np.clip(w_log_g - w_log_max, -745.0, 0.0))
                comp_sizes = np.bincount(comp_id, minlength=n_scomp)
                s_indices = np.flatnonzero(strong_rel)
                i_strong_wscale = np.zeros(s_indices.size, dtype=np.float64)
                cond_strong = 1.0

                for _ in range(2):
                    w_drops = (v_comp[cu] - v_comp[cv]) + w_emf_eff + (delta_phi[wu] - delta_phi[wv])
                    i_weak_scaled = g_weak_scaled * w_drops
                    inj_scaled = np.zeros(n_nodes, dtype=np.float64)
                    np.add.at(inj_scaled, wu, i_weak_scaled)
                    np.add.at(inj_scaled, wv, -i_weak_scaled)

                    i_strong_wscale.fill(0.0)
                    for cid_s in range(n_scomp):
                        if comp_sizes[cid_s] <= 1:
                            continue
                        members = np.flatnonzero(comp_id == cid_s)
                        m_size = int(members.size)
                        g2l = np.full(n_nodes, -1, dtype=np.int64)
                        g2l[members] = np.arange(m_size, dtype=np.int64)
                        loc_mask = (comp_id[uu_all[s_indices]] == cid_s) & (
                            uu_all[s_indices] != vv_all[s_indices]
                        )
                        if not np.any(loc_mask):
                            continue
                        loc_s_pos = np.flatnonzero(loc_mask)
                        loc_eids = s_indices[loc_s_pos]
                        lu_s = g2l[uu_all[loc_eids]]
                        lv_s = g2l[vv_all[loc_eids]]
                        lg_s = log_g_act[loc_eids]
                        lg_s_max = float(np.max(lg_s))
                        gg_s = np.exp(np.clip(lg_s - lg_s_max, -745.0, 0.0))
                        keep_s = gg_s > 0.0
                        lu_k, lv_k, gg_k = lu_s[keep_s], lv_s[keep_s], gg_s[keep_s]
                        d_s = np.zeros(m_size, dtype=np.float64)
                        np.add.at(d_s, lu_k, gg_k)
                        np.add.at(d_s, lv_k, gg_k)
                        lap_s = sp.csr_matrix(
                            (
                                np.concatenate([-gg_k, -gg_k, d_s]),
                                (
                                    np.concatenate([lu_k, lv_k, np.arange(m_size, dtype=np.int64)]),
                                    np.concatenate([lv_k, lu_k, np.arange(m_size, dtype=np.int64)]),
                                ),
                            ),
                            shape=(m_size, m_size),
                        )
                        pin_l = int(np.argmax(d_s))
                        free_l = np.array([idx for idx in range(m_size) if idx != pin_l], dtype=np.int64)
                        lap_l = lap_s[free_l, :][:, free_l]
                        dl = np.asarray(lap_l.diagonal(), dtype=np.float64)
                        isq = 1.0 / np.sqrt(dl)
                        sc_l = sp.diags(isq, format="csr")
                        leq_l = (sc_l @ lap_l @ sc_l).tocsc()
                        cond_strong = max(cond_strong, _estimate_spd_condition_number(leq_l.tocsr()))
                        rhs_l = -inj_scaled[members[free_l]]
                        phi_u_loc = np.zeros(m_size, dtype=np.float64)
                        if float(np.max(np.abs(rhs_l))) > 0.0:
                            lu_fac = spla.splu(leq_l)
                            sol_l = isq * np.asarray(lu_fac.solve(isq * rhs_l), dtype=np.float64)
                            for _ in range(2):
                                phi_u_loc[free_l] = sol_l
                                ei_l = gg_k * (phi_u_loc[lu_k] - phi_u_loc[lv_k])
                                nr_l = np.zeros(m_size, dtype=np.float64)
                                np.add.at(nr_l, lu_k, ei_l)
                                np.add.at(nr_l, lv_k, -ei_l)
                                rf_l = rhs_l - nr_l[free_l]
                                if float(np.max(np.abs(rf_l))) == 0.0:
                                    break
                                sol_l = sol_l + isq * np.asarray(lu_fac.solve(isq * rf_l), dtype=np.float64)
                            phi_u_loc[free_l] = sol_l
                        i_strong_wscale[loc_s_pos] = gg_s * (phi_u_loc[lu_s] - phi_u_loc[lv_s])
                        scale_v = math.exp(w_log_max - lg_s_max) if (w_log_max - lg_s_max) > -745.0 else 0.0
                        delta_phi[members] = phi_u_loc * scale_v

                drops_act = np.empty_like(emf_act)
                drops_act[strong_rel] = delta_phi[uu_all[strong_rel]] - delta_phi[vv_all[strong_rel]]
                drops_act[weak_rel] = (v_comp[cu] - v_comp[cv]) + w_emf_eff + (delta_phi[wu] - delta_phi[wv])

                i_act_wscale = np.empty_like(emf_act)
                i_act_wscale[strong_rel] = i_strong_wscale
                i_act_wscale[weak_rel] = g_weak_scaled * drops_act[weak_rel]

                nodal_kcl_w = np.zeros(n_nodes, dtype=np.float64)
                np.add.at(nodal_kcl_w, uu_all, i_act_wscale)
                np.add.at(nodal_kcl_w, vv_all, -i_act_wscale)
                i_scale_ref = float(np.max(np.abs(i_act_wscale))) if i_act_wscale.size > 0 else 0.0
                norm_kcl = float(np.max(np.abs(nodal_kcl_w)) / i_scale_ref) if i_scale_ref > 0.0 else 0.0
                w_scale_S = math.exp(w_log_max) if w_log_max > -745.0 else 0.0
                max_kcl_A = float(np.max(np.abs(nodal_kcl_w))) * w_scale_S

                p_joule_w = float(np.sum(i_act_wscale * drops_act))
                j_flux_w = float(np.sum(i_act_wscale * emf_act))
                ref_open_w = float(np.sum(g_weak_scaled * (w_emf_eff ** 2)))
                if max(abs(p_joule_w), abs(j_flux_w)) <= 1.0e-26 * max(ref_open_w, 1.0e-300):
                    sigma_S_m = 0.0
                    jf_err = 0.0
                else:
                    jf_err = abs(p_joule_w - j_flux_w) / max(abs(p_joule_w), abs(j_flux_w))
                    sigma_S_m = 1.0e9 * w_scale_S * p_joule_w / ((e_field_V_per_nm ** 2) * cell_volume_nm3)

                if direct_res is None or norm_kcl <= direct_res["normalized_kcl_residual"]:
                    all_drops = np.copy(emf_bonds_V)
                    all_drops[act_ids] = drops_act
                    return {
                        "conductivity_S_m": float(sigma_S_m) if not math.isfinite(sigma_S_m) else float(max(0.0, sigma_S_m)),
                        "joule_vs_flux_rel_err": float(jf_err),
                        "max_kcl_A": float(max_kcl_A),
                        "normalized_kcl_residual": float(norm_kcl),
                        "condition_number": _nonfinite_to_inf_max(cond_strong, float(quot["condition_number"])),
                        "dynamic_range": float(dyn_range),
                        "potentials_V": psi_tree + v_comp[comp_id] + delta_phi,
                        "edge_drops_V": all_drops,
                    }

    if direct_res is not None:
        all_drops = np.copy(emf_bonds_V)
        all_drops[act_ids] = direct_res["drops_act"]
        out_fb = {k: v for k, v in direct_res.items() if k != "drops_act"}
        out_fb["edge_drops_V"] = all_drops
        return out_fb

    raise ValueError(f"Kirchhoff multi-scale solver failed to converge (log_span={log_span:.2f})")


def _compute_periodic_x_winding_coupling_eV(
    tb: SupercellTBInstance,
    channel: str = "c",
) -> float:
    """Compute true periodic x-winding effective bond coupling [eV] by graph homogenization.

    Returns 0.0 whenever no periodic x-winding path exists, equals t_0 on any clean lattice
    of uniform coupling t_0 (invariant to supercell replication), and captures series WKB
    bottlenecks when intact necks fail to percolate across the torus.
    """
    total_bonds = len(tb.bonds)
    if total_bonds == 0 or not tb.periodic_axes[0]:
        return 0.0
    u_idx = np.empty(total_bonds, dtype=np.int64)
    v_idx = np.empty(total_bonds, dtype=np.int64)
    log_t = np.full(total_bonds, -float("inf"), dtype=np.float64)
    log_unit = np.zeros(total_bonds, dtype=np.float64)
    emf = np.empty(total_bonds, dtype=np.float64)
    e_unit = 1.0e-3
    for idx_b, b in enumerate(tb.bonds):
        u_idx[idx_b] = b.dot_i
        v_idx[idx_b] = b.dot_j
        emf[idx_b] = e_unit * float(b.disp_nm[0])
        t_val = float(b.t_c_eV if channel == "c" else b.t_v_eV)
        if t_val > 0.0:
            log_t[idx_b] = math.log(t_val)
    if not np.any(np.isfinite(log_t)):
        return 0.0
    ref_sol = _solve_linear_kirchhoff_from_log_conductances(
        tb.n_dots, u_idx, v_idx, log_unit, emf, e_unit, tb.cell_volume_nm3
    )
    ref_sig = float(ref_sol["conductivity_S_m"])
    if ref_sig <= 0.0:
        return 0.0
    ch_sol = _solve_linear_kirchhoff_from_log_conductances(
        tb.n_dots, u_idx, v_idx, log_t, emf, e_unit, tb.cell_volume_nm3
    )
    return float(max(0.0, float(ch_sol["conductivity_S_m"]) / ref_sig))


def solve_kirchhoff_miller_abrahams_network(
    tb: SupercellTBInstance,
    fermi_level_eV: float,
    eps_eff_static: float,
    applied_field_V_per_nm: float = 1.0e-4,
    *,
    target_free_electrons_cell: Optional[float] = None,
    target_free_holes_cell: Optional[float] = None,
) -> KirchhoffPercolationReport:
    """Solve separate periodic sparse Kirchhoff Miller-Abrahams networks for electrons and holes.

    Evaluates occupations, vacancies, and detailed balance strictly in log space (accurate far
    beyond +/-40 k_B T without underflow or artificial exponent clipping), solves electron and
    hole hopping currents on strictly separate conserving graphs, validates nonzero finite
    applied field, and preserves raw asymmetry, normalized KCL, Joule/flux, and conditioning.
    """
    e_field = _require_finite("applied_field_V_per_nm", applied_field_V_per_nm)
    if abs(e_field) == 0.0:
        raise ValueError("applied_field_V_per_nm must be non-zero for Kirchhoff homogenization")
    eps_stat = _require_finite("eps_eff_static", eps_eff_static)
    if eps_stat <= 0.0:
        raise ValueError(f"eps_eff_static must be > 0, got {eps_stat}")
    ef_val = _require_finite("fermi_level_eV", fermi_level_eV)

    mat = get_cqd_material_baseline(tb.spec.material)
    t_k = tb.spec.temperature_K
    kbt = KB_EV_K * t_k
    beta = 1.0 / kbt
    g_deg = float(tb.degeneracy_factor)

    # Dielectric-screened single-dot Coulomb charging barrier E_C(eps_eff, D), strictly invariant
    # to broken_neck_fraction when neck_diameter_nm == 0
    eff_broken_frac = tb.spec.broken_neck_fraction if tb.spec.neck_diameter_nm > 0.0 else 0.0
    neck_ratio_sq = (tb.spec.neck_diameter_nm / tb.spec.core_diameter_nm) ** 2
    intact_frac = 1.0 - eff_broken_frac
    mutual_cap_screen = max(0.15, 1.0 - 0.65 * neck_ratio_sq * intact_frac)
    e_charging_eV = (
        COULOMB_E2_OVER_4PI_EPS0_EV_NM / (eps_stat * tb.spec.core_diameter_nm)
    ) * mutual_cap_screen

    n_dots = tb.n_dots
    total_bonds = len(tb.bonds)
    if total_bonds == 0:
        return KirchhoffPercolationReport(
            hopping_conductivity_S_m=0.0,
            joule_vs_flux_rel_err=0.0,
            max_nodal_kcl_residual_A=0.0,
            detailed_balance_max_asym_S=0.0,
            percolating_bond_fraction=0.0,
            active_bond_count=0,
            total_bond_count=0,
            coulomb_charging_energy_eV=float(e_charging_eV),
        )

    mu_c: Optional[float] = (
        _solve_site_chemical_potential_for_count(
            tb.dot_ec_eV, target_free_electrons_cell, g_deg, t_k, is_hole=False
        )
        if target_free_electrons_cell is not None
        else ef_val
    )
    mu_v: Optional[float] = (
        _solve_site_chemical_potential_for_count(
            tb.dot_ev_eV, target_free_holes_cell, g_deg, t_k, is_hole=True
        )
        if target_free_holes_cell is not None
        else ef_val
    )

    if mu_c is not None:
        log_f_c = _log_fermi_occ(tb.dot_ec_eV, mu_c, t_k)
        log_vac_c = _log_fermi_vac(tb.dot_ec_eV, mu_c, t_k)
    else:
        log_f_c = np.full(n_dots, -float("inf"), dtype=np.float64)
        log_vac_c = np.full(n_dots, -float("inf"), dtype=np.float64)

    if mu_v is not None:
        # Hole occupation p_i = 1 - f(E_{v,i}); hole vacancy 1 - p_i = f(E_{v,i})
        log_p_v = _log_fermi_vac(tb.dot_ev_eV, mu_v, t_k)
        log_vac_v = _log_fermi_occ(tb.dot_ev_eV, mu_v, t_k)
    else:
        log_p_v = np.full(n_dots, -float("inf"), dtype=np.float64)
        log_vac_v = np.full(n_dots, -float("inf"), dtype=np.float64)

    dos_ph_inv_eV = 1.0 / (mat.hbar_omega_lo_eV + kbt)
    rate_prefactor_s_inv = (2.0 * math.pi / HBAR_EV_S) * dos_ph_inv_eV
    nu_adiabatic_max_s_inv = mat.hbar_omega_lo_eV / (2.0 * math.pi * HBAR_EV_S)
    log_pref_base = math.log(g_deg * (E_CHARGE_C / kbt))

    log_g_e = np.full(total_bonds, -float("inf"), dtype=np.float64)
    log_g_h = np.full(total_bonds, -float("inf"), dtype=np.float64)
    emf_bonds = np.empty(total_bonds, dtype=np.float64)
    u_idx = np.empty(total_bonds, dtype=np.int64)
    v_idx = np.empty(total_bonds, dtype=np.int64)

    max_asym_S = 0.0
    max_log_asym = 0.0
    max_rel_asym = 0.0
    active_count = 0

    for idx_b, b in enumerate(tb.bonds):
        i, j = b.dot_i, b.dot_j
        u_idx[idx_b] = i
        v_idx[idx_b] = j
        emf_bonds[idx_b] = e_field * float(b.disp_nm[0])

        local_ec = e_charging_eV * (
            1.0
            if b.is_broken or b.neck_diameter_nm == 0.0
            else max(0.10, 1.0 - (b.neck_diameter_nm / tb.spec.core_diameter_nm))
        )
        log_ec_term = -beta * local_ec

        if mu_c is not None and b.t_c_eV > 0.0:
            nu_na_c = rate_prefactor_s_inv * (b.t_c_eV ** 2)
            nu_c = (nu_na_c * nu_adiabatic_max_s_inv) / (nu_na_c + nu_adiabatic_max_s_inv)
            de_ij_c = float(tb.dot_ec_eV[j] - tb.dot_ec_eV[i])
            log_base_c = log_pref_base + math.log(nu_c) + log_ec_term
            lf_c = log_base_c + float(log_f_c[i]) + float(log_vac_c[j]) - beta * max(0.0, de_ij_c)
            lb_c = log_base_c + float(log_f_c[j]) + float(log_vac_c[i]) - beta * max(0.0, -de_ij_c)
            dlog_c = abs(lf_c - lb_c)
            max_log_asym = max(max_log_asym, dlog_c)
            max_rel_asym = max(max_rel_asym, float(-math.expm1(-dlog_c)))
            if max(lf_c, lb_c) > -745.0:
                gf_c = math.exp(lf_c) if lf_c > -745.0 else 0.0
                gb_c = math.exp(lb_c) if lb_c > -745.0 else 0.0
                max_asym_S = max(max_asym_S, abs(gf_c - gb_c))
            log_g_e[idx_b] = 0.5 * (lf_c + lb_c)

        if mu_v is not None and b.t_v_eV > 0.0:
            nu_na_v = rate_prefactor_s_inv * (b.t_v_eV ** 2)
            nu_v = (nu_na_v * nu_adiabatic_max_s_inv) / (nu_na_v + nu_adiabatic_max_s_inv)
            de_ij_h = float(tb.dot_ev_eV[i] - tb.dot_ev_eV[j])
            log_base_h = log_pref_base + math.log(nu_v) + log_ec_term
            lf_h = log_base_h + float(log_p_v[i]) + float(log_vac_v[j]) - beta * max(0.0, de_ij_h)
            lb_h = log_base_h + float(log_p_v[j]) + float(log_vac_v[i]) - beta * max(0.0, -de_ij_h)
            dlog_h = abs(lf_h - lb_h)
            max_log_asym = max(max_log_asym, dlog_h)
            max_rel_asym = max(max_rel_asym, float(-math.expm1(-dlog_h)))
            if max(lf_h, lb_h) > -745.0:
                gf_h = math.exp(lf_h) if lf_h > -745.0 else 0.0
                gb_h = math.exp(lb_h) if lb_h > -745.0 else 0.0
                max_asym_S = max(max_asym_S, abs(gf_h - gb_h))
            log_g_h[idx_b] = 0.5 * (lf_h + lb_h)

        if not b.is_broken and (b.t_c_eV > 0.0 or b.t_v_eV > 0.0):
            active_count += 1

    sol_e = _solve_linear_kirchhoff_from_log_conductances(
        n_dots, u_idx, v_idx, log_g_e, emf_bonds, e_field, tb.cell_volume_nm3
    )
    sol_h = _solve_linear_kirchhoff_from_log_conductances(
        n_dots, u_idx, v_idx, log_g_h, emf_bonds, e_field, tb.cell_volume_nm3
    )

    def _carrier_metric(sol: Dict[str, Any], primary_key: str, alias_key: Optional[str] = None) -> float:
        v_primary = float(sol[primary_key])
        if alias_key is not None and alias_key in sol:
            v_alias = float(sol[alias_key])
            if not math.isfinite(v_primary) or not math.isfinite(v_alias):
                return float("inf")
            return v_primary if v_primary >= v_alias else v_alias
        return v_primary

    raw_sig_e = float(sol_e["conductivity_S_m"])
    raw_sig_h = float(sol_h["conductivity_S_m"])
    raw_jf_e = _carrier_metric(sol_e, "joule_vs_flux_rel_err", "joule_flux_rel_err")
    raw_jf_h = _carrier_metric(sol_h, "joule_vs_flux_rel_err", "joule_flux_rel_err")
    raw_kcl_A_e = float(sol_e["max_kcl_A"])
    raw_kcl_A_h = float(sol_h["max_kcl_A"])
    raw_nkcl_e = _carrier_metric(sol_e, "normalized_kcl_residual", "kcl_residual_rel")
    raw_nkcl_h = _carrier_metric(sol_h, "normalized_kcl_residual", "kcl_residual_rel")
    raw_cond_e = float(sol_e["condition_number"])
    raw_cond_h = float(sol_h["condition_number"])
    raw_dyn_e = float(sol_e["dynamic_range"])
    raw_dyn_h = float(sol_h["dynamic_range"])

    carrier_nonfinite = not all(
        math.isfinite(v)
        for v in (
            raw_sig_e,
            raw_sig_h,
            raw_jf_e,
            raw_jf_h,
            raw_kcl_A_e,
            raw_kcl_A_h,
            raw_nkcl_e,
            raw_nkcl_h,
            raw_cond_e,
            raw_cond_h,
            raw_dyn_e,
            raw_dyn_h,
            max_asym_S,
            max_log_asym,
            max_rel_asym,
        )
    )

    sig_e = raw_sig_e if math.isfinite(raw_sig_e) else float("inf")
    sig_h = raw_sig_h if math.isfinite(raw_sig_h) else float("inf")
    sig_tot = (sig_e + sig_h) if (math.isfinite(sig_e) and math.isfinite(sig_h)) else float("inf")

    jf_e = raw_jf_e if math.isfinite(raw_jf_e) else float("inf")
    jf_h = raw_jf_h if math.isfinite(raw_jf_h) else float("inf")
    jf_max = _nonfinite_to_inf_max(raw_jf_e, raw_jf_h)
    nkcl_e = raw_nkcl_e if math.isfinite(raw_nkcl_e) else float("inf")
    nkcl_h = raw_nkcl_h if math.isfinite(raw_nkcl_h) else float("inf")

    return KirchhoffPercolationReport(
        hopping_conductivity_S_m=float(sig_tot),
        joule_vs_flux_rel_err=float(jf_max),
        max_nodal_kcl_residual_A=_nonfinite_to_inf_max(raw_kcl_A_e, raw_kcl_A_h),
        detailed_balance_max_asym_S=float(max_asym_S) if math.isfinite(max_asym_S) else float("inf"),
        percolating_bond_fraction=float(active_count) / float(total_bonds),
        active_bond_count=active_count,
        total_bond_count=total_bonds,
        coulomb_charging_energy_eV=float(e_charging_eV),
        electron_hopping_conductivity_S_m=sig_e,
        hole_hopping_conductivity_S_m=sig_h,
        detailed_balance_max_log_asym=float(max_log_asym) if math.isfinite(max_log_asym) else float("inf"),
        detailed_balance_max_rel_asym=float(max_rel_asym) if math.isfinite(max_rel_asym) else float("inf"),
        normalized_kcl_residual=_nonfinite_to_inf_max(raw_nkcl_e, raw_nkcl_h),
        max_condition_number=_nonfinite_to_inf_max(raw_cond_e, raw_cond_h),
        conductance_dynamic_range=_nonfinite_to_inf_max(raw_dyn_e, raw_dyn_h),
        electron_joule_vs_flux_rel_err=jf_e,
        hole_joule_vs_flux_rel_err=jf_h,
        electron_normalized_kcl_residual=nkcl_e,
        hole_normalized_kcl_residual=nkcl_h,
        kirchhoff_nonfinite_detected=carrier_nonfinite,
    )


def _sech_urbach_kernel(delta_e_eV: np.ndarray, width_eV: float) -> np.ndarray:
    """Normalized symmetric hyperbolic-secant lineshape K(x) = 1 / (pi * gamma * cosh(x / gamma)).

    Satisfies:
    1. Exact normalization: integral_{-inf}^{+inf} K(x) dx == 1.
    2. Exact exponential Urbach tail for |x| >> gamma: K(x) ~ (2 / (pi * gamma)) * exp(-|x| / gamma).
    """
    u = np.clip(np.abs(delta_e_eV) / float(width_eV), 0.0, 500.0)
    # 1 / cosh(u) = 2 * exp(-u) / (1 + exp(-2u)) — overflow-free for all u >= 0!
    inv_cosh = (2.0 * np.exp(-u)) / (1.0 + np.exp(-2.0 * u))
    return inv_cosh / (math.pi * float(width_eV))


def _evaluate_bare_ac_conductivity_on_grid(
    omega_eV: np.ndarray,
    drude_sum_eV_nm2: float,
    trans_de_eV: np.ndarray,
    trans_weight_eV_nm2: np.ndarray,
    eta_dc_eV: float,
    gamma_inter_eV: float,
    cell_volume_nm3: float,
    interband_lineshape: str = "sech_urbach",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate bare (unscreened) Kubo-Greenwood Re sigma(hw) = sigma_drude + sigma_inter [S/m].

    Both ``"sech_urbach"`` and ``"lorentzian"`` use the exact even-in-omega causal pair
    ``K(hw - Delta) + K(hw + Delta)``, guaranteeing ``integral_0^inf [K(E-Delta)+K(E+Delta)] dE == 1``.
    """
    pref = SIGMA_PREFACTOR_S_M / float(cell_volume_nm3)
    w = np.asarray(omega_eV, dtype=np.float64)

    # Drude intraband Lorentzian at Delta = 0
    lorentz_0 = (eta_dc_eV / math.pi) / (w * w + eta_dc_eV * eta_dc_eV)
    sigma_drude = pref * float(drude_sum_eV_nm2) * lorentz_0

    sigma_inter = np.zeros_like(w)
    if trans_de_eV.size > 0:
        if trans_de_eV.size > 1024:
            # Exact weight-preserving linear histogram binning onto <= 1024 active bins (delta ~ 0.5 meV)
            de_min = float(np.min(trans_de_eV))
            de_max = float(np.max(trans_de_eV))
            if de_max - de_min > 1.0e-9:
                n_bins = min(1024, max(256, int(math.ceil((de_max - de_min) / 5.0e-4)) + 1))
                bin_edges = np.linspace(de_min, de_max, n_bins, dtype=np.float64)
                h_bin = float(bin_edges[1] - bin_edges[0])
                scaled = (trans_de_eV - de_min) / h_bin
                idx_lo = np.clip(np.floor(scaled).astype(np.int64), 0, n_bins - 2)
                frac_hi = np.clip(scaled - idx_lo, 0.0, 1.0)
                binned_wt = np.zeros(n_bins, dtype=np.float64)
                np.add.at(binned_wt, idx_lo, trans_weight_eV_nm2 * (1.0 - frac_hi))
                np.add.at(binned_wt, idx_lo + 1, trans_weight_eV_nm2 * frac_hi)
                nz_b = np.abs(binned_wt) > 1.0e-22
                de_eval = bin_edges[nz_b]
                wt_eval = binned_wt[nz_b]
            else:
                de_eval = np.array([0.5 * (de_min + de_max)], dtype=np.float64)
                wt_eval = np.array([float(np.sum(trans_weight_eV_nm2))], dtype=np.float64)
        else:
            de_eval = trans_de_eV
            wt_eval = trans_weight_eV_nm2

        # Vectorized chunk accumulation to keep memory bounded
        chunk = 512
        for start in range(0, de_eval.size, chunk):
            de_c = de_eval[start:start + chunk][None, :]
            wt_c = wt_eval[start:start + chunk][None, :]
            w_col = w[:, None]
            if interband_lineshape == "lorentzian":
                k_minus = (gamma_inter_eV / math.pi) / ((w_col - de_c) ** 2 + gamma_inter_eV ** 2)
                k_plus = (gamma_inter_eV / math.pi) / ((w_col + de_c) ** 2 + gamma_inter_eV ** 2)
            else:
                k_minus = _sech_urbach_kernel(w_col - de_c, gamma_inter_eV)
                k_plus = _sech_urbach_kernel(w_col + de_c, gamma_inter_eV)
            sigma_inter += pref * np.sum(wt_c * (k_minus + k_plus), axis=1)

    return sigma_drude + sigma_inter, sigma_drude, sigma_inter


@dataclass(frozen=True)
class PeierlsFSumReport:
    """Exact verification report for the Peierls lattice optical f-sum rule."""

    spectral_integral_S_m_eV: float
    drude_weight_S_m_eV: float
    interband_weight_S_m_eV: float
    diamagnetic_rhs_S_m_eV: float
    spectral_integral_S_m_s_inv: float
    diamagnetic_rhs_S_m_s_inv: float
    abs_err_S_m_eV: float
    rel_err: float
    max_hermiticity_err_H_eV: float
    max_hermiticity_err_Mx_eV_nm2: float
    n_k_evaluated: int
    passed: bool
    discrete_sum_S_m_eV: float = 0.0
    discrete_rel_err: float = 0.0
    quadrature_rel_err: float = 0.0
    finite_window_integral_S_m_eV: float = 0.0
    finite_window_tail_fraction: float = 0.0
    max_hermiticity_err_J_eV_nm: float = 0.0
    max_hermiticity_err_J_inter_eV_nm: float = 0.0
    n_realizations_evaluated: int = 1
    per_realization_rel_err: Tuple[float, ...] = ()


def _f_sum_error_and_gate(
    lhs_eV: float,
    rhs_eV: float,
    tol_rel: float = 1.0e-4,
    abs_tol_near_zero: float = 1.0e-10,
) -> Tuple[float, float, bool]:
    """Return (abs_err, rel_err, passed) with clean absolute fallback when rhs_eV is near zero."""
    if not (math.isfinite(lhs_eV) and math.isfinite(rhs_eV)):
        return float("inf"), float("inf"), False
    abs_err = abs(lhs_eV - rhs_eV)
    scale = max(abs(rhs_eV), abs(lhs_eV))
    if scale <= 1.0e-8:
        rel_err = abs_err / max(scale, 1.0e-12) if abs_err > 0.0 else 0.0
        return float(abs_err), float(rel_err), bool(abs_err < abs_tol_near_zero)
    rel_err = abs_err / max(abs(rhs_eV), 1.0e-30)
    return float(abs_err), float(rel_err), bool(rel_err < float(tol_rel))


def verify_peierls_optical_f_sum_rule(
    spec_or_tb: SuperlatticeQualitySpec | SupercellTBInstance,
    *,
    fermi_level_eV: Optional[float] = None,
    temperature_K: Optional[float] = None,
    n_k_x: Optional[int] = None,
    n_omega: int = 3200,
    tol_rel: float = 1.0e-4,
    use_production_mesh: bool = True,
    finite_omega_grid_eV: Optional[np.ndarray] = None,
) -> PeierlsFSumReport:
    """Verify the Peierls lattice optical f-sum rule across all realizations on the target k-mesh.

    Compares the discrete sum C*(D/2 + W), the diamagnetic trace C*<g f K>/2, and the
    numerical bare Kubo-Greenwood line integral on [0, inf) separately for every realization.
    By default (``use_production_mesh=True`` and ``n_k_x=None``), evaluates on the exact
    production transport twist mesh ``spec.n_k_twist`` so unresolved coarse-mesh low-T cases
    honestly report ``passed=False``.
    """
    if isinstance(spec_or_tb, SuperlatticeQualitySpec):
        tbs = [
            assemble_disordered_superlattice_tb(spec_or_tb, realization_index=r_i)
            for r_i in range(spec_or_tb.n_disorder_realizations)
        ]
    else:
        tbs = [spec_or_tb]

    n_real = len(tbs)
    spec0 = tbs[0].spec
    t_k = float(temperature_K) if temperature_K is not None else spec0.temperature_K
    tau_fs = (
        spec0.scattering_time_fs
        if spec0.scattering_time_fs is not None
        else compute_cqd_scattering_time_fs(spec0.material, spec0.core_diameter_nm, t_k)
    )
    eta_dc_eV = HBAR_EV_FS / tau_fs
    mat = get_cqd_material_baseline(spec0.material)
    gamma_inter_eV = max(0.007, mat.deformation_urbach_scale_eV * (0.35 + 0.65 * (t_k / 300.0)))

    int_drude_acc = 0.0
    int_inter_acc = 0.0
    int_tot_acc = 0.0
    disc_sum_acc = 0.0
    rhs_acc = 0.0
    fin_win_acc = 0.0
    max_abs_err = 0.0
    max_rel_err = 0.0
    max_disc_rel = 0.0
    max_quad_rel = 0.0
    max_h_err = 0.0
    max_j_err = 0.0
    max_m_err = 0.0
    max_ji_err = 0.0
    n_k_last = 0
    all_ok = True
    per_real_rel: List[float] = []

    for tb in tbs:
        if n_k_x is not None:
            k_mesh = _build_twist_k_mesh(
                tb,
                n_k_twist=tb.spec.n_k_twist,
                n_k_x_override=int(n_k_x),
                shifted_baldereschi=False,
            )
        elif use_production_mesh:
            k_mesh = _build_twist_k_mesh(
                tb,
                n_k_twist=tb.spec.n_k_twist,
                shifted_baldereschi=True,
            )
        else:
            is_nonorth = abs(float(tb.supercell_lattice_vectors_nm[1, 0])) > 1.0e-12
            default_nkx = 8 if is_nonorth else 12
            k_mesh = _build_twist_k_mesh(
                tb,
                n_k_twist=min(2, tb.spec.n_k_twist),
                n_k_x_override=max(default_nkx, tb.spec.n_k_twist),
                shifted_baldereschi=False,
            )
        n_k = int(k_mesh.shape[0])
        n_k_last = n_k

        evals_list: List[np.ndarray] = []
        evecs_list: List[np.ndarray] = []
        dmat_list: List[np.ndarray] = []
        mx_list: List[np.ndarray] = []
        v_idx_list: List[np.ndarray] = []
        c_idx_list: List[np.ndarray] = []
        t_idx_list: List[np.ndarray] = []

        for kv in k_mesh:
            H, dH_dkx, Mx, dH_inter = tb.evaluate_bloch(kv)
            if tb.n_orbitals > 0:
                max_h_err = max(max_h_err, float(np.max(np.abs(H - H.conj().T))))
                max_j_err = max(max_j_err, float(np.max(np.abs(dH_dkx - dH_dkx.conj().T))))
                max_m_err = max(max_m_err, float(np.max(np.abs(Mx - Mx.conj().T))))
                max_ji_err = max(max_ji_err, float(np.max(np.abs(dH_inter - dH_inter.conj().T))))
            ev, vecs, d_mat = _diagonalize_aligned_velocity(H, dH_dkx, tb=tb, k_vec_nm_inv=kv)
            v_sel, c_sel, t_sel, _, _ = _partition_eigenstates_with_character(tb, kv, ev, vecs)
            evals_list.append(ev)
            evecs_list.append(vecs)
            dmat_list.append(d_mat)
            mx_list.append(Mx)
            v_idx_list.append(v_sel)
            c_idx_list.append(c_sel)
            t_idx_list.append(t_sel)

        all_evals = np.asarray(evals_list, dtype=np.float64)
        if fermi_level_eV is None:
            neut_r = _solve_charge_neutrality_detailed(
                all_evals, tb, val_idx_k=v_idx_list, cond_idx_k=c_idx_list, trap_idx_k=t_idx_list
            )
            ef_eV = neut_r.fermi_level_eV
        else:
            ef_eV = float(fermi_level_eV)

        g_deg = float(tb.degeneracy_factor)
        drude_acc = 0.0
        diamag_acc = 0.0
        de_all: List[np.ndarray] = []
        wt_all: List[np.ndarray] = []
        max_de = 0.5

        for ik in range(n_k):
            ev = all_evals[ik]
            vecs = evecs_list[ik]
            d_mat = dmat_list[ik]
            Mx = mx_list[ik]

            f_n = _fermi_dirac(ev, ef_eV, t_k)
            mdf_n = _minus_dfermi_de(ev, ef_eV, t_k)

            mx_diag = np.real(np.einsum("in,ij,jn->n", vecs.conj(), Mx, vecs))
            diamag_acc += g_deg * float(np.sum(f_n * mx_diag))

            de_mat = ev[None, :] - ev[:, None]
            intra_mask = np.abs(de_mat) <= DEG_TOL_EV
            d_abs2 = np.abs(d_mat) ** 2
            mdf_pair = 0.5 * (mdf_n[:, None] + mdf_n[None, :])
            drude_acc += g_deg * float(np.sum(mdf_pair[intra_mask] * d_abs2[intra_mask]))

            inter_mask = de_mat > DEG_TOL_EV
            if np.any(inter_mask):
                de_pos = de_mat[inter_mask]
                fn_diff = (f_n[:, None] - f_n[None, :])[inter_mask]
                wt_pos = (g_deg / float(n_k)) * (fn_diff / de_pos) * d_abs2[inter_mask]
                keep = np.abs(wt_pos) > 1.0e-26
                if np.any(keep):
                    de_k = de_pos[keep]
                    de_all.append(de_k)
                    wt_all.append(wt_pos[keep])
                    max_de = max(max_de, float(np.max(de_k)))

        drude_mean = drude_acc / float(n_k)
        diamag_mean = diamag_acc / float(n_k)
        trans_de = np.concatenate(de_all) if de_all else np.empty(0, dtype=np.float64)
        trans_wt = np.concatenate(wt_all) if wt_all else np.empty(0, dtype=np.float64)

        pref = SIGMA_PREFACTOR_S_M / tb.cell_volume_nm3
        disc_sum_r = pref * (0.5 * drude_mean + float(np.sum(trans_wt)))
        rhs_r = 0.5 * pref * diamag_mean

        e_cut = max_de + 30.0 * max(gamma_inter_eV, eta_dc_eV)
        n_drude = max(600, n_omega // 4)
        n_main = max(1600, n_omega // 2)
        n_tail = max(600, n_omega // 4)

        g1 = np.linspace(0.0, min(6.0 * eta_dc_eV, 0.25 * e_cut), n_drude, endpoint=False)
        g2 = np.linspace(g1[-1] if g1.size else 0.0, e_cut, n_main, endpoint=False)
        g3 = np.geomspace(e_cut, max(1.0e5, 2.0e5 * eta_dc_eV), n_tail)
        omega_grid = np.unique(np.concatenate([g1, g2, g3]))

        sigma_tot, sigma_drude, sigma_inter = _evaluate_bare_ac_conductivity_on_grid(
            omega_grid,
            drude_sum_eV_nm2=drude_mean,
            trans_de_eV=trans_de,
            trans_weight_eV_nm2=trans_wt,
            eta_dc_eV=eta_dc_eV,
            gamma_inter_eV=gamma_inter_eV,
            cell_volume_nm3=tb.cell_volume_nm3,
            interband_lineshape="sech_urbach",
        )

        int_drude_r = float(np.trapezoid(sigma_drude, omega_grid))
        int_inter_r = float(np.trapezoid(sigma_inter, omega_grid))
        int_tot_r = float(np.trapezoid(sigma_tot, omega_grid))

        if finite_omega_grid_eV is not None and finite_omega_grid_eV.size >= 2:
            sig_fin, _, _ = _evaluate_bare_ac_conductivity_on_grid(
                finite_omega_grid_eV,
                drude_sum_eV_nm2=drude_mean,
                trans_de_eV=trans_de,
                trans_weight_eV_nm2=trans_wt,
                eta_dc_eV=eta_dc_eV,
                gamma_inter_eV=gamma_inter_eV,
                cell_volume_nm3=tb.cell_volume_nm3,
                interband_lineshape="sech_urbach",
            )
            fin_win_r = float(np.trapezoid(sig_fin, finite_omega_grid_eV))
        else:
            fin_win_r = int_tot_r

        abs_disc, rel_disc, ok_disc = _f_sum_error_and_gate(disc_sum_r, rhs_r, tol_rel)
        abs_tot, rel_tot, ok_tot = _f_sum_error_and_gate(int_tot_r, rhs_r, tol_rel)
        _, rel_quad, _ = _f_sum_error_and_gate(int_tot_r, disc_sum_r, tol_rel)

        rel_r = max(rel_disc, rel_tot)
        per_real_rel.append(float(rel_r))
        max_abs_err = max(max_abs_err, abs_disc, abs_tot)
        max_rel_err = max(max_rel_err, rel_r)
        max_disc_rel = max(max_disc_rel, rel_disc)
        max_quad_rel = max(max_quad_rel, rel_quad)
        all_ok = all_ok and ok_disc and ok_tot

        int_drude_acc += int_drude_r
        int_inter_acc += int_inter_r
        int_tot_acc += int_tot_r
        disc_sum_acc += disc_sum_r
        rhs_acc += rhs_r
        fin_win_acc += fin_win_r

    inv_nr = 1.0 / float(n_real)
    int_tot_eV = int_tot_acc * inv_nr
    int_drude_eV = int_drude_acc * inv_nr
    int_inter_eV = int_inter_acc * inv_nr
    disc_sum_eV = disc_sum_acc * inv_nr
    rhs_eV = rhs_acc * inv_nr
    fin_win_eV = fin_win_acc * inv_nr
    tail_frac = (
        max(0.0, 1.0 - fin_win_eV / int_tot_eV)
        if abs(int_tot_eV) > 1.0e-18
        else 0.0
    )

    passed = bool(
        all_ok
        and max_h_err < 1.0e-12
        and max_j_err < 1.0e-12
        and max_m_err < 1.0e-12
        and max_ji_err < 1.0e-12
    )
    return PeierlsFSumReport(
        spectral_integral_S_m_eV=float(int_tot_eV),
        drude_weight_S_m_eV=float(int_drude_eV),
        interband_weight_S_m_eV=float(int_inter_eV),
        diamagnetic_rhs_S_m_eV=float(rhs_eV),
        spectral_integral_S_m_s_inv=float(int_tot_eV / HBAR_EV_S),
        diamagnetic_rhs_S_m_s_inv=float(rhs_eV / HBAR_EV_S),
        abs_err_S_m_eV=float(max_abs_err),
        rel_err=float(max_rel_err),
        max_hermiticity_err_H_eV=float(max_h_err),
        max_hermiticity_err_Mx_eV_nm2=float(max_m_err),
        n_k_evaluated=n_k_last,
        passed=passed,
        discrete_sum_S_m_eV=float(disc_sum_eV),
        discrete_rel_err=float(max_disc_rel),
        quadrature_rel_err=float(max_quad_rel),
        finite_window_integral_S_m_eV=float(fin_win_eV),
        finite_window_tail_fraction=float(tail_frac),
        max_hermiticity_err_J_eV_nm=float(max_j_err),
        max_hermiticity_err_J_inter_eV_nm=float(max_ji_err),
        n_realizations_evaluated=n_real,
        per_realization_rel_err=tuple(per_real_rel),
    )


@dataclass(frozen=True)
class UrbachFitReport:
    """Honest sub-gap exponential Urbach fit diagnostics with zero synthetic fallback."""

    urbach_energy_meV: Optional[float]
    fit_succeeded: bool
    fit_status: str
    fit_window_eV: Optional[Tuple[float, float]]
    slope_inv_eV: Optional[float]
    slope_se_inv_eV: Optional[float]
    urbach_se_meV: Optional[float]
    r_squared: Optional[float]
    rms_log_residual: Optional[float]
    dynamic_range_decades: float
    n_fit_points: int
    rising_crossing_found: bool


def _padded_gaussian_convolve(
    omega_eV: np.ndarray,
    values: np.ndarray,
    sigma_eV: float,
) -> np.ndarray:
    """Edge-padded Gaussian convolution on a uniform grid without zero-padding boundary droop."""
    y = np.asarray(values, dtype=np.float64)
    if sigma_eV <= 0.0 or omega_eV.size < 3:
        return y.copy()
    dw = float(omega_eV[1] - omega_eV[0])
    if dw <= 0.0:
        raise ValueError("omega_eV must have positive uniform spacing for convolution")
    half_w = max(4, int(math.ceil(6.0 * float(sigma_eV) / dw)))
    offsets = np.arange(-half_w, half_w + 1, dtype=np.float64) * dw
    kern = np.exp(-0.5 * (offsets / float(sigma_eV)) ** 2)
    kern /= float(np.sum(kern))
    padded = np.pad(y, (half_w, half_w), mode="edge")
    conv = np.convolve(padded, kern, mode="valid")
    return np.asarray(conv, dtype=np.float64)


def extract_urbach_and_cutoff_honest(
    omega_eV: np.ndarray,
    alpha_inter_cm1: np.ndarray,
    *,
    bright_edge_ref_eV: Optional[float] = None,
) -> Tuple[float, Optional[float], Optional[float], float, UrbachFitReport]:
    """Extract bright interband 50% onset and honest exponential Urbach tail on a single consistent grid.

    Never returns a synthetic ``gamma`` fallback or artificial 2 meV floor: if no rising
    50% crossing or genuine multi-point exponential sub-gap tail exists, returns ``None``.
    """
    w = np.asarray(omega_eV, dtype=np.float64)
    a = np.asarray(alpha_inter_cm1, dtype=np.float64)
    if w.ndim != 1 or a.ndim != 1 or w.size != a.size or w.size < 4:
        empty_rep = UrbachFitReport(
            urbach_energy_meV=None,
            fit_succeeded=False,
            fit_status="invalid_or_too_short_grid",
            fit_window_eV=None,
            slope_inv_eV=None,
            slope_se_inv_eV=None,
            urbach_se_meV=None,
            r_squared=None,
            rms_log_residual=None,
            dynamic_range_decades=0.0,
            n_fit_points=0,
            rising_crossing_found=False,
        )
        return 0.0, None, None, 0.0, empty_rep

    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(a))):
        raise ValueError("Non-finite entries passed to extract_urbach_and_cutoff_honest")

    order = np.argsort(w)
    w = w[order]
    a = a[order]

    global_peak = float(np.max(a))
    if global_peak <= 1.0e-9:
        no_bright = UrbachFitReport(
            urbach_energy_meV=None,
            fit_succeeded=False,
            fit_status="no_bright_interband_spectrum",
            fit_window_eV=None,
            slope_inv_eV=None,
            slope_se_inv_eV=None,
            urbach_se_meV=None,
            r_squared=None,
            rms_log_residual=None,
            dynamic_range_decades=0.0,
            n_fit_points=0,
            rising_crossing_found=False,
        )
        return float(max(0.0, global_peak)), None, None, 0.0, no_bright

    # Locate the first prominent bright interband band-edge peak (>= 20% of global interband max)
    bright_thresh = 0.20 * global_peak
    peak_idx: Optional[int] = None
    if bright_edge_ref_eV is not None and math.isfinite(bright_edge_ref_eV) and bright_edge_ref_eV > 0.0:
        e_lo_search = 0.72 * float(bright_edge_ref_eV)
        e_hi_search = float(bright_edge_ref_eV) + 0.35
        win_indices = np.flatnonzero((w >= e_lo_search) & (w <= e_hi_search))
        if win_indices.size >= 3 and float(np.max(a[win_indices])) >= bright_thresh:
            for idx_w in win_indices:
                ii = int(idx_w)
                if 0 < ii < w.size - 1 and a[ii] >= bright_thresh and a[ii] >= a[ii - 1] and a[ii] >= a[ii + 1]:
                    peak_idx = ii
                    break
            if peak_idx is None:
                cand = int(win_indices[int(np.argmax(a[win_indices]))])
                if a[cand] >= bright_thresh:
                    peak_idx = cand

    if peak_idx is None:
        for ii in range(1, w.size - 1):
            if a[ii] >= bright_thresh and a[ii] >= a[ii - 1] and a[ii] >= a[ii + 1] and a[ii] > a[0] * (1.0 + 1.0e-3):
                peak_idx = ii
                break
        if peak_idx is None:
            peak_idx = int(np.argmax(a))

    edge_peak_alpha = float(a[peak_idx])
    half_target = 0.5 * edge_peak_alpha

    # Require an actual rising crossing from < half_target up to >= half_target on [0, peak_idx]
    crossing_idx: Optional[int] = None
    e50: Optional[float] = None
    if peak_idx >= 1 and float(np.min(a[: peak_idx + 1])) < half_target * (1.0 - 1.0e-6):
        # Pick the last upward crossing below peak_idx associated with the main rising edge,
        # or first upward crossing from below if monotonic
        for idx in range(1, peak_idx + 1):
            a_lo = float(a[idx - 1])
            a_hi = float(a[idx])
            if a_lo < half_target <= a_hi:
                denom = a_hi - a_lo
                frac = (half_target - a_lo) / denom if denom > 0.0 else 0.0
                e50 = float(w[idx - 1] + frac * (w[idx] - w[idx - 1]))
                crossing_idx = idx
                break

    if e50 is None or crossing_idx is None or e50 <= 0.0:
        no_cross = UrbachFitReport(
            urbach_energy_meV=None,
            fit_succeeded=False,
            fit_status="no_rising_50pct_crossing",
            fit_window_eV=None,
            slope_inv_eV=None,
            slope_se_inv_eV=None,
            urbach_se_meV=None,
            r_squared=None,
            rms_log_residual=None,
            dynamic_range_decades=0.0,
            n_fit_points=0,
            rising_crossing_found=False,
        )
        return global_peak, None, None, 0.0, no_cross

    lambda_c_um = float(HC_EV_UM / e50)

    # Identify strictly monotonic sub-gap rising region below 20% of edge_peak_alpha
    a_hi_fit = 0.20 * edge_peak_alpha
    a_lo_fit = max(1.0e-4 * edge_peak_alpha, 1.0e-12)

    i_hi = crossing_idx - 1
    while i_hi >= 0 and float(a[i_hi]) > a_hi_fit:
        i_hi -= 1

    if i_hi < 4 or float(a[i_hi]) <= a_lo_fit:
        no_win = UrbachFitReport(
            urbach_energy_meV=None,
            fit_succeeded=False,
            fit_status="insufficient_subgap_points",
            fit_window_eV=None,
            slope_inv_eV=None,
            slope_se_inv_eV=None,
            urbach_se_meV=None,
            r_squared=None,
            rms_log_residual=None,
            dynamic_range_decades=0.0,
            n_fit_points=0,
            rising_crossing_found=True,
        )
        return global_peak, e50, lambda_c_um, half_target, no_win

    i_lo = i_hi
    while i_lo > 0:
        prev_a = float(a[i_lo - 1])
        curr_a = float(a[i_lo])
        if prev_a <= a_lo_fit or prev_a <= 0.0:
            break
        # Stop immediately if absorption fails strict monotonic decay downward (e.g. parasite peak or valley)
        if prev_a >= curr_a * (1.0 - 1.0e-7):
            break
        i_lo -= 1

    e_sub = w[i_lo : i_hi + 1]
    a_sub = a[i_lo : i_hi + 1]
    n_pts = int(e_sub.size)
    if n_pts < 6:
        dyn_dec = float(math.log10(max(float(a_sub[-1]) / max(float(a_sub[0]), 1.0e-300), 1.0))) if n_pts >= 2 else 0.0
        short_rep = UrbachFitReport(
            urbach_energy_meV=None,
            fit_succeeded=False,
            fit_status="insufficient_monotonic_points",
            fit_window_eV=(float(e_sub[0]), float(e_sub[-1])) if n_pts >= 2 else None,
            slope_inv_eV=None,
            slope_se_inv_eV=None,
            urbach_se_meV=None,
            r_squared=None,
            rms_log_residual=None,
            dynamic_range_decades=dyn_dec,
            n_fit_points=n_pts,
            rising_crossing_found=True,
        )
        return global_peak, e50, lambda_c_um, half_target, short_rep

    ln_a = np.log(a_sub)
    delta_ln = float(ln_a[-1] - ln_a[0])
    dyn_decades = delta_ln / math.log(10.0)
    win_tuple = (float(e_sub[0]), float(e_sub[-1]))

    # Require >= 2.0 e-folds (~0.87 decades) of monotonic dynamic range
    if delta_ln < 2.0:
        low_dyn = UrbachFitReport(
            urbach_energy_meV=None,
            fit_succeeded=False,
            fit_status="insufficient_monotonic_dynamic_range",
            fit_window_eV=win_tuple,
            slope_inv_eV=None,
            slope_se_inv_eV=None,
            urbach_se_meV=None,
            r_squared=None,
            rms_log_residual=None,
            dynamic_range_decades=float(dyn_decades),
            n_fit_points=n_pts,
            rising_crossing_found=True,
        )
        return global_peak, e50, lambda_c_um, half_target, low_dyn

    e_mean = float(np.mean(e_sub))
    y_mean = float(np.mean(ln_a))
    de = e_sub - e_mean
    dy = ln_a - y_mean
    s_xx = float(np.sum(de * de))
    s_yy = float(np.sum(dy * dy))
    if s_xx <= 0.0 or s_yy <= 0.0:
        deg_rep = UrbachFitReport(
            urbach_energy_meV=None,
            fit_succeeded=False,
            fit_status="degenerate_fit_support",
            fit_window_eV=win_tuple,
            slope_inv_eV=None,
            slope_se_inv_eV=None,
            urbach_se_meV=None,
            r_squared=None,
            rms_log_residual=None,
            dynamic_range_decades=float(dyn_decades),
            n_fit_points=n_pts,
            rising_crossing_found=True,
        )
        return global_peak, e50, lambda_c_um, half_target, deg_rep

    slope = float(np.sum(de * dy) / s_xx)
    intercept = y_mean - slope * e_mean
    resid = ln_a - (intercept + slope * e_sub)
    ss_res = float(np.sum(resid * resid))
    r_sq = float(1.0 - ss_res / s_yy)
    rms_res = float(math.sqrt(ss_res / float(n_pts)))
    dof = max(1, n_pts - 2)
    slope_se = float(math.sqrt((ss_res / float(dof)) / s_xx))

    # Split-half slope consistency gate: rejects curved Gaussian tails, parasite shoulders, and shelves
    mid_pt = n_pts // 2
    split_consistent = True
    if mid_pt >= 3 and (n_pts - mid_pt) >= 3 and slope > 0.0:
        e_lo_h, y_lo_h = e_sub[:mid_pt], ln_a[:mid_pt]
        e_hi_h, y_hi_h = e_sub[mid_pt:], ln_a[mid_pt:]
        sxx_lo = float(np.sum((e_lo_h - np.mean(e_lo_h)) ** 2))
        sxx_hi = float(np.sum((e_hi_h - np.mean(e_hi_h)) ** 2))
        if sxx_lo > 0.0 and sxx_hi > 0.0:
            sl_lo = float(np.sum((e_lo_h - np.mean(e_lo_h)) * (y_lo_h - np.mean(y_lo_h))) / sxx_lo)
            sl_hi = float(np.sum((e_hi_h - np.mean(e_hi_h)) * (y_hi_h - np.mean(y_hi_h))) / sxx_hi)
            if sl_lo <= 0.0 or sl_hi <= 0.0 or abs(sl_lo - sl_hi) / slope > 0.25:
                split_consistent = False

    if (
        slope <= 0.0
        or r_sq < 0.985
        or rms_res > 0.14
        or (slope_se / max(slope, 1.0e-30)) > 0.08
        or not split_consistent
    ):
        bad_fit = UrbachFitReport(
            urbach_energy_meV=None,
            fit_succeeded=False,
            fit_status="non_exponential_tail_rejected",
            fit_window_eV=win_tuple,
            slope_inv_eV=float(slope),
            slope_se_inv_eV=float(slope_se),
            urbach_se_meV=None,
            r_squared=float(r_sq),
            rms_log_residual=float(rms_res),
            dynamic_range_decades=float(dyn_decades),
            n_fit_points=n_pts,
            rising_crossing_found=True,
        )
        return global_peak, e50, lambda_c_um, half_target, bad_fit

    eu_meV = 1000.0 / slope
    eu_se_meV = 1000.0 * slope_se / (slope * slope)
    ok_rep = UrbachFitReport(
        urbach_energy_meV=float(eu_meV),
        fit_succeeded=True,
        fit_status="valid_exponential_fit",
        fit_window_eV=win_tuple,
        slope_inv_eV=float(slope),
        slope_se_inv_eV=float(slope_se),
        urbach_se_meV=float(eu_se_meV),
        r_squared=float(r_sq),
        rms_log_residual=float(rms_res),
        dynamic_range_decades=float(dyn_decades),
        n_fit_points=n_pts,
        rising_crossing_found=True,
    )
    return global_peak, e50, lambda_c_um, half_target, ok_rep


@dataclass(frozen=True)
class SuperlatticeTransportReport:
    """Complete electrical, localization, percolation, and IR optical report for a CQD superlattice."""

    spec: SuperlatticeQualitySpec
    material_source: str
    material_doi: str
    pitch_nm: float
    dot_packing_fraction: float
    single_dot_gap_eV: float
    effective_gap_eV: float
    cbm_eV: float
    vbm_eV: float
    fermi_level_eV: float
    charge_neutrality_residual_e: float
    conduction_miniband_width_eV: float
    valence_miniband_width_eV: float
    t_c_nominal_eV: float
    t_v_nominal_eV: float
    size_polydispersity_sigma_Ec_eV: float
    size_polydispersity_sigma_Ev_eV: float
    size_polydispersity_sigma_Eg_eV: float
    trap_energy_eV: float
    coulomb_charging_energy_eV: float
    scattering_time_fs: float
    eta_dc_eV: float
    electron_density_cm3: float
    hole_density_cm3: float
    trapped_charge_density_cm3: float
    trap_drift_factor: float
    coherent_conductivity_S_m: float
    hopping_conductivity_S_m: float
    dc_conductivity_S_m: float
    coherent_mobility_cm2_Vs: float
    hopping_mobility_cm2_Vs: float
    effective_mobility_cm2_Vs: float
    electron_mobility_cm2_Vs: float
    hole_mobility_cm2_Vs: float
    mean_band_edge_ipr: float
    delocalization_fraction: float
    transport_regime: str
    eps_eff_static: float
    eps_eff_optical: float
    refractive_index_eff: float
    local_field_factor_sq: float
    cutoff_energy_50pct_eV: Optional[float]
    cutoff_wavelength_um: Optional[float]
    peak_absorption_cm1: float
    absorption_at_cutoff_cm1: float
    urbach_energy_meV: Optional[float]
    max_hermiticity_err_H_eV: float
    max_hermiticity_err_Mx_eV_nm2: float
    kirchhoff_joule_vs_flux_rel_err: float
    kirchhoff_max_kcl_residual_A: float
    peierls_f_sum: PeierlsFSumReport
    photon_energy_grid_eV: Tuple[float, ...]
    wavelength_grid_um: Tuple[float, ...]
    sigma_re_spectrum_S_m: Tuple[float, ...]
    alpha_spectrum_cm1: Tuple[float, ...]
    # Explicit physical separation, conservation & validity fields
    single_dot_quasiparticle_gap_eV: float = 0.0
    single_dot_optical_gap_eV: float = 0.0
    single_dot_exciton_binding_eV: float = 0.0
    quasiparticle_gap_eV: float = 0.0
    optical_gap_eV: float = 0.0
    band_overlap_or_inversion: bool = False
    neutrality_satisfied: bool = True
    requested_excess_charge_e: float = 0.0
    achieved_excess_charge_e: float = 0.0
    unrepresented_charge_e: float = 0.0
    trap_species: str = "acceptor"
    trapped_electron_density_cm3: float = 0.0
    trapped_hole_density_cm3: float = 0.0
    electron_coherent_conductivity_S_m: float = 0.0
    hole_coherent_conductivity_S_m: float = 0.0
    electron_hopping_conductivity_S_m: float = 0.0
    hole_hopping_conductivity_S_m: float = 0.0
    weighted_coherent_conductivity_S_m: float = 0.0
    weighted_hopping_conductivity_S_m: float = 0.0
    electron_dc_conductivity_S_m: float = 0.0
    hole_dc_conductivity_S_m: float = 0.0
    coherence_weight_electron: float = 0.0
    coherence_weight_hole: float = 0.0
    winding_coupling_c_eV: float = 0.0
    winding_coupling_v_eV: float = 0.0
    free_carrier_mobility_cm2_Vs: float = 0.0
    free_electron_mobility_cm2_Vs: float = 0.0
    free_hole_mobility_cm2_Vs: float = 0.0
    drift_electron_mobility_cm2_Vs: float = 0.0
    drift_hole_mobility_cm2_Vs: float = 0.0
    dose_mobility_cm2_Vs: Optional[float] = None
    f_sum_converged: bool = True
    max_hermiticity_err_J_eV_nm: float = 0.0
    max_hermiticity_err_J_inter_eV_nm: float = 0.0
    kirchhoff_normalized_kcl_residual: float = 0.0
    kirchhoff_detailed_balance_max_asym_S: float = 0.0
    kirchhoff_detailed_balance_max_log_asym: float = 0.0
    kirchhoff_max_condition_number: float = 1.0
    per_realization_kirchhoff: Tuple[KirchhoffPercolationReport, ...] = ()
    urbach_fit: Optional[UrbachFitReport] = None
    alpha_interband_spectrum_cm1: Tuple[float, ...] = ()
    alpha_trap_spectrum_cm1: Tuple[float, ...] = ()
    alpha_intramanifold_spectrum_cm1: Tuple[float, ...] = ()
    alpha_drude_spectrum_cm1: Tuple[float, ...] = ()
    resolved_interband_edge_std_eV: float = 0.0
    validity_flags: Tuple[str, ...] = ()
    active_caps_and_floors: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    out_of_domain: bool = False

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["spec"] = self.spec.to_dict()
        return payload

    def to_photodiode_tcad_handoff(self) -> Dict[str, Any]:
        """Serialize clean JSON-ready microscopic parameters for photodiode TCAD.

        Fails closed (raises ValueError) if the run is out of physical domain, violates
        charge neutrality against the unclipped request, exhibits band overlap/inversion,
        or fails production-mesh Peierls f-sum convergence.
        """
        kirchhoff_nonfinite = (
            ("kirchhoff_nonfinite_diagnostic" in self.validity_flags)
            or (not math.isfinite(self.kirchhoff_max_kcl_residual_A))
            or (not math.isfinite(self.dc_conductivity_S_m))
            or (not math.isfinite(self.effective_mobility_cm2_Vs))
        )
        kirchhoff_kcl_bad = (
            (not math.isfinite(self.kirchhoff_normalized_kcl_residual))
            or self.kirchhoff_normalized_kcl_residual > 1.0e-5
            or ("kirchhoff_kcl_nonconserving" in self.validity_flags)
        )
        kirchhoff_jf_bad = (
            (not math.isfinite(self.kirchhoff_joule_vs_flux_rel_err))
            or self.kirchhoff_joule_vs_flux_rel_err > 1.0e-4
            or ("kirchhoff_joule_flux_mismatch" in self.validity_flags)
        )
        if (
            self.out_of_domain
            or not self.neutrality_satisfied
            or self.band_overlap_or_inversion
            or not self.f_sum_converged
            or kirchhoff_nonfinite
            or kirchhoff_kcl_bad
            or kirchhoff_jf_bad
        ):
            raise ValueError(
                "Refusing to export photodiode TCAD handoff for out-of-domain or unconverged transport state: "
                f"out_of_domain={self.out_of_domain}, neutrality_satisfied={self.neutrality_satisfied}, "
                f"band_overlap_or_inversion={self.band_overlap_or_inversion}, "
                f"f_sum_converged={self.f_sum_converged}, "
                f"kirchhoff_normalized_kcl_residual={self.kirchhoff_normalized_kcl_residual}, "
                f"kirchhoff_joule_vs_flux_rel_err={self.kirchhoff_joule_vs_flux_rel_err}, "
                f"validity_flags={self.validity_flags}"
            )
        handoff: Dict[str, Any] = {
            "schema_version": "kane3d.photodiode_tcad_handoff.v1.0.0",
            "kane3d_version": str(KANE3D_VERSION),
            "material": self.spec.material,
            "material_source": self.material_source,
            "material_doi": self.material_doi,
            "lattice_topology": self.spec.lattice_topology,
            "transport_regime": self.transport_regime,
            "validity": {
                "out_of_domain": bool(self.out_of_domain),
                "neutrality_satisfied": bool(self.neutrality_satisfied),
                "band_overlap_or_inversion": bool(self.band_overlap_or_inversion),
                "f_sum_converged": bool(self.f_sum_converged),
                "validity_flags": list(self.validity_flags),
                "active_caps_and_floors": dict(self.active_caps_and_floors),
            },
            "geometry_nm": {
                "core_diameter_nm": float(self.spec.core_diameter_nm),
                "neck_diameter_nm": float(self.spec.neck_diameter_nm),
                "ligand_length_nm": float(self.spec.ligand_length_nm),
                "pitch_nm": float(self.pitch_nm),
                "dot_packing_fraction": float(self.dot_packing_fraction),
            },
            "band_structure_eV": {
                "single_dot_gap_eV": float(self.single_dot_gap_eV),
                "single_dot_quasiparticle_gap_eV": float(self.single_dot_quasiparticle_gap_eV),
                "single_dot_optical_gap_eV": float(self.single_dot_optical_gap_eV),
                "single_dot_exciton_binding_eV": float(self.single_dot_exciton_binding_eV),
                "quasiparticle_gap_eV": float(self.quasiparticle_gap_eV),
                "optical_gap_eV": float(self.optical_gap_eV),
                "effective_gap_eV": float(self.effective_gap_eV),
                "cbm_eV": float(self.cbm_eV),
                "vbm_eV": float(self.vbm_eV),
                "fermi_level_eV": float(self.fermi_level_eV),
                "conduction_miniband_width_eV": float(self.conduction_miniband_width_eV),
                "valence_miniband_width_eV": float(self.valence_miniband_width_eV),
                "t_c_nominal_eV": float(self.t_c_nominal_eV),
                "t_v_nominal_eV": float(self.t_v_nominal_eV),
                "winding_coupling_c_eV": float(self.winding_coupling_c_eV),
                "winding_coupling_v_eV": float(self.winding_coupling_v_eV),
                "coulomb_charging_energy_eV": float(self.coulomb_charging_energy_eV),
                "size_polydispersity_sigma_Eg_eV": float(self.size_polydispersity_sigma_Eg_eV),
                "trap_energy_eV": float(self.trap_energy_eV),
                "trap_species": str(self.trap_species),
            },
            "electrical_transport": {
                "temperature_K": float(self.spec.temperature_K),
                "doping_cm3": float(self.spec.doping_cm3),
                "trap_density_cm3": float(self.spec.trap_density_cm3),
                "neutrality_satisfied": bool(self.neutrality_satisfied),
                "unrepresented_charge_e": float(self.unrepresented_charge_e),
                "electron_density_cm3": float(self.electron_density_cm3),
                "hole_density_cm3": float(self.hole_density_cm3),
                "trapped_charge_density_cm3": float(self.trapped_charge_density_cm3),
                "trapped_electron_density_cm3": float(self.trapped_electron_density_cm3),
                "trapped_hole_density_cm3": float(self.trapped_hole_density_cm3),
                "dc_conductivity_S_m": float(self.dc_conductivity_S_m),
                "dc_conductivity_S_cm": float(0.01 * self.dc_conductivity_S_m),
                "electron_dc_conductivity_S_m": float(self.electron_dc_conductivity_S_m),
                "hole_dc_conductivity_S_m": float(self.hole_dc_conductivity_S_m),
                "coherent_conductivity_S_m": float(self.coherent_conductivity_S_m),
                "hopping_conductivity_S_m": float(self.hopping_conductivity_S_m),
                "electron_hopping_conductivity_S_m": float(self.electron_hopping_conductivity_S_m),
                "hole_hopping_conductivity_S_m": float(self.hole_hopping_conductivity_S_m),
                "coherence_weight_electron": float(self.coherence_weight_electron),
                "coherence_weight_hole": float(self.coherence_weight_hole),
                "coherent_mobility_cm2_Vs": float(self.coherent_mobility_cm2_Vs),
                "hopping_mobility_cm2_Vs": float(self.hopping_mobility_cm2_Vs),
                "free_carrier_mobility_cm2_Vs": float(self.free_carrier_mobility_cm2_Vs),
                "free_electron_mobility_cm2_Vs": float(self.free_electron_mobility_cm2_Vs),
                "free_hole_mobility_cm2_Vs": float(self.free_hole_mobility_cm2_Vs),
                "effective_mobility_cm2_Vs": float(self.effective_mobility_cm2_Vs),
                "electron_mobility_cm2_Vs": float(self.electron_mobility_cm2_Vs),
                "hole_mobility_cm2_Vs": float(self.hole_mobility_cm2_Vs),
                "dose_mobility_cm2_Vs": float(self.dose_mobility_cm2_Vs) if self.dose_mobility_cm2_Vs is not None else None,
                "trap_drift_factor": float(self.trap_drift_factor),
                "mean_band_edge_ipr": float(self.mean_band_edge_ipr),
                "delocalization_fraction": float(self.delocalization_fraction),
                "scattering_time_fs": float(self.scattering_time_fs),
            },
            "dielectric_and_ir_optics": {
                "eps_eff_static": float(self.eps_eff_static),
                "eps_eff_optical": float(self.eps_eff_optical),
                "refractive_index_eff": float(self.refractive_index_eff),
                "local_field_factor_sq": float(self.local_field_factor_sq),
                "cutoff_energy_50pct_eV": float(self.cutoff_energy_50pct_eV) if self.cutoff_energy_50pct_eV is not None else None,
                "cutoff_wavelength_um": float(self.cutoff_wavelength_um) if self.cutoff_wavelength_um is not None else None,
                "peak_absorption_cm1": float(self.peak_absorption_cm1),
                "absorption_at_cutoff_cm1": float(self.absorption_at_cutoff_cm1),
                "urbach_energy_meV": float(self.urbach_energy_meV) if self.urbach_energy_meV is not None else None,
                "urbach_fit": asdict(self.urbach_fit) if self.urbach_fit is not None else None,
                "peierls_f_sum_rel_err": float(self.peierls_f_sum.rel_err),
                "f_sum_converged": bool(self.f_sum_converged),
                "photon_energy_grid_eV": [float(x) for x in self.photon_energy_grid_eV],
                "wavelength_grid_um": [float(x) for x in self.wavelength_grid_um],
                "sigma_re_spectrum_S_m": [float(x) for x in self.sigma_re_spectrum_S_m],
                "alpha_spectrum_cm1": [float(x) for x in self.alpha_spectrum_cm1],
                "alpha_interband_spectrum_cm1": [float(x) for x in self.alpha_interband_spectrum_cm1],
                "alpha_trap_spectrum_cm1": [float(x) for x in self.alpha_trap_spectrum_cm1],
                "alpha_intramanifold_spectrum_cm1": [float(x) for x in self.alpha_intramanifold_spectrum_cm1],
            },
            "quality_spec": self.spec.to_dict(),
        }
        # Guarantee strict JSON serializability without NaN/Inf
        json.dumps(handoff, allow_nan=False)
        return handoff


def solve_cqd_superlattice_transport(
    spec: SuperlatticeQualitySpec,
    *,
    photon_energy_grid_eV: Optional[np.ndarray] = None,
) -> SuperlatticeTransportReport:
    """Run the ensemble-averaged disordered 3D/2D CQD electrical & IR optoelectronic engine."""
    if not isinstance(spec, SuperlatticeQualitySpec):
        raise ValueError("spec must be a SuperlatticeQualitySpec instance")

    mat = get_cqd_material_baseline(spec.material)
    dot_base = compute_single_dot_band_edges(spec)
    couplings = compute_interdot_couplings(spec)
    pitch_nm, _, f_dot, _, _ = _compute_pitch_and_packing_detailed(spec)

    eps_eff_opt = complex(solve_bruggeman_dielectric(f_dot, mat.eps_inf, spec.kappa_matrix)).real
    eps_eff_stat = complex(solve_bruggeman_dielectric(f_dot, mat.eps_static, spec.kappa_matrix)).real
    n_eff = math.sqrt(eps_eff_opt)
    lf_sq = compute_spherical_local_field_factor_sq(mat.eps_inf, eps_eff_opt)

    tau_fs = (
        spec.scattering_time_fs
        if spec.scattering_time_fs is not None
        else compute_cqd_scattering_time_fs(spec.material, spec.core_diameter_nm, spec.temperature_K)
    )
    eta_dc_eV = HBAR_EV_FS / tau_fs
    t_k = spec.temperature_K

    # Pure homogeneous thermal/phonon lineshape width (ZERO static disorder double-counting)
    gamma_hom_eV = max(
        0.007,
        mat.deformation_urbach_scale_eV * (0.35 + 0.65 * (t_k / 300.0)),
    )

    if photon_energy_grid_eV is None:
        e_max_grid = max(1.8, 2.4 * dot_base["e_gap_dot_eV"] + 0.45)
        e_min_grid = max(0.005, 0.05 * dot_base["e_gap_dot_eV"])
        omega_grid = np.linspace(e_min_grid, e_max_grid, 560, dtype=np.float64)
    else:
        omega_grid = np.asarray(photon_energy_grid_eV, dtype=np.float64)
        if (
            omega_grid.ndim != 1
            or omega_grid.size < 4
            or not np.all(np.isfinite(omega_grid))
            or np.any(omega_grid <= 0.0)
        ):
            raise ValueError("photon_energy_grid_eV must be a 1D array of >= 4 finite positive energies")

    coord_map = {"simple_cubic_3d": 6, "square_2d": 4, "honeycomb_2d": 3}
    z_coord = float(coord_map[spec.lattice_topology])

    n_real = spec.n_disorder_realizations
    cbm_acc = 0.0
    vbm_acc = 0.0
    bw_c_acc = 0.0
    bw_v_acc = 0.0
    ef_acc = 0.0
    neut_res_max = 0.0
    all_neutrality_ok = True
    req_excess_acc = 0.0
    ach_excess_acc = 0.0
    unrep_charge_acc = 0.0
    any_band_inverted = False

    n_elec_acc = 0.0
    n_hole_acc = 0.0
    n_trap_e_acc = 0.0
    n_trap_h_acc = 0.0

    sigma_coh_e_raw_acc = 0.0
    sigma_coh_h_raw_acc = 0.0
    sigma_hop_e_raw_acc = 0.0
    sigma_hop_h_raw_acc = 0.0
    sigma_coh_e_eff_acc = 0.0
    sigma_coh_h_eff_acc = 0.0
    sigma_hop_e_eff_acc = 0.0
    sigma_hop_h_eff_acc = 0.0

    w_coh_e_acc = 0.0
    w_coh_h_acc = 0.0
    t_wind_c_acc = 0.0
    t_wind_v_acc = 0.0
    ipr_acc = 0.0
    deloc_acc = 0.0
    ec_charge_acc = 0.0

    max_h_err = 0.0
    max_j_err = 0.0
    max_m_err = 0.0
    max_ji_err = 0.0
    max_jf_err = 0.0
    max_kcl_res = 0.0
    max_norm_kcl = 0.0
    max_db_asym_S = 0.0
    max_db_log_asym = 0.0
    max_kirch_cond = 1.0
    kirchhoff_nonfinite_detected = False
    kirchhoff_kcl_nonfinite_detected = False
    kirchhoff_jf_nonfinite_detected = False
    kirch_reports: List[KirchhoffPercolationReport] = []

    # Production-mesh per-realization Peierls f-sum accumulators
    fsum_int_drude_acc = 0.0
    fsum_int_inter_acc = 0.0
    fsum_int_tot_acc = 0.0
    fsum_disc_acc = 0.0
    fsum_rhs_acc = 0.0
    fsum_fin_win_acc = 0.0
    fsum_max_abs_err = 0.0
    fsum_max_rel_err = 0.0
    fsum_max_disc_rel = 0.0
    fsum_max_quad_rel = 0.0
    fsum_all_ok = True
    fsum_per_real_rel: List[float] = []
    n_k_prod_last = 0

    sigma_drude_bare_acc = np.zeros_like(omega_grid)
    sigma_interband_bare_acc = np.zeros_like(omega_grid)
    sigma_trap_bare_acc = np.zeros_like(omega_grid)
    sigma_intramanifold_bare_acc = np.zeros_like(omega_grid)
    vc_de_ensemble: List[np.ndarray] = []
    vc_wt_ensemble: List[np.ndarray] = []

    merged_caps: Dict[str, Dict[str, Any]] = {}
    first_tb: Optional[SupercellTBInstance] = None

    for r_idx in range(n_real):
        tb = assemble_disordered_superlattice_tb(spec, realization_index=r_idx)
        if r_idx == 0:
            first_tb = tb
        for k_cap, v_cap in tb.cap_diagnostics.items():
            if k_cap not in merged_caps:
                merged_caps[k_cap] = dict(v_cap)
            else:
                merged_caps[k_cap]["out_of_domain"] = bool(
                    merged_caps[k_cap].get("out_of_domain", False) or v_cap.get("out_of_domain", False)
                )

        k_mesh = _build_twist_k_mesh(tb, n_k_twist=spec.n_k_twist, shifted_baldereschi=True)
        n_k = int(k_mesh.shape[0])
        n_k_prod_last = n_k
        g_deg = float(tb.degeneracy_factor)

        evals_k: List[np.ndarray] = []
        evecs_k: List[np.ndarray] = []
        dmat_k: List[np.ndarray] = []
        mx_k: List[np.ndarray] = []
        val_idx_k: List[np.ndarray] = []
        cond_idx_k: List[np.ndarray] = []
        trap_idx_k: List[np.ndarray] = []
        ipr_k: List[np.ndarray] = []

        n_d = tb.n_dots
        m_tr = tb.n_trap_orbitals

        for kv in k_mesh:
            H, dH_dkx, Mx, dH_inter = tb.evaluate_bloch(kv)
            if tb.n_orbitals > 0:
                max_h_err = max(max_h_err, float(np.max(np.abs(H - H.conj().T))))
                max_j_err = max(max_j_err, float(np.max(np.abs(dH_dkx - dH_dkx.conj().T))))
                max_m_err = max(max_m_err, float(np.max(np.abs(Mx - Mx.conj().T))))
                max_ji_err = max(max_ji_err, float(np.max(np.abs(dH_inter - dH_inter.conj().T))))
            ev, vecs, d_mat = _diagonalize_aligned_velocity(H, dH_dkx, tb=tb, k_vec_nm_inv=kv)
            v_sel, c_sel, t_sel, ipr_st, inv_flag = _partition_eigenstates_with_character(tb, kv, ev, vecs)
            if inv_flag:
                any_band_inverted = True
            evals_k.append(ev)
            evecs_k.append(vecs)
            dmat_k.append(d_mat)
            mx_k.append(Mx)
            val_idx_k.append(v_sel)
            cond_idx_k.append(c_sel)
            trap_idx_k.append(t_sel)
            ipr_k.append(ipr_st)

        all_evals = np.asarray(evals_k, dtype=np.float64)
        neut_r = _solve_charge_neutrality_detailed(
            all_evals,
            tb,
            val_idx_k=val_idx_k,
            cond_idx_k=cond_idx_k,
            trap_idx_k=trap_idx_k,
        )
        ef_r = neut_r.fermi_level_eV
        ef_acc += ef_r
        neut_res_max = max(neut_res_max, neut_r.charge_neutrality_residual_e)
        all_neutrality_ok = all_neutrality_ok and neut_r.neutrality_satisfied
        req_excess_acc += neut_r.requested_excess_charge_e
        ach_excess_acc += neut_r.achieved_excess_charge_e
        unrep_charge_acc += neut_r.unrepresented_charge_e

        val_evals = np.asarray([all_evals[ik][val_idx_k[ik]] for ik in range(n_k)], dtype=np.float64)
        cond_evals = np.asarray([all_evals[ik][cond_idx_k[ik]] for ik in range(n_k)], dtype=np.float64)
        vbm_r = float(np.max(val_evals))
        cbm_r = float(np.min(cond_evals))
        if cbm_r <= vbm_r:
            any_band_inverted = True
        vbm_acc += vbm_r
        cbm_acc += cbm_r

        # Periodic x-winding effective bond couplings & true kinetic miniband widths
        t_wind_c_r = _compute_periodic_x_winding_coupling_eV(tb, channel="c")
        t_wind_v_r = _compute_periodic_x_winding_coupling_eV(tb, channel="v")
        t_wind_c_acc += t_wind_c_r
        t_wind_v_acc += t_wind_v_r

        if all(b.t_c_eV == 0.0 for b in tb.bonds):
            bw_c_r = 0.0
        elif n_d == 1 and n_k == 1:
            bw_c_r = 2.0 * z_coord * t_wind_c_r
        else:
            ec_on_sorted = np.sort(tb.dot_ec_eV)
            delta_kin_c = np.sort(cond_evals, axis=1) - ec_on_sorted[None, :]
            bw_c_r = max(0.0, float(np.max(delta_kin_c) - np.min(delta_kin_c)))

        if all(b.t_v_eV == 0.0 for b in tb.bonds):
            bw_v_r = 0.0
        elif n_d == 1 and n_k == 1:
            bw_v_r = 2.0 * z_coord * t_wind_v_r
        else:
            ev_on_sorted = np.sort(tb.dot_ev_eV)
            delta_kin_v = np.sort(val_evals, axis=1) - ev_on_sorted[None, :]
            bw_v_r = max(0.0, float(np.max(delta_kin_v) - np.min(delta_kin_v)))

        bw_c_acc += bw_c_r
        bw_v_acc += bw_v_r

        # Overflow/underflow-safe carrier and trapped charge densities [cm^-3]
        vol_cm3 = tb.cell_volume_nm3 * 1.0e-21
        f_cond = _fermi_dirac(cond_evals, ef_r, t_k)
        vac_val = _fermi_vacancy(val_evals, ef_r, t_k)
        n_elec_cell = g_deg * float(np.mean(np.sum(f_cond, axis=1)))
        n_hole_cell = g_deg * float(np.mean(np.sum(vac_val, axis=1)))
        n_elec_r = n_elec_cell / vol_cm3
        n_hole_r = n_hole_cell / vol_cm3

        f0_tr = float(tb.trap_charge_reference)
        if m_tr > 0:
            trap_evals = np.asarray([all_evals[ik][trap_idx_k[ik]] for ik in range(n_k)], dtype=np.float64)
            f_tr_exp = _fermi_dirac(trap_evals, ef_r, t_k)
            vac_tr_exp = _fermi_vacancy(trap_evals, ef_r, t_k)
            n_tr_exp_occ = (g_deg * float(np.mean(np.sum(f_tr_exp, axis=1)))) / vol_cm3
            n_tr_exp_vac = (g_deg * float(np.mean(np.sum(vac_tr_exp, axis=1)))) / vol_cm3
        else:
            n_tr_exp_occ = 0.0
            n_tr_exp_vac = 0.0

        e_tr_nom_arr = np.array([tb.nominal_trap_energy_eV], dtype=np.float64)
        f_tr_res = float(_fermi_dirac(e_tr_nom_arr, ef_r, t_k)[0])
        vac_tr_res = float(_fermi_vacancy(e_tr_nom_arr, ef_r, t_k)[0])
        n_trap_e_r = (1.0 - f0_tr) * (n_tr_exp_occ + tb.residual_trap_density_cm3 * f_tr_res)
        n_trap_h_r = f0_tr * (n_tr_exp_vac + tb.residual_trap_density_cm3 * vac_tr_res)

        n_elec_acc += n_elec_r
        n_hole_acc += n_hole_r
        n_trap_e_acc += n_trap_e_r
        n_trap_h_acc += n_trap_h_r

        # TBC-averaged coherent Boltzmann-Kubo miniband DC conductivity using exact Hellmann-Feynman d_full
        pref_dc = SIGMA_PREFACTOR_S_M / tb.cell_volume_nm3
        lor_0 = 1.0 / (math.pi * eta_dc_eV)
        sig_coh_e_k = 0.0
        sig_coh_h_k = 0.0
        ipr_c_k = 0.0
        ipr_v_k = 0.0

        drude_ac_k = 0.0
        diamag_ac_k = 0.0
        de_vc_list: List[np.ndarray] = []
        wt_vc_list: List[np.ndarray] = []
        de_tr_list: List[np.ndarray] = []
        wt_tr_list: List[np.ndarray] = []
        de_im_list: List[np.ndarray] = []
        wt_im_list: List[np.ndarray] = []
        max_de_r = 0.5

        for ik in range(n_k):
            ev = all_evals[ik]
            vecs = evecs_k[ik]
            d_full = dmat_k[ik]
            Mx = mx_k[ik]
            ipr_states = ipr_k[ik]
            f_all = _fermi_dirac(ev, ef_r, t_k)
            mdf_all = _minus_dfermi_de(ev, ef_r, t_k)

            mx_diag = np.real(np.einsum("in,ij,jn->n", vecs.conj(), Mx, vecs))
            diamag_ac_k += g_deg * float(np.sum(f_all * mx_diag))

            c_idx = cond_idx_k[ik]
            ev_c = ev[c_idx]
            mdf_c_k = mdf_all[c_idx]
            d_c = d_full[np.ix_(c_idx, c_idx)]
            intra_c = np.abs(ev_c[None, :] - ev_c[:, None]) <= DEG_TOL_EV
            mdf_c_pair = 0.5 * (mdf_c_k[:, None] + mdf_c_k[None, :])
            sig_coh_e_k += pref_dc * g_deg * lor_0 * float(np.sum(mdf_c_pair[intra_c] * (np.abs(d_c[intra_c]) ** 2)))

            v_idx = val_idx_k[ik]
            ev_v = ev[v_idx]
            mdf_v_k = mdf_all[v_idx]
            d_v = d_full[np.ix_(v_idx, v_idx)]
            intra_v = np.abs(ev_v[None, :] - ev_v[:, None]) <= DEG_TOL_EV
            mdf_v_pair = 0.5 * (mdf_v_k[:, None] + mdf_v_k[None, :])
            sig_coh_h_k += pref_dc * g_deg * lor_0 * float(np.sum(mdf_v_pair[intra_v] * (np.abs(d_v[intra_v]) ** 2)))

            n_edge = min(4, n_d)
            ipr_c_k += float(np.mean(ipr_states[c_idx[:n_edge]]))
            ipr_v_k += float(np.mean(ipr_states[v_idx[-n_edge:]]))

            # Disjoint AC Kubo-Greenwood transition projection: interband (V<->C), trap, intramanifold (V<->V or C<->C)
            de_full = ev[None, :] - ev[:, None]
            d_abs2 = np.abs(d_full) ** 2
            intra_m = np.abs(de_full) <= DEG_TOL_EV
            mdf_p = 0.5 * (mdf_all[:, None] + mdf_all[None, :])
            drude_ac_k += g_deg * float(np.sum(mdf_p[intra_m] * d_abs2[intra_m]))

            inter_m = de_full > DEG_TOL_EV
            if np.any(inter_m):
                t_idx = trap_idx_k[ik]
                chan = np.zeros(tb.n_orbitals, dtype=np.int8)
                chan[v_idx] = 1
                chan[c_idx] = 2
                if t_idx.size > 0:
                    chan[t_idx] = 3
                c_row = chan[:, None]
                c_col = chan[None, :]

                fn_d_mat = f_all[:, None] - f_all[None, :]

                vc_mask = inter_m & (((c_row == 1) & (c_col == 2)) | ((c_row == 2) & (c_col == 1)))
                if np.any(vc_mask):
                    de_p = de_full[vc_mask]
                    wt_p = (g_deg / float(n_k)) * (fn_d_mat[vc_mask] / de_p) * d_abs2[vc_mask]
                    keep = np.abs(wt_p) > 1.0e-26
                    if np.any(keep):
                        de_vc_list.append(de_p[keep])
                        wt_vc_list.append(wt_p[keep])
                        max_de_r = max(max_de_r, float(np.max(de_p[keep])))

                tr_mask = inter_m & ((c_row == 3) | (c_col == 3))
                if np.any(tr_mask):
                    de_p = de_full[tr_mask]
                    wt_p = (g_deg / float(n_k)) * (fn_d_mat[tr_mask] / de_p) * d_abs2[tr_mask]
                    keep = np.abs(wt_p) > 1.0e-26
                    if np.any(keep):
                        de_tr_list.append(de_p[keep])
                        wt_tr_list.append(wt_p[keep])
                        max_de_r = max(max_de_r, float(np.max(de_p[keep])))

                im_mask = inter_m & (((c_row == 1) & (c_col == 1)) | ((c_row == 2) & (c_col == 2)))
                if np.any(im_mask):
                    de_p = de_full[im_mask]
                    wt_p = (g_deg / float(n_k)) * (fn_d_mat[im_mask] / de_p) * d_abs2[im_mask]
                    keep = np.abs(wt_p) > 1.0e-26
                    if np.any(keep):
                        de_im_list.append(de_p[keep])
                        wt_im_list.append(wt_p[keep])
                        max_de_r = max(max_de_r, float(np.max(de_p[keep])))

        sig_coh_e_r = (sig_coh_e_k / float(n_k)) if n_elec_cell > 0.0 else 0.0
        sig_coh_h_r = (sig_coh_h_k / float(n_k)) if n_hole_cell > 0.0 else 0.0

        mean_ipr_c_r = ipr_c_k / float(n_k)
        mean_ipr_v_r = ipr_v_k / float(n_k)
        if n_d > 1:
            pr_c = 1.0 / max(mean_ipr_c_r, 1.0 / float(n_d))
            pr_v = 1.0 / max(mean_ipr_v_r, 1.0 / float(n_d))
            deloc_c_r = float(np.clip((pr_c - 1.0) / float(n_d - 1), 0.0, 1.0))
            deloc_v_r = float(np.clip((pr_v - 1.0) / float(n_d - 1), 0.0, 1.0))
        else:
            deloc_c_r = 1.0 if t_wind_c_r > 0.0 else 0.0
            deloc_v_r = 1.0 if t_wind_v_r > 0.0 else 0.0

        if (n_elec_r + n_hole_r) > 0.0:
            mean_ipr_r = (n_elec_r * mean_ipr_c_r + n_hole_r * mean_ipr_v_r) / (n_elec_r + n_hole_r)
            deloc_r = (n_elec_r * deloc_c_r + n_hole_r * deloc_v_r) / (n_elec_r + n_hole_r)
        else:
            mean_ipr_r = 0.5 * (mean_ipr_c_r + mean_ipr_v_r)
            deloc_r = 0.5 * (deloc_c_r + deloc_v_r)
        ipr_acc += mean_ipr_r
        deloc_acc += deloc_r

        # Separate electron & hole Kirchhoff Miller-Abrahams hopping networks
        kirch = solve_kirchhoff_miller_abrahams_network(
            tb,
            ef_r,
            eps_eff_stat,
            target_free_electrons_cell=n_elec_cell,
            target_free_holes_cell=n_hole_cell,
        )
        kirch_reports.append(kirch)
        ec_r = kirch.coulomb_charging_energy_eV
        ec_charge_acc += ec_r

        kcl_vals_r = (
            float(kirch.normalized_kcl_residual),
            float(kirch.max_nodal_kcl_residual_A),
            float(getattr(kirch, "electron_normalized_kcl_residual", 0.0)),
            float(getattr(kirch, "hole_normalized_kcl_residual", 0.0)),
            float(getattr(kirch, "kcl_residual_rel", 0.0)),
        )
        jf_vals_r = (
            float(kirch.joule_vs_flux_rel_err),
            float(getattr(kirch, "electron_joule_vs_flux_rel_err", 0.0)),
            float(getattr(kirch, "hole_joule_vs_flux_rel_err", 0.0)),
            float(getattr(kirch, "joule_flux_rel_err", 0.0)),
        )
        other_kirch_vals_r = (
            float(kirch.hopping_conductivity_S_m),
            float(kirch.electron_hopping_conductivity_S_m),
            float(kirch.hole_hopping_conductivity_S_m),
            float(kirch.coulomb_charging_energy_eV),
            float(kirch.detailed_balance_max_asym_S),
            float(kirch.detailed_balance_max_log_asym),
            float(kirch.max_condition_number),
            float(sig_coh_e_r),
            float(sig_coh_h_r),
        )
        if not all(math.isfinite(v) for v in kcl_vals_r):
            kirchhoff_kcl_nonfinite_detected = True
            kirchhoff_nonfinite_detected = True
        if not all(math.isfinite(v) for v in jf_vals_r):
            kirchhoff_jf_nonfinite_detected = True
            kirchhoff_nonfinite_detected = True
        if bool(getattr(kirch, "kirchhoff_nonfinite_detected", False)) or not all(
            math.isfinite(v) for v in other_kirch_vals_r
        ):
            kirchhoff_nonfinite_detected = True

        max_jf_err = _nonfinite_to_inf_max(max_jf_err, *jf_vals_r)
        max_kcl_res = _nonfinite_to_inf_max(max_kcl_res, float(kirch.max_nodal_kcl_residual_A))
        max_norm_kcl = _nonfinite_to_inf_max(
            max_norm_kcl,
            float(kirch.normalized_kcl_residual),
            float(getattr(kirch, "electron_normalized_kcl_residual", 0.0)),
            float(getattr(kirch, "hole_normalized_kcl_residual", 0.0)),
            float(getattr(kirch, "kcl_residual_rel", 0.0)),
        )
        max_db_asym_S = _nonfinite_to_inf_max(max_db_asym_S, float(kirch.detailed_balance_max_asym_S))
        max_db_log_asym = _nonfinite_to_inf_max(max_db_log_asym, float(kirch.detailed_balance_max_log_asym))
        max_kirch_cond = _nonfinite_to_inf_max(max_kirch_cond, float(kirch.max_condition_number))

        # Symmetric carrier-resolved coherent crossover weights from true periodic winding connectivity
        w_wind_c_r = 2.0 * z_coord * t_wind_c_r
        w_wind_v_r = 2.0 * z_coord * t_wind_v_r
        sig_ec_eff = max(float(np.std(tb.dot_ec_eV)), dot_base["sigma_Ec_eV"])
        sig_ev_eff = max(float(np.std(tb.dot_ev_eV)), dot_base["sigma_Ev_eV"])
        w_coh_e_r = (
            float(np.clip(deloc_c_r * (w_wind_c_r / (w_wind_c_r + 2.0 * sig_ec_eff + 0.65 * ec_r)), 0.0, 1.0))
            if w_wind_c_r > 0.0
            else 0.0
        )
        w_coh_h_r = (
            float(np.clip(deloc_v_r * (w_wind_v_r / (w_wind_v_r + 2.0 * sig_ev_eff + 0.65 * ec_r)), 0.0, 1.0))
            if w_wind_v_r > 0.0
            else 0.0
        )
        w_coh_e_acc += w_coh_e_r
        w_coh_h_acc += w_coh_h_r

        sig_hop_e_r = kirch.electron_hopping_conductivity_S_m
        sig_hop_h_r = kirch.hole_hopping_conductivity_S_m

        sigma_coh_e_raw_acc += sig_coh_e_r
        sigma_coh_h_raw_acc += sig_coh_h_r
        sigma_hop_e_raw_acc += sig_hop_e_r
        sigma_hop_h_raw_acc += sig_hop_h_r

        sigma_coh_e_eff_acc += w_coh_e_r * sig_coh_e_r
        sigma_coh_h_eff_acc += w_coh_h_r * sig_coh_h_r
        sigma_hop_e_eff_acc += (1.0 - w_coh_e_r) * sig_hop_e_r
        sigma_hop_h_eff_acc += (1.0 - w_coh_h_r) * sig_hop_h_r

        # Separated bare AC optical channels on omega_grid (ZERO disorder re-convolution)
        de_vc_r = np.concatenate(de_vc_list) if de_vc_list else np.empty(0, dtype=np.float64)
        wt_vc_r = np.concatenate(wt_vc_list) if wt_vc_list else np.empty(0, dtype=np.float64)
        de_tr_r = np.concatenate(de_tr_list) if de_tr_list else np.empty(0, dtype=np.float64)
        wt_tr_r = np.concatenate(wt_tr_list) if wt_tr_list else np.empty(0, dtype=np.float64)
        de_im_r = np.concatenate(de_im_list) if de_im_list else np.empty(0, dtype=np.float64)
        wt_im_r = np.concatenate(wt_im_list) if wt_im_list else np.empty(0, dtype=np.float64)

        if de_vc_r.size > 0:
            vc_de_ensemble.append(de_vc_r)
            vc_wt_ensemble.append(wt_vc_r * (1.0 / float(n_real)))

        drude_mean_r = drude_ac_k / float(n_k)
        diamag_mean_r = diamag_ac_k / float(n_k)

        _, sig_drude_r, sig_vc_r = _evaluate_bare_ac_conductivity_on_grid(
            omega_grid,
            drude_sum_eV_nm2=drude_mean_r,
            trans_de_eV=de_vc_r,
            trans_weight_eV_nm2=wt_vc_r,
            eta_dc_eV=eta_dc_eV,
            gamma_inter_eV=gamma_hom_eV,
            cell_volume_nm3=tb.cell_volume_nm3,
            interband_lineshape="sech_urbach",
        )
        _, _, sig_tr_r = _evaluate_bare_ac_conductivity_on_grid(
            omega_grid,
            drude_sum_eV_nm2=0.0,
            trans_de_eV=de_tr_r,
            trans_weight_eV_nm2=wt_tr_r,
            eta_dc_eV=eta_dc_eV,
            gamma_inter_eV=gamma_hom_eV,
            cell_volume_nm3=tb.cell_volume_nm3,
            interband_lineshape="sech_urbach",
        )
        _, _, sig_im_r = _evaluate_bare_ac_conductivity_on_grid(
            omega_grid,
            drude_sum_eV_nm2=0.0,
            trans_de_eV=de_im_r,
            trans_weight_eV_nm2=wt_im_r,
            eta_dc_eV=eta_dc_eV,
            gamma_inter_eV=gamma_hom_eV,
            cell_volume_nm3=tb.cell_volume_nm3,
            interband_lineshape="sech_urbach",
        )
        sigma_drude_bare_acc += sig_drude_r
        sigma_interband_bare_acc += sig_vc_r
        sigma_trap_bare_acc += sig_tr_r
        sigma_intramanifold_bare_acc += sig_im_r

        # Per-realization production-mesh Peierls f-sum check
        all_de_r = np.concatenate([arr for arr in (de_vc_r, de_tr_r, de_im_r) if arr.size > 0]) if (
            de_vc_r.size + de_tr_r.size + de_im_r.size > 0
        ) else np.empty(0, dtype=np.float64)
        all_wt_r = np.concatenate([arr for arr in (wt_vc_r, wt_tr_r, wt_im_r) if arr.size > 0]) if (
            wt_vc_r.size + wt_tr_r.size + wt_im_r.size > 0
        ) else np.empty(0, dtype=np.float64)

        disc_sum_r = pref_dc * (0.5 * drude_mean_r + float(np.sum(all_wt_r)))
        rhs_r = 0.5 * pref_dc * diamag_mean_r

        e_cut_r = max_de_r + 30.0 * max(gamma_hom_eV, eta_dc_eV)
        g1_r = np.linspace(0.0, min(6.0 * eta_dc_eV, 0.25 * e_cut_r), 600, endpoint=False)
        g2_r = np.linspace(g1_r[-1] if g1_r.size else 0.0, e_cut_r, 1600, endpoint=False)
        g3_r = np.geomspace(e_cut_r, max(1.0e5, 2.0e5 * eta_dc_eV), 600)
        quad_omega = np.unique(np.concatenate([g1_r, g2_r, g3_r]))
        sig_q_tot, sig_q_drude, sig_q_inter = _evaluate_bare_ac_conductivity_on_grid(
            quad_omega,
            drude_sum_eV_nm2=drude_mean_r,
            trans_de_eV=all_de_r,
            trans_weight_eV_nm2=all_wt_r,
            eta_dc_eV=eta_dc_eV,
            gamma_inter_eV=gamma_hom_eV,
            cell_volume_nm3=tb.cell_volume_nm3,
            interband_lineshape="sech_urbach",
        )
        int_drude_r = float(np.trapezoid(sig_q_drude, quad_omega))
        int_inter_r = float(np.trapezoid(sig_q_inter, quad_omega))
        int_tot_r = float(np.trapezoid(sig_q_tot, quad_omega))
        fin_win_r = float(np.trapezoid(sig_drude_r + sig_vc_r + sig_tr_r + sig_im_r, omega_grid))

        abs_d, rel_d, ok_d = _f_sum_error_and_gate(disc_sum_r, rhs_r, tol_rel=1.0e-4)
        abs_t, rel_t, ok_t = _f_sum_error_and_gate(int_tot_r, rhs_r, tol_rel=1.0e-4)
        _, rel_q, _ = _f_sum_error_and_gate(int_tot_r, disc_sum_r, tol_rel=1.0e-4)

        rel_worst_r = max(rel_d, rel_t)
        fsum_per_real_rel.append(float(rel_worst_r))
        fsum_max_abs_err = max(fsum_max_abs_err, abs_d, abs_t)
        fsum_max_rel_err = max(fsum_max_rel_err, rel_worst_r)
        fsum_max_disc_rel = max(fsum_max_disc_rel, rel_d)
        fsum_max_quad_rel = max(fsum_max_quad_rel, rel_q)
        fsum_all_ok = fsum_all_ok and ok_d and ok_t
        fsum_int_drude_acc += int_drude_r
        fsum_int_inter_acc += int_inter_r
        fsum_int_tot_acc += int_tot_r
        fsum_disc_acc += disc_sum_r
        fsum_rhs_acc += rhs_r
        fsum_fin_win_acc += fin_win_r

    assert first_tb is not None
    inv_nr = 1.0 / float(n_real)
    cbm_mean = cbm_acc * inv_nr
    vbm_mean = vbm_acc * inv_nr
    qp_gap_eV = float(cbm_mean - vbm_mean)
    if qp_gap_eV <= 0.0:
        any_band_inverted = True

    e_exc_dot = float(dot_base["e_exciton_binding_dot_eV"])
    # Screen intra-dot exciton attraction in coupled film by eps_inf / max(eps_eff_opt, eps_inf)
    # and delocalization attenuation so single-dot limit matches e_optical_gap_dot_eV
    deloc_mean = deloc_acc * inv_nr
    eff_exc_eV = e_exc_dot * (1.0 - 0.5 * deloc_mean)
    raw_opt_gap_eV = qp_gap_eV - eff_exc_eV
    opt_gap_eV = max(0.0, raw_opt_gap_eV)
    if raw_opt_gap_eV < 0.0:
        merged_caps["superlattice_optical_gap_nonpositive_clamped"] = {
            "raw_value": float(raw_opt_gap_eV),
            "applied_value": 0.0,
            "out_of_domain": True,
        }
    eff_gap = qp_gap_eV

    bw_c_mean = bw_c_acc * inv_nr
    bw_v_mean = bw_v_acc * inv_nr
    ef_mean = ef_acc * inv_nr
    req_excess_mean = req_excess_acc * inv_nr
    ach_excess_mean = ach_excess_acc * inv_nr
    unrep_charge_mean = unrep_charge_acc * inv_nr

    n_elec_mean = n_elec_acc * inv_nr
    n_hole_mean = n_hole_acc * inv_nr
    n_trap_e_mean = n_trap_e_acc * inv_nr
    n_trap_h_mean = n_trap_h_acc * inv_nr
    n_trap_tot_mean = n_trap_e_mean + n_trap_h_mean

    sigma_coh_e_raw = sigma_coh_e_raw_acc * inv_nr
    sigma_coh_h_raw = sigma_coh_h_raw_acc * inv_nr
    sigma_coh_raw = sigma_coh_e_raw + sigma_coh_h_raw

    sigma_hop_e_raw = sigma_hop_e_raw_acc * inv_nr
    sigma_hop_h_raw = sigma_hop_h_raw_acc * inv_nr
    sigma_hop_raw = sigma_hop_e_raw + sigma_hop_h_raw

    sigma_coh_e_eff = sigma_coh_e_eff_acc * inv_nr
    sigma_coh_h_eff = sigma_coh_h_eff_acc * inv_nr
    sigma_hop_e_eff = sigma_hop_e_eff_acc * inv_nr
    sigma_hop_h_eff = sigma_hop_h_eff_acc * inv_nr

    weighted_coh_S_m = sigma_coh_e_eff + sigma_coh_h_eff
    weighted_hop_S_m = sigma_hop_e_eff + sigma_hop_h_eff
    sigma_dc_e_S_m = sigma_coh_e_eff + sigma_hop_e_eff
    sigma_dc_h_S_m = sigma_coh_h_eff + sigma_hop_h_eff
    total_dc_cond_S_m = sigma_dc_e_S_m + sigma_dc_h_S_m

    w_coh_e_mean = w_coh_e_acc * inv_nr
    w_coh_h_mean = w_coh_h_acc * inv_nr
    t_wind_c_mean = t_wind_c_acc * inv_nr
    t_wind_v_mean = t_wind_v_acc * inv_nr
    ipr_mean = ipr_acc * inv_nr
    ec_charge_mean = ec_charge_acc * inv_nr

    # Separated screened film optical spectra [S/m] and [cm^-1]
    scale_alpha = (ALPHA_PREFACTOR_CM1_PER_S_M / n_eff) * lf_sq
    sigma_drude_bare_mean = sigma_drude_bare_acc * inv_nr
    sigma_vc_bare_mean = sigma_interband_bare_acc * inv_nr
    sigma_tr_bare_mean = sigma_trap_bare_acc * inv_nr
    sigma_im_bare_mean = sigma_intramanifold_bare_acc * inv_nr
    sigma_tot_bare_mean = sigma_drude_bare_mean + sigma_vc_bare_mean + sigma_tr_bare_mean + sigma_im_bare_mean

    sigma_film_S_m = lf_sq * sigma_tot_bare_mean
    alpha_cm1 = (ALPHA_PREFACTOR_CM1_PER_S_M / n_eff) * sigma_film_S_m
    alpha_interband_cm1 = scale_alpha * sigma_vc_bare_mean
    alpha_trap_cm1 = scale_alpha * sigma_tr_bare_mean
    alpha_intramanifold_cm1 = scale_alpha * sigma_im_bare_mean
    alpha_drude_cm1 = scale_alpha * sigma_drude_bare_mean

    # Bright interband edge reference & resolved disorder variance from sampled H transitions
    bright_edge_ref: Optional[float] = None
    resolved_vc_std_eV = 0.0
    if vc_de_ensemble:
        vc_de_all = np.concatenate(vc_de_ensemble)
        vc_wt_all = np.concatenate(vc_wt_ensemble)
        pos_vc = vc_wt_all > 0.0
        if np.any(pos_vc):
            de_pos_vc = vc_de_all[pos_vc]
            wt_pos_vc = vc_wt_all[pos_vc]
            max_w_vc = float(np.max(wt_pos_vc))
            bright_m = wt_pos_vc >= 1.0e-3 * max_w_vc
            if np.any(bright_m):
                bright_edge_ref = float(np.min(de_pos_vc[bright_m]))
                edge_band_m = bright_m & (de_pos_vc <= bright_edge_ref + 0.18)
                if int(np.sum(edge_band_m)) >= 2:
                    w_eb = wt_pos_vc[edge_band_m]
                    e_eb = de_pos_vc[edge_band_m]
                    w_sum = float(np.sum(w_eb))
                    if w_sum > 0.0:
                        mu_eb = float(np.sum(w_eb * e_eb) / w_sum)
                        resolved_vc_std_eV = float(math.sqrt(max(0.0, float(np.sum(w_eb * ((e_eb - mu_eb) ** 2)) / w_sum))))

    _, e50_eV, lambda_c_um, alpha_50, urbach_rep = extract_urbach_and_cutoff_honest(
        omega_grid,
        alpha_interband_cm1,
        bright_edge_ref_eV=bright_edge_ref,
    )
    peak_alpha = float(np.max(alpha_cm1))
    urbach_meV = urbach_rep.urbach_energy_meV

    # Conserving multiple-trapping drift factor & carrier-resolved mobilities (ZERO duplicate penalty)
    n_free_tot = n_elec_mean + n_hole_mean
    n_tot_e = n_elec_mean + n_trap_e_mean
    n_tot_h = n_hole_mean + n_trap_h_mean
    n_tot_all = n_free_tot + n_trap_tot_mean

    trap_drift_factor = float(n_free_tot / n_tot_all) if n_tot_all > 0.0 else 1.0

    def _safe_mobility_cm2_Vs(sigma_S_m_val: float, density_cm3_val: float) -> float:
        if not math.isfinite(sigma_S_m_val) or not math.isfinite(density_cm3_val):
            return float("inf")
        if density_cm3_val > 0.0 and sigma_S_m_val > 0.0:
            return (1.0e-2 * sigma_S_m_val) / (E_CHARGE_C * density_cm3_val)
        return 0.0

    mu_free_e = _safe_mobility_cm2_Vs(sigma_dc_e_S_m, n_elec_mean)
    mu_free_h = _safe_mobility_cm2_Vs(sigma_dc_h_S_m, n_hole_mean)
    mu_free_tot = _safe_mobility_cm2_Vs(total_dc_cond_S_m, n_free_tot)

    mu_drift_e = _safe_mobility_cm2_Vs(sigma_dc_e_S_m, n_tot_e)
    mu_drift_h = _safe_mobility_cm2_Vs(sigma_dc_h_S_m, n_tot_h)
    mu_eff = _safe_mobility_cm2_Vs(total_dc_cond_S_m, n_tot_all)

    mu_coh = _safe_mobility_cm2_Vs(sigma_coh_raw, n_free_tot)
    mu_hop = _safe_mobility_cm2_Vs(sigma_hop_raw, n_free_tot)
    mu_dose: Optional[float] = (
        float(_safe_mobility_cm2_Vs(total_dc_cond_S_m, abs(spec.doping_cm3)))
        if abs(spec.doping_cm3) > 0.0
        else None
    )

    # Regime classification governed strictly by physical winding & localization (unnecked invariant)
    if total_dc_cond_S_m > 0.0:
        w_coh_dom = (sigma_dc_e_S_m * w_coh_e_mean + sigma_dc_h_S_m * w_coh_h_mean) / total_dc_cond_S_m
    else:
        w_coh_dom = 0.5 * (w_coh_e_mean + w_coh_h_mean)

    w_wind_c_mean = 2.0 * z_coord * t_wind_c_mean
    w_wind_v_mean = 2.0 * z_coord * t_wind_v_mean
    if n_free_tot > 0.0:
        dom_wind_bw = (n_elec_mean * w_wind_c_mean + n_hole_mean * w_wind_v_mean) / n_free_tot
        dom_sigma_e = (n_elec_mean * dot_base["sigma_Ec_eV"] + n_hole_mean * dot_base["sigma_Ev_eV"]) / n_free_tot
    else:
        dom_wind_bw = max(w_wind_c_mean, w_wind_v_mean)
        dom_sigma_e = 0.5 * (dot_base["sigma_Ec_eV"] + dot_base["sigma_Ev_eV"])

    if spec.trap_density_cm3 > 0.0 and trap_drift_factor < 0.20:
        regime = "trap_pinned_insulator"
    elif (
        w_coh_dom >= 0.42
        and dom_wind_bw >= 1.05 * (dom_sigma_e + 0.5 * ec_charge_mean)
        and weighted_coh_S_m >= weighted_hop_S_m
    ):
        regime = "coherent_miniband"
    elif (
        w_coh_dom >= 0.12
        and dom_wind_bw >= 0.35 * (dom_sigma_e + 0.5 * ec_charge_mean)
    ):
        regime = "weak_localization_crossover"
    else:
        regime = "percolative_hopping"

    # Production-mesh Peierls f-sum report across all realizations
    fsum_int_tot_mean = fsum_int_tot_acc * inv_nr
    fsum_int_drude_mean = fsum_int_drude_acc * inv_nr
    fsum_int_inter_mean = fsum_int_inter_acc * inv_nr
    fsum_disc_mean = fsum_disc_acc * inv_nr
    fsum_rhs_mean = fsum_rhs_acc * inv_nr
    fsum_fin_mean = fsum_fin_win_acc * inv_nr
    fsum_tail_frac = (
        max(0.0, 1.0 - fsum_fin_mean / fsum_int_tot_mean)
        if abs(fsum_int_tot_mean) > 1.0e-18
        else 0.0
    )
    f_sum_converged = bool(
        fsum_all_ok
        and max_h_err < 1.0e-12
        and max_j_err < 1.0e-12
        and max_m_err < 1.0e-12
        and max_ji_err < 1.0e-12
    )
    f_sum_rep = PeierlsFSumReport(
        spectral_integral_S_m_eV=float(fsum_int_tot_mean),
        drude_weight_S_m_eV=float(fsum_int_drude_mean),
        interband_weight_S_m_eV=float(fsum_int_inter_mean),
        diamagnetic_rhs_S_m_eV=float(fsum_rhs_mean),
        spectral_integral_S_m_s_inv=float(fsum_int_tot_mean / HBAR_EV_S),
        diamagnetic_rhs_S_m_s_inv=float(fsum_rhs_mean / HBAR_EV_S),
        abs_err_S_m_eV=float(fsum_max_abs_err),
        rel_err=float(fsum_max_rel_err),
        max_hermiticity_err_H_eV=float(max_h_err),
        max_hermiticity_err_Mx_eV_nm2=float(max_m_err),
        n_k_evaluated=n_k_prod_last,
        passed=f_sum_converged,
        discrete_sum_S_m_eV=float(fsum_disc_mean),
        discrete_rel_err=float(fsum_max_disc_rel),
        quadrature_rel_err=float(fsum_max_quad_rel),
        finite_window_integral_S_m_eV=float(fsum_fin_mean),
        finite_window_tail_fraction=float(fsum_tail_frac),
        max_hermiticity_err_J_eV_nm=float(max_j_err),
        max_hermiticity_err_J_inter_eV_nm=float(max_ji_err),
        n_realizations_evaluated=n_real,
        per_realization_rel_err=tuple(fsum_per_real_rel),
    )

    if not all_neutrality_ok:
        merged_caps["charge_neutrality_out_of_capacity"] = {
            "raw_value": float(req_excess_mean),
            "applied_value": float(ach_excess_mean),
            "unrepresented_charge_e": float(unrep_charge_mean),
            "out_of_domain": True,
        }
    if any_band_inverted:
        merged_caps["band_overlap_or_inversion"] = {
            "raw_value": float(qp_gap_eV),
            "applied_value": float(qp_gap_eV),
            "out_of_domain": True,
        }
    if not f_sum_converged:
        merged_caps["peierls_f_sum_unconverged"] = {
            "raw_value": float(fsum_max_rel_err),
            "applied_value": 1.0e-4,
            "out_of_domain": False,
        }
    cond_or_mob_nonfinite = not all(
        math.isfinite(v)
        for v in (
            total_dc_cond_S_m,
            sigma_coh_raw,
            sigma_hop_raw,
            mu_eff,
            mu_drift_e,
            mu_drift_h,
        )
    )
    kirchhoff_nonfinite = bool(
        kirchhoff_nonfinite_detected
        or kirchhoff_kcl_nonfinite_detected
        or kirchhoff_jf_nonfinite_detected
        or cond_or_mob_nonfinite
        or (not math.isfinite(max_norm_kcl))
        or (not math.isfinite(max_kcl_res))
        or (not math.isfinite(max_jf_err))
    )
    kirchhoff_kcl_bad = (
        kirchhoff_kcl_nonfinite_detected
        or (not math.isfinite(max_norm_kcl))
        or (not math.isfinite(max_kcl_res))
        or (max_norm_kcl > 1.0e-5)
    )
    kirchhoff_jf_bad = (
        kirchhoff_jf_nonfinite_detected
        or (not math.isfinite(max_jf_err))
        or (max_jf_err > 1.0e-4)
    )
    if kirchhoff_nonfinite:
        merged_caps["kirchhoff_nonfinite_diagnostic"] = {
            "raw_value": None,
            "applied_value": 0.0,
            "out_of_domain": True,
        }
    if kirchhoff_kcl_bad:
        merged_caps["kirchhoff_kcl_nonconserving"] = {
            "raw_value": float(max_norm_kcl) if math.isfinite(max_norm_kcl) else None,
            "applied_value": 1.0e-5,
            "out_of_domain": True,
        }
    if kirchhoff_jf_bad:
        merged_caps["kirchhoff_joule_flux_mismatch"] = {
            "raw_value": float(max_jf_err) if math.isfinite(max_jf_err) else None,
            "applied_value": 1.0e-4,
            "out_of_domain": True,
        }
    if not urbach_rep.rising_crossing_found:
        merged_caps["optical_cutoff_crossing_unresolved"] = {
            "raw_value": float(omega_grid[0]),
            "applied_value": float(omega_grid[-1]),
            "out_of_domain": False,
        }

    validity_flags = tuple(sorted(merged_caps.keys()))
    out_of_domain = bool(
        any(bool(v.get("out_of_domain", False)) for v in merged_caps.values())
        or not all_neutrality_ok
        or any_band_inverted
        or kirchhoff_nonfinite
        or kirchhoff_kcl_bad
        or kirchhoff_jf_bad
    )

    wavelength_um = HC_EV_UM / omega_grid
    return SuperlatticeTransportReport(
        spec=spec,
        material_source=mat.source,
        material_doi=mat.doi,
        pitch_nm=float(pitch_nm),
        dot_packing_fraction=float(f_dot),
        single_dot_gap_eV=float(dot_base["e_gap_dot_eV"]),
        effective_gap_eV=float(eff_gap),
        cbm_eV=float(cbm_mean),
        vbm_eV=float(vbm_mean),
        fermi_level_eV=float(ef_mean),
        charge_neutrality_residual_e=float(neut_res_max),
        conduction_miniband_width_eV=float(bw_c_mean),
        valence_miniband_width_eV=float(bw_v_mean),
        t_c_nominal_eV=float(couplings["t_c_intact_eV"]),
        t_v_nominal_eV=float(couplings["t_v_intact_eV"]),
        size_polydispersity_sigma_Ec_eV=float(dot_base["sigma_Ec_eV"]),
        size_polydispersity_sigma_Ev_eV=float(dot_base["sigma_Ev_eV"]),
        size_polydispersity_sigma_Eg_eV=float(dot_base["sigma_Eg_eV"]),
        trap_energy_eV=float(first_tb.nominal_trap_energy_eV),
        coulomb_charging_energy_eV=float(ec_charge_mean),
        scattering_time_fs=float(tau_fs),
        eta_dc_eV=float(eta_dc_eV),
        electron_density_cm3=float(n_elec_mean),
        hole_density_cm3=float(n_hole_mean),
        trapped_charge_density_cm3=float(n_trap_tot_mean),
        trap_drift_factor=float(trap_drift_factor),
        coherent_conductivity_S_m=float(sigma_coh_raw),
        hopping_conductivity_S_m=float(sigma_hop_raw),
        dc_conductivity_S_m=float(total_dc_cond_S_m),
        coherent_mobility_cm2_Vs=float(mu_coh),
        hopping_mobility_cm2_Vs=float(mu_hop),
        effective_mobility_cm2_Vs=float(mu_eff),
        electron_mobility_cm2_Vs=float(mu_drift_e),
        hole_mobility_cm2_Vs=float(mu_drift_h),
        mean_band_edge_ipr=float(ipr_mean),
        delocalization_fraction=float(deloc_mean),
        transport_regime=regime,
        eps_eff_static=float(eps_eff_stat),
        eps_eff_optical=float(eps_eff_opt),
        refractive_index_eff=float(n_eff),
        local_field_factor_sq=float(lf_sq),
        cutoff_energy_50pct_eV=e50_eV,
        cutoff_wavelength_um=lambda_c_um,
        peak_absorption_cm1=float(peak_alpha),
        absorption_at_cutoff_cm1=float(alpha_50),
        urbach_energy_meV=urbach_meV,
        max_hermiticity_err_H_eV=float(max_h_err),
        max_hermiticity_err_Mx_eV_nm2=float(max_m_err),
        kirchhoff_joule_vs_flux_rel_err=float(max_jf_err),
        kirchhoff_max_kcl_residual_A=float(max_kcl_res),
        peierls_f_sum=f_sum_rep,
        photon_energy_grid_eV=tuple(float(x) for x in omega_grid),
        wavelength_grid_um=tuple(float(x) for x in wavelength_um),
        sigma_re_spectrum_S_m=tuple(float(x) for x in sigma_film_S_m),
        alpha_spectrum_cm1=tuple(float(x) for x in alpha_cm1),
        single_dot_quasiparticle_gap_eV=float(dot_base["e_quasiparticle_gap_dot_eV"]),
        single_dot_optical_gap_eV=float(dot_base["e_optical_gap_dot_eV"]),
        single_dot_exciton_binding_eV=float(e_exc_dot),
        quasiparticle_gap_eV=float(qp_gap_eV),
        optical_gap_eV=float(opt_gap_eV),
        band_overlap_or_inversion=bool(any_band_inverted),
        neutrality_satisfied=bool(all_neutrality_ok),
        requested_excess_charge_e=float(req_excess_mean),
        achieved_excess_charge_e=float(ach_excess_mean),
        unrepresented_charge_e=float(unrep_charge_mean),
        trap_species=str(spec.trap_species),
        trapped_electron_density_cm3=float(n_trap_e_mean),
        trapped_hole_density_cm3=float(n_trap_h_mean),
        electron_coherent_conductivity_S_m=float(sigma_coh_e_raw),
        hole_coherent_conductivity_S_m=float(sigma_coh_h_raw),
        electron_hopping_conductivity_S_m=float(sigma_hop_e_raw),
        hole_hopping_conductivity_S_m=float(sigma_hop_h_raw),
        weighted_coherent_conductivity_S_m=float(weighted_coh_S_m),
        weighted_hopping_conductivity_S_m=float(weighted_hop_S_m),
        electron_dc_conductivity_S_m=float(sigma_dc_e_S_m),
        hole_dc_conductivity_S_m=float(sigma_dc_h_S_m),
        coherence_weight_electron=float(w_coh_e_mean),
        coherence_weight_hole=float(w_coh_h_mean),
        winding_coupling_c_eV=float(t_wind_c_mean),
        winding_coupling_v_eV=float(t_wind_v_mean),
        free_carrier_mobility_cm2_Vs=float(mu_free_tot),
        free_electron_mobility_cm2_Vs=float(mu_free_e),
        free_hole_mobility_cm2_Vs=float(mu_free_h),
        drift_electron_mobility_cm2_Vs=float(mu_drift_e),
        drift_hole_mobility_cm2_Vs=float(mu_drift_h),
        dose_mobility_cm2_Vs=mu_dose,
        f_sum_converged=f_sum_converged,
        max_hermiticity_err_J_eV_nm=float(max_j_err),
        max_hermiticity_err_J_inter_eV_nm=float(max_ji_err),
        kirchhoff_normalized_kcl_residual=float(max_norm_kcl),
        kirchhoff_detailed_balance_max_asym_S=float(max_db_asym_S),
        kirchhoff_detailed_balance_max_log_asym=float(max_db_log_asym),
        kirchhoff_max_condition_number=float(max_kirch_cond),
        per_realization_kirchhoff=tuple(kirch_reports),
        urbach_fit=urbach_rep,
        alpha_interband_spectrum_cm1=tuple(float(x) for x in alpha_interband_cm1),
        alpha_trap_spectrum_cm1=tuple(float(x) for x in alpha_trap_cm1),
        alpha_intramanifold_spectrum_cm1=tuple(float(x) for x in alpha_intramanifold_cm1),
        alpha_drude_spectrum_cm1=tuple(float(x) for x in alpha_drude_cm1),
        resolved_interband_edge_std_eV=float(resolved_vc_std_eV),
        validity_flags=validity_flags,
        active_caps_and_floors=merged_caps,
        out_of_domain=out_of_domain,
    )


__all__ = [
    "H_PLANCK_SI",
    "KB_SI",
    "HBAR_SI",
    "E_CHARGE_C",
    "SUPPORTED_CQD_MATERIALS",
    "SUPPORTED_CQD_TOPOLOGIES",
    "SUPPORTED_TRAP_SPECIES",
    "SUPPORTED_TRAP_HOST_COUPLINGS",
    "TRANSPORT_REGIMES",
    "CQDMaterialBaseline",
    "SuperlatticeQualitySpec",
    "SupercellBond",
    "SupercellTBInstance",
    "ChargeNeutralityResult",
    "KirchhoffPercolationReport",
    "PeierlsFSumReport",
    "UrbachFitReport",
    "SuperlatticeTransportReport",
    "canonicalize_cqd_material",
    "get_cqd_material_baseline",
    "solve_bruggeman_dielectric",
    "compute_spherical_local_field_factor_sq",
    "compute_cqd_scattering_time_fs",
    "compute_single_dot_band_edges",
    "compute_interdot_couplings",
    "assemble_disordered_superlattice_tb",
    "solve_kirchhoff_miller_abrahams_network",
    "verify_peierls_optical_f_sum_rule",
    "extract_urbach_and_cutoff_honest",
    "solve_cqd_superlattice_transport",
]
