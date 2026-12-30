"""Zero-dependency Python stdlib HTTP/JSON backend server for kane3d Studio.

Serves the compiled Three.js Studio bundle from ``src/kane3d/web/studio_dist``
(with clean fallbacks for ``/renders/*`` and unbuilt dev setups) alongside
JSON REST API endpoints:

- ``GET  /api/health``
- ``GET  /api/catalog``
- ``GET  /api/hardware[?device=auto|cpu|cuda:N]``
- ``POST /api/scene/parametric``
- ``POST /api/scene/upload``
- ``POST /api/simulate/preview``
- ``GET|POST /api/runs``, ``GET /api/runs/<id>``, ``POST /api/runs/<id>/cancel``
"""
from __future__ import annotations

import base64
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
from pathlib import Path
import sqlite3
import threading
import urllib.parse
import webbrowser
from typing import Any, Dict, List, Mapping, Optional, Tuple

import kane3d
from .studio_runs import RunBusy, RunStore
from kane3d.hamiltonians.materials_library import (
    ALL_MATERIAL_CARDS,
    PerovskiteSKParams,
    RocksaltSKParams,
    ZincblendeSKParams,
    get_material_card,
    list_material_cards,
    verify_bulk_bands,
)
from kane3d.web.structure_scene import (
    DEFAULT_MAX_RENDER_ATOMS,
    PRESET_SYSTEMS,
    SCENE_SCHEMA_VERSION,
    _load_archived_benchmarks,
    build_parametric_scene,
    parse_uploaded_structure,
    run_fast_preview_simulation,
)
from kane3d.system.hardware_governor import (
    ComputeDeviceProfile,
    budget_for,
    probe_compute_device,
    profile_to_dict,
)

MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024  # 25 MiB hard upload limit
DEFAULT_STUDIO_DIST: Path = Path(__file__).resolve().parent / "studio_dist"
_REPO_ROOT: Path = Path(__file__).resolve().parents[3]
_FALLBACK_RENDER_DIRS: Tuple[Path, ...] = (
    _REPO_ROOT / "studio" / "public" / "renders",
    _REPO_ROOT / "docs" / "assets" / "renders",
)

_CATALOG_LOCK = threading.Lock()
_CATALOG_CACHE: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Peer Comparison Table (12 tools: kane3d + 11 published peer codes)
# ---------------------------------------------------------------------------

PEER_COMPARISON_TOOLS: Tuple[Dict[str, Any], ...] = (
    {
        "name": f"kane3d v{kane3d.__version__}",
        "is_kane3d": True,
        "core_methodology": (
            "3D Plane-Wave Burt-Foreman 8-band Kane k·p (dense JAX + MF-FFT) + 3D FFT Eshelby strain; "
            "Zero-CSR 2-bit ZB (2-anion)/RS/Pm-3m GPU TB, B=4 void skipping, int8 Eshelby, "
            "Stoichiometric ChebFD, 4-vec Kubo, Hutch++ KB, O(sqrt(M)) adjoints, Wannier-patch/q-LoRA/3D Poisson/blind QTT"
        ),
        "target_hardware": "Single GPU (T4 / L4 / A100) + CPU workstation",
        "max_verified_scale": "GPU scaling remains unverified for this release",
        "benefits": (
            "Eliminates 3D k·p fermion doubling (<0.0005% outer-k at M=8); matrix-free stencils; "
            "19 DOI-verified cards across 3 crystal families; automated 3-loop verification & SHA-256 bundles"
        ),
        "shortcomings": (
            "Structured regular-grid stencils target zincblende, rocksalt, and cubic Pm-3m lattices; "
            "Keating VFF atomic relaxation runs on CPU at small-to-medium n"
        ),
        "license": "MIT",
        "doi": "https://github.com/taylorguo23/kane3d",
    },
    {
        "name": "kdotpy",
        "is_kane3d": False,
        "core_methodology": "1D/2D finite-difference & 3D bulk 8-band Kane k·p with magnetic fields, Landau fans, Hartree self-consistency, optics",
        "target_hardware": "CPU + CuPy GPU",
        "max_verified_scale": "1D/2D HgTe quantum wells, strips, and bulk dispersions",
        "benefits": "Gold-standard HgTe/CdTe k·p parameter calibration, magnetic-field Landau fan diagrams, and optical transitions",
        "shortcomings": "No 3D periodic plane-wave continuum nanostructures or atomistic multi-million-atom GPU tight-binding",
        "license": "GPL-3.0",
        "doi": "10.21468/SciPostPhysCodeb.47",
    },
    {
        "name": "nextnano",
        "is_kane3d": False,
        "core_methodology": "3D finite-difference/FEM 8-band k·p, 3D strain, 3D Poisson-Schrodinger, NEGF transport, CI excitons, empirical TB module",
        "target_hardware": "CPU workstation / HPC cluster",
        "max_verified_scale": "3D device heterostructures & quantum dots (10^5-10^6 grid nodes)",
        "benefits": "Mature all-in-one TCAD ecosystem with GUI, NEGF transport, and configuration-interaction excitons",
        "shortcomings": "Proprietary commercial/academic license; no zero-CSR >10^8-atom single-GPU atomistic tight-binding or JAX autodiff",
        "license": "Proprietary",
        "doi": "10.1109/TED.2007.902871",
    },
    {
        "name": "Kwant",
        "is_kane3d": False,
        "core_methodology": "Sparse tight-binding quantum transport, S-matrix/Green's functions (MUMPS), kwant.continuum discretization, CPU KPM",
        "target_hardware": "CPU (single-node / MPI MUMPS)",
        "max_verified_scale": "10^6-10^7 sparse TB sites on CPU",
        "benefits": "Flexible arbitrary lattice graphs, exact lead-attached Landauer-Buttiker scattering matrices, clean Python API",
        "shortcomings": "CPU-bound sparse matrix assembly; lacks native multi-GPU zero-CSR 3D semiconductor stencils and 3D Eshelby strain",
        "license": "BSD-2-Clause",
        "doi": "10.1088/1367-2630/16/6/063065",
    },
    {
        "name": "pybinding",
        "is_kane3d": False,
        "core_methodology": "C++-backed CSR tight-binding model builder with ARPACK, FEAST, and KPM solvers plus user-defined strain fields",
        "target_hardware": "CPU workstation",
        "max_verified_scale": "10^6-10^7 sites in CPU RAM (CSR-limited)",
        "benefits": "Fast C++ builder with expressive Python syntax for 2D materials, graphene, and strained nanoribbons",
        "shortcomings": "Explicit CSR memory bottleneck prevents >10^8-atom 3D sp3d5s* nanocrystals on single GPUs; no continuum 8-band Kane PW",
        "license": "BSD-2-Clause",
        "doi": "10.5281/zenodo.4010216",
    },
    {
        "name": "KITE",
        "is_kane3d": False,
        "core_methodology": "Matrix-free CPU Chebyshev KPM for DOS, linear/nonlinear optical conductivity, and Kubo-Bastin/Hall transport",
        "target_hardware": "Multi-core shared-memory CPU",
        "max_verified_scale": ">10^9 orbitals (2D/3D regular lattices on high-RAM CPUs)",
        "benefits": "High-accuracy Chebyshev nonlinear optics, exact Kubo-Bastin/Hall tensors, and general lattice tiling",
        "shortcomings": "CPU-only execution without GPU void-skipping block-sparse stencils, interior ChebFD eigenpairs, or continuum k·p/multiscale",
        "license": "GPL-3.0",
        "doi": "10.1098/rsos.191809",
    },
    {
        "name": "TBPLaS 2.0",
        "is_kane3d": False,
        "core_methodology": "Tight-binding propagation method (TBPM) for DOS/optics/DC conductivity, FEAST eigensolver, and Berry/Chern topology",
        "target_hardware": "Multi-core CPU / MPI clusters + NVIDIA CUDA GPUs",
        "max_verified_scale": ">10^9 orbitals (multi-node / GPU TBPM)",
        "benefits": "General arbitrary-geometry TBPM with MPI + CUDA scaling, optical spectra, and topological invariants",
        "shortcomings": "No Burt-Foreman 3D PW k·p, 2-anion B=4 void-skipping int8 Eshelby stencils, or Wannier/LoRA multiscale Poisson pipeline",
        "license": "BSD-3-Clause",
        "doi": "10.1016/j.cpc.2026.110072",
    },
    {
        "name": "GPUQT",
        "is_kane3d": False,
        "core_methodology": "GPU linear-scaling quantum transport (LSQT) via Green-Kubo velocity autocorrelation and Einstein MSD",
        "target_hardware": "NVIDIA CUDA GPU",
        "max_verified_scale": ">10^7 real-space sites on single GPU",
        "benefits": "Direct GPU transport on arbitrary MD-relaxed real-space neighbor lists (amorphous/defective carbon & 2D lattices)",
        "shortcomings": "Explicit neighbor-list memory footprint; no multi-orbital sp3d5s*+SOC semiconductor library, ChebFD, or 3D k·p",
        "license": "GPL-3.0",
        "doi": "10.1016/j.cpc.2018.04.013",
    },
    {
        "name": "NEMO 3-D",
        "is_kane3d": False,
        "core_methodology": "Matrix-free MPI sp3d5s*+SOC empirical tight-binding with atomistic Keating VFF strain and Lanczos/folded-spectrum",
        "target_hardware": "Distributed MPI HPC clusters",
        "max_verified_scale": "52M atoms (sp3d5s* electronic) / 64M atoms (Keating VFF) across HPC nodes",
        "benefits": "Pioneering million-atom sp3d5s*+SOC QD and heterostructure benchmark with atomistic VFF relaxation",
        "shortcomings": "Requires multi-node MPI cluster rather than single GPU; folded-spectrum stalls near narrow inverted gaps; legacy codebase",
        "license": "LGPL",
        "doi": "10.1109/TED.2007.902879",
    },
    {
        "name": "NEMO5",
        "is_kane3d": False,
        "core_methodology": "Parallel multiscale TCAD combining k·p, sp3d5s* tight-binding, Keating VFF, 3D Poisson-Schrodinger, and NEGF",
        "target_hardware": "Distributed MPI HPC clusters",
        "max_verified_scale": "Multi-million-atom nanowire/FinFET devices on HPC clusters",
        "benefits": "Comprehensive atomistic-to-device multiscale TCAD with phonon-coupled NEGF transport",
        "shortcomings": "Academic-restricted distribution; cluster-oriented C++/MPI stack without single-GPU zero-CSR KPM/ChebFD or JAX autodiff",
        "license": "Academic",
        "doi": "10.1109/tnano.2011.2166164",
    },
    {
        "name": "OMEN",
        "is_kane3d": False,
        "core_methodology": "Atomistic sp3d5s* ballistic and electron-phonon dissipative NEGF quantum transport with strain",
        "target_hardware": "Petascale distributed MPI + GPU supercomputers",
        "max_verified_scale": "10^5-10^6 atoms in full dissipative 3D NEGF transport",
        "benefits": "State-of-the-art dissipative open-boundary device transport for ultra-scaled transistors",
        "shortcomings": "Academic license and supercomputer requirements; not designed for >10^8-atom colloidal QD optical supercrystals",
        "license": "Academic",
        "doi": "10.1103/PhysRevB.74.205323",
    },
    {
        "name": "PESCAN",
        "is_kane3d": False,
        "core_methodology": "Plane-wave empirical pseudopotential method (EPM) with folded-spectrum eigenstates and CI excitons",
        "target_hardware": "Parallel CPU HPC clusters",
        "max_verified_scale": ">10^6 atoms (colloidal nanocrystals)",
        "benefits": "High physical fidelity wavefunctions without localized orbital basis truncation; accurate multi-particle CI excitons",
        "shortcomings": "Plane-wave FFT grid cost limits scale to ~10^6 atoms; academic distribution without single-GPU >10^8-atom film engine",
        "license": "Academic",
        "doi": "10.1006/jcph.2000.6440",
    },
)


def _build_materials_catalog() -> List[Dict[str, Any]]:
    """Build live verified metadata for all 19 DOI-cited material cards."""
    items: List[Dict[str, Any]] = []
    for key in list_material_cards(include_variants=True):
        card = get_material_card(key)
        vb = verify_bulk_bands(card)
        if isinstance(card, ZincblendeSKParams):
            cat = card.cations[0]
            a0 = float(card.a0_A[cat])
            doi = str(card.doi)
            source = str(card.source)
            compound = f"{cat}{card.anion}"
            local_dim = 2 * len(card.orbitals)
        elif isinstance(card, RocksaltSKParams):
            cat = card.cations[0]
            a0 = float(card.a0_A)
            doi = str(card.provenance_doi)
            source = str(card.source)
            compound = f"{cat}{card.anion}"
            local_dim = 2 * len(card.orbitals)
        elif isinstance(card, PerovskiteSKParams):
            a0 = float(card.a0_A)
            doi = str(card.doi)
            source = str(card.source)
            compound = str(card.material)
            local_dim = int(card.local_dim)
        else:
            continue

        dso_raw = vb.get("delta_so_eV")
        dso_val = round(float(dso_raw), 4) if (dso_raw is not None and float(dso_raw) == float(dso_raw)) else None
        items.append(
            {
                "id": key,
                "name": card.name,
                "compound": compound,
                "lattice": vb["lattice_type"],
                "basis": card.basis,
                "local_dim": int(local_dim),
                "has_soc": bool(vb["has_soc"]),
                "a0_A": round(a0, 4),
                "eg_eV": round(float(vb["eg_eV"]), 4),
                "delta_so_eV": dso_val,
                "inverted": bool(vb["inverted"]),
                "band_edge_location": vb["band_edge_location"],
                "ordering": vb["valence_conduction_ordering"],
                "hermitian_err_eV": float(vb["hermitian_err_eV"]),
                "kramers_err_eV": float(vb["kramers_err_eV"]),
                "verified": bool(vb["passed"]),
                "doi": doi,
                "source": source,
            }
        )
    return items


def _build_methodology_tracks(benchmarks: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Build structured methodology cards grounded directly in archived v2.1.0 benchmark JSONs."""
    a1 = benchmarks.get("track_a1") or {}
    a2 = benchmarks.get("track_a2") or {}
    a3 = benchmarks.get("track_a3") or {}
    tb = benchmarks.get("track_b") or {}
    m7 = benchmarks.get("dense_m7_jax") or {}
    p1 = benchmarks.get("p1_cuda_parity") or {}

    bs_rows = a1.get("blocksparse_vs_dense_scaling") or []
    bs_320 = bs_rows[-1] if bs_rows else {}
    kpm_262m = bs_320.get("kpm_262m") or {}
    pv_rows = a1.get("perovskite_100m_scale") or []
    pv_119m = pv_rows[0] if pv_rows else {}
    m7_ok = next((r for r in (m7.get("dense_m7_jax_verified") or []) if r.get("status") == "ok"), {})
    hutch = a2.get("hutchpp_variance_comparison") or {}
    adj = a2.get("checkpointed_adjoint_inverse_design") or {}
    opt_a2 = a2.get("hutchpp_optical_and_fsum") or {}
    trap_rows = a3.get("trap_qd_multimillion_chebfd") or []
    trap_max = trap_rows[-1] if trap_rows else {}
    lora = tb.get("lora_10k_qd_assembly") or {}
    ps = tb.get("poisson_schrodinger_10k_qd") or {}
    qtt = (tb.get("hybrid_qtt_compression") or {}).get("hybrid_1pct_defects") or {}

    return [
        {
            "id": "continuum_kane8",
            "name": "Continuum 8-Band Kane k·p (PW + MF-FFT + JAX)",
            "modules": ["kane3d.hamiltonians.kane8_pw", "kane3d.solvers.pw_mffft_gpu", "kane3d.jax_backend"],
            "render_image": "/renders/cqd_render_methodology_visual.png",
            "summary": (
                "Spurious-free 3D plane-wave Burt-Foreman Hamiltonian with 3D FFT Khachaturyan-Eshelby "
                "Pikus-Bir strain, degeneracy-safe JAX autodiff, and matrix-free 3D-FFT bulk-block GMRES/FEAST."
            ),
            "highlights": [
                f"M=7 dense JAX c64_ritz128: dim={m7_ok.get('dim', 11352)}, Eg={m7_ok.get('eg_gamma_eV', 0.195747):.6f} eV in {m7_ok.get('solve_1k_s_median', 12.041)} s ({m7_ok.get('peak_vram_gib', 9.625)} GiB)",
                f"Outer-k spurious weight = {100.0 * float(m7_ok.get('max_outer_shell_weight', 2.17e-5)):.4f}% (Loop-2 hard gate < 2%)",
                "Eliminates 99.985% collocated finite-difference fermion doubling",
            ],
        },
        {
            "id": "track_a1",
            "name": "Track A1: Zero-CSR B=4 Block-Sparse & >100M-to-262M GPU Core",
            "modules": ["kane3d.gpu_tb.block_sparse_stencil", "kane3d.gpu_tb.stencil_perovskite_cuda", "kane3d.gpu_tb.kubo_optical_gpu"],
            "render_image": "/renders/cqd_render_cqd_superlattice.png",
            "summary": (
                "Zero-CSR 2-bit zincblende (true 2-anion), rocksalt, and Pm-3m perovskite GPU stencils "
                "with B=4 void skipping, int8 analytic Eshelby radial strain (4 B/cell), SRAM KPM, and 4-vec Kubo optics."
            ),
            "highlights": [
                f"n=320 ZB film: {int(bs_320.get('box_equivalent_atoms', 262144000)) / 1e6:.2f}M box / {int(bs_320.get('active_crystal_atoms', 40058787)) / 1e6:.2f}M active atoms in {kpm_262m.get('peak_vram_gib', 15.309)} GiB ({bs_320.get('vram_saving_pct', 62.43)}% VRAM saved)",
                f"CsPbBr3 36^3 superlattice: {int(pv_119m.get('box_equivalent_abx3_atoms', 119439360)) / 1e6:.2f}M ABX3 box atoms in {pv_119m.get('peak_vram_gib', 29.144)} GiB ({pv_119m.get('wall_s', 77.3)} s)",
                f"Live CUDA parity vs CSR: BlockSparse={(p1.get('blocksparse_parity') or {}).get('matvec_c128_vs_csr_rel_err', 3.13e-16):.2e}, CsPbBr3={(p1.get('perovskite_parity') or {}).get('matvec_c128_vs_csr_rel_err', 8.61e-17):.2e}",
            ],
        },
        {
            "id": "track_a2",
            "name": "Track A2: Hutch++ Kubo-Bastin DC & Checkpointed Adjoints",
            "modules": ["kane3d.gpu_tb.kubo_hutchpp", "kane3d.gpu_tb.cheb_adjoint"],
            "render_image": "/renders/cqd_render_methodology_visual.png",
            "summary": (
                "Linear-in-M GPU Hutch++ trace estimation with automatic flat-spectrum fallback, "
                "Kubo-Bastin DC transport, bandpass optical parity with exact f-sum rule, and O(sqrt(M)) reverse-mode adjoints."
            ),
            "highlights": [
                f"Hutch++ band-edge variance reduction: {hutch.get('mse_variance_reduction_x', 76.4)}x ({hutch.get('bandedge_median_rel_err_naive_pct', 6.64):.2f}% -> {hutch.get('bandedge_median_rel_err_hutchpp_pct', 0.62):.2f}%)",
                f"Bandpass optical parity = {100.0 * float(opt_a2.get('optical_rel_err_vs_dense', 0.00492)):.3f}% L2; f-sum rel err = {opt_a2.get('f_sum_rule_rel_err', 7.97e-4):.2e}",
                f"3D atomistic O(sqrt(M)) adjoint: {adj.get('adjoint_vs_fd_rel_err', 7.37e-10):.2e} grad err, {adj.get('memory_saving_vs_full_tape_x', 11.38)}x tape saving, {adj.get('adamw_loss_reduction_x', 509778.0):.0f}x AdamW loss drop",
            ],
        },
        {
            "id": "track_a3",
            "name": "Track A3: Multi-Material Stoichiometric ChebFD & 2D/3D QDSLs",
            "modules": ["kane3d.gpu_tb.chebfd_gpu", "kane3d.hamiltonians.materials_library", "kane3d.observables.auger_and_exciton"],
            "render_image": "/renders/cqd_render_2d_honeycomb_pbse.png",
            "summary": (
                "Preconditioner-free stoichiometric GPU Chebyshev-filtered diagonalization certified across "
                "32 single QDs, 12 perovskite nanocubes, 7 core/shells, 7 3D QDSLs, 4 2D square/honeycomb QDSLs, and 16.78M-atom trap films."
            ),
            "highlights": [
                f"Single QDs: {len(a3.get('multimaterial_qd_sizes') or [])} verified + {len(a3.get('perovskite_nanocubes') or [])} perovskite nanocubes + {len(a3.get('core_shell_curves') or [])} core/shells",
                f"2D/3D QDSL minibands: {len(a3.get('qdsl_minibands') or [])} 3D necked + {len(a3.get('qdsl_2d_minibands') or [])} 2D square/honeycomb Dirac lattices",
                f"Trap-QD ChebFD: up to {int(trap_max.get('n_atoms', 16777216)) / 1e6:.2f}M active atoms ({trap_max.get('max_residual_eV', 3.15e-7):.2e} eV res, {trap_max.get('peak_vram_gib', 33.5)} GiB)",
            ],
        },
        {
            "id": "track_b",
            "name": "Track B: Atomistic Wannier-Patch, q-LoRA, 10k-QD Poisson & Blind QTT",
            "modules": ["kane3d.multiscale.wannier_patch", "kane3d.multiscale.lora_dimer_tb", "kane3d.electrostatics.poisson_3d", "kane3d.multiscale.qtt_hybrid"],
            "render_image": "/renders/cqd_render_perovskite_cspbbr3.png",
            "summary": (
                "Symmetry-preserving multiscale bridge from atomistic QDs to 10,000-QD gated arrays via overlapping "
                "Wannier-patch Schur downfolding, SU(2)xT quaternion LoRA + KV-Cache + MoE, 3D FFT Poisson-Schrodinger, and blind QTT."
            ),
            "highlights": [
                f"q-LoRA 10,000-QD array ({int(lora.get('physical_equivalent_atoms_r3nm', 33540000)) / 1e6:.2f}M physical atoms at R=3 nm): {lora.get('held_out_val_mae_meV', 1.4)} meV val MAE, {100.0 * float(lora.get('kv_cache_hit_rate', 0.9879)):.2f}% KV-Cache hit, {lora.get('compression_vs_sp3s_r3nm_x', 8385.0):.0f}x compression",
                f"Gated {ps.get('n_dots', 10164)}-QD 3D FFT Poisson-Schrodinger converged in {ps.get('iterations', 21)} iters (res={ps.get('final_residual_V', 3.05e-7):.2e} V)",
                f"Blind Hybrid QTT + {qtt.get('n_defects', 664)} defects: {qtt.get('byte_compression_ratio', 36.53):.2f}x byte compression (rel err={qtt.get('rel_error', 8.29e-12):.2e})",
            ],
        },
    ]


def build_studio_catalog(*, force_refresh: bool = False) -> Dict[str, Any]:
    """Assemble and cache the complete ``GET /api/catalog`` JSON payload."""
    global _CATALOG_CACHE
    with _CATALOG_LOCK:
        if _CATALOG_CACHE is not None and not force_refresh:
            return _CATALOG_CACHE

        benchmarks = _load_archived_benchmarks()
        materials = _build_materials_catalog()
        tracks = _build_methodology_tracks(benchmarks)
        payload = {
            "schema_version": "kane3d.studio_catalog.v1",
            "version": kane3d.__version__,
            "archived_benchmark_version": "2.1.0",
            "scene_schema_version": SCENE_SCHEMA_VERSION,
            "presets": list(PRESET_SYSTEMS),
            "materials": materials,
            "benchmarks": benchmarks,
            "peer_comparison": list(PEER_COMPARISON_TOOLS),
            "methodology_tracks": tracks,
        }
        _CATALOG_CACHE = payload
        return payload


# ---------------------------------------------------------------------------
# Request Parsing & Static Serving Helpers
# ---------------------------------------------------------------------------

def _find_preset(preset_id: str) -> Optional[Mapping[str, Any]]:
    pid = preset_id.strip()
    return next((p for p in PRESET_SYSTEMS if p["id"] == pid), None)


def _sanitize_control(ctrl: Mapping[str, Any], value: Any) -> Tuple[Any, Optional[str]]:
    """Return ``(value_to_use, warning)``; ``value_to_use`` is None when the default should apply."""
    name, kind = ctrl["name"], ctrl.get("type")
    default = ctrl.get("default")
    if kind == "select":
        if value in ctrl.get("options", ()):
            return value, None
        return None, f"Parameter '{name}' = {value!r} is not an allowed option; using default {default!r}."
    if kind == "toggle":
        if isinstance(value, bool):
            return value, None
        return None, f"Parameter '{name}' = {value!r} is not a boolean; using default {default!r}."
    try:
        num = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError):
        num = math.nan
    if not math.isfinite(num):
        return None, f"Parameter '{name}' = {value!r} is not a finite number; using default {default!r}."
    lo, hi = ctrl.get("min"), ctrl.get("max")
    clamped = min(max(num, lo if lo is not None else num), hi if hi is not None else num)
    if float(ctrl.get("step") or 0) >= 1:
        clamped = int(round(clamped))
    if clamped != num:
        verb = "rounded" if (lo is None or num >= lo) and (hi is None or num <= hi) else "clamped"
        return clamped, f"Parameter '{name}' = {value!r} {verb} to {clamped!r} (allowed [{lo}, {hi}])."
    return clamped, None


def sanitize_preset_params(
    preset: Mapping[str, Any], params: Optional[Mapping[str, Any]]
) -> Tuple[Dict[str, Any], List[str]]:
    """Clean Studio params at the HTTP boundary against a preset's declared controls.

    Unknown keys are dropped, None means omitted, numeric controls are clamped to
    [min, max] (integers when step >= 1), and invalid select/toggle values fall back
    to the preset default. Keys present in ``defaults`` without a control pass through.
    """
    controls = {c["name"]: c for c in preset.get("controls", ())}
    known = set(controls) | set(preset.get("defaults", {}))
    clean: Dict[str, Any] = {}
    warnings: List[str] = []
    unknown = sorted(str(k) for k in (params or {}) if k not in known)
    if unknown:
        warnings.append(f"Ignored unknown parameter(s) for preset '{preset['id']}': {', '.join(unknown)}.")
    for key, value in (params or {}).items():
        if key not in known or value is None:
            continue
        if key not in controls:
            clean[key] = value
            continue
        value, warning = _sanitize_control(controls[key], value)
        if warning:
            warnings.append(warning)
        if value is not None:
            clean[key] = value
    return clean, warnings


def _cap_render_atoms(raw: Any, ceiling: int) -> Tuple[int, Optional[str]]:
    """Parse a requested ``max_render_atoms`` and cap it at the device budget."""
    try:
        requested = int(raw)
    except (TypeError, ValueError, OverflowError):
        requested = DEFAULT_MAX_RENDER_ATOMS
    capped = max(16, min(requested, int(ceiling)))
    if requested > ceiling:
        return capped, f"max_render_atoms {requested} capped to {capped} by the compute-device budget."
    return capped, None

def _parse_multipart_upload(content_type: str, body: bytes) -> Tuple[str, str, int]:
    """Parse ``multipart/form-data`` using stdlib ``email.parser`` (Python 3.11-3.13+ safe)."""
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header_block + body)
    if not msg.is_multipart():
        raise ValueError("Invalid multipart/form-data upload payload.")

    filename: Optional[str] = None
    raw_text: Optional[str] = None
    max_render = DEFAULT_MAX_RENDER_ATOMS

    for part in msg.iter_parts():
        disp_name = part.get_param("name", header="content-disposition")
        part_fname = part.get_filename()
        payload_bytes = part.get_payload(decode=True) or b""
        if part_fname or disp_name in ("file", "structure", "content"):
            if part_fname:
                filename = part_fname
            try:
                raw_text = payload_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raw_text = payload_bytes.decode("latin-1")
        elif disp_name == "filename":
            filename = payload_bytes.decode("utf-8", errors="replace").strip()
        elif disp_name == "max_render_atoms":
            try:
                max_render = int(payload_bytes.decode("utf-8").strip())
            except ValueError:
                pass

    if not raw_text:
        raise ValueError("Multipart upload missing file content.")
    return filename or "uploaded_structure.xyz", raw_text, max_render


def _fallback_index_html() -> bytes:
    html = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'/>"
        "<title>kane3d Studio API Server</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#0b1120;color:#e2e8f0;"
        "max-width:760px;margin:48px auto;padding:0 24px;line-height:1.6}code{background:#1e293b;"
        "padding:2px 6px;border-radius:4px;color:#38bdf8}a{color:#38bdf8}</style></head><body>"
        f"<h1>kane3d Studio Backend v{kane3d.__version__}</h1>"
        "<p>The Python physics &amp; 3D structure backend is live. Compiled frontend assets "
        "(<code>src/kane3d/web/studio_dist/index.html</code>) have not been built yet.</p>"
        "<ul>"
        "<li><a href='/api/health'>GET /api/health</a></li>"
        "<li><a href='/api/catalog'>GET /api/catalog</a></li>"
        "<li><a href='/api/hardware'>GET /api/hardware</a></li>"
        "<li><code>POST /api/scene/parametric</code></li>"
        "<li><code>POST /api/scene/upload</code></li>"
        "<li><code>POST /api/simulate/preview</code></li>"
        "</ul></body></html>"
    )
    return html.encode("utf-8")


def _make_handler_class(
    static_dir: Path, max_upload_bytes: int, profile: ComputeDeviceProfile
) -> type[BaseHTTPRequestHandler]:
    resolved_static = static_dir.resolve()
    budget = budget_for(profile)
    hardware_payload = profile_to_dict(profile, budget)

    class StudioRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep test output and CLI clean; silence per-request stderr noise
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Filename")

        def _send_json(self, status: int, payload: Mapping[str, Any], *, close_conn: bool = False) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(int(status))
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if close_conn:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _send_error_json(self, status: int, message: str, *, close_conn: bool = False) -> None:
            self._send_json(status, {"error": str(message), "status": int(status)}, close_conn=close_conn)

        def _read_body(self) -> Optional[bytes]:
            cl_raw = self.headers.get("Content-Length")
            if cl_raw is None:
                return b""
            try:
                cl = int(cl_raw)
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid Content-Length header: {cl_raw!r}.")
                return None
            if cl < 0:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Negative Content-Length header.")
                return None
            if cl > max_upload_bytes:
                self._send_error_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    f"Payload size {cl} bytes exceeds limit ({max_upload_bytes} bytes).",
                    close_conn=True,
                )
                return None
            return self.rfile.read(cl) if cl > 0 else b""

        def _read_json_object(self) -> Optional[Dict[str, Any]]:
            body = self._read_body()
            if body is None:
                return None
            if not body.strip():
                return {}
            try:
                data = json.loads(body.decode("utf-8"))
            except Exception as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON request body: {exc}")
                return None
            if not isinstance(data, dict):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "JSON request body must be an object.")
                return None
            return data

        def _serve_file(self, path: Path) -> None:
            data = path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(path))
            if not ctype:
                if path.suffix.lower() == ".js":
                    ctype = "application/javascript; charset=utf-8"
                elif path.suffix.lower() == ".css":
                    ctype = "text/css; charset=utf-8"
                else:
                    ctype = "application/octet-stream"
            elif ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype = f"{ctype}; charset=utf-8"

            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _handle_static(self, url_path: str) -> None:
            rel = urllib.parse.unquote(url_path).lstrip("/")
            if not rel:
                rel = "index.html"

            # Guard against path traversal
            candidate = (resolved_static / rel).resolve()
            try:
                candidate.relative_to(resolved_static)
            except ValueError:
                self._send_error_json(HTTPStatus.FORBIDDEN, "Invalid path.")
                return

            if candidate.is_file():
                self._serve_file(candidate)
                return

            # Fallback for /renders/<name>.png from studio/public/renders or docs/assets/renders
            if rel.startswith("renders/"):
                render_name = Path(rel).name
                for rdir in _FALLBACK_RENDER_DIRS:
                    rroot = rdir.resolve()
                    rcand = (rroot / render_name).resolve()
                    try:
                        rcand.relative_to(rroot)
                    except ValueError:
                        continue
                    if rcand.is_file():
                        self._serve_file(rcand)
                        return

            # SPA fallback to index.html for client-side routes without file extension
            index_path = resolved_static / "index.html"
            if "." not in Path(rel).name:
                if index_path.is_file():
                    self._serve_file(index_path)
                    return
                body = _fallback_index_html()
                self.send_response(HTTPStatus.OK)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Static asset not found: /{rel}")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _runs(self, route, query):
            # History is private, even when the scene viewer is shared over LAN.
            port = self.server.server_port
            host = self.headers.get("Host", "")
            if (self.client_address[0] != "127.0.0.1" or
                    host not in (f"localhost:{port}", f"127.0.0.1:{port}") or
                    self.headers.get("Origin", "http://" + host) != "http://" + host or
                    self.headers.get("Sec-Fetch-Site", "same-origin") not in {"same-origin", "none"} or
                    self.headers.get("X-Kane3D-Studio") != "1"):
                self._send_error_json(403, "Open Studio at its local address.", close_conn=True)
                return
            store = self.server.runs
            parts = route.split("/")[3:]
            try:
                status = 200
                if self.command == "GET":
                    if not parts:
                        args = urllib.parse.parse_qs(query)
                        offset = int(args.get("offset", ["0"])[0])
                        if not 0 <= offset <= 10_000_000:
                            raise ValueError("Invalid history offset.")
                        reply = store.history(offset)
                    elif len(parts) == 1:
                        reply = store.get(parts[0])
                    else:
                        raise KeyError("Unknown run.")
                else:
                    if (self.headers.get_content_type() != "application/json"
                            or int(self.headers.get("Content-Length", "0")) > 8192):
                        self._send_error_json(400, "Expected a small JSON request.", close_conn=True)
                        return
                    data = self._read_json_object()
                    if data is None:
                        return
                    if len(parts) == 2 and parts[1] == "cancel":
                        reply = store.cancel(parts[0])
                    elif not parts:
                        pid, params = _run_params(data)
                        reply = store.start(pid, params)
                        status = 202
                    else:
                        raise KeyError("Unknown run.")
            except RunBusy as exc:
                self._send_error_json(409, str(exc))
            except KeyError:
                self._send_error_json(404, "Unknown run.")
            except (ValueError, TypeError, OverflowError) as exc:
                self._send_error_json(400, str(exc), close_conn=True)
            except (OSError, sqlite3.Error, RuntimeError):
                self._send_error_json(500, "Could not start the solver or access local history.")
            else:
                self._send_json(status, reply)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path.rstrip("/") or "/"

            if route == "/api/runs" or route.startswith("/api/runs/"):
                return self._runs(route, parsed.query)

            if route == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "kane3d-studio",
                        "version": kane3d.__version__,
                        "schema_version": SCENE_SCHEMA_VERSION,
                        "presets_count": len(PRESET_SYSTEMS),
                        "materials_count": len(ALL_MATERIAL_CARDS),
                        "max_upload_bytes": max_upload_bytes,
                        "static_ready": (resolved_static / "index.html").is_file(),
                        "compute": {"device_id": profile.device_id, "tier": profile.tier},
                    },
                )
                return

            if route == "/api/hardware":
                requested = urllib.parse.parse_qs(parsed.query).get("device")
                if not requested:
                    self._send_json(HTTPStatus.OK, hardware_payload)
                    return
                try:
                    probed = probe_compute_device(requested[0])
                except ValueError as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                    return
                self._send_json(HTTPStatus.OK, profile_to_dict(probed, budget_for(probed)))
                return

            if route == "/api/catalog":
                try:
                    cat = build_studio_catalog()
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Failed to build catalog: {exc}")
                    return
                self._send_json(HTTPStatus.OK, cat)
                return

            if route.startswith("/api/"):
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: {route}")
                return

            self._handle_static(parsed.path)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path.rstrip("/")

            if route == "/api/runs" or route.startswith("/api/runs/"):
                return self._runs(route, parsed.query)

            if route == "/api/scene/parametric":
                data = self._read_json_object()
                if data is None:
                    return
                preset_id = data.get("preset_id") or data.get("preset")
                if not isinstance(preset_id, str) or not preset_id.strip():
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing required field 'preset_id'.")
                    return
                params = data.get("params")
                if params is not None and not isinstance(params, dict):
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "'params' must be a JSON object.")
                    return
                boundary_warnings: List[str] = []
                preset = _find_preset(preset_id)
                if preset is not None:
                    params, boundary_warnings = sanitize_preset_params(preset, params)
                max_atoms, cap_warning = _cap_render_atoms(
                    data.get("max_render_atoms", DEFAULT_MAX_RENDER_ATOMS), budget.max_render_atoms
                )
                if cap_warning:
                    boundary_warnings.append(cap_warning)
                try:
                    scene = build_parametric_scene(preset_id, params=params, max_render_atoms=max_atoms)
                except (ValueError, KeyError, TypeError) as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                    return
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Scene build error: {exc}")
                    return
                scene.setdefault("warnings", []).extend(boundary_warnings)
                self._send_json(HTTPStatus.OK, scene)
                return

            if route == "/api/scene/upload":
                ctype = (self.headers.get("Content-Type") or "").lower()
                if "multipart/form-data" in ctype:
                    body = self._read_body()
                    if body is None:
                        return
                    try:
                        filename, raw_text, max_atoms = _parse_multipart_upload(
                            self.headers.get("Content-Type", ""), body
                        )
                    except ValueError as exc:
                        self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                        return
                elif "application/json" in ctype or not ctype:
                    data = self._read_json_object()
                    if data is None:
                        return
                    filename = str(data.get("filename") or data.get("name") or "").strip()
                    raw_val = data.get("content")
                    if raw_val is None:
                        raw_val = data.get("raw_text")
                    if raw_val is None:
                        raw_val = data.get("text")
                    if not filename:
                        self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing required field 'filename'.")
                        return
                    if not isinstance(raw_val, str) or not raw_val.strip():
                        self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing non-empty field 'content'.")
                        return
                    if str(data.get("encoding", "")).lower() == "base64":
                        try:
                            raw_text = base64.b64decode(raw_val).decode("utf-8")
                        except Exception as exc:
                            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid base64 content: {exc}")
                            return
                    else:
                        raw_text = raw_val
                    max_atoms = data.get("max_render_atoms", DEFAULT_MAX_RENDER_ATOMS)
                else:
                    # Raw text/plain upload with ?filename=... or X-Filename header
                    body = self._read_body()
                    if body is None:
                        return
                    qs = urllib.parse.parse_qs(parsed.query)
                    filename = (
                        (qs.get("filename") or [None])[0]
                        or self.headers.get("X-Filename")
                        or "uploaded_structure.xyz"
                    )
                    raw_text = body.decode("utf-8", errors="replace")
                    max_atoms = DEFAULT_MAX_RENDER_ATOMS

                max_atoms, cap_warning = _cap_render_atoms(max_atoms, budget.max_upload_render_atoms)
                try:
                    scene = parse_uploaded_structure(filename, raw_text, max_render_atoms=max_atoms)
                except (ValueError, KeyError, TypeError) as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                    return
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Upload parse error: {exc}")
                    return
                if cap_warning:
                    scene.setdefault("warnings", []).append(cap_warning)
                self._send_json(HTTPStatus.OK, scene)
                return

            if route == "/api/simulate/preview":
                data = self._read_json_object()
                if data is None:
                    return
                try:
                    preview = run_fast_preview_simulation(data)
                except (ValueError, KeyError, TypeError) as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                    return
                except Exception as exc:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Preview simulation error: {exc}")
                    return
                self._send_json(HTTPStatus.OK, preview)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: {route}")

    return StudioRequestHandler


def _run_params(data):
    pid = data.get("preset_id")
    params = data.get("params", {})
    if pid not in ("single_qd_hgte", "core_shell_cdse_zns", "qdsl_3d_necked",
                   "qdsl_2d_square", "qdsl_2d_honeycomb", "continuum_kane8_cage",
                   "perovskite_cspbbr3_cube", "perovskite_cspbbr3_sl",
                   "disordered_cqd_film", "trap_qd_supercrystal"):
        raise ValueError("Select a supported simulation preset.")
    if not isinstance(params, dict) or set(data) - {"preset_id", "params"}:
        raise ValueError("Expected preset_id and a parameters object.")
    preset = _find_preset(pid)
    controls = {item["name"] for item in preset["controls"]}
    defaults = preset["defaults"]
    if pid == "continuum_kane8_cage" and params.get("grid_n") == 48:
        params = {k: v for k, v in params.items() if k != "grid_n"}
    for name, value in params.items():
        if value is None or (name not in controls and defaults.get(name) != value):
            raise ValueError(f"Invalid simulation parameter: {name}")
    clean, warnings = sanitize_preset_params(preset, params)
    if warnings:
        raise ValueError(warnings[0])
    config = {**defaults, **clean}
    if pid == "continuum_kane8_cage":
        if config["pw_cutoff_M"] > 4:
            raise ValueError("Select M = 3 or 4 for a desktop calculation.")
        config["grid_n"] = 48  # The interactive geometry preview uses a smaller mesh.
    return pid, config


class StudioHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def server_close(self):
        if hasattr(self, "runs"):
            self.runs.close()
        super().server_close()


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 8502,
    default_device: Optional[str] = None,
    *,
    static_dir: Optional[Path | str] = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    device: Optional[str] = None,
) -> StudioHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` for kane3d Studio (supports ``port=0``).

    ``device`` is resolved once into an immutable compute profile; raises ValueError if malformed.
    """
    if default_device is not None:
        if device is not None:
            raise TypeError("Specify only one of device and default_device")
        device = default_device
    if device is None:
        device = "auto"
    sdir = DEFAULT_STUDIO_DIST if static_dir is None else Path(static_dir)
    profile = probe_compute_device(device)
    handler_cls = _make_handler_class(sdir, int(max_upload_bytes), profile)
    server = StudioHTTPServer((str(host), int(port)), handler_cls)
    server.runs = RunStore()
    server.compute_profile = profile
    return server


def serve_studio(
    host: str = "127.0.0.1",
    port: int = 8502,
    *,
    open_browser: bool = True,
    static_dir: Optional[Path | str] = None,
    device: str = "auto",
) -> int:
    """Launch the kane3d Studio HTTP server until interrupted."""
    server = create_studio_server(host=host, port=port, static_dir=static_dir, device=device)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}"
    profile = server.compute_profile
    print(f"kane3d Studio v{kane3d.__version__} running at {url}")
    print(f"Compute device: {profile.device_id} (tier {profile.tier})")
    for warning in profile.warnings:
        print(f"  WARNING: {warning}")
    print("Press Ctrl+C to stop.")

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nkane3d Studio stopped.")
    finally:
        server.server_close()
    return 0


__all__ = [
    "MAX_UPLOAD_BYTES",
    "DEFAULT_STUDIO_DIST",
    "PEER_COMPARISON_TOOLS",
    "StudioHTTPServer",
    "build_studio_catalog",
    "create_studio_server",
    "sanitize_preset_params",
    "serve_studio",
]
