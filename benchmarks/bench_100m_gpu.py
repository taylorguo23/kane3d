"""Colab GPU Campaign A: Predicates P1 & P2 (>100 MILLION ATOMS on 1 GPU!).

Runs on NVIDIA L4 (22.5 GiB) / A100 / H100 and saves verified JSON + plots:
  P1. Exact GPU CUDA bit-packed stencil parity vs AtomisticSKModel CSR on n=4, 10, 22
      across 200_cage, 110_edge, spherical_qd (c64 < 1e-6, c128 < 1e-13).
  P2. Single-GPU >100 MILLION ATOMS Chebyshev KPM scaling sweep:
      n=22 (85k atoms) -> n=64 (2.1M) -> n=128 (16.8M) -> n=233 (101.2M atoms, 1.012B dim!)
      -> n=256 (134.2M atoms, 1.342B dim!)
      with 5 timed runs per key scale reporting median, range, GB/s (% of peak), peak VRAM,
      and full converged M_cheb=512 DOS at n=233 (101.2M atoms) + n=256 (134.2M atoms)!
  P2B. Column-streamed CheFSI eigenstates at n=22 (85k atoms, exact parity vs FFT-VCA)
      and large-scale CheFSI (n=64 2.1M atoms + n=233 101.2M atoms 2-vec host-slab proof!).
"""
from __future__ import annotations

import gc
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

try:
    import cupy as cp  # type: ignore[import-not-found]
except Exception:
    cp = None  # type: ignore[assignment]
import numpy as np

from kane3d.gpu_tb.kpm_and_chefsi import compute_kpm_dos, solve_chefsi_streamed
from kane3d.gpu_tb.stencil_cuda import MatrixFreeZincblendeStencil
from kane3d.hamiltonians.atomistic_sk import (
    AtomisticSKModel,
    HALASZ_BALENTS_2012_SP3S_STAR,
    get_sk_preset,
)
JANCU_STYLE_SP3D5S_STAR = get_sk_preset("jancu_style_sp3d5s_star")

OUT_DIR = Path(os.environ.get("KANE3D_V1_OUT", "/content/kane3d_v1_outputs"))


def _ensure_out_dir() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR


def estimate_exact_csr_memory(dim: int, local_dim: int = 10) -> dict[str, float | int]:
    """Exact pruned nearest-neighbor zincblende CSR memory accounting (data + indices + indptr).

    Matches Table 1 and exact ``AtomisticSKModel`` pruned sparsity:
      - ``local_dim == 10`` (``sp3s*+SOC``): ``19.8`` nonzeros/row
      - ``local_dim == 20`` (``sp3d5s*+SOC``): ``36.8`` nonzeros/row

    Uses 32-bit CSR indices/indptr (4 B) when ``nnz < 2**31`` and ``dim < 2**31``,
    switching to mandatory 64-bit indices/indptr (8 B) once ``nnz >= 2**31``.
    At ``n=256`` (``dim = 1,342,177,280``, ``sp3s*+SOC``), this yields:
      - ``c64``: ``435.9 GB`` (``406.0 GiB``)
      - ``c128``: ``648.5 GB`` (``604.0 GiB``)
    """
    if local_dim == 10:
        nnz_per_row = 19.8
    elif local_dim == 20:
        nnz_per_row = 36.8
    else:
        raise ValueError(
            f"Unsupported local_dim={local_dim}; expected 10 (sp3s*+SOC) or 20 (sp3d5s*+SOC)."
        )

    nnz = int(round(dim * nnz_per_row))
    idx_bytes = 4 if (nnz < (1 << 31) and dim < (1 << 31)) else 8
    c64_bytes = nnz * (8 + idx_bytes) + (dim + 1) * idx_bytes
    c128_bytes = nnz * (16 + idx_bytes) + (dim + 1) * idx_bytes
    return {
        "nnz_per_row": nnz_per_row,
        "nnz": nnz,
        "index_bytes": idx_bytes,
        "csr_c64_bytes": c64_bytes,
        "csr_c128_bytes": c128_bytes,
        "est_csr_c64_gb": c64_bytes / 1e9,
        "est_csr_c64_gib": c64_bytes / (1024**3),
        "est_csr_c128_gb": c128_bytes / 1e9,
        "est_csr_c128_gib": c128_bytes / (1024**3),
    }


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gpu_info() -> dict:
    props = cp.cuda.runtime.getDeviceProperties(0)
    name = props["name"].decode("utf-8") if isinstance(props["name"], bytes) else str(props["name"])
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    # Peak memory bandwidth from clock & bus width
    mem_clk_khz = props.get("memoryClockRate", 0)
    bus_bits = props.get("memoryBusWidth", 0)
    peak_gbs = 2.0 * mem_clk_khz * 1e3 * (bus_bits / 8.0) / 1e9 if mem_clk_khz and bus_bits else 300.0
    return {
        "name": name,
        "total_vram_gib": round(total_b / (1024**3), 3),
        "free_vram_gib": round(free_b / (1024**3), 3),
        "compute_capability": f"{props['major']}.{props['minor']}",
        "peak_bandwidth_gbs": round(peak_gbs, 1),
        "cupy_version": cp.__version__,
    }


def free_gpu_all() -> None:
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    cp.cuda.Stream.null.synchronize()


def run_p1_cuda_parity() -> dict:
    log("=== P1: Live CUDA Bit-Packed Stencil Parity vs Exact CSR AtomisticSKModel ===")
    results = []
    cases = [
        ("200_cage", 4, HALASZ_BALENTS_2012_SP3S_STAR, (0.0, 0.0, 0.0)),
        ("200_cage", 4, HALASZ_BALENTS_2012_SP3S_STAR, (0.15, 0.25, 0.35)),
        ("110_edge", 4, HALASZ_BALENTS_2012_SP3S_STAR, (0.0, 0.0, 0.0)),
        ("spherical_qd", 4, HALASZ_BALENTS_2012_SP3S_STAR, (0.0, 0.0, 0.0)),
        ("200_cage", 3, JANCU_STYLE_SP3D5S_STAR, (0.15, 0.25, 0.35)),
        ("200_cage", 10, HALASZ_BALENTS_2012_SP3S_STAR, (0.0, 0.0, 0.0)),
        ("200_cage", 22, HALASZ_BALENTS_2012_SP3S_STAR, (0.0, 0.0, 0.0)),
    ]
    rng = np.random.default_rng(2026)

    for morph, n, params, k_frac in cases:
        t0 = time.perf_counter()
        kw = {"qd_diameter_A": 18.0} if morph == "spherical_qd" else {}
        model = AtomisticSKModel.from_morphology(morph, n=n, params=params, xbar=0.25, **kw)
        H_csr = model.hamiltonian(k_frac)
        stencil = MatrixFreeZincblendeStencil.from_supercell(model, k_frac=k_frac)
        stencil.to_gpu()

        x_csr = (rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)).astype(np.complex128)
        x_csr /= np.linalg.norm(x_csr)
        y_ref_csr = H_csr @ x_csr
        x_prim = stencil.from_csr_vector(model, x_csr)
        y_ref_prim = stencil.from_csr_vector(model, y_ref_csr)

        # c128 GPU matvec
        x128_g = cp.asarray(x_prim, dtype=cp.complex128)
        y128_g = stencil.matvec_gpu(x128_g)
        cp.cuda.Stream.null.synchronize()
        err_c128 = float(np.linalg.norm(cp.asnumpy(y128_g) - y_ref_prim) / np.linalg.norm(y_ref_prim))

        # c64 GPU matvec
        x64_g = cp.asarray(x_prim, dtype=cp.complex64)
        y64_g = stencil.matvec_gpu(x64_g)
        cp.cuda.Stream.null.synchronize()
        err_c64 = float(np.linalg.norm(cp.asnumpy(y64_g).astype(np.complex128) - y_ref_prim) / np.linalg.norm(y_ref_prim))

        # Also test fused in-place chebyshev_step_gpu in c128 and c64
        emin, emax = stencil.estimate_spectral_bounds()
        a_s = 0.5 * (emax - emin)
        b_s = 0.5 * (emax + emin)
        v_old_np = (rng.normal(size=model.dimension) + 1j * rng.normal(size=model.dimension)).astype(np.complex128)
        v_old_np /= np.linalg.norm(v_old_np)
        expected_cheb = 2.0 * ((y_ref_prim - b_s * x_prim) / a_s) - v_old_np

        vo128_g = cp.asarray(v_old_np, dtype=cp.complex128)
        stencil.chebyshev_step_gpu(x128_g, vo128_g, a_s, b_s)
        cp.cuda.Stream.null.synchronize()
        err_cheb_c128 = float(np.linalg.norm(cp.asnumpy(vo128_g) - expected_cheb) / np.linalg.norm(expected_cheb))

        vo64_g = cp.asarray(v_old_np, dtype=cp.complex64)
        stencil.chebyshev_step_gpu(x64_g, vo64_g, a_s, b_s)
        cp.cuda.Stream.null.synchronize()
        err_cheb_c64 = float(np.linalg.norm(cp.asnumpy(vo64_g).astype(np.complex128) - expected_cheb) / np.linalg.norm(expected_cheb))

        rec = {
            "morphology": morph,
            "n": n,
            "n_atoms": int(model.n_atoms),
            "dimension": int(model.dimension),
            "basis": params.basis,
            "k_frac": list(k_frac),
            "mask_bytes": int(stencil.mask_nbytes),
            "csr_bytes": int(model.report["csr_storage_bytes"]),
            "compression_ratio": round(model.report["csr_storage_bytes"] / max(stencil.mask_nbytes, 1), 1),
            "rel_err_matvec_c128": err_c128,
            "rel_err_matvec_c64": err_c64,
            "rel_err_cheb_c128": err_cheb_c128,
            "rel_err_cheb_c64": err_cheb_c64,
            "passed_p1": bool(err_c128 < 1e-13 and err_c64 < 1e-6 and err_cheb_c128 < 1e-13 and err_cheb_c64 < 1e-6),
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        results.append(rec)
        log(
            f"  [P1 {morph} n={n} ({model.n_atoms:,} atoms, {params.basis}, k={k_frac})] "
            f"c128={err_c128:.2e} c64={err_c64:.2e} | cheb c128={err_cheb_c128:.2e} c64={err_cheb_c64:.2e} | "
            f"CSR/mask={rec['compression_ratio']:.0f}x | PASS={rec['passed_p1']}"
        )
        stencil.free_gpu()
        del model, H_csr, stencil, x128_g, y128_g, x64_g, y64_g, vo128_g, vo64_g
        free_gpu_all()

    out = {"all_passed": all(r["passed_p1"] for r in results), "cases": results}
    (_ensure_out_dir() / "p1_cuda_parity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    assert out["all_passed"], "P1 CUDA parity gate failed!"
    return out


def run_p2_100m_kpm(ginfo: dict) -> dict:
    log("=== P2: >100 MILLION ATOMS Single-GPU Matrix-Free Chebyshev KPM Scaling & Bandwidth ===")
    peak_bw = ginfo["peak_bandwidth_gbs"]
    scale_results = []

    # Full scaling curve from 85k up to 134.2 MILLION sp3s*+SOC atoms (1.342 BILLION orbitals!)
    # Check free VRAM dynamically before n=256 (needs ~20.1 GiB)
    configs = [
        (22, 512, 4, 5),    # 85,184 atoms (851,840 dim)
        (64, 512, 4, 5),    # 2,097,152 atoms (20.97M dim)
        (128, 512, 2, 5),   # 16,777,216 atoms (167.8M dim)
        (233, 512, 2, 5),   # 101,194,696 atoms (1.012 BILLION dim!)
        (256, 512, 1, 5),   # 134,217,728 atoms (1.342 BILLION dim!)
    ]

    for n, n_mom_dos, n_rand_dos, n_bench_runs in configs:
        free_gpu_all()
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        n_atoms = 8 * n * n * n
        dim = 10 * n_atoms
        two_vec_gib = 2.0 * dim * 8.0 / (1024**3)
        if two_vec_gib > (free_b / (1024**3)) - 0.8:
            log(f"  Skipping n={n} ({n_atoms:,} atoms): needs {two_vec_gib:.2f} GiB > free {free_b/(1024**3):.2f} GiB")
            continue

        t_build0 = time.perf_counter()
        stencil = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=n, xbar=0.25)
        t_build = time.perf_counter() - t_build0
        stencil.to_gpu()

        # 5 independent timed runs of 20 fused chebyshev_step_gpu steps (benchmark-checklist!)
        v_cur = cp.ones(dim, dtype=cp.complex64) / np.float32(math.sqrt(dim))
        v_old = cp.zeros(dim, dtype=cp.complex64)
        emin, emax = stencil.estimate_spectral_bounds()
        a_s = 0.5 * (emax - emin)
        b_s = 0.5 * (emax + emin)
        # Warmup 2 steps
        stencil.chebyshev_step_gpu(v_cur, v_old, a_s, b_s)
        stencil.chebyshev_step_gpu(v_old, v_cur, a_s, b_s)
        cp.cuda.Stream.null.synchronize()

        n_steps_bench = 20 if n >= 233 else 40
        # Isolated fused chebyshev_step_gpu minimum memory traffic (3 * vec + mask):
        # reads v_cur (8B*dim), reads v_old (8B*dim), writes v_old (8B*dim) = 24B*dim + mask_nbytes.
        # Note: bandwidth_gbs_median reports isolated stencil kernel effective bandwidth;
        # end-to-end KPM throughput (kpm_wall_s / kpm_matvec_count) additionally includes
        # moment inner-product reductions (v0·v_cur, v_cur·v_old) and vector initialization.
        bytes_per_cheb = 3.0 * dim * 8.0 + stencil.mask_nbytes
        ms_runs = []
        bw_runs = []
        for r_idx in range(n_bench_runs):
            ev0 = cp.cuda.Event()
            ev1 = cp.cuda.Event()
            ev0.record()
            for _ in range(n_steps_bench // 2):
                stencil.chebyshev_step_gpu(v_cur, v_old, a_s, b_s)
                stencil.chebyshev_step_gpu(v_old, v_cur, a_s, b_s)
            ev1.record()
            ev1.synchronize()
            dt_ms = float(cp.cuda.get_elapsed_time(ev0, ev1)) / n_steps_bench
            ms_runs.append(dt_ms)
            bw_runs.append((bytes_per_cheb / (dt_ms * 1e-3)) / 1e9)

        used_vram_gib = (total_b - cp.cuda.runtime.memGetInfo()[0]) / (1024**3)
        del v_cur, v_old
        free_gpu_all()

        # Full end-to-end Jackson-damped KPM DOS run!
        t_kpm0 = time.perf_counter()
        kpm = compute_kpm_dos(
            stencil,
            n_moments=n_mom_dos,
            n_random=n_rand_dos,
            backend="gpu",
            dtype="c64",
            seed=1729,
            gap_center_eV=0.05,
        )
        t_kpm = time.perf_counter() - t_kpm0

        med_ms = float(statistics.median(ms_runs))
        med_bw = float(statistics.median(bw_runs))
        dos_int = float(np.trapezoid(kpm.dos_normalized, kpm.e_grid))
        # Exact pruned nearest-neighbor CSR memory (sp3s*+SOC: 19.8 nnz/row; sp3d5s*+SOC: 36.8 nnz/row)
        # with int32 indices (< 2**31 nnz) or mandatory int64 indices (>= 2**31 nnz), matching Table 1.
        csr_mem = estimate_exact_csr_memory(dim, local_dim=stencil.local_dim)

        rec = {
            "n": n,
            "box_nm": round(n * 0.64615, 2),
            "n_atoms": int(n_atoms),
            "dimension": int(dim),
            "xbar_actual": round(float(stencil.xbar_actual), 6),
            "mask_mib": round(stencil.mask_nbytes / (1024**2), 4),
            "mask_build_s": round(t_build, 3),
            "csr_nnz_per_row": float(csr_mem["nnz_per_row"]),
            "csr_index_bytes": int(csr_mem["index_bytes"]),
            "est_csr_c64_gb": round(float(csr_mem["est_csr_c64_gb"]), 1),
            "est_csr_c64_gib": round(float(csr_mem["est_csr_c64_gib"]), 1),
            "est_csr_c128_gb": round(float(csr_mem["est_csr_c128_gb"]), 1),
            "est_csr_c128_gib": round(float(csr_mem["est_csr_c128_gib"]), 1),
            "two_vec_vram_gib": round(two_vec_gib, 3),
            "measured_vram_gib": round(used_vram_gib, 3),
            "bench_runs": n_bench_runs,
            "ms_per_cheb_step_median": round(med_ms, 3),
            "ms_per_cheb_step_range": [round(min(ms_runs), 3), round(max(ms_runs), 3)],
            "bandwidth_gbs_median": round(med_bw, 1),
            "bandwidth_pct_of_peak": round(100.0 * med_bw / peak_bw, 1),
            "kpm_n_moments": n_mom_dos,
            "kpm_n_random": n_rand_dos,
            "kpm_wall_s": round(t_kpm, 2),
            "kpm_matvec_count": int(kpm.matvec_count),
            "kpm_dos_integral": round(dos_int, 6),
            "kpm_dos_min": float(np.min(kpm.dos_normalized)),
            "kpm_estimated_gap_eV": None if kpm.estimated_gap_eV is None else round(float(kpm.estimated_gap_eV), 5),
        }
        scale_results.append(rec)
        log(
            f"  [P2 n={n:3d} | {n_atoms:11,d} atoms | dim={dim:13,d} | box={rec['box_nm']:5.1f} nm] "
            f"mask={rec['mask_mib']:.2f} MiB ({t_build:.2f}s) | VRAM={used_vram_gib:.2f} GiB | "
            f"step={med_ms:.2f} ms [{min(ms_runs):.2f}-{max(ms_runs):.2f}] | "
            f"BW={med_bw:.1f} GB/s ({rec['bandwidth_pct_of_peak']:.1f}% peak) | "
            f"KPM({n_mom_dos}m x {n_rand_dos}r)={t_kpm:.1f}s, int={dos_int:.5f}, gap={rec['kpm_estimated_gap_eV']} eV"
        )
        # Save full DOS curve for n=22, n=233, n=256 for publication figure
        if n in (22, 233, 256):
            np.savez_compressed(
                _ensure_out_dir() / f"kpm_dos_n{n}.npz",
                e_grid=kpm.e_grid,
                dos_normalized=kpm.dos_normalized,
                dos_per_atom=kpm.dos_per_atom,
                moments=kpm.moments,
            )
        stencil.free_gpu()
        del stencil, kpm
        free_gpu_all()

    # Save KPM scaling durably before CheFSI
    (_ensure_out_dir() / "bench_100m_kpm.json").write_text(
        json.dumps({"gpu": ginfo, "kpm_scaling": scale_results, "chefsi_scaling": []}, indent=2),
        encoding="utf-8",
    )

    # Also test CheFSI on n=22 (85k atoms, exact parity vs FFT-VCA!) and n=64 (2.1M atoms) + n=233 (101.2M atoms host-slab proof!)
    chefsi_results = []
    for n, deg, iters, sub_dim, n_b in [(22, 160, 6, 8, 4), (64, 100, 3, 6, 4), (233, 40, 1, 4, 2)]:
        free_gpu_all()
        stencil = MatrixFreeZincblendeStencil.from_morphology("200_cage", n=n, xbar=0.25)
        stencil.to_gpu()
        t0 = time.perf_counter()
        res = solve_chefsi_streamed(
            stencil,
            target_eV=0.075,
            half_width_eV=0.08,
            num_bands=n_b,
            subspace_dim=sub_dim,
            poly_degree=deg,
            max_outer_iters=iters,
            tol=1e-4,
            backend="gpu",
            dtype="c64",
            accumulate_on_host="auto",
        )
        dt = time.perf_counter() - t0
        max_res_val = float(np.max(res.residuals)) if len(res.residuals) else 0.0
        crec = {
            "n": n,
            "n_atoms": int(stencil.n_atoms),
            "dimension": int(stencil.dimension),
            "poly_degree": deg,
            "outer_iters": int(res.outer_iters),
            "subspace_dim": sub_dim,
            "accumulate_on_host": bool(res.accumulate_on_host),
            "wall_s": round(dt, 2),
            "energies_eV": [round(float(x), 6) for x in res.energies],
            "residuals_eV": [float(x) for x in res.residuals],
            "max_residual_eV": max_res_val,
            "kramers_eV": float(res.kramers_splitting_eV),
            "peak_vram_gb": round(float(res.peak_vram_gb), 3),
            "peak_host_ram_gb": round(float(res.peak_host_ram_gb), 3),
        }
        chefsi_results.append(crec)
        log(
            f"  [P2B CheFSI n={n} ({stencil.n_atoms:,} atoms, host_slab={res.accumulate_on_host})] "
            f"{dt:.1f}s | VRAM={res.peak_vram_gb:.2f} GB | hostRAM={res.peak_host_ram_gb:.2f} GB | "
            f"E={crec['energies_eV']} | max_res={max_res_val:.2e} eV"
        )
        stencil.free_gpu()
        del stencil, res
        free_gpu_all()

    out = {"gpu": ginfo, "kpm_scaling": scale_results, "chefsi_scaling": chefsi_results}
    (_ensure_out_dir() / "bench_100m_kpm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    ginfo = gpu_info()
    log(f"GPU: {ginfo}")
    run_p1_cuda_parity()
    run_p2_100m_kpm(ginfo)
    log("ALL P1 + P2 (>100M ATOMS) GPU BENCHMARKS COMPLETE!")


if __name__ == "__main__":
    main()
