"""Unit coverage for stateless hardware probing and budget clamping."""
import collections.abc
import concurrent.futures
import json
import os
import stat
import sys
import tempfile
import threading
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

# Support direct unittest and pytest invocation from an uninstalled worktree.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kane3d.system import (
    VALID_SOLVER_BACKENDS,
    ComputeDeviceProfile,
    GPUDeviceInfo,
    bind_cuda_device,
    clamp_workbench_params,
    compute_simulation_limits,
    compute_tiled_cell_count,
    mount_compute_device,
    parse_nvidia_smi_csv,
    probe_compute_device,
)


def _gpu(index, name, vram, source="mock", free=None, capability="8.9"):
    return GPUDeviceInfo(
        index,
        f"cuda:{index}",
        name,
        float(vram),
        float(vram - 0.5 if free is None else free),
        capability,
        source,
    )


def _profile(overrides=None, **kwargs):
    values = dict(
        requested_device="cpu",
        device_id="cpu",
        device_name="CPU",
        tier="cpu_minimal",
        is_gpu_mounted=False,
        gpu_index=None,
        cpu_cores=2,
        ram_total_gb=7.7,
        ram_avail_gb=5.0,
    )
    values.update(overrides or {})
    values.update(kwargs)
    return ComputeDeviceProfile(**values)


def _cupy_module(device_factory=None, device_count=0):
    class Runtime:
        @staticmethod
        def getDeviceCount():
            return device_count

    class Device:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            return device_factory(self.index, "enter")

        def __exit__(self, exc_type, exc, tb):
            return device_factory(self.index, "exit")

    return types.SimpleNamespace(cuda=types.SimpleNamespace(Device=Device, runtime=Runtime()))


class TestNvidiaCSV(unittest.TestCase):
    def test_valid_multiple_rows_and_mig_resilience(self):
        raw = "\n".join(
            [
                "0, NVIDIA L4, 24564, 23000, 8.9",
                "1, [N/A], [N/A], [N/A], [N/A]",
                "garbage",
                "",
                "2, Tesla T4",
                "3, NVIDIA A100, 40960, 39000, 8.0",
            ]
        )
        devices = parse_nvidia_smi_csv(raw)
        self.assertEqual([gpu.index for gpu in devices], [0, 3])
        self.assertEqual(devices[0].device_id, "cuda:0")
        self.assertEqual(devices[0].name, "NVIDIA L4")
        self.assertAlmostEqual(devices[0].vram_total_gb, 24564 / 1024.0)
        self.assertAlmostEqual(devices[0].vram_free_gb, 23000 / 1024.0)
        self.assertEqual(devices[0].compute_capability, "8.9")

    def test_quoted_name_and_bad_rows_do_not_hide_valid_rows(self):
        raw = (
            "0, \"GPU, Special\", 8192, 4096, 6.1\n"
            "-1, Bad Index, 100, 90, 1.0\n"
            "1, Zero Memory, 0, 0, 1.0\n"
            "2, Nonfinite, nan, 20, 1.0\n"
            "2, InfMem, inf, 20, 1.0\n"
            "2, NegInfFree, 2048, -inf, 1.0\n"
            "3, Truncated, 100\n"
            "bad\x00nul, Corrupted, 1024, 512, 7.5\n"
            "4, Good After Bad, 1024, -50, 7.5\n"
            "5, Clamped Free, 2048, 4096, 8.0\n"
        )
        devices = parse_nvidia_smi_csv(raw)
        self.assertEqual([gpu.index for gpu in devices], [0, 4, 5])
        self.assertEqual(devices[0].name, "GPU, Special")
        self.assertEqual(devices[1].vram_free_gb, 0.0)
        self.assertEqual(devices[2].vram_free_gb, devices[2].vram_total_gb)
        self.assertEqual(parse_nvidia_smi_csv(""), ())
        self.assertEqual(parse_nvidia_smi_csv(None), ())

    def test_dataclasses_are_frozen_and_json_serializable(self):
        gpu = GPUDeviceInfo(0, "cuda:0", "L4", 22.0, 21.8, "8.9", "mock")
        profile = probe_compute_device(
            "cuda:0", mock_gpus=[gpu], override_host_params=(8, 32.0, 20.0)
        )
        self.assertEqual(profile.mounted_device, "cuda:0")
        for value in (gpu, profile, compute_simulation_limits(profile)):
            with self.assertRaises(Exception):
                value.new_attribute = 1
            json.dumps(value.to_dict())
        self.assertEqual(profile.to_dict()["detected_gpus"][0]["index"], 0)


class TestProbe(unittest.TestCase):
    def test_auto_without_gpus(self):
        profile = probe_compute_device("auto", mock_gpus=[], override_host_params=(16, 64, 40))
        self.assertEqual(profile.device_id, "cpu")
        self.assertFalse(profile.is_gpu_mounted)
        self.assertIsNone(profile.gpu_index)
        self.assertEqual(profile.detected_gpus, ())
        self.assertIn("No usable GPU", profile.fallback_reason)

    def test_auto_selects_largest_vram_and_lowest_index_tie(self):
        profile = probe_compute_device(
            "auto",
            mock_gpus=[_gpu(2, "A100", 40), _gpu(0, "L4", 24), _gpu(1, "L4 B", 24)],
            override_host_params=(8, 32, 20),
        )
        self.assertEqual(profile.device_id, "cuda:2")
        self.assertEqual(profile.tier, "gpu_datacenter")
        tie = probe_compute_device(
            None, mock_gpus=[_gpu(3, "L4 B", 24), _gpu(1, "L4 A", 24)]
        )
        self.assertEqual(tie.requested_device, "auto")
        self.assertEqual(tie.device_id, "cuda:1")

    def test_explicit_indices_aliases_and_mount_compatibility(self):
        gpus = [_gpu(0, "T4", 15), _gpu(1, "L4", 22)]
        for requested, expected in ((" CUDA:0 ", "cuda:0"), ("cuda:1", "cuda:1"), ("gpu", "cuda:0"), ("cuda", "cuda:0")):
            profile = probe_compute_device(requested, mock_gpus=gpus)
            self.assertEqual(profile.device_id, expected)
            self.assertTrue(profile.is_gpu_mounted)
            self.assertEqual(profile.gpu_index, int(expected.split(":")[1]))
        self.assertEqual(
            mount_compute_device("cuda:1", mock_gpus=gpus, override_host_params=(8, 32.0, 20.0)),
            probe_compute_device("cuda:1", mock_gpus=gpus, override_host_params=(8, 32.0, 20.0)),
        )
        self.assertIs(mount_compute_device, probe_compute_device)

    def test_missing_and_malformed_devices_fall_back(self):
        for requested in ("cuda:9", "cuda:abc", "cuda:-1", "cuda:+0", "cuda:0_0", "tpu:9"):
            profile = probe_compute_device(requested, mock_gpus=[_gpu(0, "L4", 22)])
            self.assertEqual(profile.device_id, "cpu")
            self.assertTrue(profile.fallback_reason)
        empty_auto = probe_compute_device("", mock_gpus=[_gpu(0, "L4", 22)])
        self.assertEqual(empty_auto.device_id, "cuda:0")
        profile = probe_compute_device("gpu", mock_gpus=[])
        self.assertEqual(profile.device_id, "cpu")
        self.assertTrue(profile.fallback_reason)

    def test_explicit_cpu_still_reports_detected_gpus(self):
        gpu = _gpu(0, "L4", 22)
        profile = probe_compute_device("cpu", mock_gpus=[gpu], override_host_params=(16, 64, 40))
        self.assertEqual(profile.device_id, "cpu")
        self.assertEqual(profile.detected_gpus, (gpu,))
        self.assertEqual(profile.cpu_cores, 16)
        self.assertEqual(profile.ram_total_gb, 64.0)
        self.assertEqual(profile.ram_avail_gb, 40.0)

    def test_all_cpu_tiers(self):
        cases = [
            ((2, 7.7, 5.0), "cpu_minimal", 1800, 6, 3, "kane8_pw"),
            ((8, 32, 20), "cpu_standard", 6000, 8, 4, "kane8_pw_mffft"),
            ((16, 64, 40), "cpu_workstation", 16000, 12, 5, "kane8_pw_mffft"),
        ]
        for host, tier, atoms, n_uc, cutoff, solver in cases:
            with self.subTest(tier=tier):
                profile = probe_compute_device("cpu", mock_gpus=[], override_host_params=host)
                self.assertEqual(profile.tier, tier)
                limits = compute_simulation_limits(profile)
                self.assertEqual(limits.max_active_atoms, atoms)
                self.assertEqual(limits.max_n_uc, n_uc)
                self.assertEqual(limits.max_pw_cutoff_M, cutoff)
                self.assertEqual(limits.recommended_pw_solver, solver)

    def test_all_gpu_tiers(self):
        for vram, tier, atoms in ((8, "gpu_entry", 250000), (15, "gpu_entry", 250000), (22, "gpu_workstation", 2000000), (24, "gpu_workstation", 2000000), (40, "gpu_datacenter", 16000000), (80, "gpu_datacenter", 16000000)):
            with self.subTest(vram=vram):
                profile = probe_compute_device("auto", mock_gpus=[_gpu(0, "GPU", vram)])
                self.assertEqual(profile.tier, tier)
                limits = compute_simulation_limits(profile)
                self.assertEqual(limits.max_active_atoms, atoms)
                self.assertTrue(limits.is_gpu_mounted)
                self.assertEqual(limits.recommended_pw_solver, "kane8_pw_mffft")

    def test_physical_probe_errors_are_cleanly_contained(self):
        broken = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                runtime=types.SimpleNamespace(getDeviceCount=mock.Mock(side_effect=RuntimeError("driver")))
            )
        )
        with mock.patch.dict(sys.modules, {"cupy": broken}), mock.patch(
            "kane3d.system.hardware_governor.subprocess.run", side_effect=OSError("missing")
        ):
            profile = probe_compute_device("cuda:0", override_host_params=(4, 16, 10))
        self.assertEqual(profile.device_id, "cpu")
        self.assertEqual(profile.detected_gpus, ())
        self.assertFalse(profile.cupy_available)

    def test_cupy_dict_properties_and_nvidia_smi_cupy_available_flag(self):
        runtime = types.SimpleNamespace(
            getDeviceCount=lambda: 1,
            getDeviceProperties=lambda idx: {
                "name": b"NVIDIA L4",
                "totalGlobalMem": 24 * (1024 ** 3),
                "major": 8,
                "minor": 9,
            },
        )
        fake_cupy = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=runtime))
        with mock.patch.dict(sys.modules, {"cupy": fake_cupy}), mock.patch(
            "kane3d.system.hardware_governor.subprocess.run", side_effect=OSError("no smi")
        ):
            profile = probe_compute_device("auto", override_host_params=(8, 32, 20))
        self.assertEqual(profile.device_id, "cuda:0")
        self.assertEqual(profile.device_name, "NVIDIA L4")
        self.assertEqual(profile.compute_capability, "8.9")
        self.assertAlmostEqual(profile.vram_total_gb, 24.0)
        self.assertTrue(profile.cupy_available)

        smi_result = types.SimpleNamespace(
            returncode=0,
            stdout="0, NVIDIA L4, 24576, 23552, 8.9\n",
        )
        with mock.patch.dict(sys.modules, {"cupy": fake_cupy}), mock.patch(
            "kane3d.system.hardware_governor.subprocess.run", return_value=smi_result
        ):
            smi_profile = probe_compute_device("auto", override_host_params=(8, 32, 20))
        self.assertEqual(smi_profile.device_id, "cuda:0")
        self.assertTrue(smi_profile.cupy_available)
        self.assertAlmostEqual(smi_profile.vram_free_gb, 23.0)

    def test_concurrency_has_no_environment_or_cross_thread_state(self):
        self.assertIsNone(os.environ.get("KANE3D_COMPUTE_DEVICE"))
        before = dict(os.environ)
        gpu = _gpu(0, "L4", 22)

        def worker(worker_id):
            results = []
            for iteration in range(8):
                requested = "cuda:0" if (worker_id + iteration) % 2 == 0 else "cpu"
                profile = probe_compute_device(
                    requested, mock_gpus=[gpu], override_host_params=(16, 64, 40)
                )
                results.append((requested, profile.device_id, profile.tier, profile.is_gpu_mounted))
            return results

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            batches = list(pool.map(worker, range(32)))
        self.assertEqual(sum(map(len, batches)), 256)
        for batches_for_thread in batches:
            for requested, device, tier, mounted in batches_for_thread:
                if requested == "cuda:0":
                    self.assertEqual((device, tier, mounted), ("cuda:0", "gpu_workstation", True))
                else:
                    self.assertEqual((device, tier, mounted), ("cpu", "cpu_workstation", False))
        self.assertEqual(dict(os.environ), before)
        self.assertIsNone(os.environ.get("KANE3D_COMPUTE_DEVICE"))


class TestBindCudaDevice(unittest.TestCase):
    def test_cpu_is_noop_without_cupy_import(self):
        before = dict(os.environ)
        with mock.patch.dict(sys.modules, {"cupy": None}):
            with bind_cuda_device(_profile()):
                pass
        self.assertEqual(dict(os.environ), before)

    def test_enter_exit_and_caller_exception_propagation(self):
        events = []

        def device_factory(index, event):
            events.append((event, index))
            return None

        profile = _profile(
            overrides=dict(
                device_id="cuda:1", tier="gpu_workstation", is_gpu_mounted=True,
                gpu_index=1, detected_gpus=(_gpu(1, "L4", 22, source="nvidia-smi"),),
            )
        )
        before = dict(os.environ)
        with mock.patch.dict(sys.modules, {"cupy": _cupy_module(device_factory, 1)}):
            with self.assertRaisesRegex(RuntimeError, "caller failure"):
                with bind_cuda_device(profile):
                    events.append(("body", 1))
                    raise RuntimeError("caller failure")
        self.assertEqual(events, [("enter", 1), ("body", 1), ("exit", 1)])
        self.assertEqual(dict(os.environ), before)

    def test_mock_device_entry_failure_is_noop_but_body_error_propagates(self):
        def fail_entry(index, event):
            if event == "enter":
                raise RuntimeError("no CUDA device")
            return None

        profile = _profile(
            overrides=dict(
                device_id="cuda:0", tier="gpu_workstation", is_gpu_mounted=True,
                gpu_index=0, detected_gpus=(_gpu(0, "L4", 22),),
            )
        )
        with mock.patch.dict(sys.modules, {"cupy": _cupy_module(fail_entry, 0)}):
            with bind_cuda_device(profile):
                pass
            with self.assertRaisesRegex(ValueError, "body survives"):
                with bind_cuda_device(profile):
                    raise ValueError("body survives")

    def test_nonmock_device_entry_failure_raises(self):
        def fail_entry(index, event):
            raise RuntimeError("physical device unavailable")

        profile = _profile(
            overrides=dict(
                device_id="cuda:0", is_gpu_mounted=True, gpu_index=0,
                detected_gpus=(_gpu(0, "L4", 22, source="nvidia-smi"),),
            )
        )
        with mock.patch.dict(sys.modules, {"cupy": _cupy_module(fail_entry)}):
            with self.assertRaisesRegex(RuntimeError, "physical device unavailable"):
                with bind_cuda_device(profile):
                    self.fail("must not enter body")

    def test_exit_does_not_leak_outer_exception_and_rejects_bad_gpu_index(self):
        exit_args = []

        class RecordingDevice:
            def __init__(self, index):
                self.index = index

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                exit_args.append((exc_type, exc, tb))
                return None

        fake_cupy = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                Device=RecordingDevice,
                runtime=types.SimpleNamespace(getDeviceCount=lambda: 1),
            )
        )
        profile = _profile(
            overrides=dict(
                device_id="cuda:0", is_gpu_mounted=True, gpu_index=0,
                detected_gpus=(_gpu(0, "L4", 22, source="nvidia-smi"),),
            )
        )
        with mock.patch.dict(sys.modules, {"cupy": fake_cupy}):
            try:
                raise KeyError("outer error")
            except KeyError:
                with bind_cuda_device(profile):
                    pass
        self.assertEqual(exit_args, [(None, None, None)])

        for bad_idx in (True, -1):
            bad_profile = _profile(overrides=dict(is_gpu_mounted=True, gpu_index=bad_idx))
            with self.assertRaises(ValueError):
                with bind_cuda_device(bad_profile):
                    pass


class TestClamp(unittest.TestCase):
    def setUp(self):
        self.cpu_limits = compute_simulation_limits(
            probe_compute_device("cpu", mock_gpus=[], override_host_params=(2, 7.7, 5.0))
        )
        self.gpu_limits = compute_simulation_limits(
            probe_compute_device("cuda:0", mock_gpus=[_gpu(0, "L4", 22)])
        )

    def test_null_safe_spec_case_and_no_input_mutation(self):
        params = {"n_uc": None, "periodic_tiling": -2, "backend": "kane8_pw"}
        original = dict(params)
        out, warnings = clamp_workbench_params(params, self.cpu_limits)
        self.assertEqual(params, original)
        self.assertNotIn("n_uc", out)
        self.assertEqual(out["periodic_tiling"], 1)
        self.assertIn(out["backend"], ("kane8_pw", "kane8_pw_mffft"))
        self.assertEqual(out["compute_device"], self.cpu_limits.device_id)
        self.assertTrue(warnings)

    def test_f2_compute_device_never_becomes_backend(self):
        out, _ = clamp_workbench_params({"backend": "cuda:0"}, self.gpu_limits)
        self.assertEqual(out["compute_device"], "cuda:0")
        self.assertEqual(out["backend"], "kane8_pw_mffft")
        self.assertNotEqual(out["backend"], "cuda:0")
        out, warnings = clamp_workbench_params({"backend": "kane8_pw_mffft"}, self.cpu_limits)
        self.assertEqual(out["backend"], "kane8_pw")
        self.assertTrue(warnings)
        for backend in VALID_SOLVER_BACKENDS:
            out, _ = clamp_workbench_params({"backend": backend}, self.gpu_limits)
            self.assertEqual(out["backend"], backend)

    def test_f5_geometry_tiling_steps_down(self):
        params = {
            "topology": "sc_necked", "n_uc": 6, "periodic_tiling": 2,
            "core_diameter_nm": 3.4, "shell_thickness_nm": 0.3,
        }
        out, warnings = clamp_workbench_params(params, self.cpu_limits)
        self.assertEqual(out["periodic_tiling"], 1)
        self.assertTrue(any("periodic_tiling" in warning for warning in warnings))

    def test_f5_tiled_cell_counts(self):
        self.assertEqual(compute_tiled_cell_count("single_qd", 9), 1)
        self.assertEqual(compute_tiled_cell_count("finite_qd", 9), 1)
        self.assertEqual(compute_tiled_cell_count("square_2d", 3), 9)
        self.assertEqual(compute_tiled_cell_count("honeycomb_2d", 3), 9)
        self.assertEqual(compute_tiled_cell_count("sc_necked", 3), 27)
        self.assertEqual(compute_tiled_cell_count("perovskite", 2), 8)
        out, warnings = clamp_workbench_params(
            {"topology": "single_qd", "periodic_tiling": 2}, self.cpu_limits
        )
        self.assertEqual(out["periodic_tiling"], 1)
        self.assertTrue(warnings)

    def test_f5_upload_budget_and_render_decimation(self):
        out, warnings = clamp_workbench_params(
            {"active_source": "upload", "uploaded_n_atoms": 50000}, self.cpu_limits
        )
        self.assertTrue(out["solver_blocked_by_governor"])
        self.assertLessEqual(out["max_render_primitives"], 1800)
        self.assertTrue(any("downsample" in warning.lower() for warning in warnings))
        out, _ = clamp_workbench_params(
            {"active_source": " UPLOAD ", "uploaded_n_atoms": 1000}, self.cpu_limits
        )
        self.assertFalse(out["solver_blocked_by_governor"])
        self.assertEqual(out["max_render_primitives"], 1000)
        out, _ = clamp_workbench_params(
            {"active_source": "upload", "uploaded_n_atoms": -10}, self.cpu_limits
        )
        self.assertEqual(out["uploaded_n_atoms"], 0)
        self.assertFalse(out["solver_blocked_by_governor"])

    def test_all_lower_and_upper_bounds_and_geometry_guards(self):
        out, warnings = clamp_workbench_params(
            {
                "n_uc": 1, "perovskite_n_uc": 1, "periodic_tiling": 0,
                "pw_cutoff_M": 0, "kpm_moments": 1, "core_diameter_nm": 0.1,
                "shell_thickness_nm": -1, "neck_diameter_nm": -2,
            },
            self.cpu_limits,
        )
        self.assertGreaterEqual(out["n_uc"], 2)
        self.assertGreaterEqual(out["perovskite_n_uc"], 2)
        self.assertGreaterEqual(out["periodic_tiling"], 1)
        self.assertGreaterEqual(out["pw_cutoff_M"], 1)
        self.assertGreaterEqual(out["kpm_moments"], 32)
        self.assertEqual(out["core_diameter_nm"], 0.4)
        self.assertEqual(out["shell_thickness_nm"], 0.0)
        self.assertEqual(out["neck_diameter_nm"], 0.0)
        self.assertTrue(warnings)
        out, _ = clamp_workbench_params(
            {"n_uc": 999, "periodic_tiling": 999, "pw_cutoff_M": 999, "kpm_moments": 999999},
            self.cpu_limits,
        )
        self.assertEqual(out["n_uc"], self.cpu_limits.max_n_uc)
        # The full n_uc=6 box plus 3D tiling exceeds the atom budget, so
        # validate the upper tiling bound separately with a smaller cell.
        out, _ = clamp_workbench_params(
            {"n_uc": 1, "periodic_tiling": 999, "pw_cutoff_M": 999, "kpm_moments": 999999},
            self.cpu_limits,
        )
        self.assertEqual(out["n_uc"], 2)
        self.assertEqual(out["periodic_tiling"], self.cpu_limits.max_periodic_tiling)
        self.assertEqual(out["pw_cutoff_M"], self.cpu_limits.max_pw_cutoff_M)
        self.assertEqual(out["kpm_moments"], self.cpu_limits.max_kpm_moments)

    def test_active_atoms_per_cell_steps_n_uc_down(self):
        out, warnings = clamp_workbench_params(
            {"n_uc": 6, "active_atoms_per_cell": 3000}, self.cpu_limits
        )
        self.assertLess(out["n_uc"], 6)
        self.assertLessEqual(3000 * (out["n_uc"] / 6) ** 3, self.cpu_limits.max_active_atoms)
        self.assertTrue(warnings)

    def test_perovskite_steps_down_and_2d_uses_squared_tiling(self):
        tighter_limits = replace(self.cpu_limits, max_active_atoms=500)
        out, warnings = clamp_workbench_params(
            {"topology": "perovskite", "perovskite_n_uc": 6}, tighter_limits
        )
        self.assertLessEqual(5 * out["perovskite_n_uc"] ** 3, 500)
        self.assertLess(out["perovskite_n_uc"], 6)
        self.assertTrue(warnings)

        out_p_active, warnings_p_active = clamp_workbench_params(
            {"topology": "perovskite", "perovskite_n_uc": 6, "active_atoms_per_cell": 1500},
            tighter_limits,
        )
        self.assertLess(out_p_active["perovskite_n_uc"], 6)
        self.assertLessEqual(1500 * (out_p_active["perovskite_n_uc"] / 6) ** 3, 500)
        self.assertTrue(warnings_p_active)

        # Discriminate 2D (tiling**2) vs 3D (tiling**3): n_uc=4 -> 512 atoms/cell.
        # At budget=2500: 512*4=2048 <= 2500 (2D keeps tiling=2), 512*8=4096 > 2500 (3D steps to 1).
        mid_limits = replace(self.cpu_limits, max_active_atoms=2500)
        for topo_2d in ("square_2d", "honeycomb_2d"):
            out_2d, _ = clamp_workbench_params(
                {"topology": topo_2d, "n_uc": 4, "periodic_tiling": 2}, mid_limits
            )
            self.assertEqual(out_2d["periodic_tiling"], 2)
        out_3d, _ = clamp_workbench_params(
            {"topology": "sc_necked", "n_uc": 4, "periodic_tiling": 2}, mid_limits
        )
        self.assertEqual(out_3d["periodic_tiling"], 1)

    def test_bool_nan_inf_and_string_edge_cases(self):
        bad_params = {
            "n_uc": True,
            "perovskite_n_uc": False,
            "periodic_tiling": "3.0",
            "pw_cutoff_M": "abc",
            "kpm_moments": float("inf"),
            "core_diameter_nm": float("nan"),
            "shell_thickness_nm": float("inf"),
            "neck_diameter_nm": True,
            "a0_A": 0.0,
            "active_atoms_per_cell": "invalid",
            "backend": " kane8_pw ",
        }
        original = dict(bad_params)
        out, warnings = clamp_workbench_params(bad_params, self.cpu_limits)
        self.assertEqual(bad_params, original)
        for dropped in (
            "n_uc",
            "perovskite_n_uc",
            "pw_cutoff_M",
            "kpm_moments",
            "core_diameter_nm",
            "shell_thickness_nm",
            "neck_diameter_nm",
            "a0_A",
            "active_atoms_per_cell",
        ):
            self.assertNotIn(dropped, out)
        self.assertEqual(out["periodic_tiling"], 1)
        self.assertEqual(out["backend"], "kane8_pw")
        self.assertGreaterEqual(len(warnings), 9)

        # Float string within bounds parses cleanly without warning.
        out_str, _ = clamp_workbench_params(
            {"n_uc": "4.0", "periodic_tiling": "1", "backend": True}, self.cpu_limits
        )
        self.assertEqual(out_str["n_uc"], 4)
        self.assertEqual(out_str["periodic_tiling"], 1)
        self.assertEqual(out_str["backend"], self.cpu_limits.recommended_pw_solver)

        # Malformed upload atom counts fail closed.
        for bad_count in (True, float("nan"), float("inf"), "not_a_number"):
            out_up, warn_up = clamp_workbench_params(
                {"active_source": "upload", "uploaded_n_atoms": bad_count}, self.cpu_limits
            )
            self.assertTrue(out_up["solver_blocked_by_governor"])
            self.assertNotIn("uploaded_n_atoms", out_up)
            self.assertTrue(warn_up)

        # single_qd reset emits only the single-QD warning, not a bogus budget warning.
        out_sqd, warn_sqd = clamp_workbench_params(
            {"topology": "single_qd", "n_uc": 2, "periodic_tiling": 2}, self.cpu_limits
        )
        self.assertEqual(out_sqd["periodic_tiling"], 1)
        self.assertEqual(len(warn_sqd), 1)
        self.assertIn("single-QD", warn_sqd[0])

        with self.assertRaises(TypeError):
            compute_tiled_cell_count("sc_necked", True)

    def test_auditor_regressions_postcondition_understated_override_cutoff_and_upload_fail_closed(self):
        # 1. Postcondition when minimum n_uc=2 still exceeds max_active_atoms (50000 * (2/6)^3 = 1852 > 1800)
        out_over, warn_over = clamp_workbench_params(
            {
                "n_uc": 6,
                "active_atoms_per_cell": 50000,
                "solver_blocked_by_governor": False,
                "max_render_primitives": 999999,
            },
            self.cpu_limits,
        )
        self.assertEqual(out_over["n_uc"], 2)
        self.assertTrue(out_over["solver_blocked_by_governor"])
        self.assertLessEqual(out_over["max_render_primitives"], self.cpu_limits.max_render_primitives)
        self.assertGreater(out_over["active_atoms_per_cell"], self.cpu_limits.max_active_atoms)
        self.assertTrue(any("blocking solver execution" in w.lower() for w in warn_over))

        # 2. Understated active_atoms_per_cell=1 cannot hide 8,640-atom tiled perovskite geometry
        out_p, warn_p = clamp_workbench_params(
            {
                "topology": "perovskite",
                "perovskite_n_uc": 6,
                "periodic_tiling": 2,
                "active_atoms_per_cell": 1,
            },
            self.cpu_limits,
        )
        self.assertEqual(out_p["periodic_tiling"], 1)
        self.assertEqual(out_p["active_atoms_per_cell"], 5 * (out_p["perovskite_n_uc"] ** 3))
        self.assertLessEqual(
            out_p["active_atoms_per_cell"] * compute_tiled_cell_count("perovskite", out_p["periodic_tiling"]),
            self.cpu_limits.max_active_atoms,
        )
        self.assertTrue(any("understated" in w.lower() for w in warn_p))

        # 3. CPU standard tier (max_pw_cutoff_M=4) downgrades kane8_pw_mffft when requested pw_cutoff_M=3
        cpu_std_limits = compute_simulation_limits(
            probe_compute_device("cpu", mock_gpus=[], override_host_params=(8, 32.0, 20.0))
        )
        self.assertEqual(cpu_std_limits.max_pw_cutoff_M, 4)
        out_m3, warn_m3 = clamp_workbench_params(
            {"backend": "kane8_pw_mffft", "pw_cutoff_M": 3},
            cpu_std_limits,
        )
        self.assertEqual(out_m3["backend"], "kane8_pw")
        self.assertTrue(warn_m3)
        out_m4, _ = clamp_workbench_params(
            {"backend": "kane8_pw_mffft", "pw_cutoff_M": 4},
            cpu_std_limits,
        )
        self.assertEqual(out_m4["backend"], "kane8_pw_mffft")

        # 4. Absent or None uploaded_n_atoms fails closed and caps max_render_primitives
        for missing_upload in (
            {"active_source": "upload", "solver_blocked_by_governor": False, "max_render_primitives": 999999},
            {"active_source": "upload", "uploaded_n_atoms": None, "solver_blocked_by_governor": False, "max_render_primitives": 999999},
        ):
            out_missing, warn_missing = clamp_workbench_params(missing_upload, self.cpu_limits)
            self.assertTrue(out_missing["solver_blocked_by_governor"])
            self.assertLessEqual(out_missing["max_render_primitives"], self.cpu_limits.max_render_primitives)
            self.assertTrue(warn_missing)

    def test_nvidia_smi_without_executable_cupy_falls_back_to_cpu_and_uses_abs_path_across_threads(self):
        smi_result = types.SimpleNamespace(
            returncode=0,
            stdout="0, NVIDIA L4, 24576, 23552, 8.9\n",
        )
        broken_cupy = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                runtime=types.SimpleNamespace(
                    getDeviceCount=mock.Mock(side_effect=RuntimeError("driver mismatch"))
                )
            )
        )
        seen_cmds = []

        def fake_run(cmd, **kwargs):
            seen_cmds.append(cmd[0])
            return smi_result

        with mock.patch.dict(sys.modules, {"cupy": broken_cupy}), mock.patch(
            "kane3d.system.hardware_governor.subprocess.run", side_effect=fake_run
        ):
            for req in ("auto", "gpu", "cuda:0"):
                prof = probe_compute_device(req, override_host_params=(8, 32.0, 20.0))
                self.assertEqual(prof.device_id, "cpu")
                self.assertFalse(prof.is_gpu_mounted)
                self.assertFalse(prof.cupy_available)
                self.assertEqual(len(prof.detected_gpus), 1)
                self.assertIsNotNone(prof.fallback_reason)
                self.assertIn("CuPy/CUDA runtime", prof.fallback_reason or "")

            # 32-thread concurrent execution on the physical probe path with zero os.environ access
            def thread_job(tid):
                target = "cuda:0" if tid % 2 == 0 else "cpu"
                return probe_compute_device(target, override_host_params=(8, 32.0, 20.0))

            with mock.patch("kane3d.system.hardware_governor.os.environ", new=types.MappingProxyType({})):
                with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
                    profs = list(pool.map(thread_job, range(32)))
            self.assertEqual(len(profs), 32)
            self.assertTrue(all(p.device_id == "cpu" and not p.is_gpu_mounted for p in profs))
            self.assertTrue(all(os.path.isabs(c) for c in seen_cmds))

    def test_restricted_visibility_remapped_cupy_devices_and_mixed_topology_and_extreme_a0(self):
        # B1: nvidia-smi reports GPU 0 (T4 15GB) and GPU 1 (A100 40GB), while CuPy exposes
        # only 1 logical device (index 0 -> remapped A100 40GB).
        smi_two_gpus = types.SimpleNamespace(
            returncode=0,
            stdout=(
                "0, Tesla T4, 15360, 14800, 7.5\n"
                "1, NVIDIA A100, 40960, 39500, 8.0\n"
            ),
        )
        remapped_runtime = types.SimpleNamespace(
            getDeviceCount=lambda: 1,
            getDeviceProperties=lambda idx: (
                {
                    "name": b"NVIDIA A100",
                    "totalGlobalMem": 40 * (1024 ** 3),
                    "major": 8,
                    "minor": 0,
                }
                if idx == 0
                else (_ for _ in ()).throw(RuntimeError("invalid device ordinal"))
            ),
        )
        remapped_cupy = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=remapped_runtime))
        with mock.patch.dict(sys.modules, {"cupy": remapped_cupy}), mock.patch(
            "kane3d.system.hardware_governor.subprocess.run", return_value=smi_two_gpus
        ):
            # Requesting cuda:1 must NOT mount an unexposed ordinal
            p_cuda1 = probe_compute_device("cuda:1", override_host_params=(8, 32.0, 20.0))
            self.assertEqual(p_cuda1.device_id, "cpu")
            self.assertFalse(p_cuda1.is_gpu_mounted)
            self.assertTrue(p_cuda1.cupy_available)

            # Requesting auto or cuda:0 mounts logical cuda:0 with A100 40GB datacenter tier (not T4 15GB)
            for req in ("auto", "cuda:0", "gpu"):
                p_ok = probe_compute_device(req, override_host_params=(8, 32.0, 20.0))
                self.assertEqual(p_ok.device_id, "cuda:0")
                self.assertTrue(p_ok.is_gpu_mounted)
                self.assertEqual(p_ok.tier, "gpu_datacenter")
                self.assertAlmostEqual(p_ok.vram_total_gb, 40.0)

        # B2: explicit non-perovskite topology is never overridden by incidental perovskite_n_uc
        out_mixed, warn_mixed = clamp_workbench_params(
            {"topology": "sc_necked", "perovskite_n_uc": 2, "periodic_tiling": 2},
            self.cpu_limits,
        )
        self.assertEqual(out_mixed["periodic_tiling"], 1)
        self.assertTrue(any("periodic_tiling reduced" in w for w in warn_mixed))

        # B3 / R1: extreme finite floats and oversized JSON integers (10**400) never raise
        for extreme in (
            {"a0_A": 1e-200, "core_diameter_nm": 3.4, "n_uc": 4},
            {"a0_A": 1e200, "core_diameter_nm": 1e200, "shell_thickness_nm": 1e200, "n_uc": 4},
        ):
            out_ext, warn_ext = clamp_workbench_params(extreme, self.cpu_limits)
            self.assertGreaterEqual(out_ext["a0_A"], 0.5)
            self.assertLessEqual(out_ext["a0_A"], 100.0)
            self.assertTrue(warn_ext)

        out_huge_a0, warn_huge_a0 = clamp_workbench_params(
            {"a0_A": 10 ** 400, "core_diameter_nm": 3.4}, self.cpu_limits
        )
        self.assertNotIn("a0_A", out_huge_a0)
        self.assertTrue(warn_huge_a0)

        out_huge_core, warn_huge_core = clamp_workbench_params(
            {"core_diameter_nm": 10 ** 400, "n_uc": 4}, self.cpu_limits
        )
        self.assertNotIn("core_diameter_nm", out_huge_core)
        self.assertTrue(warn_huge_core)

        out_huge_atoms, warn_huge_atoms = clamp_workbench_params(
            {"active_atoms_per_cell": 10 ** 400, "n_uc": 6}, self.cpu_limits
        )
        self.assertEqual(out_huge_atoms["n_uc"], 2)
        self.assertTrue(out_huge_atoms["solver_blocked_by_governor"])
        self.assertTrue(warn_huge_atoms)

        # Exceed CPython's 4,300-digit int_max_str_digits threshold without raising ValueError
        mega = 10 ** 5000
        out_mega1, warn_mega1 = clamp_workbench_params(
            {"n_uc": mega, "core_diameter_nm": mega, "a0_A": mega}, self.cpu_limits
        )
        self.assertEqual(out_mega1["n_uc"], self.cpu_limits.max_n_uc)
        self.assertNotIn("core_diameter_nm", out_mega1)
        self.assertNotIn("a0_A", out_mega1)
        self.assertGreaterEqual(len(warn_mega1), 3)

        out_mega2, warn_mega2 = clamp_workbench_params(
            {"active_atoms_per_cell": mega, "n_uc": 6}, self.cpu_limits
        )
        self.assertEqual(out_mega2["n_uc"], 2)
        self.assertTrue(out_mega2["solver_blocked_by_governor"])
        self.assertTrue(warn_mega2)

        out_mega3, warn_mega3 = clamp_workbench_params(
            {"active_source": "upload", "uploaded_n_atoms": mega}, self.cpu_limits
        )
        self.assertTrue(out_mega3["solver_blocked_by_governor"])
        self.assertLessEqual(out_mega3["max_render_primitives"], self.cpu_limits.max_render_primitives)
        self.assertTrue(warn_mega3)

        # Customized SimulationBudgetLimits with 10**5000 upper bounds + oversized CUDA suffix
        mega_limits = replace(
            self.cpu_limits,
            max_n_uc=mega,
            max_active_atoms=mega,
            max_render_primitives=mega,
        )
        out_mega_lim, warn_mega_lim = clamp_workbench_params(
            {"n_uc": 1, "active_source": "upload", "uploaded_n_atoms": mega * 10},
            mega_limits,
        )
        self.assertEqual(out_mega_lim["n_uc"], 2)
        self.assertTrue(out_mega_lim["solver_blocked_by_governor"])
        self.assertTrue(warn_mega_lim)
        for warning_batch in (warn_mega1, warn_mega2, warn_mega3, warn_mega_lim):
            self.assertTrue(all(len(msg) <= 240 for msg in warning_batch))

        huge_cuda = probe_compute_device("cuda:" + ("9" * 5000), mock_gpus=[_gpu(0, "L4", 22)])
        self.assertEqual(huge_cuda.device_id, "cpu")
        self.assertLessEqual(len(huge_cuda.fallback_reason or ""), 240)

    def test_barrier_32_threads_real_subprocess_zero_environ_reads_and_writes(self):
        class EnvironSentinel(collections.abc.MutableMapping):
            def __init__(self):
                self._data = {"PATH": "/usr/bin:/bin"}
                self._lock = threading.Lock()
                self.reads = 0
                self.writes = 0

            def _record_read(self):
                with self._lock:
                    self.reads += 1

            def _record_write(self):
                with self._lock:
                    self.writes += 1

            def __getitem__(self, key):
                self._record_read()
                return self._data[key]

            def get(self, key, default=None):
                self._record_read()
                return self._data.get(key, default)

            def __contains__(self, key):
                self._record_read()
                return key in self._data

            def __iter__(self):
                self._record_read()
                return iter(list(self._data))

            def __len__(self):
                self._record_read()
                return len(self._data)

            def keys(self):
                self._record_read()
                return self._data.keys()

            def items(self):
                self._record_read()
                return self._data.items()

            def values(self):
                self._record_read()
                return self._data.values()

            def copy(self):
                self._record_read()
                return dict(self._data)

            def __setitem__(self, key, value):
                self._record_write()
                self._data[key] = value

            def __delitem__(self, key):
                self._record_write()
                del self._data[key]

        runtime = types.SimpleNamespace(
            getDeviceCount=lambda: 1,
            getDeviceProperties=lambda idx: {
                "name": b"NVIDIA L4",
                "totalGlobalMem": 24 * (1024 ** 3),
                "major": 8,
                "minor": 9,
            },
        )
        fake_cupy = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                runtime=runtime,
                Device=lambda idx: contextlib.nullcontext(),
            )
        )

        import contextlib

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_smi = Path(tmpdir) / "nvidia-smi"
            fake_smi.write_text(
                "#!/bin/sh\nprintf '0, NVIDIA L4, 24576, 23552, 8.9\\n'\n",
                encoding="utf-8",
            )
            fake_smi.chmod(stat.S_IRWXU)

            sentinel = EnvironSentinel()
            barrier = threading.Barrier(32)

            def worker(tid):
                barrier.wait(timeout=10.0)
                req = "cuda:0" if tid % 2 == 0 else "cpu"
                prof = probe_compute_device(req, override_host_params=(8, 32.0, 20.0))
                with bind_cuda_device(prof):
                    lim = compute_simulation_limits(prof)
                self.assertEqual(len(prof.detected_gpus), 1)
                det = prof.detected_gpus[0]
                return req, prof.device_id, prof.is_gpu_mounted, lim.tier, det.probe_source, det.vram_free_gb

            with (
                mock.patch.dict(sys.modules, {"cupy": fake_cupy}),
                mock.patch(
                    "kane3d.system.hardware_governor._NVIDIA_SMI_ABS_PATHS",
                    (str(fake_smi),),
                ),
                mock.patch("os.environ", sentinel),
            ):
                with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
                    futures = [pool.submit(worker, i) for i in range(32)]
                    outcomes = [f.result(timeout=15.0) for f in futures]

            self.assertEqual(len(outcomes), 32)
            self.assertEqual(sentinel.reads, 0)
            self.assertEqual(sentinel.writes, 0)
            for req, dev_id, mounted, tier, probe_src, free_gb in outcomes:
                self.assertEqual(probe_src, "cupy+nvidia-smi")
                self.assertAlmostEqual(free_gb, 23.0)
                if req == "cuda:0":
                    self.assertEqual((dev_id, mounted, tier), ("cuda:0", True, "gpu_workstation"))
                else:
                    self.assertEqual((dev_id, mounted, tier), ("cpu", False, "cpu_standard"))


if __name__ == "__main__":
    unittest.main()
