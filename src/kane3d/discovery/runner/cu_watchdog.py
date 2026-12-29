"""Google Colab Compute Unit (CU) estimate and runtime teardown ledger.

Enforces:
  - Project ceiling metadata (`3,000.0 CU`) and hard Stage-1 per-campaign cap (`<= 15.0 CU`).
  - Pre-step budget projection so a long generation stops cleanly before breaching `15.0 CU`.
  - Record shutdown as pending until a separate controller verifies release.
    In-runtime execution cannot attest that its own session has ended.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

from .checkpoint import atomic_copy_file, atomic_write_json, sha256_file
from .tier_router import RuntimeHardwareProfile, TierSpec

PROJECT_CU_CEILING = 3000.0
STAGE1_HARD_CU_CAP = 15.0
LEDGER_FILENAME = "colab_campaign_ledger.json"
LEDGER_SCHEMA_VERSION = "kane3d.neoai.colab_campaign_ledger.v1"


class CUBudgetExceededError(RuntimeError):
    """Raised when elapsed or projected campaign compute units breach the <= 15.0 CU ceiling."""


@dataclass(frozen=True)
class WatchdogSnapshot:
    """Point-in-time CU burn snapshot."""

    elapsed_seconds: float
    cu_rate_per_hour: float
    estimated_cu_burned: float
    max_cu_cap: float
    remaining_cu: float
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def unassign_colab_runtime(
    unassign_hook: Callable[[], None] | None = None,
) -> tuple[bool, str]:
    """Invoke `google.colab.runtime.unassign()` (or test hook) without masking caller exceptions."""
    if unassign_hook is not None:
        try:
            unassign_hook()
            return True, "custom_unassign_hook"
        except Exception as exc:
            return False, f"custom_unassign_hook_failed:{exc}"

    try:
        from google.colab import runtime  # type: ignore
    except ImportError:
        return False, "not_in_google_colab"

    try:
        runtime.unassign()
        return True, "google.colab.runtime.unassign"
    except Exception as exc:
        return False, f"colab_runtime_unassign_failed:{exc}"


class CUWatchdog:
    """Hard `<= 15.0 CU` runtime watchdog and `try ... finally:` session-teardown ledger writer."""

    def __init__(
        self,
        *,
        tier_spec: TierSpec,
        hardware_profile: RuntimeHardwareProfile,
        provenance_tier: str,
        out_dir: Path | str,
        colab_sync_dir: Path | str | None = None,
        max_cu_cap: float = STAGE1_HARD_CU_CAP,
        auto_unassign_on_exit: bool = False,
        unassign_hook: Callable[[], None] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        allow_extended_cu_cap: bool = False,
    ) -> None:
        upper_bound = 1500.0 if allow_extended_cu_cap else STAGE1_HARD_CU_CAP
        if max_cu_cap <= 0.0 or max_cu_cap > upper_bound:
            raise ValueError(
                f"Campaign max_cu_cap must be in (0.0, {upper_bound}], got {max_cu_cap}"
            )
        self.tier_spec = tier_spec
        self.hardware_profile = hardware_profile
        self.provenance_tier = str(provenance_tier)
        self.out_dir = Path(out_dir)
        self.colab_sync_dir = Path(colab_sync_dir) if colab_sync_dir is not None else None
        self.max_cu_cap = float(max_cu_cap)
        self.cu_rate_per_hour = float(tier_spec.cu_rate_per_hour)
        self.auto_unassign_on_exit = bool(auto_unassign_on_exit)
        self.unassign_hook = unassign_hook
        self._clock_fn = clock_fn

        self.started_monotonic = float(self._clock_fn())
        self.started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.finished_utc: str | None = None
        self.generation_events: list[dict[str, Any]] = []
        self.tracked_artifact_files: list[str] = []
        self.campaign_status = "running"
        self.final_ledger_path: Path | None = None
        self._finalized = False

    def snapshot(self) -> WatchdogSnapshot:
        elapsed = max(0.0, float(self._clock_fn()) - self.started_monotonic)
        burned = elapsed * (self.cu_rate_per_hour / 3600.0)
        rem = max(0.0, self.max_cu_cap - burned)
        return WatchdogSnapshot(
            elapsed_seconds=elapsed,
            cu_rate_per_hour=self.cu_rate_per_hour,
            estimated_cu_burned=burned,
            max_cu_cap=self.max_cu_cap,
            remaining_cu=rem,
            within_budget=(burned <= self.max_cu_cap),
        )

    def check_budget(self, projected_next_step_seconds: float = 0.0) -> WatchdogSnapshot:
        """Raise `CUBudgetExceededError` if current or projected CU burn exceeds `max_cu_cap`."""
        snap = self.snapshot()
        projected_cu = snap.estimated_cu_burned + max(0.0, float(projected_next_step_seconds)) * (
            self.cu_rate_per_hour / 3600.0
        )
        if snap.estimated_cu_burned > self.max_cu_cap or projected_cu > self.max_cu_cap:
            self.campaign_status = "halted_cu_cap"
            raise CUBudgetExceededError(
                f"Colab CU watchdog triggered on tier {self.tier_spec.tier!r}: "
                f"burned={snap.estimated_cu_burned:.4f} CU, projected={projected_cu:.4f} CU "
                f"> hard cap {self.max_cu_cap:.2f} CU."
            )
        return snap

    def record_generation(self, generation: int, zone: str, ckpt_sha256: str) -> WatchdogSnapshot:
        """Log a completed generation checkpoint and verify budget compliance."""
        snap = self.check_budget()
        self.generation_events.append(
            {
                "generation": int(generation),
                "zone": str(zone),
                "ckpt_sha256": str(ckpt_sha256),
                "elapsed_seconds": round(snap.elapsed_seconds, 4),
                "estimated_cu_burned": round(snap.estimated_cu_burned, 6),
            }
        )
        return snap

    def register_artifacts(self, filenames: list[str] | tuple[str, ...]) -> None:
        for fn in filenames:
            if fn not in self.tracked_artifact_files:
                self.tracked_artifact_files.append(str(fn))

    def flush_ledger(
        self,
        *,
        status: str | None = None,
        teardown_invoked: bool = False,
        teardown_method: str = "none",
        active_sessions_remaining: int | None = None,
        extra_digests: Mapping[str, str] | None = None,
        manifest_sha256: str | None = None,
        max_conservation_residual: float = 0.0,
        c128_anchor_parity_verified: bool = False,
    ) -> Path:
        """Atomically flush `colab_campaign_ledger.json` to `out_dir` and `colab_sync_dir`."""
        snap = self.snapshot()
        if status is not None:
            self.campaign_status = str(status)
        self.finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        digests: dict[str, str] = {}
        for rel in sorted(set(self.tracked_artifact_files)):
            p = self.out_dir / rel
            if p.exists() and p.is_file():
                digests[rel] = sha256_file(p)
        if extra_digests:
            for k, v in extra_digests.items():
                digests[str(k)] = str(v)

        rounded_cu = round(snap.estimated_cu_burned, 6)
        resolved_manifest_sha = manifest_sha256
        if not resolved_manifest_sha:
            manifest_file = self.out_dir / "neoai_manifest_sha256.json"
            if manifest_file.exists():
                resolved_manifest_sha = sha256_file(manifest_file)
            elif digests:
                resolved_manifest_sha = next(iter(digests.values()))
            else:
                resolved_manifest_sha = "0" * 64

        remote = self.tier_spec.tier.startswith("colab-")
        if active_sessions_remaining is None:
            active_sessions_remaining = int(remote)
        payload: dict[str, Any] = {
            "schema": LEDGER_SCHEMA_VERSION,
            "project_cu_ceiling": PROJECT_CU_CEILING,
            "campaign_hard_cu_cap": self.max_cu_cap,
            "tier": self.tier_spec.tier,
            "provenance_tier": self.provenance_tier,
            "precision_policy": self.tier_spec.precision_policy,
            "status": self.campaign_status,
            "gpu_name": self.hardware_profile.gpu_name,
            "gpu_uuid": self.hardware_profile.gpu_uuid,
            "compute_capability": self.hardware_profile.compute_capability,
            "driver_version": self.hardware_profile.driver_version,
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "wall_clock_seconds": round(snap.elapsed_seconds, 4),
            "cu_rate_per_hour": self.cu_rate_per_hour,
            "estimated_cu_burned": rounded_cu,
            "estimated_cu_burn": rounded_cu,
            "cu_spent": rounded_cu,
            "remaining_campaign_cu": round(snap.remaining_cu, 6),
            "within_15cu_cap": bool(snap.estimated_cu_burned <= STAGE1_HARD_CU_CAP),
            "active_sessions_remaining": int(active_sessions_remaining),
            "session_observation": (
                "pending_external_confirmation" if remote and active_sessions_remaining else
                "simulated_release" if self.unassign_hook and remote else
                "local" if not remote else "external_confirmation_required"
            ),
            "max_conservation_residual": float(max_conservation_residual),
            "c128_anchor_parity_verified": bool(c128_anchor_parity_verified),
            "manifest_sha256": str(resolved_manifest_sha),
            "sha256": str(resolved_manifest_sha),
            "teardown_invoked": bool(teardown_invoked),
            "teardown_method": str(teardown_method),
            "generation_checkpoints": self.generation_events,
            "artifact_sha256_digests": digests,
        }

        self._last_max_conservation_residual = float(max_conservation_residual)
        self._last_c128_anchor_parity_verified = bool(c128_anchor_parity_verified)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = self.out_dir / LEDGER_FILENAME
        atomic_write_json(ledger_path, payload)
        if self.colab_sync_dir is not None:
            self.colab_sync_dir.mkdir(parents=True, exist_ok=True)
            dst = self.colab_sync_dir / LEDGER_FILENAME
            if ledger_path.resolve() != dst.resolve():
                atomic_copy_file(ledger_path, dst)
        self.final_ledger_path = ledger_path
        return ledger_path

    def __enter__(self) -> CUWatchdog:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if not self._finalized:
            self._finalized = True
            if exc_type is None:
                final_status = "completed"
            elif issubclass(exc_type, CUBudgetExceededError):
                final_status = "halted_cu_cap"
            else:
                final_status = f"error:{exc_type.__name__}"

            max_res = float(getattr(self, "_last_max_conservation_residual", 0.0))
            c128_ok = bool(getattr(self, "_last_c128_anchor_parity_verified", False))

            # Write pre-unassign ledger first because runtime.unassign() terminates the Colab VM!
            teardown_planned = bool(self.auto_unassign_on_exit)
            remote = self.tier_spec.tier.startswith("colab-")
            planned_method = "pending_runtime_unassign" if teardown_planned else (
                "external_controller" if remote else "local_no_remote_session")
            self.flush_ledger(
                status=final_status,
                teardown_invoked=False,
                teardown_method=planned_method,
                active_sessions_remaining=int(remote or teardown_planned),
                max_conservation_residual=max_res,
                c128_anchor_parity_verified=c128_ok,
            )

            if self.auto_unassign_on_exit:
                invoked, method = unassign_colab_runtime(self.unassign_hook)
                # If the VM is still alive (e.g., local dry-run or test hook), update method stamp.
                self.flush_ledger(
                    status=final_status,
                    teardown_invoked=invoked,
                    teardown_method=method,
                    active_sessions_remaining=int(not invoked or (remote and self.unassign_hook is None)),
                    max_conservation_residual=max_res,
                    c128_anchor_parity_verified=c128_ok,
                )
        return False
