"""Preemption-proof single-file atomic .ckpt.npz checkpointing and coordinate-hashed RNG.

Guarantees:
  1. Coordinate-hashed deterministic RNG streams derived via SHA-256 -> SeedSequence so
     stochastic evaluation at `(master_seed, zone, generation, candidate_idx)` is 100%
     independent of preemption history or execution order.
  2. Single-file `.ckpt.npz` persistence written via temporary file + `flush()` + `os.fsync()`
     + atomic `os.replace()` (+ POSIX directory `fsync`), embedding both JSON metadata,
     metadata SHA-256, and per-array raw-byte SHA-256 digests (`allow_pickle=False`).
  3. Per-generation atomic `neoai_manifest_sha256.json` update + optional direct mirroring
     to `--colab-sync-dir` on mounted Google Drive.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any
import uuid

import numpy as np

MANIFEST_FILENAME = "neoai_manifest_sha256.json"
CKPT_SCHEMA_VERSION = "kane3d.neoai.ckpt.v1"
MANIFEST_SCHEMA_VERSION = "kane3d.neoai.manifest.v1"


def _json_default(obj: Any) -> Any:
    """Serialize NumPy scalars, booleans, and arrays cleanly to native JSON types."""
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def _fsync_parent_dir(path: Path) -> None:
    """Best-effort POSIX parent-directory fsync after atomic os.replace."""
    if os.name != "posix":
        return
    try:
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def coordinate_seed_sequence(master_seed: int, *coords: int | str) -> np.random.SeedSequence:
    """Derive a preemption-invariant SeedSequence purely from `(master_seed, *coords)` via SHA-256."""
    token = ":".join([str(int(master_seed)), *[str(c) for c in coords]]).encode("utf-8")
    digest = hashlib.sha256(token).digest()
    entropy_u32 = np.frombuffer(digest, dtype="<u4").tolist()
    return np.random.SeedSequence(entropy_u32)


def coordinate_rng(master_seed: int, *coords: int | str) -> np.random.Generator:
    """Return a deterministic `np.random.Generator` keyed solely on `(master_seed, *coords)`."""
    return np.random.default_rng(coordinate_seed_sequence(master_seed, *coords))


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 over canonical sorted-key UTF-8 JSON bytes."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def atomic_write_bytes(path: Path | str, data: bytes) -> str:
    """Atomically write bytes via temp file + flush + os.fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        _fsync_parent_dir(target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return hashlib.sha256(data).hexdigest()


def atomic_write_json(path: Path | str, payload: Mapping[str, Any]) -> str:
    """Atomically write formatted JSON via temp file + flush + os.fsync + os.replace."""
    raw = (json.dumps(payload, indent=2, sort_keys=False, default=_json_default) + "\n").encode("utf-8")
    return atomic_write_bytes(path, raw)


def atomic_copy_file(src: Path | str, dst: Path | str) -> str:
    """Atomically mirror a file to `dst` (e.g., mounted Google Drive) with fsync + os.replace."""
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_name(f".{dst_p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with src_p.open("rb") as fin, tmp.open("wb") as fout:
            shutil.copyfileobj(fin, fout, length=65536)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp, dst_p)
        _fsync_parent_dir(dst_p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return sha256_file(dst_p)


def _array_digest_record(arr: np.ndarray) -> dict[str, Any]:
    contig = np.ascontiguousarray(arr)
    return {
        "dtype": str(contig.dtype),
        "shape": list(contig.shape),
        "sha256": hashlib.sha256(contig.tobytes()).hexdigest(),
    }


class AtomicGenerationCheckpoint:
    """Single-file atomic `.ckpt.npz` store with embedded metadata and per-array SHA-256 verification."""

    def __init__(
        self,
        ckpt_path: Path | str,
        spec_sha256: str,
        *,
        sync_dir: Path | str | None = None,
    ) -> None:
        p = Path(ckpt_path)
        if not p.name.endswith(".ckpt.npz"):
            raise ValueError(f"Checkpoint filename must end with '.ckpt.npz', got {p.name!r}")
        self.path = p
        self.spec_sha256 = str(spec_sha256)
        self.sync_dir = Path(sync_dir) if sync_dir is not None else None

    def exists(self) -> bool:
        return self.path.exists() or (self.sync_dir is not None and (self.sync_dir / self.path.name).exists())

    def save(
        self,
        meta: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray] | None = None,
    ) -> str:
        """Atomically persist metadata + state arrays into a single `.ckpt.npz` archive."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        norm_arrays: dict[str, np.ndarray] = {}
        array_digests: dict[str, dict[str, Any]] = {}
        if arrays is not None:
            for key in sorted(arrays.keys()):
                skey = str(key)
                if skey.startswith("__meta_"):
                    raise ValueError(f"Reserved checkpoint array key prefix '__meta_': {skey!r}")
                contig = np.ascontiguousarray(np.asarray(arrays[key]))
                norm_arrays[skey] = contig
                array_digests[skey] = _array_digest_record(contig)

        payload_meta = dict(meta)
        payload_meta["schema"] = CKPT_SCHEMA_VERSION
        payload_meta["spec_sha256"] = self.spec_sha256
        payload_meta["saved_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        raw_meta = json.dumps(payload_meta, sort_keys=True, separators=(",", ":"), default=_json_default).encode(
            "utf-8"
        )
        meta_sha = hashlib.sha256(raw_meta).hexdigest().encode("ascii")
        raw_arr_digests = json.dumps(array_digests, sort_keys=True, separators=(",", ":")).encode("utf-8")

        archive_map: dict[str, np.ndarray] = {
            "__meta_json_bytes__": np.frombuffer(raw_meta, dtype=np.uint8),
            "__meta_sha256__": np.frombuffer(meta_sha, dtype=np.uint8),
            "__meta_arrays_sha256__": np.frombuffer(raw_arr_digests, dtype=np.uint8),
            **norm_arrays,
        }

        tmp = self.path.with_name(f".{self.path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz")
        try:
            with tmp.open("wb") as f:
                np.savez_compressed(f, **archive_map)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
            _fsync_parent_dir(self.path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

        file_sha = sha256_file(self.path)
        if self.sync_dir is not None:
            synced_ckpt = self.sync_dir / self.path.name
            synced_sha = atomic_copy_file(self.path, synced_ckpt)
            if synced_sha != file_sha:
                raise IOError(f"Drive sync SHA-256 mismatch for {synced_ckpt}: {synced_sha} != {file_sha}")
        return file_sha

    def load(self) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
        """Load and verify `.ckpt.npz` state, falling back to `sync_dir` if local scratch was wiped."""
        source_path = self.path
        if not source_path.exists():
            if self.sync_dir is not None and (self.sync_dir / self.path.name).exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
                atomic_copy_file(self.sync_dir / self.path.name, self.path)
                source_path = self.path
            else:
                return None

        with np.load(source_path, allow_pickle=False) as archive:
            required_keys = {"__meta_json_bytes__", "__meta_sha256__", "__meta_arrays_sha256__"}
            if not required_keys.issubset(set(archive.files)):
                raise ValueError(f"Malformed checkpoint archive missing metadata keys: {source_path}")

            raw_meta = archive["__meta_json_bytes__"].tobytes()
            expected_meta_sha = archive["__meta_sha256__"].tobytes().decode("ascii")
            actual_meta_sha = hashlib.sha256(raw_meta).hexdigest()
            if actual_meta_sha != expected_meta_sha:
                raise ValueError(
                    f"Checkpoint metadata SHA-256 mismatch in {source_path}: "
                    f"{actual_meta_sha} != {expected_meta_sha}"
                )

            meta: dict[str, Any] = json.loads(raw_meta.decode("utf-8"))
            if meta.get("schema") != CKPT_SCHEMA_VERSION:
                raise ValueError(f"Unexpected checkpoint schema {meta.get('schema')!r} in {source_path}")
            if meta.get("spec_sha256") != self.spec_sha256:
                raise ValueError(
                    f"Checkpoint spec_sha256 mismatch ({meta.get('spec_sha256')} != {self.spec_sha256}); "
                    "pass --no-resume or use a fresh output directory."
                )

            expected_arr_digests: dict[str, dict[str, Any]] = json.loads(
                archive["__meta_arrays_sha256__"].tobytes().decode("utf-8")
            )
            user_keys = sorted(k for k in archive.files if not k.startswith("__meta_"))
            if user_keys != sorted(expected_arr_digests.keys()):
                raise ValueError(
                    f"Checkpoint array key mismatch in {source_path}: {user_keys} != {sorted(expected_arr_digests)}"
                )

            arrays: dict[str, np.ndarray] = {}
            for k in user_keys:
                arr = np.ascontiguousarray(np.array(archive[k], copy=True))
                rec = _array_digest_record(arr)
                exp = expected_arr_digests[k]
                if rec != exp:
                    raise ValueError(f"Corrupt array {k!r} in checkpoint {source_path}: {rec} != {exp}")
                arrays[k] = arr

            return meta, arrays


def write_sha256_manifest(
    out_dir: Path | str,
    tracked_files: Sequence[str],
    *,
    extra_meta: Mapping[str, Any] | None = None,
    sync_dir: Path | str | None = None,
) -> Path:
    """Atomically write `neoai_manifest_sha256.json` covering tracked artifacts and checkpoints."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict[str, Any]] = {}
    for rel_name in sorted(set(tracked_files)):
        fpath = root / rel_name
        if fpath.exists() and fpath.is_file():
            entries[rel_name] = {
                "bytes": int(fpath.stat().st_size),
                "sha256": sha256_file(fpath),
            }

    payload: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA_VERSION,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": entries,
    }
    if extra_meta:
        payload["metadata"] = dict(extra_meta)

    manifest_path = root / MANIFEST_FILENAME
    atomic_write_json(manifest_path, payload)

    if sync_dir is not None:
        sroot = Path(sync_dir)
        sroot.mkdir(parents=True, exist_ok=True)
        for rel_name in entries:
            src_f = root / rel_name
            dst_f = sroot / rel_name
            if src_f.resolve() != dst_f.resolve():
                atomic_copy_file(src_f, dst_f)
        if manifest_path.resolve() != (sroot / MANIFEST_FILENAME).resolve():
            atomic_copy_file(manifest_path, sroot / MANIFEST_FILENAME)

    return manifest_path


def verify_sha256_manifest(
    out_dir: Path | str,
    required_files: Sequence[str] | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify `neoai_manifest_sha256.json` byte sizes and SHA-256 digests on disk."""
    root = Path(out_dir)
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.exists():
        return False, [f"Missing SHA-256 manifest: {manifest_path}"], {}

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, [f"Malformed JSON in {manifest_path}: {exc}"], {}

    if data.get("schema") != MANIFEST_SCHEMA_VERSION:
        return False, [f"Unexpected manifest schema {data.get('schema')!r} in {manifest_path}"], data

    files_map = data.get("files", {})
    if not isinstance(files_map, dict) or not files_map:
        return False, ["Manifest contains zero tracked files."], data

    errors: list[str] = []
    if required_files is not None:
        for req in required_files:
            if req not in files_map:
                errors.append(f"Required artifact {req!r} is missing from {MANIFEST_FILENAME}")

    for rel_name, info in sorted(files_map.items()):
        fpath = root / rel_name
        if not fpath.resolve().is_relative_to(root.resolve()) or not isinstance(info, dict):
            errors.append(f"Invalid tracked artifact: {rel_name}")
            continue
        if not fpath.is_file():
            errors.append(f"Tracked file missing on disk: {rel_name}")
            continue
        actual_bytes = int(fpath.stat().st_size)
        expected_bytes = int(info.get("bytes", -1))
        if actual_bytes != expected_bytes:
            errors.append(f"Byte-size mismatch on {rel_name}: expected {expected_bytes}, got {actual_bytes}")
        actual_sha = sha256_file(fpath)
        expected_sha = str(info.get("sha256", ""))
        if actual_sha != expected_sha:
            errors.append(f"SHA-256 mismatch on {rel_name}: expected {expected_sha}, got {actual_sha}")

    return len(errors) == 0, errors, data


def run_resumable_generations(
    *,
    ckpt: AtomicGenerationCheckpoint,
    n_generations: int,
    master_seed: int,
    zone_tag: str,
    step_fn: Callable[
        [int, np.random.Generator, dict[str, Any], dict[str, np.ndarray]],
        tuple[dict[str, Any], dict[str, np.ndarray]],
    ],
    initial_state_fn: Callable[[], tuple[dict[str, Any], dict[str, np.ndarray]]] | None = None,
    resume: bool = True,
    manifest_dir: Path | str | None = None,
    on_generation_saved: Callable[[int, dict[str, Any], str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Execute `0 .. n_generations - 1` with per-generation `.ckpt.npz` saves and exact `--resume`.

    Because each generation receives `coordinate_rng(master_seed, zone_tag, gen_idx)` and
    pure `(meta, arrays)` state loaded from `.ckpt.npz`, interrupting after any generation
    and resuming produces bit-identical arrays and metadata to an uninterrupted sweep.
    """
    if n_generations < 0:
        raise ValueError(f"n_generations must be >= 0, got {n_generations}")

    loaded = ckpt.load() if resume else None
    if loaded is not None:
        meta, arrays = loaded
        start_gen = int(meta.get("completed_generations", 0))
    else:
        if initial_state_fn is not None:
            init_meta, init_arrays = initial_state_fn()
            meta = dict(init_meta)
            arrays = {k: np.array(v, copy=True) for k, v in init_arrays.items()}
        else:
            meta = {}
            arrays = {}
        start_gen = 0
        meta["completed_generations"] = 0
        meta["total_generations"] = int(n_generations)
        meta["complete"] = n_generations == 0
        if n_generations == 0:
            ckpt.save(meta, arrays)

    for gen_idx in range(start_gen, int(n_generations)):
        gen_rng = coordinate_rng(master_seed, zone_tag, gen_idx)
        next_meta, next_arrays = step_fn(gen_idx, gen_rng, dict(meta), dict(arrays))
        meta = dict(next_meta)
        arrays = {k: np.ascontiguousarray(np.asarray(v)) for k, v in next_arrays.items()}
        meta["completed_generations"] = int(gen_idx + 1)
        meta["total_generations"] = int(n_generations)
        meta["complete"] = bool((gen_idx + 1) >= int(n_generations))

        ckpt_sha = ckpt.save(meta, arrays)
        if manifest_dir is not None:
            mroot = Path(manifest_dir)
            rel_ckpt = os.path.relpath(ckpt.path, mroot)
            write_sha256_manifest(
                mroot,
                [rel_ckpt],
                extra_meta={
                    "zone_tag": zone_tag,
                    "completed_generations": int(gen_idx + 1),
                    "total_generations": int(n_generations),
                    "complete": meta["complete"],
                },
                sync_dir=ckpt.sync_dir,
            )
        if on_generation_saved is not None:
            on_generation_saved(gen_idx, meta, ckpt_sha)

    return meta, arrays
