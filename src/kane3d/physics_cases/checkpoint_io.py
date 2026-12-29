"""Single-file atomic checkpointing, coordinate-hashed RNG, and SHA-256 manifests.

Checkpoint consistency guarantees:
- Stores both JSON metadata and numerical ring-buffer arrays (e.g., 2-point secant
  phi_km1, phi_km2, dq_km1, dq_km2) inside a single atomic .ckpt.npz file written via
  tmp -> fsync -> os.replace so SIGKILL/preemption never leaves torn JSON/NPZ pairs.
- Derives per-point RNG seeds via pure coordinate hashing SeedSequence([master, case, idx])
  so resumed runs produce bit-identical stochastic traces regardless of preemption index.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np


def _json_default(obj: Any) -> Any:
    """Safely serialize NumPy 1.x/2.x scalars, booleans, and ndarrays to native JSON types."""
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def deterministic_point_rng(master_seed: int, case_id: int, point_index: int, sub_tag: int = 0) -> np.random.Generator:
    """Return a preemption-invariant RNG keyed solely on (master_seed, case_id, point_index, sub_tag)."""
    ss = np.random.SeedSequence([int(master_seed), int(case_id), int(point_index), int(sub_tag)])
    return np.random.default_rng(ss)


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_spec_sha256(spec_dict: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 of a canonical JSON-serialized configuration."""
    payload = json.dumps(spec_dict, sort_keys=True, separators=(",", ":"), default=_json_default).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_write_json(path: Path | str, data: Mapping[str, Any]) -> str:
    """Atomically write formatted JSON to disk via tmp + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    raw = (json.dumps(data, indent=2, sort_keys=False, default=_json_default) + "\n").encode("utf-8")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return hashlib.sha256(raw).hexdigest()


class AtomicSweepCheckpoint:
    """Single-file atomic .ckpt.npz checkpoint store for multi-hour Colab GPU sweeps."""

    def __init__(self, ckpt_path: Path | str, spec_sha256: str) -> None:
        self.path = Path(ckpt_path)
        self.spec_sha256 = str(spec_sha256)

    def load(self) -> Optional[tuple[Dict[str, Any], Dict[str, np.ndarray]]]:
        """Load verified checkpoint state, returning None if absent."""
        if not self.path.exists():
            return None
        with np.load(self.path, allow_pickle=False) as archive:
            if "__meta_json_bytes__" not in archive or "__meta_sha256__" not in archive:
                raise ValueError(f"Malformed checkpoint archive: {self.path}")
            raw_bytes = archive["__meta_json_bytes__"].tobytes()
            stored_sha = bytes(archive["__meta_sha256__"].tobytes()).decode("ascii")
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != stored_sha:
                raise ValueError(f"Checkpoint metadata SHA-256 mismatch in {self.path}")
            meta = json.loads(raw_bytes.decode("utf-8"))
            if meta.get("spec_sha256") != self.spec_sha256:
                raise ValueError(
                    f"Checkpoint spec_sha256 mismatch ({meta.get('spec_sha256')} != {self.spec_sha256}); "
                    "pass a clean output directory or remove stale checkpoint."
                )
            arrays = {
                k: np.array(archive[k], copy=True)
                for k in archive.files
                if not k.startswith("__meta_")
            }
            return meta, arrays

    def save(self, meta: Mapping[str, Any], arrays: Optional[Mapping[str, np.ndarray]] = None) -> None:
        """Atomically persist metadata + ring-buffer arrays into a single .ckpt.npz file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload_dict = dict(meta)
        payload_dict["spec_sha256"] = self.spec_sha256
        raw_bytes = json.dumps(payload_dict, sort_keys=True, separators=(",", ":"), default=_json_default).encode(
            "utf-8"
        )
        digest = hashlib.sha256(raw_bytes).hexdigest().encode("ascii")

        save_map: Dict[str, np.ndarray] = {
            "__meta_json_bytes__": np.frombuffer(raw_bytes, dtype=np.uint8),
            "__meta_sha256__": np.frombuffer(digest, dtype=np.uint8),
        }
        if arrays is not None:
            for k, arr in arrays.items():
                save_map[str(k)] = np.asarray(arr)

        tmp_stem = self.path.with_name(f".{self.path.stem}.{os.getpid()}.tmp")
        tmp_npz = tmp_stem.with_suffix(".npz")
        with tmp_npz.open("wb") as f:
            np.savez_compressed(f, **save_map)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_npz, self.path)


def write_manifest_sha256(out_dir: Path | str, filenames: list[str]) -> Path:
    """Write v2_3_manifest_sha256.json covering all completed case JSON artifacts."""
    root = Path(out_dir)
    entries: Dict[str, Dict[str, Any]] = {}
    for fn in sorted(filenames):
        p = root / fn
        if p.exists():
            entries[fn] = {
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
    manifest_path = root / "v2_3_manifest_sha256.json"
    atomic_write_json(
        manifest_path,
        {
            "schema": "kane3d.v2_3.manifest.v1",
            "files": entries,
        },
    )
    return manifest_path


def verify_manifest_sha256(out_dir: Path | str) -> tuple[bool, list[str]]:
    """Verify every file recorded in v2_3_manifest_sha256.json matches disk bytes."""
    root = Path(out_dir)
    manifest_path = root / "v2_3_manifest_sha256.json"
    if not manifest_path.exists():
        return False, [f"Missing manifest: {manifest_path}"]
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = data.get("files", {})
    if not files:
        return False, ["Manifest contains zero tracked files."]
    errors: list[str] = []
    for fn, info in files.items():
        p = root / fn
        if not p.exists():
            errors.append(f"Missing tracked output file: {fn}")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != info.get("sha256"):
            errors.append(f"SHA-256 mismatch on {fn}: expected {info.get('sha256')}, got {actual_sha}")
    return len(errors) == 0, errors
