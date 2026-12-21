"""Public historical regression replay. This program never authorizes a release."""
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _case_names(names):
    cases = {}
    for i in (1, 2, 3):
        matches = sorted(n for n in names if Path(n).name.startswith(f"case{i}_") and n.endswith(".json"))
        if len(matches) != 1:
            raise ValueError(f"expected exactly one case{i}_*.json, found {len(matches)}")
        cases[i] = matches[0]
    return cases


def _verify_hashes(cases, raw, receipts):
    """Check every available manifest/lock entry against the raw case bytes."""
    checked = set()
    case_names = set(cases.values())
    for receipt_name, receipt in receipts:
        if "files" in receipt:
            entries = {name: row["sha256"] for name, row in receipt["files"].items()}
        else:
            entries = receipt.get("verified_input_sha256", {})
        if not isinstance(entries, dict):
            raise ValueError(f"invalid hash table in {receipt_name}")
        for name, expected in entries.items():
            base = Path(name).name
            if base not in case_names:
                continue
            actual = _sha256(raw[next(full for full in case_names if Path(full).name == base)])
            if actual != expected:
                raise ValueError(f"hash mismatch for {base} in {receipt_name}")
            checked.add(base)
    if checked != case_names:
        raise ValueError("manifest/lock does not cover all three case JSONs")


def _load_bundle(path):
    if path.is_dir():
        names = sorted(p.name for p in path.iterdir() if p.is_file())
        raw = {name: (path / name).read_bytes() for name in names}
        receipts = []
        for name in names:
            if name.endswith("_manifest_sha256.json") or name.endswith("_LOCK_READY.json"):
                receipts.append((name, json.loads(raw[name])))
        if not receipts:
            raise ValueError("bundle has no in-bundle manifest/lock receipt")
    elif path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = sorted(n for n in archive.namelist() if not n.endswith("/"))
            raw = {name: archive.read(name) for name in names}
        receipts = [(name, json.loads(raw[name])) for name in names
                    if Path(name).name.endswith(("_manifest_sha256.json", "_LOCK_READY.json"))]
        if not receipts:
            raise ValueError("bundle has no in-bundle manifest/lock receipt")
    else:
        raise ValueError("input must be a bundle directory or ZIP archive")
    cases = _case_names(names)
    _verify_hashes(cases, raw, receipts)
    return [json.loads(raw[cases[i]]) for i in (1, 2, 3)]


def _non_overlapping(case):
    geometry = case.get("geometry_audit", {})
    sweep = case.get("structure_quality_sweep", {})
    for table in (geometry, sweep, sweep.get("ordered_cryo_6K", {})):
        for key in ("non_overlapping", "non_overlap", "cubes_non_overlapping"):
            if key in table:
                value = table[key]
                if not isinstance(value, bool):
                    raise ValueError(f"{key} must be a boolean")
                return value, value
    pitch = float(geometry["pitch_nm"])
    edge = float(geometry["cube_edge_nm"])
    spacing = 0.5 * 1.42 * pitch
    return spacing > edge, {"center_spacing_nm": spacing, "cube_edge_nm": edge}


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{label} must be a finite number")
    return value


def _ordered_time_series(ordered):
    t = ordered["t_ps"]
    y = ordered["i_rad_per_ps"]
    if not isinstance(t, list) or not isinstance(y, list) or len(t) != len(y) or len(t) < 3:
        raise ValueError("invalid ordered time series")
    t = [_finite_number(value, "t_ps entry") for value in t]
    y = [_finite_number(value, "i_rad_per_ps entry") for value in y]
    if any(t[index] >= t[index + 1] for index in range(len(t) - 1)):
        raise ValueError("t_ps must be strictly increasing")
    return t, y


def replay(path):
    case_a, case_b, case_c = _load_bundle(Path(path))
    a, b, c = case_a["sweep_series"], case_b["sweep_series"], case_c["sweep_series"]
    conductance = a["fet_pristine"]["g_sheet_uS_per_sq"]
    if not conductance or min(conductance) <= 0:
        raise ValueError("conductance must contain positive values")
    ratio = max(conductance) / min(conductance)

    separated, geometry_observed = _non_overlapping(case_c)
    regime = b.get("regime_cryopeak_sc100", {})
    peaks = regime.get("seed_peaks_K", [])
    if not isinstance(peaks, list):
        raise ValueError("seed_peaks_K must be an array")
    hits = sum(value == 235.0 for value in peaks)

    ordered = c["structure_quality_sweep"]["ordered_cryo_6K"]
    t, y = _ordered_time_series(ordered)
    peak_index = max(range(len(y)), key=y.__getitem__)
    peak = y[peak_index]
    half = peak / 2
    rising = any(y[j] < half <= y[j + 1] for j in range(peak_index))
    falling = any(y[j] >= half > y[j + 1] for j in range(peak_index, len(y) - 1))
    crossings = [j for j in range(peak_index + 1, len(y)) if y[j] <= peak / math.e]
    decay = None
    if crossings:
        j = crossings[0]
        decay = (t[j - 1] + (t[j] - t[j - 1]) *
                 (peak / math.e - y[j - 1]) / (y[j] - y[j - 1]) - t[peak_index])
    sa = next(float(row["mid_ladder_sa_enhancement_x"])
              for row in c["superabsorption_scaling"] if row["n_coh"] == 1)

    tests = [
        ("ordered ratio rounded to 2 decimals", round(ratio, 2) == 10212.23, ratio),
        ("non-overlapping perovskite emitter cubes", separated, geometry_observed),
        ("235 K peak across 32 tested seeds", len(peaks) >= 32 and hits == 32, [hits, 32]),
        ("two-sided FWHM identifiable", rising and falling, y[0] / peak),
        ("peak to 1/e time rounded to 2 decimals in ps",
         decay is not None and round(decay, 2) == 193.17, decay),
        ("single-emitter absorption relative to itself equals unity", math.isclose(sa, 1.0), sa),
    ]
    return [{"test": label, "state": "PASS" if ok else "BLOCK", "observed": observed}
            for label, ok, observed in tests]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(json.dumps({"state": "UNKNOWN", "reason": "usage: python replay.py BUNDLE_PATH"}))
        return 2
    try:
        results = replay(Path(argv[0]))
    except Exception as exc:
        print(json.dumps({"state": "UNKNOWN", "reason": str(exc)}))
        return 2
    print(json.dumps({"results": results}, indent=2))
    return 1 if any(row["state"] == "BLOCK" for row in results) else 0


if __name__ == "__main__":
    sys.exit(main())
