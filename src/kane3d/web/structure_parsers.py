"""Strict, deterministic atomic-structure parsers for the Studio frontend."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import PurePosixPath
import re
from typing import Any, Dict, List, Optional, Tuple

_ELEMENT = re.compile(r"^[A-Z][a-z]?$")
_SYMBOL_MASS_PAIRS: Tuple[Tuple[str, float], ...] = (
    ("H", 1.008), ("He", 4.0026), ("Li", 6.94), ("Be", 9.0122), ("B", 10.81), ("C", 12.011),
    ("N", 14.007), ("O", 15.999), ("F", 18.998), ("Ne", 20.180), ("Na", 22.990), ("Mg", 24.305),
    ("Al", 26.982), ("Si", 28.085), ("P", 30.974), ("S", 32.06), ("Cl", 35.45), ("Ar", 39.948),
    ("K", 39.098), ("Ca", 40.078), ("Sc", 44.956), ("Ti", 47.867), ("V", 50.942), ("Cr", 51.996),
    ("Mn", 54.938), ("Fe", 55.845), ("Co", 58.933), ("Ni", 58.693), ("Cu", 63.546), ("Zn", 65.38),
    ("Ga", 69.723), ("Ge", 72.630), ("As", 74.922), ("Se", 78.971), ("Br", 79.904), ("Kr", 83.798),
    ("Rb", 85.468), ("Sr", 87.62), ("Y", 88.906), ("Zr", 91.224), ("Nb", 92.906), ("Mo", 95.95),
    ("Tc", 98.0), ("Ru", 101.07), ("Rh", 102.91), ("Pd", 106.42), ("Ag", 107.87), ("Cd", 112.41),
    ("In", 114.82), ("Sn", 118.71), ("Sb", 121.76), ("Te", 127.60), ("I", 126.90), ("Xe", 131.29),
    ("Cs", 132.91), ("Ba", 137.33), ("La", 138.91), ("Ce", 140.12), ("Pr", 140.91), ("Nd", 144.24),
    ("Pm", 145.0), ("Sm", 150.36), ("Eu", 151.96), ("Gd", 157.25), ("Tb", 158.93), ("Dy", 162.50),
    ("Ho", 164.93), ("Er", 167.26), ("Tm", 168.93), ("Yb", 173.05), ("Lu", 174.97), ("Hf", 178.49),
    ("Ta", 180.95), ("W", 183.84), ("Re", 186.21), ("Os", 190.23), ("Ir", 192.22), ("Pt", 195.08),
    ("Au", 196.97), ("Hg", 200.59), ("Tl", 204.38), ("Pb", 207.2), ("Bi", 208.98), ("Po", 209.0),
    ("At", 210.0), ("Rn", 222.0), ("Fr", 223.0), ("Ra", 226.0), ("Ac", 227.0), ("Th", 232.04),
    ("Pa", 231.04), ("U", 238.03), ("Np", 237.0), ("Pu", 244.0), ("Am", 243.0), ("Cm", 247.0),
    ("Bk", 247.0), ("Cf", 251.0), ("Es", 252.0), ("Fm", 257.0), ("Md", 258.0), ("No", 259.0),
    ("Lr", 266.0), ("Rf", 267.0), ("Db", 268.0), ("Sg", 269.0), ("Bh", 270.0), ("Hs", 277.0),
    ("Mt", 278.0), ("Ds", 281.0), ("Rg", 282.0), ("Cn", 285.0), ("Nh", 286.0), ("Fl", 289.0),
    ("Mc", 290.0), ("Lv", 293.0), ("Ts", 294.0), ("Og", 294.0),
)
_ATOMIC_MASSES: Dict[str, float] = dict(_SYMBOL_MASS_PAIRS)
_SYMBOLS = frozenset(_ATOMIC_MASSES.keys())


@dataclass(frozen=True)
class ParsedStructure:
    filename: str
    format_name: str
    atoms: Tuple[Dict[str, Any], ...]
    species_counts: Dict[str, int]
    bounding_diameter_nm: float


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {label}: {value!r}.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {value!r}.")
    return result


def _symbol(value: Any) -> str:
    if not isinstance(value, str) or not _ELEMENT.fullmatch(value) or value not in _SYMBOLS:
        raise ValueError(f"Invalid chemical symbol: {value!r}.")
    return value


def _vec3_norm(v: Tuple[float, float, float]) -> float:
    # math.hypot avoids intermediate v*v overflow on large finite coordinates
    norm = math.hypot(v[0], v[1], v[2])
    if not math.isfinite(norm):
        raise ValueError("Derived radial extent overflowed finite floating-point bounds.")
    return norm


def _finish(filename: str, format_name: str, raw: list) -> ParsedStructure:
    if not raw:
        raise ValueError("Structure contains no atoms.")
    rows: List[Dict[str, Any]] = []
    masses: List[float] = []
    for item in raw:
        element = _symbol(item[0])
        xyz_a = tuple(_finite(v, "coordinate") for v in item[1:4])
        rows.append(
            {
                "element": element,
                "xyz_A": xyz_a,
                "role": str(item[4]) if len(item) > 4 else "core",
            }
        )
        masses.append(_ATOMIC_MASSES[element])

    total_mass = math.fsum(masses)
    if not math.isfinite(total_mass) or total_mass <= 0.0:
        raise ValueError("Total atomic mass must be finite and positive.")

    com_nm = tuple(
        _finite(
            math.fsum(m * (row["xyz_A"][axis] * 0.1) for m, row in zip(masses, rows)) / total_mass,
            "center-of-mass coordinate",
        )
        for axis in range(3)
    )
    for row in rows:
        row["xyz_nm"] = tuple(
            _finite(row["xyz_A"][axis] * 0.1 - com_nm[axis], "centered coordinate")
            for axis in range(3)
        )

    n = len(rows)
    if n == 1:
        diameter = 0.0
    else:
        max_r = max(_vec3_norm(row["xyz_nm"]) for row in rows)
        diameter = _finite(2.0 * max_r, "bounding_diameter_nm")

    return ParsedStructure(
        filename,
        format_name,
        tuple(rows),
        dict(sorted(Counter(row["element"] for row in rows).items())),
        diameter,
    )


_EXTXYZ_KV_TOKEN = re.compile(
    r"""([A-Za-z_][A-Za-z0-9_]*)=(?:"([^"]*)"|'([^']*)'|([^\s"'=]+))(?=\s|$)"""
)


def _parse_extxyz_header(
    header: str,
) -> Tuple[bool, Optional[Tuple[int, int, Optional[int], int, Tuple[Tuple[int, str], ...]]]]:
    """Validate extended XYZ Lattice= and Properties= declarations when present.

    Returns ``(has_extxyz_kv, column_spec)`` where ``column_spec`` is
    ``(species_col, pos_col, role_col, total_cols, typed_checks)`` when ``Properties=`` is present.
    """
    has_kw_hint = bool(re.search(r"(?:^|\s)(?:Lattice|Properties)\s*=", header, flags=re.IGNORECASE)) or (
        "Lattice=" in header or "Properties=" in header
    )
    if not has_kw_hint:
        return False, None

    # Strictly scan whitespace-separated tokens / quoted key=value pairs across the entire header
    pos = 0
    n_hdr = len(header)
    lattice_vals: List[Tuple[str, bool]] = []
    prop_vals: List[str] = []

    while pos < n_hdr:
        while pos < n_hdr and header[pos].isspace():
            pos += 1
        if pos >= n_hdr:
            break
        m = _EXTXYZ_KV_TOKEN.match(header, pos)
        if m is not None:
            key = m.group(1)
            quoted_val = m.group(2) if m.group(2) is not None else m.group(3)
            bare_val = m.group(4)
            val = quoted_val if quoted_val is not None else (bare_val or "")
            is_quoted = quoted_val is not None
            key_low = key.lower()
            if key_low == "lattice":
                lattice_vals.append((val, is_quoted))
            elif key_low == "properties":
                prop_vals.append(val)
            pos = m.end()
        else:
            # Bare non-kv comment word is allowed only if it contains no '=' and no quotes;
            # any malformed key=value (unclosed quote, trailing chars after closing quote, etc.) raises ValueError.
            end_tok = pos
            while end_tok < n_hdr and not header[end_tok].isspace():
                end_tok += 1
            bad_tok = header[pos:end_tok]
            if "=" in bad_tok or '"' in bad_tok or "'" in bad_tok:
                raise ValueError(f"Malformed extxyz header token: {bad_tok!r}.")
            pos = end_tok

    if len(lattice_vals) > 1:
        raise ValueError("Duplicate Lattice= declaration in extxyz header.")
    if len(prop_vals) > 1:
        raise ValueError("Duplicate Properties= declaration in extxyz header.")
    if not lattice_vals and not prop_vals:
        raise ValueError("Malformed extxyz Lattice=/Properties= header.")

    if lattice_vals:
        lat_body, lat_quoted = lattice_vals[0]
        if not lat_quoted:
            raise ValueError("extxyz Lattice= must be a quoted 9-number matrix.")
        lat_tokens = lat_body.split()
        if len(lat_tokens) != 9:
            raise ValueError(f"extxyz Lattice= requires 9 numbers, got {len(lat_tokens)}.")
        for tok in lat_tokens:
            _finite(tok, "extxyz Lattice component")

    col_spec: Optional[Tuple[int, int, Optional[int], int, Tuple[Tuple[int, str], ...]]] = None
    if prop_vals:
        prop_str = prop_vals[0]
        parts = prop_str.split(":")
        if len(parts) < 6 or (len(parts) % 3) != 0:
            raise ValueError(f"extxyz Properties= must be name:type:ncols triplets, got {prop_str!r}.")
        col_cursor = 0
        species_col: Optional[int] = None
        pos_col: Optional[int] = None
        role_col: Optional[int] = None
        seen_names: set[str] = set()
        seen_canonical: set[str] = set()
        typed_checks: List[Tuple[int, str]] = []
        for idx in range(0, len(parts), 3):
            pname, ptype, pcols_s = parts[idx], parts[idx + 1], parts[idx + 2]
            if not pname or ptype not in ("S", "R", "I", "L") or not re.fullmatch(r"[0-9]+", pcols_s):
                raise ValueError(f"Invalid extxyz property triplet {(pname, ptype, pcols_s)!r}.")
            ncols = int(pcols_s)
            if ncols <= 0:
                raise ValueError("extxyz property column count must be >= 1.")
            key_low = pname.lower()
            if key_low in seen_names:
                raise ValueError(f"Duplicate extxyz property declaration {pname!r}.")
            seen_names.add(key_low)
            canon = (
                "species"
                if key_low in ("species", "symbol", "element")
                else ("pos" if key_low in ("pos", "positions", "position") else key_low)
            )
            if canon in seen_canonical:
                raise ValueError(f"Conflicting duplicate extxyz reserved property {pname!r}.")
            seen_canonical.add(canon)
            if canon == "species":
                if ptype != "S" or ncols != 1:
                    raise ValueError("extxyz species property must have type S:1.")
                species_col = col_cursor
            elif canon == "pos":
                if ptype != "R" or ncols != 3:
                    raise ValueError("extxyz pos property must have type R:3.")
                pos_col = col_cursor
            elif canon == "role":
                if ptype != "S" or ncols != 1:
                    raise ValueError("extxyz role property must have type S:1.")
                role_col = col_cursor
            for c_off in range(ncols):
                typed_checks.append((col_cursor + c_off, ptype))
            col_cursor += ncols
        if species_col is None or pos_col is None:
            raise ValueError("extxyz Properties= must declare both species:S:1 and pos:R:3.")
        col_spec = (species_col, pos_col, role_col, col_cursor, tuple(typed_checks))

    return True, col_spec


def _xyz(filename: str, content: str, extxyz: bool) -> ParsedStructure:
    lines = content.splitlines()
    if len(lines) < 2:
        raise ValueError("XYZ input requires an atom count and comment line.")
    count_text = lines[0].strip()
    if not re.fullmatch(r"[0-9]+", count_text) or int(count_text) <= 0:
        raise ValueError("XYZ atom count must be a positive integer.")
    count = int(count_text)
    header = lines[1]
    has_kv, col_spec = _parse_extxyz_header(header)
    format_name = "extxyz" if (extxyz or has_kv) else "xyz"
    rows = lines[2:]
    if len(rows) < count:
        raise ValueError(f"XYZ declares {count} atoms but only {len(rows)} coordinate rows are present.")
    if any(line.strip() for line in rows[count:]):
        raise ValueError("XYZ contains trailing non-empty data after the declared atoms.")
    raw = []
    for index, line in enumerate(rows[:count], 1):
        fields = line.split()
        if col_spec is not None:
            sp_col, pos_col, role_col, total_cols, typed_checks = col_spec
            if len(fields) != total_cols:
                raise ValueError(
                    f"extxyz atom row {index} has {len(fields)} columns, expected {total_cols} per Properties=."
                )
            for c_idx, c_type in typed_checks:
                tok_v = fields[c_idx]
                if c_type == "R":
                    _finite(tok_v, f"extxyz real column {c_idx + 1}")
                elif c_type == "I":
                    if not re.fullmatch(r"[+-]?[0-9]+", tok_v):
                        raise ValueError(f"extxyz integer column {c_idx + 1} got {tok_v!r}.")
                elif c_type == "L":
                    if tok_v not in ("T", "F", "True", "False", "true", "false", "0", "1"):
                        raise ValueError(f"extxyz logical column {c_idx + 1} got {tok_v!r}.")
            elem = _symbol(fields[sp_col])
            x_s, y_s, z_s = fields[pos_col], fields[pos_col + 1], fields[pos_col + 2]
            if role_col is not None:
                raw.append((elem, x_s, y_s, z_s, fields[role_col]))
            else:
                raw.append((elem, x_s, y_s, z_s))
        else:
            if len(fields) < 4:
                raise ValueError(f"XYZ atom row {index} requires Element x y z.")
            _symbol(fields[0])
            raw.append((fields[0], fields[1], fields[2], fields[3]))
    return _finish(filename, format_name, raw)


def _poscar(filename: str, content: str) -> ParsedStructure:
    lines = content.splitlines()
    if len(lines) < 8:
        raise ValueError("POSCAR input is incomplete.")
    scale_tokens = lines[1].split()
    if len(scale_tokens) != 1:
        raise ValueError("POSCAR scale line requires exactly one number.")
    scale = _finite(scale_tokens[0], "POSCAR scale factor")
    if scale == 0.0:
        raise ValueError("POSCAR scale factor must not be zero.")
    lattice_lines = lines[2:5]
    if any(len(line.split()) != 3 for line in lattice_lines):
        raise ValueError("POSCAR requires three 3-component lattice vectors.")
    lattice = [[_finite(line.split()[c], "lattice component") for c in range(3)] for line in lattice_lines]
    det = (
        lattice[0][0] * (lattice[1][1] * lattice[2][2] - lattice[1][2] * lattice[2][1])
        - lattice[0][1] * (lattice[1][0] * lattice[2][2] - lattice[1][2] * lattice[2][0])
        + lattice[0][2] * (lattice[1][0] * lattice[2][1] - lattice[1][1] * lattice[2][0])
    )
    if not math.isfinite(det) or abs(det) <= 1e-18:
        raise ValueError("POSCAR requires a nonsingular lattice matrix.")
    if scale < 0.0:
        lattice_scale = _finite((abs(scale) / abs(det)) ** (1.0 / 3.0), "POSCAR volume scale")
    else:
        lattice_scale = scale
    matrix = [[_finite(v * lattice_scale, "scaled lattice component") for v in row] for row in lattice]
    comment = lines[0].split()
    tokens = lines[5].split()
    if not tokens:
        raise ValueError("POSCAR element/count line is empty.")
    if all(re.fullmatch(r"[0-9]+", token) for token in tokens):
        count_tokens = tokens
        symbols = [token for token in comment if token in _SYMBOLS]
        index = 6
    else:
        symbols = [_symbol(token) for token in tokens]
        index = 6
        if index >= len(lines):
            raise ValueError("POSCAR is missing atom counts.")
        count_tokens = lines[index].split()
        index = 7
    if (
        not count_tokens
        or len(count_tokens) != len(symbols)
        or not all(re.fullmatch(r"[0-9]+", token) for token in count_tokens)
    ):
        raise ValueError(
            "POSCAR requires a valid VASP 4 comment element list or VASP 5 symbols and matching integer counts."
        )
    counts = [int(token) for token in count_tokens]
    total = sum(counts)
    if total <= 0:
        raise ValueError("POSCAR must contain at least one atom.")
    selective = False
    if index < len(lines):
        optional = lines[index].split()
        if optional and optional[0].lower() in ("s", "selective", "selective_dynamics"):
            selective = True
            index += 1
    if index >= len(lines):
        raise ValueError("POSCAR is missing coordinate mode.")
    mode_tokens = lines[index].split()
    index += 1
    if not mode_tokens:
        raise ValueError("POSCAR coordinate mode must be Direct or Cartesian.")
    mode = mode_tokens[0].lower()
    if mode in ("d", "direct"):
        is_direct = True
    elif mode in ("c", "cart", "cartesian", "k", "kart", "kartesian"):
        is_direct = False
    else:
        raise ValueError("POSCAR coordinate mode must be Direct or Cartesian.")
    if len(lines) < index + total:
        raise ValueError("POSCAR has fewer coordinate rows than declared atoms.")
    raw = []
    for species, count in zip(symbols, counts):
        for _ in range(count):
            fields = lines[index].split()
            index += 1
            if selective:
                if len(fields) != 6:
                    raise ValueError("POSCAR Selective dynamics rows require 3 coordinates plus 3 T/F flags.")
                if any(value.upper() not in ("T", "F") for value in fields[3:6]):
                    raise ValueError("POSCAR selective-dynamics flags must be T or F.")
            elif len(fields) != 3:
                raise ValueError("POSCAR coordinate rows require exactly 3 numeric columns.")
            values = [_finite(value, "POSCAR coordinate") for value in fields[:3]]
            if is_direct:
                xyz = [
                    _finite(math.fsum(values[c] * matrix[c][r] for c in range(3)), "POSCAR Cartesian coordinate")
                    for r in range(3)
                ]
            else:
                xyz = [_finite(lattice_scale * value, "POSCAR Cartesian coordinate") for value in values]
            raw.append((species, *xyz))
    if any(line.strip() for line in lines[index:]):
        raise ValueError("POSCAR contains trailing non-empty data.")
    return _finish(filename, "poscar", raw)


def _json(filename: str, content: str) -> ParsedStructure:
    def reject_constant(value: Any) -> Any:
        raise ValueError(f"Non-finite JSON constant {value} is not allowed.")

    try:
        data = json.loads(content, parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON structure: {exc.msg}.") from exc
    if not isinstance(data, dict):
        raise ValueError("JSON structure must be an object.")
    entries = data["atoms"] if "atoms" in data else data.get("sites")
    if not isinstance(entries, list) or not entries:
        raise ValueError("JSON structure requires a non-empty atoms or sites list.")
    raw_units = data.get("units", "A")
    if raw_units is None:
        raw_units = "A"
    if not isinstance(raw_units, str):
        raise ValueError(f"Invalid JSON units: {raw_units!r}.")
    units_key = raw_units.strip().lower()
    if units_key in ("a", "ang", "angstrom", "angstroms", "å"):
        xyz_factor = 1.0
    elif units_key in ("nm", "nanometer", "nanometers", "nanometre", "nanometres"):
        xyz_factor = 10.0
    else:
        raise ValueError(f"Unsupported JSON coordinate units: {raw_units!r}.")
    raw = []
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"JSON atom {index} must be an object.")
        species = entry.get("element", entry.get("species", entry.get("symbol")))
        _symbol(species)
        if "xyz_A" in entry:
            values_raw = entry["xyz_A"]
            if not isinstance(values_raw, (list, tuple)) or len(values_raw) != 3:
                raise ValueError(f"JSON atom {index} requires three coordinates.")
            values = [_finite(v, "coordinate") for v in values_raw]
        elif "xyz_nm" in entry:
            values_raw = entry["xyz_nm"]
            if not isinstance(values_raw, (list, tuple)) or len(values_raw) != 3:
                raise ValueError(f"JSON atom {index} requires three coordinates.")
            values = [_finite(_finite(v, "coordinate") * 10.0, "coordinate") for v in values_raw]
        elif all(key in entry for key in ("x", "y", "z")):
            values = [
                _finite(_finite(entry[key], "coordinate") * xyz_factor, "coordinate")
                for key in ("x", "y", "z")
            ]
        else:
            raise ValueError(f"JSON atom {index} lacks xyz_A, xyz_nm, or x/y/z coordinates.")
        role = entry.get("role", "core")
        if not isinstance(role, str):
            raise ValueError(f"JSON atom {index} role must be a string.")
        raw.append((species, *values, role))
    return _finish(filename, "json", raw)


def parse_atomic_structure_text(filename: str, content: str) -> ParsedStructure:
    """Parse one structure, raising ValueError instead of synthesizing fallback atoms."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A non-empty structure filename is required.")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Structure content is empty.")
    cleaned = content.lstrip("\ufeff")
    name = PurePosixPath(filename.strip().replace("\\", "/")).name.lower()
    suffix = PurePosixPath(name).suffix
    try:
        if suffix == ".json":
            return _json(filename, cleaned)
        if suffix in (".xyz", ".extxyz"):
            return _xyz(filename, cleaned, suffix == ".extxyz")
        if suffix in (".poscar", ".contcar", ".vasp") or name in ("poscar", "contcar"):
            return _poscar(filename, cleaned)
    except ValueError:
        raise
    except ArithmeticError as exc:
        raise ValueError(f"Arithmetic overflow while parsing {filename!r}: {exc}.") from exc
    raise ValueError(f"Unsupported structure format for {filename!r}.")
