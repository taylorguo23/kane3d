"""Nested-grid check of full *integrated* probe currents in intact rock-salt films."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .comparator import G0_CONDUCTANCE_SI, KB_EV_PER_K
from .reciprocal import ReciprocalColumn
from .voltage import VoltageSolution, solve_voltage_probes


@dataclass(frozen=True)
class VoltagePoint:
    """One voltage and its integral on one specified quadrature grid."""
    n_energies: int
    current_A: float
    current_density_A_cm2: float
    unitarity: float
    reciprocity: float | None
    solution: VoltageSolution


def nested_voltage_current(
    config: Any, realization: dict[str, Any], energies_eV: np.ndarray, *,
    strides: tuple[int, ...] = (1,), chunk_size: int = 32,
    max_table_bytes: int = 512 * 2**20,
) -> list[VoltagePoint]:
    """Build the scattering table once and refit all probes for each stride.

    Only use when the intended model has local, thermalizing voltage probes.
    Each stride must include the last grid point. The memory limit applies
    to the retained interior-to-interior table, excluding working arrays.
    """
    column = ReciprocalColumn(config, realization)
    e = np.asarray(energies_eV, dtype=float)
    n, lz = column.n, column.lz
    if e.ndim != 1 or len(e) < 2 or not np.isfinite(e).all() or np.any(np.diff(e) <= 0):
        raise ValueError("Supply a strictly increasing finite energy grid")
    if (not strides or any(not isinstance(s, int) or s < 1 or (len(e)-1) % s for s in strides)
            or not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError("Invalid stride or chunk size")
    if lz < 3 or not column.gamma or config.temperature_K < 1:
        raise ValueError("Require at least one interior probe and temperature >= 1 K")
    n_probes = 2 * n * (lz - 2)
    if len(e) * n_probes**2 * 8 > max_table_bytes:
        raise MemoryError("Voltage probe table exceeds the configured memory limit")
    edge = 2 * n
    t = np.empty((len(e), n_probes, n_probes))
    left, right = (np.empty((len(e), n_probes)) for _ in range(2))
    direct = np.empty(len(e))
    unit, rec = 0., 0.
    for i in range(0, len(e), chunk_size):
        sel = slice(i, i + chunk_size)
        mat, flux, same_slice = column._blocks(e[sel])
        unit, rec = max(unit, flux), max(rec, same_slice)
        left[sel] = mat[:, edge:-edge, :edge].sum(axis=2)
        right[sel] = mat[:, edge:-edge, -edge:].sum(axis=2)
        t[sel] = mat[:, edge:-edge, edge:-edge]
        direct[sel] = mat[:, -edge:, :edge].sum(axis=(1, 2))
    idx = np.arange(n_probes)
    t[:, idx, idx] = 0.
    ef, bias = float(config.fermi_energy_eV), float(config.bias_V)
    initial = ef + np.repeat(realization["phi_dots_hamiltonian_V"][n:-n], 2)
    area = n * (realization["micro"]["pitch_nm"] * 1.e-7)**2
    out = []
    for stride in strides:
        x = e[::stride]
        weights = np.diff(x) / 2
        weights = np.r_[weights, 0.] + np.r_[0., weights]
        y, z = left[::stride], right[::stride]
        sol = solve_voltage_probes(
            energies=x, weights=weights, mu_left=ef + .5*bias, mu_right=ef - .5*bias,
            kt=KB_EV_PER_K * config.temperature_K, initial=initial, from_left=y, from_right=z,
            to_left=y, to_right=z, between=t[::stride], direct=direct[::stride],
        )
        current = sol.current_eV * G0_CONDUCTANCE_SI * realization["channel_spin_weight"]
        out.append(VoltagePoint(len(x), current, current/area, unit, rec, sol))
    return out


def nested_general_voltage_current(
    config: Any, realization: dict[str, Any], energies_eV: np.ndarray, *,
    strides: tuple[int, ...] = (1,), chunk_size: int = 32,
    max_table_bytes: int = 512 * 2**20,
) -> list[VoltagePoint]:
    """Use the general directional scattering matrix, including at finite field.

    This explicitly requests thermal voltage probes. Rebuild scattering data
    in small energy batches, then solve all *integrated* currents together.
    The reciprocity entry is undefined at finite magnetic field.
    """
    from .comparator import _solve_oracle_q_cbr_transport
    e = np.asarray(energies_eV, dtype=float)
    if e.ndim != 1 or len(e) < 2 or not np.isfinite(e).all() or np.any(np.diff(e) <= 0):
        raise ValueError("Supply a strictly increasing finite energy grid")
    if (not strides or any(not isinstance(s, int) or s < 1 or (len(e)-1) % s for s in strides)
            or not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError("Invalid stride or chunk size")
    if config.temperature_K < 1:
        raise ValueError("Minimum temperature is 1 K")
    tbl = {}
    ids = None
    flux = 0.
    reciprocity = 0. if not config.magnetic_field_T else None
    for start in range(0, len(e), chunk_size):
        sl = slice(start, start + chunk_size)
        row = _solve_oracle_q_cbr_transport(config, realization, e[sl], terminal_table_only=True)
        if "between" not in row:
            raise ValueError("The column needs connected, active interior probes")
        if ids is None:
            ids = row["dot_index"]
            if 8*len(e)*len(ids)**2 > max_table_bytes:
                raise MemoryError("Voltage probe table exceeds the configured memory limit")
            for k in ["from_left", "from_right", "to_left", "to_right", "direct", "between"]:
                tbl[k] = np.empty((len(e), *row[k].shape[1:]))
        if ids != row["dot_index"]:
            raise ValueError("Mismatched probe ordering")
        flux = max(flux, row["unitarity"])
        for k, array in tbl.items():
            array[sl] = row[k]
        if reciprocity is not None:
            reciprocity = max(reciprocity,
                float(np.abs(row["from_left"] - row["to_left"]).max()),
                float(np.abs(row["from_right"] - row["to_right"]).max()),
                float(np.abs(row["between"] - row["between"].swapaxes(1, 2)).max()))
    area = realization["n_perp"] * (realization["micro"]["pitch_nm"] * 1.e-7)**2
    ef, bias = config.fermi_energy_eV, config.bias_V
    out = []
    for stride in strides:
        x = e[::stride]
        dw = np.diff(x) / 2
        sol = solve_voltage_probes(
            energies=x, weights=np.r_[dw, 0.] + np.r_[0., dw],
            mu_left=ef+.5*bias, mu_right=ef-.5*bias, kt=KB_EV_PER_K * config.temperature_K,
            initial=ef+realization["phi_dots_hamiltonian_V"][ids],
            **{k: arr[::stride] for k, arr in tbl.items()},
        )
        current = sol.current_eV * G0_CONDUCTANCE_SI * realization["channel_spin_weight"]
        out.append(VoltagePoint(len(x), current, current/area, flux, reciprocity, sol))
    return out
