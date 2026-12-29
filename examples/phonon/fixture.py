"""Regenerate and validate the undressed two-contact example from its card."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from threadpoolctl import threadpool_limits

from kane3d.discovery.oracle import comparator as c
from kane3d.discovery.oracle.valleys import ValleyControls
from kane3d.discovery.phonon import Column
from kane3d.discovery.schemas import ColumnDisorderConfig

HERE = Path(__file__).resolve().parent
ARCHIVE = "e89d2db36579e7a85eeed38319fb31bdec4b6b24ee18ff78fd90be4d3fb4ad3a"
PARENT = "5b09670506e615c5046630977e6e62b3bb17904f66feecacd75d8b37d642b8c8"


def load():
    """Read and checksum the bare H and diagonal contact widths."""
    path = HERE / "undressed.npz"
    if sha256(path.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("The example archive differs from its reference hash")
    with np.load(path, allow_pickle=False) as data:
        return Column(**dict(data), orbitals=8, spin=2)


def verify():
    cfg = ColumnDisorderConfig(**json.loads((HERE/"supplied_02.json").read_text()))
    policy = c.resolve_oracle_precision_policy("cpu-ci")
    with threadpool_limits(limits=1):
        a = c._assemble_matched_column_realization(cfg, policy)
        raw = c._assemble_matched_column_realization(
            replace(cfg, polaron_reorg_eV=0.), policy,
            valley_controls=ValleyControls(probe_scale=0.))
    for field in ("trap_active_mask", "surf_active_mask", "phi_dots_hamiltonian_V",
                  "dot_rotations_so3", "gamma_lead_eV", "lead_indices_left",
                  "lead_indices_right"):
        np.testing.assert_array_equal(a[field], raw[field])
    if (len(raw["v_forward"]) != 7 or np.any(raw["trap_active_mask"]) or
            not all(np.any(v) for v in raw["v_forward"])):
        raise ValueError("Expected seven connected bonds and no active traps")
    shift = np.diag(np.repeat([.5, -.3], 4))*cfg.polaron_reorg_eV
    np.testing.assert_allclose(np.array(a["h_slices"])+shift, raw["h_slices"], rtol=0, atol=2.e-15)
    mode = raw["micro"]["hbar_omega_lo_eV"]
    narrowing = np.exp(-.5*cfg.polaron_reorg_eV/mode)
    np.testing.assert_allclose(np.array(raw["v_forward"])*narrowing, a["v_forward"],
                               rtol=0, atol=2.e-15)
    h = block_diag(*raw["h_slices"]).astype(complex)
    for i, v in enumerate(raw["v_forward"]):
        x, y = slice(i*8, i*8+8), slice(i*8+8, i*8+16)
        h[x, y], h[y, x] = v, v.conj().T
    leads = np.zeros((2, 64))
    for i, k in enumerate(("left", "right")):
        leads[i, 56*i+raw["lead_indices_"+k]] = raw["gamma_lead_eV"]
    column = load()
    np.testing.assert_allclose(column.H, h, rtol=0, atol=2.e-15)
    np.testing.assert_allclose(column.leads, leads, rtol=0, atol=2.e-15)
    np.testing.assert_allclose(
        [column.mu_eV, column.bias_V, column.kT_eV, column.lo_eV],
        [cfg.fermi_energy_eV, cfg.bias_V, cfg.temperature_K*c.KB_EV_PER_K, mode],
        rtol=0, atol=2.e-15)
    parent = c.array_digest(a["h_slices"], a["v_forward"])
    # Hash differences caused by last-bit roundoff on a different BLAS
    # platform are disclosed separately from the numerical comparisons.
    return dict(parent_sha256=parent, exact_parent=parent == PARENT,
                archive_sha256=ARCHIVE, bare_H_sha256=c.array_digest(column.H),
                reassembled_sha256=c.array_digest(h), matched_disorder_and_field=True,
                profile_V=np.asarray(raw["phi_dots_hamiltonian_V"]).tolist(),
                bonds=7, spin=2, terminals=2, lead_width_eV=float(leads.max()),
                polaron_reorg_eV=0., probe_scale=raw["valley_controls"].probe_scale,
                removed_narrowing=float(narrowing), energy_eV=mode)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
