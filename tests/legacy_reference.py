"""Portable parity data from TB_GUI v8.6 (v8.3 compact atomistic interface).

To regenerate, set KANE3D_TB_GUI_DIR to the independent reference source directory
and run this file with a Kane3D install available. Neither solver in Kane3D is
called to produce the reference Hamiltonians. The two bulk cards are shared inputs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

FOLDER = Path(__file__).with_name("reference")
ARCHIVE = FOLDER / "tb_gui_v86.npz"
METADATA = FOLDER / "tb_gui_v86.json"
BULK_K = ((0., 0., 0.), (0.25, 0., 0.), (0.17, -0.23, 0.31), (-0.42, 0.19, -0.11))
GAMMA = (0., 0., 0.)
OFF_AXIS = (0.25, 0.125, 0.5)
MORPHOLOGIES = ("200_cage", "waveguide", "110_cage", "111_cage", "antidot")


def _legacy_model(name, n):
    import tb_v8_examples
    import tb_v8_materials
    import tb_v83_large

    card = tb_v8_materials.material_card("halasz2012_standard_soc")
    recipe = tb_v8_examples.atomic_recipe(name, n=n)
    project = tb_v83_large.default_project(recipe, card)
    geometry = tb_v83_large.generate_geometry(project["structure_recipe"])
    return geometry, tb_v83_large.build_model(project, geometry)


def _key(name, n, k_frac):
    tag = {GAMMA: "gamma", OFF_AXIS: "off_axis"}[tuple(k_frac)]
    return f"{name}_{n}_{tag}"


def regenerate(directory: Path):
    from kane3d.materials.database import CDTE_NOVIK_2005, HGTE_NOVIK_2005

    sys.path.insert(0, str(directory))
    import tb_kane8

    FOLDER.mkdir(exist_ok=True)
    arrays = {}
    geometries = {}
    for material in (HGTE_NOVIK_2005, CDTE_NOVIK_2005):
        card = material.to_legacy_tb_kane8_dict()
        arrays[material.name] = np.stack([tb_kane8.bulk_hamiltonian(k, card) for k in BULK_K])

    for n in [3, 4, 5]:
        for name in MORPHOLOGIES if n == 4 else ["200_cage"]:
            geometry, model = _legacy_model(name, n)
            prefix = f"{name}_{n}"
            report = geometry["report"]
            geometries[prefix] = {
                "atom_count": int(report["atom_count"]),
                "species_counts": {s: int(c) for s, c in report["species_counts"].items()},
            }
            arrays[prefix + "_frac"] = np.asarray(geometry["frac"], dtype=float)
            for k in [OFF_AXIS] if n == 4 else [GAMMA, OFF_AXIS]:
                mat = model.hamiltonian(k, sparse=True).tocsr()
                key = _key(name, n, k)
                for field in ("data", "indices", "indptr", "shape"):
                    arrays[key + "_" + field] = np.asarray(getattr(mat, field))

    np.savez_compressed(ARCHIVE, **arrays)
    module_hashes = {}
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and Path(path).resolve().is_relative_to(directory) and str(path).endswith(".py"):
            module_hashes[Path(path).relative_to(directory).as_posix()] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    doc = {
        "reference": "TB_GUI v8.6, CompactAtomicModel v8.3 and tb_kane8",
        "bulk_k_nm_inverse": BULK_K,
        "morphologies": geometries,
        "atomistic_k_fractional": [GAMMA, OFF_AXIS],
        "source_sha256": module_hashes,
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
    }
    METADATA.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


class Reference:
    """Compare to frozen arrays and, when available, the original implementation."""

    def __init__(self, live):
        self.live = live
        self.meta = json.loads(METADATA.read_text(encoding="utf8"))
        if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != self.meta["archive_sha256"]:
            raise ValueError("TB_GUI reference digest does not match")
        self.archive = np.load(ARCHIVE, allow_pickle=False)

    def bulk(self, k, material):
        matrix = self.archive[material.name][BULK_K.index(tuple(k))]
        if self.live:
            import tb_kane8
            result = tb_kane8.bulk_hamiltonian(k, material.to_legacy_tb_kane8_dict())
            np.testing.assert_allclose(result, matrix, rtol=0, atol=1e-14)
            return result
        return matrix

    def atomistic(self, name, n, k):
        key = _key(name, n, k)
        data, indices, indptr, shape = (self.archive[key+"_"+tag] for tag in ("data", "indices", "indptr", "shape"))
        matrix = csr_matrix((data, indices, indptr), shape=tuple(shape))
        prefix = f"{name}_{n}"
        geometry = {"report": self.meta["morphologies"][prefix], "frac": self.archive[prefix + "_frac"]}
        if self.live:
            actual, model = _legacy_model(name, n)
            np.testing.assert_allclose(actual["frac"], geometry["frac"], atol=1e-14, rtol=0)
            for key, expected in geometry["report"].items():
                assert actual["report"][key] == expected
            result = model.hamiltonian(k, sparse=True)
            assert np.max(np.abs((result - matrix).data), initial=0.) < 1e-14
            return actual, result
        return geometry, matrix


if __name__ == "__main__":
    regenerate(Path(os.environ["KANE3D_TB_GUI_DIR"]).expanduser().resolve(strict=True))
