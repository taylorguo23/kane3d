"""Regenerate from the 64-state Hamiltonian on two independent meshes."""
import runpy
from pathlib import Path
import numpy as np
import pytest

example = runpy.run_path(str(Path(__file__).parents[1]/"examples/contact/eight_dot.py"))


def test_eight_dot_regression():
    out = example["evaluate"]()
    a = out["fine"]
    values = [a["thermal"],out["split3"]["fraction"],a["optimal"],a["gap"]]
    np.testing.assert_allclose(values, [.009979377007754687,.5164637451600834,
                                      .5281502779639525,.9853841888007708], atol=1e-12, rtol=0)
    d = out["biased"]
    assert abs(d["shift_meV"] + 38.99033249182124) < 1e-9
    assert abs(d["centered"] / d["response"] - 1) < 1e-6
    assert a["flux"] < 1e-10 and d["closure"] < 1e-10


def test_eight_dot_checksum(tmp_path):
    path = tmp_path / "input.npz"
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError,match="checksum"):
        example["evaluate"](path)
