"""Physical conductance can be unique when a disconnected occupation is not."""
from dataclasses import replace

import numpy as np
import pytest

from kane3d.discovery import paired
from kane3d.discovery.oracle import reciprocal as rr
from kane3d.discovery.oracle.valleys import ValleyControls


def test_exclusion_changes_only_an_unobserved_component():
    # Two left, four internal, two right probes. A connected series pair
    # coexists with a floating pair and a direct transmission.
    t = np.zeros((3, 8, 8))
    for a,b,x in ((0, 2, .1), (2, 3, .25), (3, 7, .2), (4, 5, .8), (1, 6, .01)):
        t[:, a, b] = t[:, b, a] = x
    t[1, 0, 4] = t[1, 4, 0] = 1.e-220
    t[2, 0, 4] = t[2, 4, 0] = 1.e-24
    t[2, 5, 6] = t[2, 6, 5] = 2.e-24
    original = t.copy()
    assert rr._exclude_islands(t, 1) == 2
    np.testing.assert_array_equal(t[1:], original[1:])
    assert t[0, 4, 5] == t[0, 5, 4] == 0.
    total, _, residual, violation, count = rr._probe_response(t, 1)
    assert residual < 1.e-12 and violation < 1.e-12 and count > 0
    np.testing.assert_allclose(total, .01+1./(10.+4.+5.), rtol=5.e-15)
    # An unphysical one-way exit is not dropped.
    original[0, 7, 4] = 1.e-30
    with pytest.raises(np.linalg.LinAlgError, match="source-free"):
        rr._exclude_islands(original, 1)


def test_internal_sheets_of_an_ideal_column_do_not_conduct():
    cfg = replace(paired.get_canonical_discovery_configs(lz=6, seed=42)["A2"],
                  nx=2, ny=2, biplane_step_parity=1)
    ctrl = ValleyControls(leakage=0., splitting=0., intervalley_fraction=0.)
    a = paired.audit_column(cfg, controls=ctrl).summary
    assert a["accepted"]
    assert all(x["excluded_island_rows"]>0 for x in a["mesh_records"])
    assert a["G_Q_G0"] < 1.e-26
    assert a["G_C_G0"] > 0
