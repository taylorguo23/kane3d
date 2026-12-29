"""Verify the first-passage accounting independently of the mesh."""
from dataclasses import replace

import numpy as np
import pytest

from kane3d.discovery import get_canonical_discovery_configs
from kane3d.discovery.oracle import (
    ReciprocalColumn, ValleyControls, classify_probe_paths, column_probe_paths,
)
from kane3d.discovery.oracle import comparator as c


def link(t, i, j, v):
    t[:, i, j] = t[:, j, i] = v


def test_two_leads_single_probe_each_and_serial_path():
    a = np.zeros((3, 6, 6))
    link(a, 0, 4, [.1, .1, .2])
    link(a, 0, 2, [.3, 0., .2])
    link(a, 4, 2, [.1, 0., 0.])
    link(a, 0, 3, [0., .2, 0.])
    link(a, 4, 3, [0., .2, .2])
    link(a, 2, 3, [0., 0., .2])
    result = classify_probe_paths(a, 1)
    np.testing.assert_allclose(result.weights,
        [[.1, .075, 0., 0.], [.1, 0., .1, 0.], [.2, 0., 0., .2/3.]])
    # For the series chain successful walks have 1, 2, ... visits to
    # each family with geometric ratio 1/4.
    np.testing.assert_allclose(result.visits,
        [[.075, 0.], [0., .1], [.2/3*4/3, .2/3*4/3]])


def test_disconnected_interior_no_probe_and_invalid_data():
    a = np.zeros((1, 6, 6))
    link(a, 0, 4, .11)
    link(a, 2, 3, .12)
    actual = classify_probe_paths(a, 1)
    assert actual.excluded_islands == 2
    np.testing.assert_array_equal(actual.weights, [[.11, 0., 0., 0.]])
    b = np.zeros((1, 4, 4))
    link(b, 0, 2, .11)
    np.testing.assert_array_equal(classify_probe_paths(b, 1).weights, actual.weights)
    for bad in (np.inf, -.1, np.nan, .1, 1.e-20):
        b[0, 1, 2] = bad
        with pytest.raises(ValueError):
            classify_probe_paths(b, 1)


def _finite_walk(t):
    # Mark each visit in a two-bit mask. This forward recursion never
    # constructs a resolvent and does not use reversibility.
    q = t[2:-2, 2:-2]
    left = t[2:-2, :2].sum(axis=1)
    right = t[-2:, 2:-2].sum(axis=0)
    den = left + right + q.sum(axis=0)
    answer = np.zeros(4)
    answer[0] = t[-2:, :2].sum()
    # Components hold probability times input flux, S visits, M visits.
    current = np.zeros((4, len(left), 3))
    current[0, :, 0] = left
    weights = np.zeros(2)
    for _ in range(1000):
        new = np.zeros_like(current)
        for i in range(len(left)):
            marked = current[:, i].copy()
            marked[:, 1+i%2] += marked[:, 0]
            emitted = marked * (right[i]/den[i])
            weights += emitted[:, 1:].sum(axis=0)
            for j in range(4):
                mask = j | (1 << (i%2))
                answer[mask] += emitted[j, 0]
                new[mask] += (q[:, i]/den[i])[:, None]*marked[j]
        current = new
        if current.sum() < 1.e-16:
            return answer, weights
    raise AssertionError("Truncated before convergence")


def test_against_forward_propagation_of_marked_walks():
    rng = np.random.default_rng(1429)
    t = rng.uniform(.002, .03, size=(5, 8, 8))
    t += t.swapaxes(1, 2).copy()
    for row in t:
        np.fill_diagonal(row, 0.)
    original = t.copy()
    y = classify_probe_paths(t, 1)
    np.testing.assert_array_equal(t, original)
    for i, a in enumerate(t):
        expected, visits = _finite_walk(a)
        np.testing.assert_allclose(y.weights[i], expected, rtol=2.e-13)
        np.testing.assert_allclose(y.visits[i], visits, rtol=2.e-13)
    reverse = np.r_[6:8, 2:6, 0:2]
    x = classify_probe_paths(t[:, reverse][:, :, reverse], 1)
    np.testing.assert_allclose(y.weights, x.weights, rtol=1.e-13)


def test_much_weaker_leads_than_internal_connections():
    t = np.zeros((1, 6, 6))
    link(t, 0, 2, 1.e-24)
    link(t, 2, 3, .1)
    link(t, 3, 4, 1.e-24)
    s = classify_probe_paths(t, 1)
    assert s.positive_solves >= 1
    assert s.weights[0, 3] == pytest.approx(.5e-24, rel=1.e-10, abs=0.)
    assert s.visits[0, 0] == pytest.approx(.025, rel=1.e-10)


@pytest.mark.parametrize("parity", [0, 1])
@pytest.mark.parametrize("mixed", [0., None, .45, 1.])
def test_complete_valley_spectrum_and_family_limits(parity, mixed):
    cfg = replace(get_canonical_discovery_configs(6, 198)["A2"], biplane_step_parity=parity)
    ctrl = ValleyControls(intervalley_fraction=mixed)
    real = c._assemble_matched_column_realization(
        cfg, c.resolve_oracle_precision_policy("cpu-ci"), valley_controls=ctrl)
    col = ReciprocalColumn(cfg, real)
    e = np.array([.25, .35, .39, .396, .405, .445])
    ref = col.spectrum(e)
    path = column_probe_paths(col, e, chunk_size=3)
    np.testing.assert_allclose(path.transmission, ref.transmission, rtol=1.e-9, atol=1.e-24)
    np.testing.assert_allclose(path.weights[:, 0], ref.coherent, rtol=1.e-12)
    assert path.balance < 1.e-10
    if mixed in (0., 1.):
        np.testing.assert_array_equal(path.weights[:, (2-int(mixed), 3)], 0.)
    else:
        assert np.all(path.weights[2:5] > 0)


@pytest.mark.parametrize("material,seed,energy,reference", [
    ("PbSe", 2602600000, .426390929114089, [8.09569017e-10, 1.88199676e-9]),
    ("PbS", 2602602000, .43490858783026265, [3.33190462e-10, 2.41585085e-9]),
])
def test_small_transmission_does_not_lose_the_reverse_solution(material, seed, energy, reference):
    from kane3d.discovery.paired import standard_disorder
    cfg = replace(get_canonical_discovery_configs(20, seed)["A2"], material=material,
                  biplane_step_parity=1)
    real = c._assemble_matched_column_realization(
        cfg, c.resolve_oracle_precision_policy("cpu-ci"), z_disorder_vector=standard_disorder(cfg))
    col = ReciprocalColumn(cfg, real)
    path = column_probe_paths(col, [energy])
    assert path.reversal <= 1.e-20+1.e-8*path.transmission[0]
    assert path.sum_rule <= 1.e-20+1.e-8*path.transmission[0]
    np.testing.assert_allclose(path.weights[0, [1, 3]], reference, rtol=2.e-7)
    np.testing.assert_allclose(path.transmission, col.spectrum(np.array([energy])).transmission,
                               rtol=2.e-8, atol=1.e-20)


def test_cli_records_the_four_path_classes_and_archive_hashes(tmp_path):
    import hashlib
    import json
    from kane3d.cli.main import main

    out = tmp_path/"paths and spaces"
    args = ["paired", "--nx", "1", "--ny", "1", "--lz", "4", "--seed", "86",
            "--paths", "--splitting", "0.1", "--intervalley-fraction", ".01",
            "--out", str(out)]
    assert main(args) == 0
    report = json.loads((out/"pair.json").read_text(encoding="utf8"))
    assert report["pair"]["accepted"]
    for side in ("odd", "even"):
        entry = report[side]
        assert entry["controls"]["splitting"] == .1 and entry["intervalley_fraction"] == .01
        rec = entry["probe_paths"]
        assert rec["classes"] == ["direct", "symmetric_only", "shared_only", "both"]
        p = out/rec["archive"]
        assert p.name == f"{side}_paths.npz"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == rec["sha256"]
        with np.load(p) as paths, np.load(out/(side+".npz")) as spec:
            np.testing.assert_array_equal(paths["energy_eV"], spec["energy_eV"])
            np.testing.assert_allclose(paths["weights"].sum(axis=1), spec["transmission"],
                                       rtol=1.e-8, atol=1.e-20)
        for mode, field in (("thermal", "G_Q_G0"), ("secant", "secant_G0")):
            assert sum(rec[mode]["fractions"]) == pytest.approx(1.)
            assert sum(rec[mode]["parts_G0"]) == pytest.approx(entry[field], rel=1.e-9, abs=1.e-22)
    assert main(args) == 2
    assert main(["paired", "--splitting", "-.1", "--out", str(tmp_path/"bad")]) == 2
