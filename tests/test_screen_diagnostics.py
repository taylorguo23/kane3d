"""Independent finite-record telegraph calculation and CLI guard tests."""
from itertools import product
import json
import numpy as np
from kane3d.cli.main import main
from kane3d.discovery import dynamics as probes


def test_nonlinear_telegraph_expected_periodogram():
    rates = np.array([.3, 2.])
    n, dt = 4, .1
    mean = np.zeros(n//2 + 1)
    total = 0.
    for path in product([1, -1], repeat=2*n):
        signs = np.asarray(path).reshape(2, n)
        p = -.5*np.expm1(-2*rates[:, None]*dt)
        weight = .25*np.prod(np.where(np.diff(signs, axis=1) != 0, p, 1-p))
        y = np.exp(.38/np.sqrt(2)*signs.sum(axis=0))
        mean += weight * abs(np.fft.rfft(y - y.mean()))**2
        total += weight
    assert np.isclose(total, 1.)
    expected = probes._telegraph_periodogram(rates, n, dt)
    np.testing.assert_allclose(mean, expected, rtol=1.e-12, atol=1.e-14)


def test_no_silent_cli_gpu_substitution(monkeypatch, tmp_path):
    monkeypatch.setattr(probes, "_HAS_CUPY", False)
    dest = tmp_path/"gpu.json"
    rc = main(["discover", "--dynamics", "q4_superabsorption", "--dynamics-backend", "gpu",
               "--zone", "A2", "--skip-minimax", "--out", str(dest)])
    assert rc == 2 and not dest.exists()


def test_failed_optional_check_affects_exit_status(monkeypatch, tmp_path):
    import kane3d.discovery as pkg
    def rejected(**kwargs):
        return {"conservation_gate_passed": False, "backend": "test", "scope": "injected failure"}
    monkeypatch.setattr(pkg, "simulate_q2_hgte_meg_solid_survival", rejected)
    dest = tmp_path/"failure.json"
    rc = main(["discover", "--dynamics", "q2_meg", "--zone", "A2", "--lz", "3",
               "--skip-minimax", "--out", str(dest)])
    result = json.loads(dest.read_text(encoding="utf8"))
    assert rc == 1 and result["zone_conservation_gates_passed"]
    assert not result["all_conservation_gates_passed"]
    assert not result["dynamics_conservation_checks"]["q2_meg"]["conservation_gate_passed"]
