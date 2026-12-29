"""Direct terminal flux and CLI examples for the release candidate."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from kane3d.cli.main import main
from kane3d.discovery import get_canonical_discovery_configs
from kane3d.discovery.oracle import batched_tail as b, comparator as c
from kane3d.discovery.oracle.voltage_spectrum import (
    nested_general_voltage_current, nested_voltage_current,
)


@pytest.mark.parametrize("lz,scale", [(1, 0.), (2, 0.), (5, 0.), (5, .034), (5, 1.e-16)])
def test_reduced_absorption_equals_dense_scattering(lz, scale):
    """Sum individual amplitudes independently in a dense scattering problem."""
    rng = np.random.default_rng(84302)
    n, g = 3, .053
    v = .018*(rng.normal(size=(1,max(1,lz-1),n,n)) + 1j*rng.normal(size=(1,max(1,lz-1),n,n)))
    h = .01*(rng.normal(size=(1,lz,n,n)) + 1j*rng.normal(size=(1,lz,n,n)))
    h += h.conj().swapaxes(-1,-2)
    e = np.array([-.08, .018, .050])
    gp = rng.random((1,lz,n))*scale
    data = {}
    x, res, kind = b._reduced_scattering(
        h,v,e,gp,np.ones_like(gp),np.full_like(gp,1.),g,.019,
        b.resolve_oracle_precision_policy("cpu-ci"),diagnostic=data)
    assert res < 1.e-12 and kind.startswith("numpy-")
    H = np.zeros((lz*n,lz*n),dtype=complex)
    for j in range(lz):
        s = slice(j*n,(j+1)*n)
        H[s,s] = h[0,j]
        if j:
            H[s,(j-1)*n:j*n] = v[0,j-1].conj().T
            H[(j-1)*n:j*n,s] = v[0,j-1]
    gamma = gp.ravel().copy()
    gamma[:n] = gamma[-n:] = 0.
    gamma[:n] += g
    gamma[-n:] += g
    for i, en in enumerate(e):
        G = np.linalg.inv(np.diag(en + .5j*gamma)-H)
        R = np.linalg.norm(np.eye(n)-1j*g*G[:n,:n])**2
        T = g**2*np.linalg.norm(G[-n:,:n])**2
        A = g*(gamma[n:-n,None]*abs(G[n:-n,:n])**2).sum()
        np.testing.assert_allclose([data[k][0,i] for k in ("reflection","direct","absorption")],
                                   [R,T,A],atol=1.e-30,rtol=2.e-12)
        assert x[0,i] >= T - 1.e-13 and x[0,i] <= T+A+1.e-13
        if scale == 0.:
            assert data["sequential"][0,i] <= 1.e-30


def test_double_request_never_dispatches_float2(monkeypatch):
    cfg = get_canonical_discovery_configs(lz=4)["A2"]
    z = b._deterministic_seed_batch_z(cfg,4)
    policy = b.resolve_oracle_precision_policy("colab-a100", force_full_grid_c128=True)
    monkeypatch.setattr(b,"_get_cuda_batched_rgf_kernel",lambda: pytest.fail("c64 dispatch"))
    r = b._evaluate_batched_z_vectors(cfg,z,policy)
    assert r["grid_storage_dtype"] == "complex128"
    assert r["backend"] == "numpy-vectorized-f64"
    assert r["unitarity_residual"] < 1.e-12 and not r["grid_convergence_checked"]
    with pytest.raises(ValueError, match="disorder"):
        b._evaluate_batched_z_vectors(cfg,z[:,1:],policy)


def test_voltage_nested_matches_directional_reference():
    cfg = replace(get_canonical_discovery_configs(lz=5)["A0"], nx=1, ny=2)
    r = c._assemble_matched_column_realization(cfg,c.resolve_oracle_precision_policy("cpu-ci"))
    e = np.linspace(-.06,.82,129)
    rows = [fn(cfg,r,e,strides=(4,2,1),chunk_size=19) for fn in
            (nested_voltage_current,nested_general_voltage_current)]
    for a, d in zip(*rows):
        assert a.solution.converged and d.solution.converged
        assert d.solution.conservation_defect < 1.e-11 and d.reciprocity < 1.e-11
        assert a.current_A == pytest.approx(d.current_A,rel=1.e-10,abs=1.e-20)
        np.testing.assert_allclose(a.solution.potentials_eV,d.solution.potentials_eV,atol=1.e-10)
    for fn in [nested_general_voltage_current, nested_voltage_current]:
        with pytest.raises(MemoryError):
            fn(cfg,r,e,max_table_bytes=16)
        with pytest.raises(ValueError):
            fn(cfg,r,e,strides=(3,))


def test_paired_example_round_trip(tmp_path):
    command = ["paired","--nx","1","--ny","1","--lz","4","--out",str(tmp_path)]
    assert main(command) == 0
    f = tmp_path/"pair.json"
    data = json.loads(f.read_text(encoding="utf8"))
    assert data["pair"]["accepted"] and data["pair"]["classical_difference_G0"] == 0
    assert data["odd"]["matched_inputs_sha256"] == data["even"]["matched_inputs_sha256"]
    for key in ("odd","even"):
        item = data[key]
        assert item["grid_agreement"] and len(item["mesh_records"]) >= 2
        assert hashlib.sha256((tmp_path/(key+".npz")).read_bytes()).hexdigest() == item["spectrum_sha256"]
    before = f.read_bytes()
    assert main(command) == 2 and f.read_bytes() == before
    for option, value in (("--lz","1"),("--ny","0"),("--seed","-1"),("--leakage","nan")):
        assert main(["paired",option,value,"--out",str(tmp_path/"bad")]) == 2
    assert not (tmp_path/"bad").exists()


def test_python_module_entrypoint():
    ret = subprocess.run([sys.executable,"-m","kane3d","--help"],check=True,
                         text=True,capture_output=True,encoding="utf8")
    assert "paired" in ret.stdout and "RuntimeWarning" not in ret.stderr


def test_version_matches_library():
    from kane3d import __version__
    ret = subprocess.run([sys.executable, "-m", "kane3d", "--version"], check=True,
                         text=True, capture_output=True, encoding="utf8")
    assert ret.stdout.strip() == f"kane3d {__version__}"
    assert not ret.stderr
