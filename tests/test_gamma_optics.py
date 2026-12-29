"""Small six-state fixtures test selection rules without a production diagonalization."""
import json
import numpy as np
import pytest

from kane3d.cli.main import main
from kane3d.observables.gamma import NECKS_NM, gamma_response, _fixture, _from_projection


@pytest.mark.parametrize("neck",NECKS_NM)
def test_dark_longitudinal_and_isotropic_axis(neck):
    p = gamma_response(neck,[1,1,1])
    assert p["passed"] and p["initial_rank"]==1
    assert p["gap_slope_eV"]<0. and p["transition_trace_eV2"]>1.e-12
    a = np.ones(3)/np.sqrt(3.)
    np.testing.assert_allclose(p["normalized_tensor"],.5*(np.eye(3)-np.outer(a,a)),rtol=0.,atol=1.e-6)
    x = gamma_response(neck,[1,0,0])
    assert x["passed"] and x["initial_rank"]==2
    np.testing.assert_allclose(x["normalized_tensor"],np.eye(3)/3.,rtol=0.,atol=1.e-6)
    assert p["gap_slope_eV"]/x["gap_slope_eV"]==pytest.approx(np.sqrt(2.),abs=1.e-6)


def test_gauge_invariance_and_positive_tensor():
    d = _fixture()["masks"]["neck25"]["derivative"]
    h = np.asarray(d["real"])+1j*np.asarray(d["imag"])
    rng = np.random.default_rng(2039)
    u = np.zeros((6,6),complex)
    for a,b in ((0,4),(4,6)):
        u[a:b,a:b] = np.linalg.qr(rng.normal(size=(b-a,b-a))+1j*rng.normal(size=(b-a,b-a)))[0]
    for n in ([1,0,0],[1,-2,4],[1.,1.,1.],[1.e300,-2.e300,4.e300]):
        g = _from_projection(h,n)
        z = _from_projection(u.conj().T@h@u,n)
        assert g["passed"] and z["passed"]
        t = np.asarray(z["normalized_tensor"])
        assert np.min(np.linalg.eigvalsh(t))>=-1.e-12
        np.testing.assert_allclose(t,g["normalized_tensor"],rtol=0.,atol=1.e-12)
        assert np.trace(t)==pytest.approx(1.)


@pytest.mark.parametrize("x",[[0.,0.,0.],[np.inf,1.,2.],[np.nan,0.,0.],[1.,0.],[1.,1.e-13,0.]])
def test_invalid_ray(x):
    with pytest.raises(ValueError):
        gamma_response(direction=x)


def test_only_real_masks():
    with pytest.raises(ValueError,match="neck"):
        gamma_response(2.7)


def test_cli_gamma(tmp_path,capsys):
    out = tmp_path/"optical test"
    assert main(["gamma","--neck-nm","3.0","--direction","2","-3","5","--out",str(out)])==0
    x = json.loads(capsys.readouterr().out)
    assert json.loads((out/"ray.json").read_text(encoding="utf8"))==x and x["passed"]
    assert len((out/"meridian.csv").read_text(encoding="utf8").splitlines())==183
    assert (out/"meridian.pdf").read_bytes().startswith(b"%PDF-")
    assert (out/"meridian.png").read_bytes().startswith(b"\x89PNG")
    assert main(["gamma","--out",str(out)])==2
    assert main(["gamma","--direction","0","0","0"])==2
