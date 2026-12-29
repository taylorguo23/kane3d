"""Independent examples for the optional atomistic band-edge benchmarks."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pytest
from scipy.sparse import csr_matrix


@pytest.fixture
def scripts(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "benchmarks" / "release_26"
    monkeypatch.syspath_prepend(str(directory))
    import check_off_m
    return check_off_m


@pytest.fixture
def solver(scripts):
    from scipy.linalg import lapack
    if not hasattr(lapack, "zhetrs"):
        pytest.skip("Optional cyclic-layer benchmark requires LAPACK zhetrs in SciPy")
    import bloch_response
    return bloch_response


def test_cyclic_counts_and_independent_right_hand_sides(solver):
    """A shuffled ring of unequal layers with both signs of the shift."""
    tags = np.repeat([0, 1, 2, 3, 4], [2, 3, 1, 4, 2])
    rng = np.random.default_rng(120)
    rng.shuffle(tags)
    d = len(tags)
    h = rng.normal(size=(d,d)) + 1j*rng.normal(size=(d,d))
    h *= np.isin(abs(tags[:,None]-tags), [0, 1, 4])
    h += h.conj().T
    eigenvalues = np.linalg.eigvalsh(h)
    for shift in (-.45, .72):
        f = solver.LayerFactor(csr_matrix(h), tags, shift)
        assert f.count == int(np.sum(eigenvalues < shift))
        for cols in (1, 3):
            b = rng.normal(size=(d,cols)) + 1j*rng.normal(size=(d,cols))
            x = f.solve(b)
            np.testing.assert_allclose((h-shift*np.eye(d)) @ x, b, rtol=0, atol=2.e-12)


def test_nonlocal_layer_hopping_rejected(solver):
    with pytest.raises(ValueError, match="Nonlocal"):
        solver.LayerFactor(csr_matrix(np.ones((4,4), complex)), np.arange(4), 0.5)


def test_folded_doublet_in_a_rotated_frame(solver):
    """A virtual pair at +2 eV along x contributes -|t|²/2, one at +3 eV along y contributes -|t|²/3.

    The direct quadratic term is -0.3, added to the virtual process.
    The spin splitting, the scalar curvature and the stationary radius
    are invariant under a nontrivial change of Kramers basis.
    """
    n = 6
    h = np.diag([0, 0, 2, 2, 3, 3]).astype(complex)
    f = solver.LayerFactor(csr_matrix(h), np.repeat(np.arange(3),2), 1.e-4)
    a, t, b = .061, .4, .3
    v = np.zeros((3,n,n), complex)
    v[0,:2,:2] = [[0,a],[a,0]]
    v[1,:2,:2] = [[0,-1j*a],[1j*a,0]]
    for i in range(2):
        v[i,:2,2+2*i:4+2*i] = 1j*t*np.eye(2)
        v[i,2+2*i:4+2*i,:2] = -1j*t*np.eye(2)
    second = -2*b*np.eye(3)[:,:,None,None]*np.eye(2)
    for rotation in (np.eye(2), np.array([[1,1j],[1j,1]])/np.sqrt(2.)):
        u = np.eye(n,2,dtype=complex) @ rotation
        linear, quad, log, skew = solver.tensors(h,f,u,0.,v@u,second)
        assert log[-1] < 1.e-8 and skew < 1.e-10
        stats = solver.directional(linear,quad)
        np.testing.assert_allclose(stats["slope_gram"],np.diag([a*a,a*a,0]),atol=1.e-13)
        diag = np.diag([-b-t*t/2,-b-t*t/3,-b])
        np.testing.assert_allclose(stats["centroid_B"],diag,atol=1.e-11,rtol=0)
        y = stats["directions"]["y"]
        assert y["peak_distance"] == pytest.approx(a/(2*(b+t*t/3)),abs=1.e-10)
        assert y["predicted_rise_eV"] == pytest.approx(a*a/(4*(b+t*t/3)),abs=1.e-10)
        assert "peak_distance" not in stats["directions"]["z"]


def test_check_requires_complete_identified_plan(tmp_path, scripts):
    plan = tmp_path / "plan.json"
    row = dict(label="neck30",axis="Y",scale=1.,primary=True,name="neck30_Y_10")
    plan.write_text(json.dumps(dict(cases=[row])))
    with pytest.raises(ValueError, match="digest"):
        scripts.design(plan,"0"*64)
    with pytest.raises(ValueError, match="Incomplete"):
        scripts.design(plan,scripts.digest(plan))
    plan.write_text(json.dumps(dict(cases=[row, row])))
    with pytest.raises(ValueError, match="duplicate"):
        scripts.design(plan,scripts.digest(plan))


@pytest.mark.parametrize("what", ["count","solver","pair","threshold"])
def test_check_rejects_false_success(scripts,what):
    info = dict(sha256="plan", method="cpu", sources={"x":"a"},wheel={"version":"example"})
    c = dict(expected_occupation=8,name="neck30_Y_10")
    j = dict(contract=info,passed=True,checks={"inside":True},case=c,geometry={"occupied":8},
             upper=dict(occupation=8,shift_eV=.20),lower=dict(occupation=6,shift_eV=-.20),
             energy=[-.01,.01],history=[dict(eigenvalues_eV=[-.01,.01],residual_eV=1.e-12)])
    inputs = dict(sources=info["sources"],wheel=info["wheel"])
    scripts.verify_row(c,"cpu",j,inputs,"plan")
    if what=="count":
        j["lower"]["occupation"]=5
    elif what=="solver":
        info["method"]="gpu"
    elif what=="pair":
        j["energy"][0]=-.03
    else:
        j["history"][0]["residual_eV"]=1.e-10
    with pytest.raises(ValueError):
        scripts.verify_row(c,"cpu",j,inputs,"plan")
