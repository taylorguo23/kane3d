"""Algebraic transport checks with reproducible passive Hamiltonian ensembles."""
import numpy as np
import pytest
from scipy.special import expit
from kane3d.discovery.oracle import (terminal_blocks, common_filter, compute_contact_bounds,
    energy_response_derivative)
from kane3d.discovery.oracle.voltage import solve_voltage_probes
from kane3d.discovery.oracle.contact_bound import response


def network(seed, field):
    rng = np.random.default_rng(seed)
    n = 3 + seed % 4
    a = rng.normal(size=(n,n))
    if field:
        a = a + 1j*rng.normal(size=a.shape)
    h = (a + a.conj().T) * .01
    widths = rng.uniform(.004, .03, n)
    e = np.linspace(-.09,.09,17)
    w = rng.uniform(.002,.011,len(e))
    i = np.eye(n)
    gamma = np.diag(widths)
    root = np.diag(np.sqrt(widths))
    g = np.linalg.inv(e[:,None,None]*i - h + .5j*gamma)
    s = i - 1j*root @ g @ root
    np.testing.assert_allclose(h,h.conj().T,atol=0,rtol=0)
    np.testing.assert_allclose(s.conj().transpose(0,2,1) @ s,
                               np.broadcast_to(i,s.shape),atol=2e-13,rtol=0)
    if not field:
        np.testing.assert_allclose(s,s.transpose(0,2,1),atol=2e-13,rtol=0)
    return e, w, abs(s)**2


@pytest.mark.parametrize("field",[False,True])
@pytest.mark.parametrize("seed",range(8))
def test_passive_network(seed,field):
    e,w,t = network(seed, field)
    kt = .01 + seed*.002
    b = terminal_blocks(t)
    v,d = compute_contact_bounds(e,w,0.,kt,b)
    assert v["valid"] and v["closure"] < 1e-10
    # Direct Kron reduction, constructed independently of the block convention.
    beta = w*expit(e/kt)*expit(-e/kt)/kt
    lap = np.eye(t.shape[1])*t.sum(axis=2)[:,:,None] - t
    reduced = np.einsum("e,eij->ij",beta,lap)
    z = np.r_[1.,0.,d["potential"]]
    current = reduced @ z
    np.testing.assert_allclose(current,np.r_[v["G"],-v["G"],np.zeros(len(z)-2)],atol=1e-13)
    assert abs(current.sum()) < 1e-13
    if not field:
        np.testing.assert_allclose(reduced,reduced.T,atol=1e-13)
        assert v["local"] < 1e-20
    assert 0 <= v["thermal"] <= v["optimal"] + 1e-13
    assert v["optimal"] <= v["G"]-v["elastic"]+v["local"]+1e-13
    m = np.sin(e*100)
    f = common_filter(e,w,0.,kt,b,m)
    f2 = common_filter(e,w,0.,kt,b,3-7*m)
    assert abs(f["fraction"]-f2["fraction"]) < 1e-13
    assert 0 <= f["fraction"] <= f["optimal_fraction"]+1e-13
    for k in ("input","output","reverse_input","reverse_output"):
        assert abs(sum(d[k])-v["G"]) < 1e-13
    np.testing.assert_allclose(reduced[2:,2:]@d["potential"],-reduced[2:,0],atol=1e-13)
    left,right = .012,-.012
    p = solve_voltage_probes(energies=e,weights=w,mu_left=left,mu_right=right,kt=kt,
                            initial=np.zeros(len(z)-2),**b)
    assert p.converged and p.residual_eV < 1e-10
    occ = expit((np.r_[left,right,p.potentials_eV]-e[:,None])/kt)
    currents = np.einsum("e,eij,ej->i",w,lap,occ)
    assert abs(currents.sum()) < 1e-12 and max(abs(currents[2:])) < 1e-10
    assert abs(currents[0]-p.current_eV) < 1e-10
    r,details = energy_response_derivative(e,w,b,p.potentials_eV,left,right,kt)
    assert r["valid"] and abs(details["outgoing"].sum()-details["incoming"].sum()) < 1e-12
    assert min(details["z"]) >= 0 and max(details["z"]) <= 1+1e-12
    assert r["check"]["complement"] < 1e-12


def test_common_filter_need_not_beat_heating():
    p = np.array([[.2],[.5],[.8]])
    b = dict(from_left=p,to_left=p,from_right=1-p,to_right=1-p,direct=np.zeros(3),
             between=np.zeros((3,1,1)))
    heat,_ = response(np.ones(3),np.array([-1.,0.,1.]),b)
    step,_ = response(np.ones(3),np.array([0.,0.,1.]),b)
    assert heat["thermal"]/heat["G"] == pytest.approx(.24)
    assert step["thermal"]/step["G"] == pytest.approx(.18)


def test_invalid_inputs():
    e,w,t = network(1,True)
    b = terminal_blocks(t)
    for weights,mask in [(w[:-1],e),(w,np.ones(len(e))),(-w,e)]:
        with pytest.raises(ValueError):
            common_filter(e,weights,0.,.01,b,mask)
    t[:,0,2],t[:,2,0] = t[:,2,0].copy(),t[:,0,2].copy()
    with pytest.raises(ValueError,match="flux"):
        terminal_blocks(t)
    with pytest.raises((ValueError,np.linalg.LinAlgError)):
        compute_contact_bounds(e,w,0.,.01,terminal_blocks(np.zeros_like(t)))


def test_weak_terminal_flux_cannot_hide_behind_reflection():
    t = np.broadcast_to(np.eye(3), (3, 3, 3)).copy()
    t[:, 0, 1] = 1.e-11
    t[:, 1, 0] = 6.e-11
    with pytest.raises(ValueError, match="flux"):
        terminal_blocks(t)


def _directed_calls(e, w, kt, b):
    p = np.zeros(b["from_left"].shape[1])
    return (lambda: compute_contact_bounds(e, w, 0., kt, b),
            lambda: common_filter(e, w, 0., kt, b, np.arange(len(e))),
            lambda: energy_response_derivative(e, w, b, p, .01, -.01, kt),
            lambda: solve_voltage_probes(energies=e, weights=w, mu_left=.01, mu_right=-.01,
                                         kt=kt, initial=p, **b))


@pytest.mark.parametrize("fault", ["reverse", "duplicate", "negative", "both", "zero_kt",
                                   "negative_kt", "nan", "inf", "nonfinite_block", "weak_flux"])
def test_directed_input_guards(fault):
    e, w, t = network(3, True)
    kt = .01
    b = terminal_blocks(t * 1.e-11)
    if fault == "reverse":
        e = e[::-1]
    if fault == "duplicate":
        e[1] = e[0]
    if fault in ("negative", "both"):
        w = -w
    if fault in ("both", "negative_kt"):
        kt = -kt
    if fault == "zero_kt":
        kt = 0.
    if fault == "nan":
        e[2] = np.nan
    if fault == "inf":
        w[3] = np.inf
    if fault == "nonfinite_block":
        b["direct"][0] = np.nan
    if fault == "weak_flux":
        b["to_right"] *= 6
    for call in _directed_calls(e, w, kt, b):
        with pytest.raises(ValueError):
            call()


def test_weak_current_requires_relative_balance_even_with_strong_probe():
    # An almost isolated drain: the initial potential gives a tiny probe
    # residual but misses the entire drain current at the source.
    e = np.array([-.01, .01])
    strong = np.ones((2, 1))
    weak = strong * 1.e-11
    sol = solve_voltage_probes(energies=e, weights=np.ones(2)*.04, mu_left=.04, mu_right=-.04,
                               kt=.01, initial=np.array([.04]), from_left=strong, to_left=strong,
                               from_right=weak, to_right=weak, direct=np.zeros(2), between=np.zeros((2, 1, 1)))
    assert sol.iterations > 0
    assert not sol.converged or sol.terminal_mismatch_eV <= 1.e-8*abs(sol.current_eV) + 1.e-18
