"""Regression tests for the trap channel basis and multiscale cut equations."""
from __future__ import annotations

from decimal import Decimal, localcontext
import math
from unittest.mock import patch

import numpy as np
import pytest

from kane3d.discovery import paired
from kane3d.discovery.oracle import comparator as co
from kane3d.discovery.oracle.classical import local_multiplets, trap_channels


def random_unitary(rng, d):
    return np.linalg.qr(rng.standard_normal((d,d))+1j*rng.standard_normal((d,d)))[0]


def test_basis_invariant_dimer_and_band_exclusion():
    rng = np.random.default_rng(20261227)
    a = local_multiplets(np.array([-.1,-.1,0.,0.]))
    b = local_multiplets(np.array([.2,.2,.2]))
    ep = np.array([-.05,-.09,.003,-.003])
    eq = np.array([.1,.14,.18])
    roles = np.array([-1,-1,0,0]), np.ones(3)
    m = np.zeros((4,3),complex)
    m[0,0] = 2.  # direct valence-to-conduction term must not leak in
    m[2,0],m[3,1] = .8,.3
    for j in range(6):
        x = np.zeros((4,4),complex)
        x[:2,:2],x[2:,2:] = random_unitary(rng,2),random_unitary(rng,2)
        z = x.conj().T@m@random_unitary(rng,3)
        s,p,q = trap_channels(z,a,b,*roles,ep,eq)
        np.testing.assert_allclose(s,[.64,.09],rtol=1.e-14)
        np.testing.assert_allclose(p,[0.,0.])
        np.testing.assert_allclose(q,[.14,.14])
        sr,qr,pr = trap_channels(z.conj().T,b,a,*roles[::-1],eq,ep)
        np.testing.assert_allclose(sr,s,rtol=1.e-14)
        np.testing.assert_allclose(pr,p)
        np.testing.assert_allclose(qr,q)


def test_singleton_and_null_block():
    a = local_multiplets(np.array([.0]))
    b = local_multiplets(np.array([.2,.2+1.e-5]))
    m = np.array([[.003-.004j,0.]])
    s,x,y = trap_channels(m,a,b,np.zeros(1),np.ones(2),np.array([0.]),np.array([.18,.19]))
    assert x.tolist()==[0.] and y.tolist()==[.18]
    np.testing.assert_allclose(s,[25.e-6],atol=0,rtol=1.e-14)
    assert [z.size for z in trap_channels(m*0,a,b,np.zeros(1),np.ones(2),
                                        np.array([0.]),np.array([.1,.19]))]==[0,0,0]


def test_multiplets_limit_complete_span():
    eps = np.finfo(float).eps
    s = local_multiplets(np.array([0.,100.*eps,200.*eps,.5,.5+eps]))
    assert [(a.start,a.stop) for a in s]==[(0,2),(2,3),(3,5)]


@pytest.mark.parametrize("seed",[101,102,4507])
def test_hgte_a1_local_rotation(seed):
    cfg = paired.get_canonical_discovery_configs(lz=10,seed=seed)["A1"]
    realization = co._assemble_matched_column_realization(cfg, co.resolve_oracle_precision_policy("cpu-ci"))
    native = np.linalg.eigh
    rng = np.random.default_rng(10107)
    count = 0
    def rotated(matrix):
        nonlocal count
        e, u = native(matrix)
        for g in local_multiplets(e):
            if g.stop-g.start>1:
                count += 1
                u[:,g] = u[:,g]@random_unitary(rng,g.stop-g.start)
        assert np.linalg.norm(matrix@u-u*e)<1.e-12
        return e,u
    base = co._solve_oracle_c_classical_transport(cfg,realization)
    with patch.object(co.np.linalg,"eigh",rotated):
        result = co._solve_oracle_c_classical_transport(cfg,realization)
    assert count>0
    for key in ("conductance_G0","j_dark_A_cm2","fano_factor"):
        np.testing.assert_allclose(base[key],result[key],rtol=1.e-9,atol=0.)
    assert max(result["kirchhoff_residual"],base["kirchhoff_residual"])<1.e-10


def decimal_drops(n,src,snk,edges):
    """Independent positive elimination with back substitution."""
    with localcontext() as ctx:
        ctx.prec=80
        g = [dict() for _ in range(n)]
        def add(a,b,v):
            g[a][b] = g[b][a] = g[a].get(b,Decimal(0))+v
        for u,v,l in edges:
            add(u,v,Decimal.from_float(float(l)).exp())
        memory=[]
        for i in reversed(range(n)):
            if i in (src,snk):
                continue
            row = list(g[i].items())
            total = sum(g[i].values())
            memory.append((i,row,total))
            for j,(a,v) in enumerate(row):
                del g[a][i]
                for b,w in row[:j]:
                    add(a,b,v*w/total)
        potential = {src:Decimal(1),snk:Decimal(0)}
        for i,row,total in reversed(memory):
            potential[i] = sum(potential[a]*v for a,v in row)/total
        return np.array([float(potential[a]-potential[b]) for a,b,_ in edges]), float(g[src][snk].ln())


@pytest.mark.parametrize("contrast",[20.,709.,740.,800.,2500.])
def test_weak_parallel_branch_no_inverse_exponential(contrast):
    edges = [(0,1,0.),(1,2,-contrast),(2,3,-contrast),(0,3,0.)]
    r = co._solve_kirchhoff_mst_tree_currents(4,0,3,edges)
    expected,log_g = decimal_drops(4,0,3,edges)
    np.testing.assert_allclose(r["edge_drops"],expected,rtol=0.,atol=1.e-14)
    assert np.isfinite(r["edge_currents_scaled"]).all()
    assert abs(r["edge_drops"][1]-.5)<1.e-8


@pytest.mark.parametrize("span",[4.,75.,2200.])
def test_random_multiscale_mesh_with_float_underflow(span):
    rng = np.random.default_rng(360)
    for j in range(6):
        n = 9
        src,snk = 2,7
        edges = [(k,(k+1)%n,-rng.random()*span) for k in range(n)]
        edges.extend((int(k),int((k+3)%n),-rng.random()*span) for k in rng.integers(0,n,10))
        edges.append((src,snk,-.1*span))
        rng.shuffle(edges)
        ref,log_g = decimal_drops(n,src,snk,edges)
        sol = co._solve_kirchhoff_mst_tree_currents(n,src,snk,edges)
        cur = sol["edge_currents_scaled"]
        inp = sum(v*((i==src)-(k==src)) for v,(i,k,_) in zip(cur,edges))
        np.testing.assert_allclose(sol["edge_drops"],ref,atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(math.log(inp)+sol["log_g_ref"],log_g,atol=1.e-12,rtol=0.)
        assert max(abs(sol["edge_drops"]))<=1.+1.e-12


def test_tree_dead_end_needs_no_chord():
    edges = [(0,1,-2500.),(0,2,0.),(2,3,0.)]
    sol = co._solve_kirchhoff_mst_tree_currents(4,0,3,edges)
    np.testing.assert_allclose(sol["edge_drops"],[0.,.5,.5],atol=1.e-15,rtol=0.)
