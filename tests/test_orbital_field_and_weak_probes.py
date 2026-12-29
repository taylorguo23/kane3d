"""Closed-path flux, matched parameter records and weakly grounded probes."""
from dataclasses import replace
import numpy as np
import pytest

from kane3d.discovery import paired as a
from kane3d.discovery.oracle import comparator as c, reciprocal as rr, batched_tail as bt
from kane3d.discovery.oracle.anchors import compare_anchor_records
from kane3d.discovery.hunter.prediction import stream_identity


def _assemble(cfg, field):
    return c._assemble_matched_column_realization(
        cfg, c.resolve_oracle_precision_policy("cpu-ci"),orbital_field=field)


@pytest.mark.parametrize("value", [1.537,-.729])
def test_peierls_curl_on_all_faces(value):
    cfg = replace(a.get_canonical_discovery_configs(3,12)["A2"],magnetic_field_T=value)
    zero = _assemble(replace(cfg,magnetic_field_T=0.),"axial_z")
    for field in ("axial_z","symmetric_z","legacy_v24"):
        real = _assemble(cfg,field)
        unit = c.E_CHARGE_C/c.HBAR_SI*value*(real["micro"]["pitch_nm"]*1.e-9)**2
        def phase(start,axis):
            x,y,z=start
            i=8*(2*x+y)
            if axis==2:
                return real["v_forward"][z][i,i]/zero["v_forward"][z][i,i]
            j=i+(16 if axis==0 else 8)
            return real["h_slices"][z][i,j]/zero["h_slices"][z][i,j]
        axes = np.eye(3,dtype=int)
        for i,j,expected,old in [(0,1,1.,-2.),(1,2,0.,-.5),(2,0,0.,-.5)]:
            for origin in (np.zeros(3,dtype=int),axes[3-i-j]):
                cycle = (phase(origin,i)*phase(origin+axes[i],j)/
                         (phase(origin+axes[j],i)*phase(origin,j)))
                factor=old if field=="legacy_v24" else expected
                assert cycle==pytest.approx(np.exp(1j*factor*unit),abs=1.e-14,rel=0.)


@pytest.mark.parametrize("preset", ["A1","A2"])
def test_physical_field_gauges_give_same_scattering(preset):
    cfg=replace(a.get_canonical_discovery_configs(4,23)[preset],magnetic_field_T=1.3)
    fields=("axial_z","symmetric_z")
    r,s=(_assemble(cfg,field) for field in fields)
    # Basis rephasing g(x,y) = exp(i e B xy a^2 / (2 hbar)).
    unit=c.E_CHARGE_C/c.HBAR_SI*cfg.magnetic_field_T*(r["micro"]["pitch_nm"]*1.e-9)**2
    g=np.repeat(np.exp(.5j*unit*np.array([x*y for x in range(cfg.nx) for y in range(cfg.ny)])),
                r["n_orb_dot"])
    for tag in ("h_slices","v_forward"):
        for h,k in zip(r[tag],s[tag]):
            np.testing.assert_allclose(g[:,None]*h*g.conj()[None],k,atol=3.e-15,rtol=0.)
    energy=np.array([-.451,-.18,.011,.23,.386,.456])
    t=[c._solve_oracle_q_cbr_transport(cfg,x,energy,terminal_table_only=True) for x in (r,s)]
    for key in ("direct","from_left","to_left","between","from_right","to_right"):
        np.testing.assert_allclose(t[0][key],t[1][key],rtol=2.e-10,atol=2.e-14)
    with pytest.raises(ValueError,match="finite field"):
        _assemble(cfg,"bad_mode")
    with pytest.raises(ValueError,match="magnetic"):
        bt._evaluate_batched_z_vectors(cfg,a.standard_disorder(cfg)[None],c.resolve_oracle_precision_policy("cpu-ci"))


def test_explicit_disorder_and_field_identity_required_on_anchors():
    cfg=replace(a.get_canonical_discovery_configs(3,17)["A2"],magnetic_field_T=.3,nx=1,ny=1)
    x=a.standard_disorder(cfg)
    r,s=[c.compare_quantum_classical(cfg,requested_grid_dtype=d,z_disorder_vector=x)
         for d in ("complex64","complex128")]
    assert stream_identity(r)==stream_identity(s)==("vector",a.array_digest(x))
    assert r.extra_observables["orbital_field"]=="axial_z"
    with pytest.raises(ValueError,match="original disorder"):
        compare_anchor_records(r.to_dict(),s.to_dict())
    params=dict(z_disorder_vector=x)
    cert=compare_anchor_records(r.to_dict(),s.to_dict(),parameters=params)
    assert cert["passed"] and cert["orbital_field"]=="axial_z"
    # Both sides omitting the field cannot certify a finite-field identity.
    no_field = [result.to_dict() for result in (r, s)]
    for row in no_field:
        del row["extra_observables"]["orbital_field"]
    with pytest.raises(ValueError, match="field"):
        compare_anchor_records(*no_field, parameters=params)
    other=s.to_dict()
    other["extra_observables"]["orbital_field"]="legacy_v24"
    with pytest.raises(ValueError,match="field"):
        compare_anchor_records(r.to_dict(),other,parameters=params)
    other=s.to_dict()
    other["extra_observables"]["disorder_vector_sha256"]="c"*64
    with pytest.raises(ValueError,match="disorder"):
        compare_anchor_records(r.to_dict(),other,parameters=params)


def test_nearly_floating_probes_preserve_absorption_probabilities():
    t=np.zeros((1,6,6))
    # One probe is fed from the left, the other drains to the right.
    # The unit link is stronger than the lead rates by 25 orders of magnitude.
    t[0,2,0]=t[0,0,2]=3.e-25
    t[0,3,4]=t[0,4,3]=1.e-25
    t[0,3,2]=t[0,2,3]=1.
    conductance,direct,balance,violation,n=rr._probe_response(t,1)
    assert n==1 and direct[0]==0. and violation==0.
    assert balance<1.e-14
    assert conductance[0]==pytest.approx(.75e-25,abs=0.,rel=2.e-15)
    t[0,2,0]=t[0,0,2]=t[0,3,4]=t[0,4,3]=0.
    with pytest.raises(np.linalg.LinAlgError,match="Floating"):
        rr._probe_response(t,1)


def test_positive_elimination_against_chain_and_dense_solve():
    rng=np.random.default_rng(12)
    for k in (1,2,7,32):
        p=rng.random((k,k))
        np.fill_diagonal(p,0.)
        left,right=rng.random((2,k))
        z=rr._positive_probe_solve(p,left,right)
        expected=np.linalg.solve(np.diag(p.sum(axis=1)+left+right)-p,left)
        np.testing.assert_allclose(z,expected,rtol=3e-14,atol=0.)
        assert np.all((0<=z)&(z<=1))
        np.testing.assert_allclose(z+rr._positive_probe_solve(p,right,left),1.,rtol=0.,atol=1.e-15)
