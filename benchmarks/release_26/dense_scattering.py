"""Independent dense scattering check for intact, zero-field PbSe/PbS columns.

Build the full operator in the original eight-mode basis. Invert before
transforming the result to evaluate the reservoir traces. All probe occupation
and transmission calculations use real double precision. This is a validation
program, intended for moderate columns with full-rank leads.
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import scipy
from threadpoolctl import threadpool_limits
from kane3d.discovery.oracle import comparator as c, ValleyControls
from kane3d.discovery.paired import array_digest
from kane3d.discovery.runner.portable import (
    installed_wheel, device, DeviceUsage, sha256_file, atomic_write_json,
)
from kane3d.discovery.schemas import ColumnDisorderConfig


class DenseCheck:
    """Retain both bands and their common probes in one inverse."""

    def __init__(self, cfg, real, cp):
        if (cfg.material not in ("PbSe","PbS") or cfg.magnetic_field_T!=0. or
                cfg.p_intact!=1. or cfg.lz<2 or cfg.throat_trap_fraction or
                cfg.unpassivated_surface_fraction or real["n_orb_dot"]!=8):
            raise ValueError("Require intact nonmagnetic PbSe or PbS")
        self.cfg,self.cp=cfg,cp
        self.xp=xp=np if cp is None else cp
        nd=self.nd=cfg.nx*cfg.ny*cfg.lz
        n=self.n=cfg.nx*cfg.ny
        channels=self.channels=8*n
        dim=self.dim=8*nd
        h=np.zeros((dim,dim),dtype=np.complex128)
        for z in range(cfg.lz):
            here=slice(z*channels,(z+1)*channels)
            h[here,here]=real["h_slices"][z]
            if z>0:
                prev=slice((z-1)*channels,z*channels)
                h[prev,here]=real["v_forward"][z-1]
                h[here,prev]=real["v_backward"][z-1]
        if not np.array_equal(h.conj().T,h) or np.any(h.imag):
            raise ValueError("Unexpected column symmetry")
        self.h=xp.asarray(h)
        # Each diagonal expectation in an equal-modulus Hadamard combination
        # equals the average of the four valley energies of the site and band.
        self.levels=xp.asarray(np.diag(h).real.reshape(nd,2,4).mean(axis=2)[n:-n])
        ctrl=real["valley_controls"]
        self.gamma=real["scattering"]["gamma_ph_eV"]*ctrl.probe_scale
        self.kt=c.KB_EV_PER_K*cfg.temperature_K
        self.sigma=(self.gamma**2+(1.5*self.kt)**2+1.e-8)**.5
        self.f=ctrl.fraction(cfg.temperature_K)
        self.lead=float(real["gamma_lead_eV"])
        self.unit=xp.eye(channels,dtype=xp.complex128)
        self.rot=xp.asarray(np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],
                                     dtype=np.complex128)/2)
        self.defects=xp.zeros(6,dtype=xp.float64)

    def measure(self,e):
        """Compute T and the direct term. Terminal index 0/1 labels the left/right lead."""
        x=self.xp
        d,n,ch=self.dim,self.n,self.channels
        b=len(e)
        m=2*(self.nd-2*n)
        size=2+2*(self.nd-2*n)
        # Absorptive self energies are local in site and band. Each plus-mode
        # probe and all-mode probe floats across both bands of the same dot.
        tau=self.gamma*x.exp(-.5*x.minimum(140.,((e[:,None,None]-self.levels[None])/self.sigma)**2))
        aa=tau*(1.-self.f)
        bb=tau*self.f if self.gamma*self.f>1.e-9 else x.zeros_like(tau)
        matrix=x.broadcast_to(-self.h,(b,d,d)).copy()
        idx=x.arange(d)
        matrix[:,idx,idx]+=e[:,None]
        lead_idx=x.concatenate((idx[:ch],idx[-ch:]))
        matrix[:,lead_idx,lead_idx]+=.5j*self.lead
        sl=idx[ch:-ch].reshape(m,4)
        matrix[:,sl,sl]+=.5j*bb.reshape(b,m,1)
        matrix[:,sl[:,:,None],sl[:,None,:]]+=.125j*aa.reshape(b,m,1,1)
        inverse=x.linalg.inv(matrix)
        if inverse.dtype!=x.complex128:
            raise TypeError("Require complex128 inversion")
        # Backward error on the left-incident states; the full symmetry of G
        # separately catches erroneous indexing of the floating terminals.
        parity=x.max(x.abs(inverse-inverse.swapaxes(-1,-2)),axis=(1,2))
        norm=x.max(x.abs(inverse),axis=(1,2))
        check=matrix@inverse[:,:,:ch]
        check[:,:ch]-=self.unit
        self.defects[0]=x.maximum(self.defects[0],x.max(x.abs(check)))
        self.defects[1]=x.maximum(self.defects[1],x.max(parity/x.maximum(1.,norm)))
        del check,matrix
        # Change basis *after* taking the resolvent. Every probe linewidth
        # is diagonal in the transformed basis, simplifying Caroli traces.
        inv=inverse.reshape(b,d//4,4,d//4,4).swapaxes(2,3)
        rotated=((self.rot@inv)@self.rot.T).swapaxes(2,3).reshape(b,d,d)
        del inverse,inv
        w=x.zeros((b,d,size),dtype=x.float64)
        w[:,:ch,0]=self.lead
        w[:,-ch:,1]=self.lead
        indices=x.arange(m)//2
        w[:,sl[:,0],2+2*indices]=aa.reshape(b,m)
        w[:,sl,3+2*indices[:,None]]=bb.reshape(b,m,1)
        from_left=rotated[:,:,:ch]
        s=self.unit-1j*self.lead*from_left[:,:ch]
        other=from_left[:,ch:]
        flux=s.conj().swapaxes(-1,-2)@s-self.unit
        flux+=self.lead*(other.conj().swapaxes(-1,-2)@(w[:,ch:].sum(axis=-1)[:,:,None]*other))
        self.defects[2]=x.maximum(self.defects[2],x.max(x.linalg.norm(flux,axis=(1,2))))
        prob=w.swapaxes(-1,-2)@(x.square(x.abs(rotated))@w)
        self.defects[3]=x.maximum(self.defects[3],x.max(x.abs(prob-prob.swapaxes(1,2))))
        direct=prob[:,1,0].copy()
        if size==2:
            return x.stack((direct,direct),axis=1)
        ip=x.arange(size)
        prob[:,ip,ip]=0.
        total=prob[:,2:].sum(axis=2)
        scale=x.where(total>0,total,1.)
        a=-prob[:,2:,2:]/scale[:,:,None]
        ip=ip[2:]-2
        a[:,ip,ip]=1.
        rhs=prob[:,2:,:2]/scale[:,:,None]
        z=x.linalg.solve(a,rhs)
        defect=x.max(x.abs((a@z-rhs)*scale[:,:,None]))
        self.defects[4]=x.maximum(self.defects[4],defect)
        self.defects[5]=x.maximum(self.defects[5],x.maximum(-z.min(),z.max()-1.))
        t=direct+x.sum(prob[:,1,2:]*z[:,:,0],axis=1)
        return x.stack((t,direct),axis=1)

    def evaluate(self,energies,batch):
        xp=self.xp
        if self.cp is not None:
            import cupyx
            scope=cupyx.errstate(linalg="raise")
        else:
            scope=nullcontext()
        with scope:
            e=xp.asarray(energies,dtype=xp.float64)
            parts=[self.measure(e[i:i+batch]) for i in range(0,len(e),batch)]
            t=xp.concatenate(parts)
            defects=self.defects
            if self.cp is not None:
                t,defects=map(xp.asnumpy,(t,defects))
        keys=("inverse_absolute","relative_reciprocity","unitarity","terminal_symmetry",
              "probe_balance","occupation_violation")
        return t,dict(zip(keys,defects.tolist()))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def run(wheel,digest,packet,out,tier,batch=16,limit=None):
    if batch<1:
        raise ValueError("Positive energy batch required")
    info=installed_wheel(wheel,digest)
    info.pop("package_path")
    cp,hardware=device(tier)
    meta=read(packet/"packet.json")
    if meta["arrays_sha256"]!=sha256_file(packet/"input.npz"):
        raise ValueError("Mismatched data")
    out.mkdir(exist_ok=True,parents=True)
    contract=dict(packet_sha256=sha256_file(packet/"packet.json"),source_sha256=sha256_file(__file__),
                  wheel=info,tier=tier,hardware=hardware,batch=batch,numpy=np.__version__,scipy=scipy.__version__,
                  backend="cupy-dense-c128" if cp else "numpy-dense-c128")
    index=[]
    with np.load(packet/"input.npz",allow_pickle=False) as f:
        for case in meta["cases"][:limit]:
            key=case["id"]
            record=out/(key+".json")
            raw=out/(key+".npz")
            if record.exists():
                row=read(record)
                if row["contract"]!=contract or row["sha256"]!=sha256_file(raw):
                    raise ValueError("Incompatible dense check")
            else:
                cfg=ColumnDisorderConfig(**case["config"])
                ctrl=ValleyControls(**case["controls"])
                z=f[key+"_z"]
                if array_digest(z)!=case["disorder_sha256"]:
                    raise ValueError("Bad vector")
                r=c._assemble_matched_column_realization(cfg,c.resolve_oracle_precision_policy("cpu-ci"),
                                                       z_disorder_vector=z,valley_controls=ctrl)
                def matrix_hash(data):
                    return array_digest(np.array(data["h_slices"]),np.array(data["v_forward"]))
                representation="axial_z"
                if (packet/"operators.json").exists():
                    from dense_fixture import use_fixture
                    r,representation=use_fixture(packet,case,r)
                elif matrix_hash(r)!=case["hamiltonian_sha256"]:
                    if cfg.magnetic_field_T != 0.:
                        raise ValueError("Unexpected finite field")
                    # Historical zero-field phases can retain negative-zero
                    # imaginary parts. Require the old binary hash and exact
                    # complex equality, then use those exact historical bytes.
                    old=c._assemble_matched_column_realization(cfg,c.resolve_oracle_precision_policy("cpu-ci"),
                            z_disorder_vector=z,valley_controls=ctrl,orbital_field="legacy_v24")
                    if matrix_hash(old)!=case["hamiltonian_sha256"]:
                        raise ValueError("Hamiltonian changed across the two solvers")
                    for tag in ("h_slices","v_forward","v_backward"):
                        np.testing.assert_array_equal(old[tag],r[tag])
                    r=old
                    representation="legacy_v24_signed_zeros"
                if matrix_hash(r)!=case["hamiltonian_sha256"]:
                    raise ValueError("Hamiltonian mismatch")
                e,w,tref,dref=f[key+"_grid"].T
                st=DenseCheck(cfg,r,cp)
                if not index:
                    st.evaluate(e[:min(len(e),batch)],batch)
                    st.defects[:]=0.
                with DeviceUsage(cp) as timer:
                    values,defects=st.evaluate(e,batch)
                t,d=values.T
                error=np.abs(values-np.column_stack([tref,dref]))
                calculated=expected=None
                if case["full_integral"]:
                    dx=(e-cfg.fermi_energy_eV)/st.kt
                    p=np.exp(-np.abs(dx))
                    weight=w*p/((1.+p)**2*st.kt)
                    expected=float(np.dot(weight,tref))
                    calculated=float(np.dot(weight,t))
                agreement=(np.all(error<=1.e-11+1.e-7*np.column_stack([tref,dref]))
                        and (expected is None or abs(calculated-expected)<=1.e-22+1.e-7*expected))
                passed=bool(np.isfinite(values).all() and t.min()>=0 and agreement
                            and all(0.<=v<1.e-10 for v in defects.values()))
                np.savez_compressed(raw,energies=e,transmission=t,direct=d)
                row=dict(id=key,contract=contract,sha256=sha256_file(raw),agreement=bool(agreement),passed=passed,
                         n=len(e),dimension=st.dim,performance=timer.summary(),defects=defects,
                         representation=representation,hamiltonian_sha256=matrix_hash(r),
                         max_absolute_error=error.max(axis=0).tolist(),G_Q_G0=calculated,reference_G_Q_G0=expected)
                atomic_write_json(record,row)
                print(key,len(e),round(timer.elapsed,2),row["max_absolute_error"],max(defects.values()),passed,flush=True)
            index.append(dict(file=record.name,sha256=sha256_file(record),passed=row["passed"]))
    atomic_write_json(out/"done.json",dict(contract=contract,index=index))
    if not index or not all(v["passed"] for v in index):
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("wheel","digest","packet","out","tier"):
        p.add_argument(name,type=Path if name in ("wheel","packet","out") else str)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--limit",type=int)
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
