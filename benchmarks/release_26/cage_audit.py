"""Independent reductions for the 14 nm cage figure and the CLI example.

Check a direct plane-wave sum at selected voxels, the Fourier strain trace
from the cubic Christoffel equation, and the two distinct high-k metrics.
Test stationarity of the edge *subspace* under basis enlargement. State
indices refer to the two levels bracketing 70 meV, without a filling claim.
"""
from __future__ import annotations
import argparse
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from kane3d import get_material_pair
from kane3d.discovery.runner.portable import installed_wheel, sha256_file, atomic_write_json
from kane3d.io.bundle import audit_run_bundle

SIDES = ("valence","conduction")


def check(condition,message):
    if not condition:
        raise ValueError(message)


def elastic_trace(x):
    # Independent 3x3 linear solves. A centered spectral gradient assigns
    # zero to the unpaired Nyquist bin on an even grid.
    a,b = get_material_pair("hgte_cdte_novik_2005")
    avg = float(x.mean())
    def blend(attr):
        return (1-avg)*getattr(a,attr)+avg*getattr(b,attr)
    c11,c12,c44 = [blend(f"C{s}_GPa") for s in ("11","12","44")]
    misfit = (b.a0_A-a.a0_A)/blend("a0_A")
    coeff = np.fft.fftn((x-avg)*misfit)
    q = np.fft.fftfreq(len(x))
    if len(x)%2==0:
        q[len(x)//2] = 0.
    v = np.stack(np.meshgrid(q,q,q,indexing="ij"),axis=-1).reshape(-1,3)
    multiplier = np.full(len(v),-3.)
    for start in range(0,len(v),4096):
        u = v[start:start+4096,:]
        keep = (u!=0).any(axis=1)
        d = u[keep]
        size = np.square(d).sum(axis=1)
        tensor = (c12+c44)*d[:,:,None]*d[:,None,:]
        tensor[:,range(3),range(3)] = c44*size[:,None]+(c11-c44)*d*d
        displacement = np.linalg.solve(tensor,d[:,:,None]).squeeze(-1)
        multiplier[np.flatnonzero(keep)+start] += (c11+2*c12)*np.sum(d*displacement,axis=1)
    out = multiplier.reshape(x.shape)*coeff
    out[0,0,0] = 0.
    return np.fft.ifftn(out).real


def direct_density(m,c,rho):
    n = len(rho)
    points = np.array(list(product([0,n//4,n//2-1,n//2,(3*n)//4,n-1],repeat=3)))
    phase = np.exp(2j*np.pi*((points+.5)/n-.5)@m.T)
    density = np.sum(np.abs(phase@c.reshape(len(m),-1))**2,axis=1)/(c.shape[-1]*n**3)
    return float(np.max(abs(density-rho[tuple(points.T)]))*n**3)


def subspaces(a,b):
    m0,u0 = a
    m1,u1 = b
    index = {tuple(r):i for i,r in enumerate(m1)}
    overlap = [index[tuple(r)] for r in m0]
    a0 = u0.reshape(-1,u0.shape[-1])
    b0 = u1[overlap].reshape(-1,u1.shape[-1])
    sv = np.linalg.svd(a0.conj().T@b0,compute_uv=False)
    return dict(min_singular_value=float(min(sv)),loss=float(max(0.,1-min(sv)**2)),
                leakage=float(max(0.,1-np.linalg.norm(b0)**2/b0.shape[-1])))


def inspect_arrays(row, path, calc_trace):
    n,m = row["grid"],row["cutoff"]
    with np.load(path,allow_pickle=False) as z:
        coeff = z["eigenvectors"]
        miller = z["miller"]
        f = z["composition"]
        tr = z["strain_trace"]
        e = z["energies_eV"]
        check(e.shape==(16,) and len(miller)*8==len(coeff) and np.isfinite(e).all(),"Bad dimensions")
        check(set(map(tuple,miller))=={v for v in product(range(-m,m+1),repeat=3)
              if sum(i*i for i in v)<=m*m} and len(set(map(tuple,miller)))==len(miller),"Cutoff mismatch")
        np.testing.assert_allclose(coeff.conj().T@coeff,np.eye(len(e)),atol=2e-10,rtol=0.)
        check(f.shape==tr.shape==(n,n,n) and abs(f.mean()-.25)<1e-12,"Composition mismatch")
        check((abs(tr.mean())<1.e-12 and (row["strain"] or not tr.any())),"Incorrect strain")
        error = None
        if row["strain"] and calc_trace:
            error = float(np.max(abs(elastic_trace(f)-tr)))
            check(error<5e-12,"Christoffel solve mismatch")
        np.testing.assert_allclose(e,row["energies_eV"],rtol=0.,atol=1.e-13)
        state = coeff.reshape(len(miller),8,len(e))
        w = (np.abs(state)**2).sum(axis=1)
        fixed = w[(abs(miller)>=3).any(axis=1)].sum(axis=0)
        outer = w[(miller**2).sum(axis=1)>(m-.5)**2].sum(axis=0)
        for arr,k in [(fixed,"fd_weight"),(outer,"outer_weight")]:
            np.testing.assert_allclose(arr,z[k],atol=1.e-12,rtol=0.)
        peak = float(max(max(fixed),max(outer)))
        check(abs(peak-row["high_k_weight"])<1e-12 and bool(peak<.02)==row["checks"]["high_k"],
              "High-k gate mismatch")
        check(all(test for k,test in row["checks"].items() if k!="high_k"),"Other numerical failure")
        edges = [e[e<.07].max(),e[e>.07].min()]
        check(abs(edges[1]-edges[0]-row["gap_eV"])<1.e-12,"Gap mismatch")
        subs,errors = {},{}
        for side,energy in zip(SIDES,edges):
            ids = np.flatnonzero(abs(e-energy)<1.e-8)
            check(ids.tolist()==row[side]["indices"] and len(ids)==2,"Check degeneracy")
            rho = z[side+"_density"]
            check(abs(rho.sum()-1)<2e-12 and rho.min()>=0,"Normalization mismatch")
            mats = state[:,:,ids]
            errors[side] = direct_density(miller,mats,rho)
            check(errors[side]<1e-9,"Density reconstruction mismatch")
            subs[side] = (miller,mats)
        return subs,dict(error_trace=error,error_density_cell_mean_units=errors,
                         peak_state=int(np.argmax(fixed)),peak_fixed=float(max(fixed)),
                         peak_outer=float(max(outer)))


def run(wheel,digest,spec,bundle,out,records):
    w = installed_wheel(wheel,digest)
    w.pop("package_path")
    station = audit_run_bundle(bundle)
    check(station["passed"],"CLI bundle audit failed")
    cli = json.loads((bundle/"manifest.json").read_text(encoding="utf8"))
    check(cli["software"]["kane3d"]==w["version"] and cli["result"]["n_k"]==13,
          "Incorrect example version or number of k points")
    with np.load(bundle/"arrays.npz",allow_pickle=False) as z:
        q = z["k_frac"]
        check(q.shape==(13,3) and np.allclose(q[[0,3,6,9,12]],
              [[0.,0.,0.],[.5,0,0],[.5,.5,0],[.5,.5,.5],[0.,0.,0.]]),"Unexpected path")
        energies = z["energies_eV"]
        check(np.max(z["residuals"])<1.e-5 and np.all(np.isfinite(energies)) and
              max(np.max(z[k]) for k in ("outer_shell_weight","fd8_cutoff_weight"))<.02,
              "CLI gates failed")
        np.testing.assert_allclose(energies[0],energies[-1],rtol=0.,atol=1e-8)
        np.testing.assert_allclose(z["gamma6"]+z["gamma8"]+z["gamma7"],1.,atol=1.e-6,rtol=0.)
    source = sha256_file(Path(__file__).with_name("cage_validation.py"))
    reference,scatter,seen,links = {},[],set(),[]
    for token in records:
        folder = Path(token)
        for path in sorted(folder.glob("M*_*.json")):
            row = json.loads(path.read_text())
            con = row["contract"]
            check(con["spec_sha256"]==sha256_file(spec) and con["source_sha256"]==source,
                  "Spec or script mismatch")
            archive = path.with_suffix(".npz")
            check(archive.name==row["archive"] and sha256_file(archive)==row["archive_sha256"],
                  "Incorrect coefficient archive")
            ident = (row["grid"],row["strain"])
            sub,checkup = inspect_arrays(row,archive,ident not in seen)
            seen.add(ident)
            for side in SIDES:
                checkup[side+"_gamma6"] = row[side]["character"]["gamma6"]
                checkup[side+"_fixed"] = row[side]["high_k_fd8"]
            reduced = {k:row[k] for k in ("grid","cutoff","strain","n_pw","dimension","valence_eV",
                       "conduction_eV","gap_eV","high_k_weight","checks","max_hermiticity_eV",
                       "max_residual_eV","fft_minus_dense_eV","max_kramers_eV","trace_range","calculation")}
            entry = dict(**reduced,**checkup,host=folder.name,file=path.name,source=sha256_file(path),
                         wheel=con["wheel"]["sha256"],arrays=row["archive_sha256"])
            name = path.stem
            if name in reference:
                orig = reference[name]
                dev = float(np.max(abs(np.asarray(orig["e"])-row["energies_eV"])))
                links.append(dict(name=name,target=folder.name,energies=dev,
                             **{side:subspaces(orig[side],sub[side]) for side in SIDES}))
                check(dev<1e-8 and max(links[-1][s]["loss"] for s in SIDES)<1e-8,
                      "Cross-device disagreement")
            else:
                reference[name] = dict(e=row["energies_eV"],**sub)
            scatter.append(entry)
    reference_e = reference["M4_N48_strain"]["e"]
    cli_error = float(max(abs(energies[0]-reference_e)))
    check(cli_error<1e-5,"CLI spectrum mismatch")
    changes = []
    for m in range(3,7):
        for state in ("strain","free"):
            x = reference[f"M{m}_N48_{state}"]
            y = reference[f"M{m+1}_N48_{state}"]
            changes.append(dict(first=m,second=m+1,strain=state=="strain",
                           **{s:subspaces(x[s],y[s]) for s in SIDES}))
    check(not out.exists(),"Output exists")
    payload = dict(implementation=sha256_file(Path(__file__)),example=sha256_file(spec),wheel=w,
                   bundle=sha256_file(bundle/"manifest.json"),producer=source,
                   sample_error_eV=cli_error,results=scatter,hardware=links,enlargement=changes)
    atomic_write_json(out,payload)
    print(sha256_file(out),len(scatter),len(links),"CLI",cli_error,"strain",
          max(r["error_trace"] or 0. for r in scatter),"density",
          max(max(r["error_density_cell_mean_units"].values()) for r in scatter),
          "repeat",max(r["energies"] for r in links))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("wheel","digest","spec","bundle","out"):
        p.add_argument(k,type=str if k=="digest" else Path)
    p.add_argument("records",nargs="+")
    with threadpool_limits(limits=1):
        run(**vars(p.parse_args()))
