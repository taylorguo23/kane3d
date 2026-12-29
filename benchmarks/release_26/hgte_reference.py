"""Independent atomistic checks for the HgTe examples, at fixed geometry.

Build a conventional-cell sparse matrix, using Cartesian missing-neighbour
directions for passivation. Compare against the block-packed stencil at
Gamma and away from Gamma. Assemble all eigenvalues only in the small
benchmark. "Near zero" on the larger cells denotes a local spectral window.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import json
import time

import numpy as np
import scipy
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits

from hgte_edges import REFERENCES, structure
from kane3d.discovery.runner.portable import atomic_write_json, installed_wheel, sha256_file
from kane3d.gpu_tb.block_sparse_stencil import BlockSparseZincblendeStencil
from kane3d.gpu_tb.chebfd_gpu import stoichiometric_electron_count
from kane3d.gpu_tb.qd_geometries import atom_positions_A, build_qdsl_mask, build_single_qd_mask
from kane3d.hamiltonians.atomistic_sk import (
    AtomisticSKModel, FCC_SUBLATTICE_HALF_INT, build_zincblende_supercell,
)
from kane3d.hamiltonians.materials_library import get_material_card


def generate(label, k=(0., 0., 0.)):
    if label in REFERENCES:
        q, stencil = structure(label)
        stencil.set_k_frac(k)
        return q, stencil
    card = get_material_card("HgTe")
    a = float(card.a0_A[card.cations[0]])
    if label == "small":
        q = build_single_qd_mask(n=5, shape="sphere", core_diameter_nm=2.2,
                                 lattice="zincblende", a_ref_A=a)
    elif label.startswith("neck"):
        nm = float(label[4:]) / 10.
        q = build_qdsl_mask(n=12, geometry="sc_necked", core_diameter_nm=5.4,
                            neck_diameter_nm=nm, vacuum_pores=True, lattice="zincblende", a_ref_A=a)
    else:
        raise ValueError(label)
    stencil = BlockSparseZincblendeStencil.from_qd_mask(
        q, params=card, k_frac=k, passivation_anion_shift_eV=-15., passivation_cation_shift_eV=15.)
    return q, stencil


def assemble(q, stencil, k):
    """Explicit active-atom matrix from the independent SK constructor."""
    param = stencil.params
    assert param.anion == "Te" and param.cations[0] == "Hg" and stencil.local_dim == 10
    cell = build_zincblende_supercell("bulk", n=q.repeat, a_ref_A=q.a_ref_A, anion="Te",
                                      core_cation="Hg", barrier_cation=param.cations[-1],
                                      bulk_cation="Hg")
    cells = np.asarray(cell.cell_index, int)
    basis = np.asarray(cell.basis_index, int)
    ab = basis // 4
    fcc = 2*cells + FCC_SUBLATTICE_HALF_INT[basis % 4]
    ix = (fcc[:, 0] % q.grid_shape[0], fcc[:, 1] % q.grid_shape[1],
          (fcc.sum(axis=1)//2) % q.grid_shape[2], ab)
    pos_a = atom_positions_A(q.repeat, q.a_ref_A, q.lattice)[ix]
    cell.frac = pos_a / (np.array(q.repeat)*q.a_ref_A)
    active = q.region_mask("active")[ix]
    shell = q.region_mask("shell_or_surface")[ix] & bool(q.has_shell)
    cell.species = ("Te", *param.cations)
    cell.species_codes = np.where(ab == 0, 0, 1 + shell.astype(int)).astype(np.int32)
    model = AtomisticSKModel(cell, param, spin=True, atomic_soc=True, periodic=(True,)*3,
                             active_atoms=active, passivation=None)
    bare = model.hamiltonian(tuple(k), sparse=True)
    pos = pos_a[active]
    sublat = ab[active]
    size = np.asarray(q.repeat, dtype=int)*4
    coords = np.rint(pos*4./q.a_ref_A).astype(int) % size
    site = {tuple(c): i for i, c in enumerate(coords)}
    if len(site) != q.n_active_atoms or len(site) != stencil.n_active_atoms:
        raise ValueError("Incorrect active site projection")
    tetra = np.array([v for v in product([-1, 1], repeat=3) if np.prod(v) == 1])
    orbital = [param.orbitals.index(s) for s in ("s", "px", "py", "pz")]
    blocks = np.zeros((len(site), 10, 10))
    crossings = np.zeros(3, dtype=np.int64)
    bonds, missing, edges = 0, 0, []
    for i, (pt, atom) in enumerate(zip(coords, sublat)):
        for direction in tetra * (1-2*atom):
            other = pt + direction
            j = site.get(tuple(other % size))
            if j is not None:
                if sublat[j] == atom:
                    raise ValueError("Same-sublattice tetrahedral bond")
                if atom == 0:
                    crossings += ((other < 0) | (other >= size))
                    bonds += 1
                    edges.append((i,j))
                continue
            h = np.zeros(5)
            h[orbital] = np.r_[1., direction]*.5
            blocks[i] += (-15. if atom == 0 else 15.) * np.kron(np.outer(h, h), np.eye(2))
            missing += 1
    if bonds*2 + missing != 4*len(site):
        raise ValueError("Broken bond accounting")
    indices = np.arange(len(site))
    correction = sparse.bsr_matrix((blocks, indices, np.arange(len(site)+1)), shape=bare.shape)
    h = (bare+correction).tocsr()
    h.eliminate_zeros()
    perm = np.asarray(edges, np.int32).reshape(-1, 2)
    conn = sparse.coo_matrix((np.ones(len(perm)), perm.T), shape=(len(site),)*2)
    components = sparse.csgraph.connected_components(conn, directed=False, return_labels=False)
    arrays = dict(xyz_nm=pos/10., atom_code=cell.species_codes[active], edges=perm,
                  surface=q.region_mask("surface")[ix][active])
    stats = dict(bonds=bonds, missing=missing, wrap_bonds=crossings.tolist(),
                 components=int(components), species=list(cell.species), repeat=list(q.repeat),
                 box_nm=(np.array(q.repeat)*q.a_ref_A/10.).tolist(), lattice_A=q.a_ref_A,
                 occupied=stoichiometric_electron_count(stencil), active_atoms=len(site),
                 active_dimension=h.shape[0], reserved_atoms=stencil.n_atoms,
                 reserved_dimension=stencil.dimension, active_dofs=stencil.n_active_dofs,
                 counts=q.counts, nnz=h.nnz, k_frac=list(k),
                 csr_bytes=h.data.nbytes+h.indptr.nbytes+h.indices.nbytes)
    assert stats["occupied"] == 8*int(np.sum(sublat == 0))
    return model, h, arrays, stats


def compare(model, h, stencil):
    delta = h-h.getH()
    herm = float(abs(delta).max())
    rng = np.random.default_rng(45263)
    errors = []
    for _ in range(3):
        x = rng.normal(size=model.dimension) + 1j*rng.normal(size=model.dimension)
        packed = stencil.from_csr_vector(model, x)
        image = stencil.to_csr_vector(model, stencil.matvec_cpu(packed))
        exact = h @ x
        errors.append(float(np.linalg.norm(exact-image)/np.linalg.norm(exact)))
    if max(herm, *errors)>1.e-12:
        raise ArithmeticError((herm, errors))
    return dict(hermiticity=herm, action=errors)


def spectrum(h, mode, shift=0., states=24):
    if mode=="dense":
        eig, vec = linalg.eigh(h.toarray(), driver="evd", overwrite_a=True)
    elif mode=="shift":
        rng = np.random.default_rng(93659)
        v = rng.normal(size=h.shape[0])+1j*rng.normal(size=h.shape[0])
        eig, vec = eigsh(h, k=states, sigma=shift, which="LM", tol=1.e-12, v0=v,
                         ncv=max(states*3+1, 55))
        idx = np.argsort(eig)
        eig, vec = eig[idx], vec[:,idx]
    else:
        raise ValueError(mode)
    # Reorthogonalize the small subspace before reporting Kramers pairs.
    if mode=="shift":
        basis, _ = np.linalg.qr(vec)
        projected = basis.conj().T @ (h @ basis)
        eig, rotation = np.linalg.eigh(projected)
        vec = basis @ rotation
    residuals = np.linalg.norm(h@vec - vec*eig[None,:],axis=0)
    if float(residuals.max())>1.e-8:
        raise ArithmeticError(("Ritz residual",residuals))
    return eig, vec, residuals


def evaluate(wheel, digest, out, labels, mode="matvec", kx=0., states=24, shift=0.):
    info = installed_wheel(wheel, digest)
    info.pop("package_path")
    out.mkdir(parents=True, exist_ok=True)
    contract = dict(wheel=info, source=sha256_file(__file__), geometry=sha256_file(Path(__file__).with_name("hgte_edges.py")),
                    numpy=np.__version__, scipy=scipy.__version__, mode=mode, states=states, shift=shift)
    for label in labels:
        key = f"{label}-kx{kx:g}"
        t0 = time.perf_counter()
        k = [kx, 0., 0.]
        q, st = generate(label, k)
        model, h, arrays, stats = assemble(q, st, k)
        assembly = time.perf_counter()-t0
        checks = compare(model, h, st)
        row = dict(contract=contract, label=label, geometry=stats, checks=checks, seconds_build=assembly)
        print(key, stats["active_atoms"], stats["active_dimension"], stats["wrap_bonds"],
              stats["components"], stats["bonds"], checks,flush=True)
        if mode!="matvec":
            if mode=="dense" and h.shape[0]>5000:
                raise ValueError("Dense benchmark is restricted to small active systems")
            t0 = time.perf_counter()
            eig, vec, res = spectrum(h, mode, shift, states)
            row["seconds_eigensolve"] = time.perf_counter()-t0
            if mode=="dense":
                n = stats["occupied"]
            else:
                n = int(np.searchsorted(eig, shift))
            if n < 2 or n+2>len(eig):
                raise ValueError("Insufficient two-sided window")
            edge = eig[n-1:n+1]
            # A local count around the chosen shift is not an independent
            # proof of the number of states below the gap.
            row.update(v_eV=float(edge[0]), c_eV=float(edge[1]), gap_eV=float(np.diff(edge)[0]),
                       index=n, states=len(eig), max_residual_eV=float(res.max()),
                       edge_kramers_eV=max(float(eig[n-1]-eig[n-2]), float(eig[n+1]-eig[n])))
            arrays.update(eigenvalues_eV=eig, residuals_eV=res)
            for side, energy in zip(("v", "c"), edge):
                keep = abs(eig-energy) < 1.e-7
                row[side+"_multiplicity"] = int(keep.sum())
                vectors = vec[:, keep].reshape(len(arrays["atom_code"]), 10, -1)
                density = np.mean(np.sum(abs(vectors)**2,axis=1),axis=1)
                arrays[side+"_density"] = density
                np.testing.assert_allclose(density.sum(),1.,rtol=1.e-10,atol=0.)
            if kx in (0.,.5) and row["edge_kramers_eV"]>1.e-7:
                raise ArithmeticError(("Missing Kramers partner", edge, row["edge_kramers_eV"]))
            if label in REFERENCES and kx==0.:
                row["vs_reference_eV"] = float(np.max(abs(edge-REFERENCES[label])))
                if row["vs_reference_eV"]>1.e-5:
                    raise ArithmeticError(("Unexpected local gap",edge,REFERENCES[label]))
            print(key,edge,row["gap_eV"],row["max_residual_eV"],row["seconds_eigensolve"],flush=True)
        dst = out/(key+".npz")
        if dst.exists():
            raise FileExistsError(dst)
        np.savez_compressed(dst,**arrays)
        row["arrays_sha256"] = sha256_file(dst)
        atomic_write_json(out/(key+".json"),json.loads(json.dumps(row,default=lambda x:x.tolist(),allow_nan=False)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel", type=Path)
    p.add_argument("digest")
    p.add_argument("out", type=Path)
    p.add_argument("labels", nargs="+")
    p.add_argument("--mode", choices=("dense","shift","matvec"), default="matvec")
    p.add_argument("--kx", type=float, default=0.)
    p.add_argument("--states", type=int, default=24)
    p.add_argument("--shift", type=float, default=0.)
    with threadpool_limits(limits=1):
        evaluate(**vars(p.parse_args()))
