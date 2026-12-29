"""Exercise the two-channel screen and cache independently of a timing assertion."""
from types import SimpleNamespace

import numpy as np
import pytest

from kane3d.discovery.oracle import batched_tail as b


def test_screen_compilation_cache_and_retry(monkeypatch):
    attempts = []
    device = [0]
    def compile_kernel(source,name,options):
        attempts.append((device[0],name,options))
        assert "#ifdef K3D_NARROW" in source
        if len(attempts)==1:
            raise RuntimeError("simulated compiler failure")
        return lambda *a:None
    cp = SimpleNamespace(
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(getDeviceCount=lambda:2,getDevice=lambda:device[0]),
            get_current_stream=lambda:SimpleNamespace(synchronize=lambda:None)),
        asarray=np.asarray,empty=np.empty,float64=np.float64,RawKernel=compile_kernel)
    monkeypatch.setattr(b,"_CACHED_CUDA_KERNELS",{})
    monkeypatch.setattr(b,"_cp",cp)
    assert b._get_cuda_batched_rgf_kernel(2) is None
    narrow = b._get_cuda_batched_rgf_kernel(2)
    wide = b._get_cuda_batched_rgf_kernel(8)
    assert narrow is not None and wide is not None and narrow is not wide
    assert b._get_cuda_batched_rgf_kernel(2) is narrow
    assert b._get_cuda_batched_rgf_kernel(4) is wide
    device[0]=1
    assert b._get_cuda_batched_rgf_kernel(2) is not narrow
    assert [r[-1] for r in attempts]==[("-DK3D_NARROW=1",)]*2+[(),("-DK3D_NARROW=1",)]


def test_narrow_wide_narrow_on_nondefault_cuda_stream():
    cp = b._cp
    if cp is None:
        pytest.skip("CuPy GPU needed for alternating widths")
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        available = 0
    if not available:
        pytest.skip("CUDA device needed for alternating widths")
    cpu = b.resolve_oracle_precision_policy("cpu-ci",prefer_c64_sweep=True)
    gpu = b.resolve_oracle_precision_policy("local-rtx4060-smoke")
    rng = np.random.default_rng(3194154)
    with cp.cuda.Stream(non_blocking=True):
        for d,lz in ((2,1),(2,4),(4,5),(8,3),(2,8)):
            # 35 threads exercise a partially occupied launch block.
            n = 5
            h = .02*(rng.normal(size=(n,lz,d,d))+1j*rng.normal(size=(n,lz,d,d)))
            h = np.asarray(h+h.swapaxes(-1,-2).conj(),dtype=np.complex64)
            v = np.asarray(.017*(rng.normal(size=(n,max(lz-1,1),d,d))+
                                   1j*rng.normal(size=(n,max(lz-1,1),d,d))),dtype=np.complex64)
            if lz>1:
                v[-1,0]=0
            e = np.linspace(-.06,.08,7)
            z = rng.random((n,lz,d))*.006
            args = h,v,e,z,np.ones_like(z),np.full_like(z,.6),.05,.02
            a,ra,engine = b._reduced_scattering(*args,cpu)
            x,rx,actual = b._reduced_scattering(*args,gpu)
            assert engine.startswith("numpy-") and actual.startswith("cupy-")
            np.testing.assert_allclose(x,a,atol=2e-13,rtol=2e-11)
            assert np.all((x>=0)&(x<=d)) and max(ra,rx)<1e-10
            if lz>1:
                assert not x[-1].any()
