"""Optional CUDA iteration for the four-orbital sectors in the PbSe example.

Sixteen adjacent lanes hold one complex 4x4 matrix. Each warp evaluates
two energies. Both Schur sweeps follow _green. The host recomputes the
final step, including residual and fluxes, in NumPy with pivoted solves.
"""

from __future__ import annotations

import numpy as np

from kane3d.discovery.phonon import _pv_kernel


_CODE = r"""
struct Z {
    double x, y;
    __device__ Z(double a=0., double b=0.) : x(a), y(b) {}
};
__device__ Z operator+(Z a, Z b){return Z(a.x+b.x,a.y+b.y);}
__device__ Z operator-(Z a, Z b){return Z(a.x-b.x,a.y-b.y);}
__device__ Z operator*(Z a, Z b){return Z(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
__device__ Z lane(Z a, int i){
    return Z(__shfl_sync(0xffffffff,a.x,i,16),__shfl_sync(0xffffffff,a.y,i,16));
}
__device__ Z adj(Z z, int i){
    Z a=lane(z,4*(i%4)+i/4);
    return Z(a.x,-a.y);
}
__device__ Z mul(Z a,Z b,int i){
    Z c;
    #pragma unroll
    for(int k=0;k<4;k++)
        c=c+lane(a,i/4*4+k)*lane(b,k*4+i%4);
    return c;
}
__device__ Z inv(Z a,int i){
    int row=i/4, col=i%4;
    Z z(row==col);
    #pragma unroll
    for(int k=0;k<4;k++){
        Z d=lane(a,5*k);
        double t=1./(d.x*d.x+d.y*d.y);
        Z u(d.x*t,-d.y*t);
        Z q=lane(a,row*4+k);
        Z n=lane(a,k*4+col)*u;
        Z h=lane(z,k*4+col)*u;
        a=(row==k)?n:a-q*n;
        z=(row==k)?h:z-q*h;
    }
    return z;
}
__device__ Z dress(Z v,Z x,int i){
    return mul(mul(v,x,i),adj(v,i),i);
}
extern "C" __global__ void schur(
      Z* out,const Z* gamma,const Z* disp,const Z* base,const Z* v,const Z* w,
      const double* energy, const int n) {
    int i=threadIdx.x%16;
    int j=(blockIdx.x*blockDim.x+threadIdx.x)/16;
    if(j>=n) return;
    int off=16*j+i;
    int all=8*n*16;
    Z de((i/4==i%4)?energy[j]:0.);
    Z d[8], l[8], r[8], sigma, sl, sr;
    #pragma unroll
    for (int k=0;k<8;k++){
        int a=k*16*n+off;
        Z yl=gamma[a]+w[k*16+i];
        Z yr=gamma[a+all]+w[(k+8)*16+i];
        Z bare=de-base[16*k+i]-disp[a]+Z(0.,.5)*(yl+yr);
        d[k]=bare-sigma;
        l[k]=yl+sl;
        r[k]=yr+sr;
        if(k<7){
            Z f=v[16*k+i];
            Z t=mul(adj(f,i),inv(d[k],i),i);
            sigma=mul(t,f,i);
            sl=dress(t,l[k],i);
            sr=dress(t,r[k],i);
        }
    }
    sigma=sl=sr=Z();
    #pragma unroll
    for(int k=7;k>=0;k--){
        int a=k*16*n+off;
        Z gr=inv(d[k]-sigma,i);
        Z xl=dress(gr,l[k]+sl,i);
        Z xr=dress(gr,r[k]+sr,i);
        out[a]=Z(.5)*(xl+adj(xl,i));
        out[a+all]=Z(.5)*(xr+adj(xr,i));
        if(k>0){
            Z yl=gamma[a]+w[k*16+i];
            Z yr=gamma[a+all]+w[(k+8)*16+i];
            Z bare=de-base[16*k+i]-disp[a]+Z(0.,.5)*(yl+yr);
            Z f=v[16*(k-1)+i];
            Z t=mul(f,inv(bare-sigma,i),i);
            sigma=mul(t,adj(f,i),i);
            sl=dress(t,yl+sl,i);
            sr=dress(t,yr+sr,i);
        }
    }
}
"""


class CudaStep:
    """Accelerate only validated eight-dot input with 4+4 factorization."""

    def __init__(self, h, leads, energy, f, m, bose, g):
        import cupy as cp

        n = len(energy)
        if h.shape != (32, 32) or n % 2:
            raise ValueError("CUDA requires eight 4x4 blocks and even node count")
        self.schur = cp.RawKernel(_CODE, "schur")
        self.cp, self.n, self.m = cp, n, m
        self.e = cp.asarray(energy)
        self.kernel = cp.asarray(_pv_kernel(n))
        self.plus = cp.asarray((bose + f[:, None, m:, None]) * g**2)
        self.minus = cp.asarray((bose + 1 - f[:, None, :-m, None]) * g**2)
        i = np.arange(8)
        blocks = h.reshape(8, 4, 8, 4)
        self.base = cp.asarray(blocks[i, :, i, :])
        self.v = cp.asarray(blocks[i[:-1], :, i[1:], :])
        self.w = cp.zeros((2, 8, 4, 4), dtype=cp.complex128)
        self.w[0, 0] = cp.asarray(np.diag(leads[0, :4]))
        self.w[1, -1] = cp.asarray(np.diag(leads[1, -4:]))
        self.x = cp.empty((2, 8, n, 16), dtype=cp.complex128)

    def __call__(self, y):
        cp, n, m = self.cp, self.n, self.m
        z = cp.fft.fft((y[0]+y[1]).transpose(0, 2, 1), n=len(self.kernel))
        z *= self.kernel
        d = cp.ascontiguousarray(cp.fft.ifft(z)[:, :, :n].transpose(0, 2, 1))
        self.schur(((n+7)//8,), (128,), (self.x, y, d, self.base, self.v,
                                         self.w, self.e, np.int32(n)))
        new = cp.zeros_like(y)
        new[:, :, :-m] = self.plus * self.x[:, :, m:]
        new[:, :, m:] += self.minus * self.x[:, :, :-m]
        return new


def iterate(h, leads, energy, f, m, bose, g, mixing, max_iter, tol, callback):
    engine = CudaStep(h, leads, energy, f, m, bose, g)
    cp = engine.cp
    y = cp.zeros_like(engine.x)
    history = []
    depth = min(28, int(3.5e9/(2*y.nbytes)))
    ys, rs = [], []
    support = cp.asarray((f[0]-f[1]).reshape(-1,m))
    e0 = cp.asarray((energy-energy.mean()).reshape(-1,m)) / .04
    gram = np.zeros((depth, depth))
    for step in range(1, max_iter+1):
        new = engine(y)
        delta = new-y
        res = float(cp.max(cp.abs(delta))/cp.max(cp.abs(new)))
        history.append(res)
        if callback is not None:
            callback(step, res)
        if not np.isfinite(res):
            raise ArithmeticError("Non-finite CUDA iterate")
        if res < min(tol, 1.e-13) or step == max_iter:
            break
        y += mixing*delta
        if step%12==0 and res < 3.e-5 and depth > 1:
            if len(ys) == depth:
                ys.pop(0)
                rs.pop(0)
                gram[:-1, :-1] = gram[1:, 1:].copy()
            # Scale modes associated with charge and energy leaks on
            # each exact phonon ladder. A residual of zero still requires
            # every rate to satisfy the original unmixed equation.
            xr, xl = engine.x[1].view(cp.float64), engine.x[0].view(cp.float64)
            imbalance = cp.sum(delta[0].view(cp.float64)*xr -
                               delta[1].view(cp.float64)*xl,axis=(0,2)).reshape(-1,m)
            weighted = support*imbalance
            current = cp.sum(weighted,axis=0)
            power = cp.sum(weighted*e0,axis=0)
            rs.append(cp.concatenate((delta.view(cp.float64).ravel(),current*3.,power*2.)))
            ys.append(y.copy())
            k = len(ys)
            col = cp.asnumpy(cp.stack([z @ rs[-1] for z in rs]))
            gram[k-1, :k] = gram[:k, k-1] = col
            a = gram[:k, :k]
            norm = np.sqrt(np.diag(a))
            rhs = 1./norm
            weights = np.linalg.solve(a / np.outer(norm,norm) + np.eye(k)*1e-13, rhs)*rhs
            weights /= np.sum(weights)
            if np.max(abs(weights)) < 1.e4:
                y.fill(0)
                for coeff, old in zip(weights, ys):
                    y += coeff*old
            if k > 1 and col[-1] > 100.*gram[k-2, k-2]:
                ys.clear()
                rs.clear()
    return cp.asnumpy(y).reshape(2, 8, len(energy), 4, 4), history

