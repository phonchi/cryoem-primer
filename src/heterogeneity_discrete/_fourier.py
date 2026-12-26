"""固定姿態的三維重建：投影、反投影與 Toeplitz 正規方程式，用 NUFFT 計算（同第 10 章）。"""
import finufft
import numpy as np

def _pts(R, L):
    k = np.arange(L) - L // 2; X, Y = np.meshgrid(k, k); q = 2 * np.pi / L * (X[None, ..., None] * R[:, None, None, 0] + Y[None, ..., None] * R[:, None, None, 1])
    return [np.ascontiguousarray(q[..., j].ravel()) for j in (2, 1, 0)]

def ft2(y):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(y, axes=(-2, -1))), axes=(-2, -1)) / y.shape[-1]

def disc(L):
    k = np.arange(L) - L // 2; return (k[:, None] ** 2 + k ** 2 < (L / 2) ** 2).astype(float)

def forward(V, R):
    L = len(V); return finufft.nufft3d2(*_pts(R, L), V.astype(complex), isign=-1, eps=1e-6, nthreads=2).reshape(-1, L, L) / L

_shell = lambda L: np.rint(np.sqrt(sum(f ** 2 for f in np.meshgrid(*[np.fft.fftfreq(L) * L] * 3, indexing="ij")))).astype(int)

def power(V):
    """每個頻率殼層的平均功率（么正 FFT）。"""
    s = _shell(len(V)).ravel(); return np.bincount(s, (np.abs(np.fft.fftn(V)) ** 2 / V.size).ravel()) / np.bincount(s)

def solve(Y, H, w, R, lam, iters=15, x=None):
    """min_V Σ_i w_i ||Y_i − H_i A_i V||² + Σ_k lam(|k|) |V̂(k)|²，共軛梯度。"""
    L = Y.shape[-1]; pts = _pts(R, L); W = w[:, None, None]
    b = finufft.nufft3d1(*pts, (W * H * Y).astype(complex).ravel(), (L,) * 3, isign=1, eps=1e-6, nthreads=2).real / L
    k = finufft.nufft3d1(*pts, (W * H ** 2).astype(complex).ravel(), (2 * L,) * 3, isign=1, eps=1e-6, nthreads=2).real / L ** 2
    k[0] = 0; k[:, 0] = 0; k[:, :, 0] = 0; K = np.fft.rfftn(np.fft.ifftshift(k)); lam = np.atleast_1d(lam).astype(float); lam = lam[np.minimum(_shell(L), len(lam) - 1)]
    op = lambda v: np.fft.irfftn(K * np.fft.rfftn(v, (2 * L,) * 3), (2 * L,) * 3)[:L, :L, :L] + np.fft.ifftn(lam * np.fft.fftn(v)).real
    x = np.zeros((L,) * 3) if x is None else x; r = b - op(x); p = r; rz = np.vdot(r, r)
    for _ in range(iters):
        q = op(p); a = rz / np.vdot(p, q); x = x + a * p; r = r - a * q; rz, old = np.vdot(r, r), rz; p = r + rz / old * p
    return x
