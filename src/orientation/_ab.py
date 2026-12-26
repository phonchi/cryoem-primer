"""從頭重建的零件：E 步的權重、把影像放回三維，以及評分。"""
import numpy as np
from _ops import finufft, match, polar, register, so3_grid, templates


class Data:
    """影像先轉成極座標 Fourier，之後都在這裡計算。"""
    def __init__(self, y, sigma, kmax, nth):
        self.kr, self.nth, self.L = np.arange(1, kmax + 1.0), nth, y.shape[-1]
        self.P, self.sigma = polar(y, self.kr, nth), sigma


def weights(V, data, idx, G, kmax=None):
    """每張影像在所有角度上的後驗權重 w[i, 方向, ψ]。"""
    P, kr = data.P[idx], data.kr
    if kmax: P, kr = P[:, :kmax], kr[:kmax]
    E = match(P, templates(V, G[:, 0], kr, data.nth)) * 2 * np.pi / data.sigma ** 2
    E -= E.min((1, 2), keepdims=True); w = np.exp(-E)
    return w / w.sum((1, 2), keepdims=True)


def accumulate(w, data, idx, G, V=None):
    """不給 V：回傳 (Σ w A*y, Σ w A*A 的卷積核)。給 V：回傳梯度 Σ w A*(y - A V)。"""
    L, nth, kr = data.L, data.nth, data.kr
    # 對同一個方向，先把影像依 ψ 反轉再加權平均：S[方向, 半徑, θ]
    Wf = np.fft.fft(w, axis=-1).conj(); S = np.fft.ifft(np.einsum("ijm,ikm->jkm", Wf, np.fft.fft(data.P[idx], axis=-1), optimize=True), axis=-1)
    m = w.sum((0, 2)); th = 2 * np.pi * np.arange(nth) / nth
    kx, ky = np.outer(kr, np.cos(th)), np.outer(kr, np.sin(th)); R = G[:, 0]
    p = 2 * np.pi / L * (kx[None, ..., None] * R[:, None, None, 0] + ky[None, ..., None] * R[:, None, None, 1])
    pts = [np.ascontiguousarray(p[..., j].ravel()) for j in (2, 1, 0)]
    a = np.sqrt(kr)[None, :, None] * 2 * np.pi / nth                       # 極座標面積；P 已含另一個 sqrt(kr)
    if V is not None: S = S - m[:, None, None] * templates(V, R, kr, nth)
    b = finufft.nufft3d1(*pts, (S * a).ravel(), (L,) * 3, isign=1, eps=1e-6, nthreads=2).real / L
    if V is not None: return b
    c = np.broadcast_to(m[:, None, None] * a * np.sqrt(kr)[None, :, None], S.shape).astype(complex)
    K = finufft.nufft3d1(*pts, c.ravel(), (2 * L,) * 3, isign=1, eps=1e-6, nthreads=2).real / L ** 2
    K[0] = 0; K[:, 0] = 0; K[:, :, 0] = 0
    return b, np.fft.fftn(np.fft.ifftshift(K)).real


def score(V, data, idx, G, Rtrue):
    """最佳角度和真值（扣掉全域旋轉與鏡像）的誤差中位數。"""
    w = weights(V, data, idx, G); i = w.reshape(len(w), -1).argmax(1)
    S, e, flip, Q = register(G.reshape(-1, 3, 3)[i], Rtrue)
    return e, flip, Q


def fsc_aligned(U, V, Q, flip, kmax):
    """把 U 轉到 V 的座標再算 FSC：在每個球殼上取 Û(Qξ) 與 V̂(ξ)。"""
    if flip: U = np.roll(U[::-1], 1, 0)                                    # z → -z
    x = np.random.default_rng(0).normal(size=(1500, 3)); x /= np.linalg.norm(x, axis=1, keepdims=True); L = len(U); out = []
    for k in range(1, kmax + 1):
        f = lambda W, q: finufft.nufft3d2(*(np.ascontiguousarray(q[:, j]) for j in (2, 1, 0)), W.astype(complex), isign=-1, eps=1e-6)
        a, b = f(U, 2 * np.pi * k / L * x @ Q.T), f(V, 2 * np.pi * k / L * x)
        out.append(np.vdot(a, b).real / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real + 1e-30))
    return np.array(out)
