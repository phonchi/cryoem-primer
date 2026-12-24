"""二維影像、未知平面內旋轉與位移的 EM（K = 1，白雜訊）。"""
import numpy as np
from scipy.ndimage import affine_transform


def rotate(x, a):
    """以影像中心為原點，把影像轉 a（弧度）。"""
    c, s = np.cos(a), np.sin(a); M = np.array([[c, s], [-s, c]]); o = np.array(x.shape) // 2
    return affine_transform(x, M.T, offset=o - M.T @ o, order=1)


def em2d(Y, x, sigma, iters, n_ang=36, max_shift=3, hard=False):
    """Y: (n,L,L)。每輪回傳平均影像；sigma 每輪更新。"""
    n, L = Y.shape[:2]; F = Y.reshape(n, -1); ang = 2 * np.pi * np.arange(n_ang) / n_ang
    sh = [(i, j) for i in range(-max_shift, max_shift + 1) for j in range(-max_shift, max_shift + 1)]; out = [x]
    for _ in range(iters):
        bank = np.array([np.roll(r, s, (0, 1)).ravel() for r in (rotate(x, a) for a in ang) for s in sh])    # 所有姿態的預測影像
        g = (F @ bank.T - (bank ** 2).sum(1) / 2) / sigma ** 2
        w = np.exp(g - g.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)                                # E 步
        if hard: w = (w == w.max(1, keepdims=True)).astype(float)
        S = (w.T @ F).reshape(n_ang, len(sh), L, L); res = (F ** 2).sum() - 2 * np.sum((w.T @ F) * bank) + (w.sum(0) @ (bank ** 2).sum(1))
        x = np.mean([rotate(np.sum([np.roll(q, (-i, -j), (0, 1)) for q, (i, j) in zip(Sa, sh)], 0), -a) for Sa, a in zip(S, ang)], 0) * n_ang / n   # M 步
        sigma = np.sqrt(res / F.size); out.append(x)
    return np.array(out), w.max(1), sigma


def best_match(x, ref, n_ang=180):
    """在旋轉與位移之下，x 與 ref 的最大相關係數，以及對齊後的 x。"""
    r = ref - ref.mean(); Fr = np.conj(np.fft.fft2(r)); best = (-2, x)
    for a in 2 * np.pi * np.arange(n_ang) / n_ang:
        q = rotate(x - x.mean(), a); c = np.real(np.fft.ifft2(np.fft.fft2(q) * Fr)); k = np.unravel_index(c.argmax(), c.shape)
        v = c[k] / np.linalg.norm(q) / np.linalg.norm(r)
        if v > best[0]: best = (v, np.roll(q, (-k[0], -k[1]), (0, 1)))
    return best
