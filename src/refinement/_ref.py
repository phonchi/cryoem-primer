"""精修用的零件：小旋轉、局部搜尋、由半圖 FSC 決定的重建。"""
import numpy as np
from _ops import finufft, freq


def rotvec(w):
    """小旋轉 exp([w]×)，w 的單位是弧度。"""
    a = np.linalg.norm(w, axis=-1)[:, None, None] + 1e-12; K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]; K = K - K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K


def local_search(V, Y, R, step, kmax):
    """每張影像在目前角度附近試 27 個小旋轉（每軸 -1, 0, 1 步），取誤差最小的。只用半徑 kmax 內的一半頻率。"""
    L = len(V); g = np.radians(step) * np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
    KX, KY = freq(L); m = (KX ** 2 + KY ** 2 <= kmax ** 2) & (KX ** 2 + KY ** 2 < (L / 2) ** 2) & ((KY > 0) | ((KY == 0) & (KX > 0)))
    kx, ky, Ym = 2 * np.pi / L * KX[m], 2 * np.pi / L * KY[m], Y[:, m]; best, out = np.full(len(R), np.inf), R.copy()
    for w in g:
        Rw = rotvec(w[None]) @ R; p = kx[None, :, None] * Rw[:, None, 0] + ky[None, :, None] * Rw[:, None, 1]
        P = finufft.nufft3d2(*(np.ascontiguousarray(p[..., j].ravel()) for j in (2, 1, 0)), V.astype(complex), isign=-1, eps=1e-4, nthreads=2).reshape(Ym.shape) / L
        e = np.sum(abs(Ym - P) ** 2, 1); b = e < best; best[b], out[b] = e[b], Rw[b]
    return out
