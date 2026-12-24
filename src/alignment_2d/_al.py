"""二維剛體對齊的核心：窮舉位移，旋轉用一維 FFT。"""
import numpy as np
import scipy.sparse as sp
from _spa import CENTERS, WIDTHS

PART = dict(centers=CENTERS * 1.3, widths=WIDTHS * .75)            # 本章用的粒子：六顆高斯球

def shift_grid(tmax):
    g = np.arange(-tmax, tmax + 1)
    return np.array([(tx, ty) for ty in g for tx in g if tx * tx + ty * ty <= tmax * tmax], float)

def polar_op(L, t, nth, radii):
    """稀疏矩陣：把 L×L 影像取樣到以「中心 + t」為原點的極座標格點（雙線性內插）。"""
    th = 2 * np.pi * np.arange(nth) / nth
    x = (L // 2 + t[0] + radii[:, None] * np.cos(th)).ravel()      # 排列為（半徑, 角度）
    y = (L // 2 + t[1] + radii[:, None] * np.sin(th)).ravel()
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - x0, y - y0
    row, col, val = [], [], []
    for dx, dy, w in [(0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)), (0, 1, (1-fx)*fy), (1, 1, fx*fy)]:
        X, Y = x0 + dx, y0 + dy; ok = (X >= 0) & (X < L) & (Y >= 0) & (Y < L)
        row.append(np.flatnonzero(ok)); col.append((Y * L + X)[ok]); val.append(w[ok])
    return sp.csr_matrix((np.concatenate(val), (np.concatenate(row), np.concatenate(col))), (x.size, L * L))

def align(Y, a, shifts, nth=180, rmax=None):
    """y_i(x) = a(R_ψ⁻¹(x − t)) + 雜訊。回傳每張影像的 ψ（弧度）、t 與最大相關。"""
    L = a.shape[-1]; tmax = np.abs(shifts).max()
    radii = np.arange(0.5, (rmax or L // 2 - 1 - tmax) + 0.01)
    A = np.fft.rfft((polar_op(L, (0, 0), nth, radii) @ a.ravel()).reshape(-1, nth))
    best = np.full(len(Y), -np.inf); psi = np.zeros(len(Y)); t = np.zeros((len(Y), 2)); F = Y.reshape(len(Y), -1).T
    for s in shifts:                                                # 位移：窮舉
        P = np.fft.rfft((polar_op(L, s, nth, radii) @ F).T.reshape(len(Y), -1, nth))
        c = np.fft.irfft(np.einsum("r,nrm,rm->nm", radii, P, A.conj()), nth)   # 旋轉：一次算完 nth 個角度
        j = c.argmax(1); v = c[np.arange(len(Y)), j]; up = v > best
        best[up] = v[up]; psi[up] = 2 * np.pi * j[up] / nth; t[up] = s
    return psi, t, best * 2 * np.pi / nth

def undo(Y, psi, t):
    """把每張影像移回、轉回參考的座標：x_i(u) = y_i(R_ψ u + t)。"""
    L = Y.shape[-1]; g = np.arange(L) - L // 2; X, V = np.meshgrid(g, g)
    out = np.zeros_like(Y, dtype=float)
    from scipy.ndimage import map_coordinates
    for i, (p, s) in enumerate(zip(psi, t)):
        c, n = np.cos(p), np.sin(p)
        out[i] = map_coordinates(Y[i], [n * X + c * V + s[1] + L // 2, c * X - n * V + s[0] + L // 2], order=1, mode="constant")
    return out

def ang_err(a, b):
    """兩個角度的差，單位為度，範圍 0–180。"""
    return np.degrees(np.abs(np.angle(np.exp(1j * (a - b)))))
