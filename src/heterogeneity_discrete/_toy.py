"""二維物體、一維投影的小模型：三維重建的縮小版。"""
import numpy as np

def radon(p, angles):
    """每個角度一個 p×p² 矩陣：像素 (x,y) 落在偵測器座標 x cosθ + y sinθ，線性內插。"""
    x = np.arange(p) - (p - 1) / 2
    X, Y = np.meshgrid(x, x)
    out = np.zeros((len(angles), p, p * p))
    for a, t in enumerate(angles):
        s = (X * np.cos(t) + Y * np.sin(t)).ravel() + (p - 1) / 2
        j = np.floor(s).astype(int); f = s - j
        for jj, w in ((j, 1 - f), (j + 1, f)):
            ok = (jj >= 0) & (jj < p)
            out[a, jj[ok], np.arange(p * p)[ok]] += w[ok]
    return out

def blobs(p, items):
    """items = [(x, y, 寬度, 強度), ...]"""
    x = np.arange(p) - (p - 1) / 2
    X, Y = np.meshgrid(x, x)
    return sum(a * np.exp(-((X - u) ** 2 + (Y - v) ** 2) / (2 * w * w)) for u, v, w, a in items).ravel()
