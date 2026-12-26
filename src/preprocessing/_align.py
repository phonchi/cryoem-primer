"""迭代位移校正的核心。"""
import numpy as np

def peak(c, r):
    """在 ±r 的範圍找最大值，再用拋物線求次像素位置。c 的原點在 [0, 0]。"""
    L = len(c); w = np.arange(-r, r + 1); s = c[np.ix_(w % L, w % L)]
    iy, ix = np.unravel_index(np.argmax(s[1:-1, 1:-1]), (2 * r - 1, 2 * r - 1)); iy += 1; ix += 1
    sub = lambda a, b, d: 0.5 * (a - d) / (a - 2 * b + d)
    return np.array([w[ix] + sub(s[iy, ix - 1], s[iy, ix], s[iy, ix + 1]), w[iy] + sub(s[iy - 1, ix], s[iy, ix], s[iy + 1, ix])])

def align(movie, B=150.0, r=12, iters=8, tol=0.02, trace=None):
    """回傳每個影格的位移 x[i]；影格 i 的內容比第 0 個影格偏了 x[i]。"""
    T, L = len(movie), movie.shape[-1]
    f = np.fft.fftfreq(L); ky, kx = np.meshgrid(f, f, indexing="ij")
    F = np.fft.fft2(movie - movie.mean((1, 2), keepdims=True))
    W = np.exp(-2 * B * (kx ** 2 + ky ** 2) / 4)
    x = np.zeros((T, 2))
    for t in range(iters):
        G = F * np.exp(2j * np.pi * (kx * x[:, 0, None, None] + ky * x[:, 1, None, None]))   # 移回原位
        S = G.sum(0)
        d = np.array([peak(np.real(np.fft.ifft2((S - G[i]).conj() * G[i] * W)), r) for i in range(T)])
        x = x + d; x = x - x[0]                          # 絕對位置不可識別，固定第 0 個影格
        if trace is not None:
            trace.append((x.copy(), np.abs(d - d.mean(0)).max()))
        if np.abs(d - d.mean(0)).max() < tol:
            break
    G = F * np.exp(2j * np.pi * (kx * x[:, 0, None, None] + ky * x[:, 1, None, None]))
    return x, np.real(np.fft.ifft2(G.sum(0)))
