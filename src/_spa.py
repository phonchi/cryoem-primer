"""全站共用的小型成像模擬器。

模擬分子是幾顆三維高斯球的和，所以投影有閉式解：旋轉中心、丟掉 z、再畫二維高斯。
座標以像素為單位，原點在影像中央。
"""
import numpy as np

CENTERS = np.array([[0, 0, 0], [7, 1, 2], [-5, 5, -2], [-3, -7, 3], [3, 6, 6], [4, -5, -6.0]])
WIDTHS = np.array([3.6, 2.2, 2.4, 2.0, 1.7, 1.9])
AMPS = np.array([1.0, 0.9, 0.8, 1.0, 0.9, 0.7])


def grid(L):
    x = np.arange(L) - L // 2
    return np.meshgrid(x, x, indexing="xy")          # X 向右、Y 向下


def random_rotations(n, rng):
    """SO(3) 上的均勻（Haar）取樣：常態四元數正規化。"""
    q = rng.normal(size=(n, 4))
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def rot_z(a):
    """平面內旋轉。"""
    a = np.atleast_1d(a)
    c, s, o, i = np.cos(a), np.sin(a), 0 * a, 0 * a + 1
    return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, i], -1)], 1)


def project(R, L=32, shifts=None, centers=CENTERS, widths=WIDTHS, amps=AMPS):
    """影像 I(x,y) = ∫ V(Rᵀ(x,y,z)) dz。R: (n,3,3)；centers 可為 (K,3) 或 (n,K,3)。"""
    X, Y = grid(L)
    c = np.einsum("nij,nkj->nki", R, np.broadcast_to(centers, (len(R),) + np.shape(centers)[-2:]))
    if shifts is not None:
        c = c + np.pad(shifts, ((0, 0), (0, 1)))[:, None, :]
    w2 = widths[:, None, None] ** 2; h = amps[:, None, None] * np.sqrt(2 * np.pi * w2)
    out = np.empty((len(c), L, L))
    for i, q in enumerate(c[..., None, None]):                 # 逐張計算，記憶體不隨影像張數增加
        out[i] = np.sum(h * np.exp(-((X - q[:, 0]) ** 2 + (Y - q[:, 1]) ** 2) / (2 * w2)), axis=0)
    return out


def volume(L=32, centers=CENTERS, widths=WIDTHS, amps=AMPS):
    """密度圖 V[z, y, x]。"""
    x = np.arange(L) - L // 2
    Z, Y, X = np.meshgrid(x, x, x, indexing="ij")
    V = np.zeros((L, L, L))
    for (a, b, c), w, m in zip(centers, widths, amps):
        V += m * np.exp(-((X - a) ** 2 + (Y - b) ** 2 + (Z - c) ** 2) / (2 * w * w))
    return V


def ctf(L, defocus_um, pixel=3.0, kv=300, cs_mm=2.7, w=0.1, B=60.0):
    """CTF（欠焦為正），排列與 np.fft.fft2 相同。"""
    V = kv * 1e3
    lam = 12.2643 / np.sqrt(V * (1 + 0.978466e-6 * V))              # Å，相對論修正
    f = np.fft.fftfreq(L, d=pixel)
    s2 = f[None, :] ** 2 + f[:, None] ** 2
    chi = np.pi * lam * defocus_um * 1e4 * s2 - 0.5 * np.pi * cs_mm * 1e7 * lam ** 3 * s2 ** 2
    return -np.sin(chi + np.arcsin(w)) * np.exp(-B * s2 / 4)


def apply_ctf(img, H):
    return np.real(np.fft.ifft2(np.fft.fft2(img) * H))


def add_noise(img, snr, rng):
    """SNR = 訊號變異數 / 雜訊變異數（整批共用一個雜訊水準）。"""
    sigma = np.sqrt(np.var(img) / snr)
    return img + rng.normal(scale=sigma, size=img.shape), sigma
