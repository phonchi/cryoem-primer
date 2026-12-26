"""本頁共用：有細節的假分子、有色雜訊、最小平方學出來的線性濾波器、FRC。"""
import numpy as np
from _spa import project, random_rotations

def atoms(n=70, rad=11, seed=1):
    """橢球內 n 顆窄高斯「原子」，投影在高頻仍有訊號。"""
    r = np.random.default_rng(seed); p = r.normal(size=(n, 3))
    p *= rad * r.random((n, 1)) ** (1 / 3) / np.linalg.norm(p, axis=1, keepdims=True) * np.array([1, .75, .6])
    return dict(centers=p, widths=np.full(n, 1.1), amps=r.uniform(.6, 1.4, n))

def views(n, rng, L=48, mol=None):
    """n 張不同方向的乾淨投影，整批除以標準差（所以雜訊變異數就是 1/SNR）。"""
    x = project(random_rotations(n, rng), L, **(mol or atoms())); return (x - x.mean()) / x.std()

def lag(x, i, j):
    return np.roll(x, (i, j), (-2, -1))

def colored(shape, sigma, rng, rho=.35):
    """相鄰像素相關的雜訊：白雜訊與 [ρ,1,ρ]⊗[ρ,1,ρ] 卷積，再縮到變異數 σ²。"""
    e = rng.normal(size=shape)
    for a in (-1, -2):
        e = (e + rho * (np.roll(e, 1, a) + np.roll(e, -1, a))) / np.sqrt(1 + 2 * rho ** 2)
    return sigma * e

def offsets(h, blind=False):
    return [(i, j) for i in range(-h, h + 1) for j in range(-h, h + 1) if not (blind and i == j == 0)]

def fit(inp, target, off):
    """最小平方學一個卷積濾波器：target ≈ Σ_k w_k · inp(位移 off_k)。正規方程式只需要自相關與互相關，用 FFT 一次算完。"""
    F, T = np.fft.fft2(inp), np.fft.fft2(target); o = np.array(off)
    auto, cross = np.fft.ifft2(np.sum(abs(F) ** 2, 0)).real, np.fft.ifft2(np.sum(F.conj() * T, 0)).real
    d = o[:, None] - o[None]; return np.linalg.solve(auto[d[..., 0], d[..., 1]], cross[o[:, 0], o[:, 1]])

def apply(w, x, off):
    return sum(c * lag(x, *o) for c, o in zip(w, off))

def rings(L):
    f = np.fft.fftfreq(L) * L; return np.rint(np.hypot(f[:, None], f[None])).astype(int)

def frc(a, b):
    """二維影像的 Fourier 環相關（第 0…L/2−1 環）。"""
    L = a.shape[-1]; s = rings(L).ravel(); A, B = np.fft.fft2(a), np.fft.fft2(b)
    add = lambda v: np.bincount(s, v.ravel())[: L // 2]
    return add((A * B.conj()).real) / np.sqrt(add(abs(A) ** 2) * add(abs(B) ** 2))
