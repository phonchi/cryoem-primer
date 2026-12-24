"""本章共用：假蛋白鏈、密度圖、殼層與濾波。長度單位都是 Å。"""
import numpy as np

def chain(n, rng, rad=None, step=3.8):
    """壓縮在球內、彼此不碰撞的 Cα 折線；走進死路就退回幾步重走。"""
    rad = rad or 2.7 * n ** (1 / 3) + 3; p = [rng.normal(size=3) * 2.0]
    for _ in range(100 * n):
        if len(p) == n: return np.array(p) - np.mean(p, 0)
        d = rng.normal(size=(40, 3)); c = p[-1] + step * d / np.linalg.norm(d, axis=1, keepdims=True); ok = np.linalg.norm(c, axis=1) < rad
        if len(p) > 1: ok &= np.linalg.norm(c[:, None] - np.array(p[:-1])[None], axis=2).min(1) > 4.2
        if ok.any(): p.append(c[ok][0])
        else: p = p[: max(1, len(p) - rng.integers(3, 25))]
    raise RuntimeError("折線生成失敗")

def atoms(ca, rng, per=8):
    """每個殘基在 Cα 附近再放 per−1 顆原子，得到接近蛋白質的原子密度。"""
    d = rng.normal(size=(len(ca), per - 1, 3)); d *= (1.4 + 1.6 * rng.random((len(ca), per - 1, 1))) / np.linalg.norm(d, axis=2, keepdims=True)
    return np.concatenate([ca[:, None], ca[:, None] + d], 1).reshape(-1, 3)

def density(x, L, pix, B=20.0, w=None):
    """原子座標 (n,3)（x,y,z 順序）轉成 V[z,y,x]。B 可以是純量或每顆原子一個值；形狀因子近似為常數。"""
    s2 = np.broadcast_to(np.asarray(B, float), len(x)) / (8 * np.pi ** 2); g = (np.arange(L) - L // 2) * pix
    e = np.exp(-(g[None, None] - x.T[:, :, None]) ** 2 / (2 * s2[None, :, None])) / np.sqrt(2 * np.pi * s2)[None, :, None]
    return np.einsum("ak,aj,ai->kji", e[2] * (1 if w is None else w[:, None]), e[1], e[0], optimize=True)

def freq2(L, pix):
    f = np.fft.fftfreq(L, pix); return sum(g ** 2 for g in np.meshgrid(f, f, f, indexing="ij"))

def shells(L):
    return np.rint(np.sqrt(freq2(L, 1.0)) * L).astype(int)

def radial(v, s, L):
    """殼層平均。"""
    return np.bincount(s.ravel(), v.ravel())[: L // 2] / np.bincount(s.ravel())[: L // 2]

def fsc(FA, FB, s, L):
    return radial((FA * FB.conj()).real, s, L) / np.sqrt(radial(abs(FA) ** 2, s, L) * radial(abs(FB) ** 2, s, L))

def apply(V, H):
    return np.fft.ifftn(np.fft.fftn(V) * H).real

def spread(c, s):
    """把每殼一個值的曲線攤回三維，超過範圍的填 0。"""
    return np.where(s < len(c), c[np.minimum(s, len(c) - 1)], 0.0)

def corr(a, b, m=None):
    a, b = (a.ravel(), b.ravel()) if m is None else (a[m], b[m]); a = a - a.mean(); b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))
