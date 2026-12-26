"""本章共用：原子狀模擬分子、殼層編號、FSC。"""
import numpy as np

def molecule(L, n=500, rad=0.27, width=0.9, seed=0, anisotropy=(1, 0.8, 0.65)):
    """橢球內隨機放 n 顆窄高斯「原子」，功率譜在高頻仍然不為零。回傳 V[z,y,x] 與座標（像素，原點在中央）。"""
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3)); p *= rng.random((n, 1)) ** (1 / 3) / np.linalg.norm(p, axis=1, keepdims=True)
    p = p * rad * L * np.array(anisotropy)
    x = np.arange(L) - L // 2
    g = np.exp(-(x[None, None] - p.T[:, :, None]) ** 2 / (2 * width ** 2))      # (3, n, L)
    return np.einsum("ak,aj,ai->kji", g[2], g[1], g[0]), p

def shells(L, dim=3):
    """每個 Fourier 係數屬於第幾殼（以 1/L 為單位四捨五入），排列與 np.fft.fftn 相同。"""
    f = np.fft.fftfreq(L) * L
    return np.rint(np.sqrt(sum(g ** 2 for g in np.meshgrid(*[f] * dim, indexing="ij")))).astype(int)

def fsc(A, B, s=None):
    """A、B：兩張圖（或圖的 Fourier 轉換，複數陣列）。回傳第 0…L/2−1 殼的相關。"""
    s = shells(A.shape[0], A.ndim) if s is None else s
    FA, FB = (np.fft.fftn(X) if np.isrealobj(X) else X for X in (A, B))
    add = lambda v: np.bincount(s.ravel(), v.ravel())[: A.shape[0] // 2]
    return add((FA * FB.conj()).real) / np.sqrt(add(abs(FA) ** 2) * add(abs(FB) ** 2))

def crossing(c, t, start=2):
    """曲線第一次掉到門檻以下的位置（線性內插，單位是殼層）。t 可以是曲線。"""
    d = c - t; i = start + int(np.argmax(d[start:] < 0))
    return len(c) - 1.0 if d[i] >= 0 else i - 1 + d[i - 1] / (d[i - 1] - d[i])

def noise_with(P, rng):
    """功率譜為 P（與 fftn 同排列、單位是每個係數的 E|N|²）的實數雜訊。"""
    L = P.shape[0]
    return np.fft.ifftn(np.fft.fftn(rng.normal(size=P.shape)) * np.sqrt(P / P.size)).real

def envelope(L, B):
    """exp(−B s²/4)，s 以 1/像素為單位。"""
    f = np.fft.fftfreq(L)
    return np.exp(-B / 4 * sum(g ** 2 for g in np.meshgrid(f, f, f, indexing="ij")))
