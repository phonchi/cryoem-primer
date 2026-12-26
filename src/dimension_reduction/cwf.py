"""CTF 不同的影像怎麼合起來估共變異數？"""
import numpy as np
from _lab import plt, save, show, value
from _spa import CENTERS, ctf, project, random_rotations

L = 24; d = L * L
F = lambda a: np.fft.fft2(a.reshape(-1, L, L), norm="ortho").reshape(-1, d)
iF = lambda a: np.real(np.fft.ifft2(a.reshape(-1, L, L), norm="ortho"))
psd = lambda M: (lambda w, U: (U * np.maximum(w, 0)) @ U.conj().T)(*np.linalg.eigh((M + M.conj().T) / 2))

def covariances(Y, H, sig2):
    """回傳平均影像、未收縮與收縮後的共變異數、只看對角線的功率譜。"""
    n, g = len(Y), d / len(Y)
    h2 = np.maximum((H ** 2).sum(0), 1e-3 * n)
    mu = (H * Y).sum(0) / h2                                    # 平均影像的最小平方解
    R = H * (Y - H * mu)                                        # 反投影後的殘差 h ∘ r
    den = np.maximum((H ** 2).T @ (H ** 2) / n, 1e-3)
    D = np.sqrt(h2 * sig2 / n)                                  # 反投影雜訊的標準差
    B = R.T @ R.conj() / n
    raw = (B - np.diag(D ** 2)) / den                           # 逐元素解正規方程式
    lam, V = np.linalg.eigh(B / D[:, None] / D)                 # 白化後，純雜訊的特徵值落在 MP 範圍
    t = lam - 1 - g
    ell = np.where(lam > (1 + np.sqrt(g)) ** 2, (t + np.sqrt(np.maximum(t ** 2 - 4 * g, 0))) / 2, 0)
    shrunk = D[:, None] * ((V * ell) @ V.conj().T) * D / den    # 由 λ 反推尖峰 ℓ，再轉回原座標
    return mu, psd(raw), psd(shrunk), np.maximum(np.real(np.diag(raw)), 0), int((ell > 0).sum())

def wiener(Y, H, mu, C, sig2):
    out = np.empty_like(Y)
    for h in np.unique(H, axis=0):                              # 同一個 CTF 的影像共用一個濾波器
        i = np.all(H == h, 1)
        G = np.linalg.solve(h[:, None] * C * h + sig2 * np.eye(d), h[:, None] * C.conj().T).conj().T
        out[i] = mu + (Y[i] - h * mu) @ G.T
    return iF(out)

# hide
def trial(n, snr):
    rng = np.random.default_rng(7)
    X = project(random_rotations(n, rng), L, centers=CENTERS * .75, widths=np.array([2.6, 1.6, 1.8, 1.5, 1.3, 1.4]))
    H = np.stack([ctf(L, u).ravel() for u in np.linspace(1.0, 3.0, 12)])[rng.integers(0, 12, n)]
    Xh = F(X); sig2 = np.mean(np.abs(H * Xh) ** 2) / snr
    Y = H * Xh + F(rng.normal(scale=np.sqrt(sig2), size=X.shape))
    mu, raw, shr, var, k = covariances(Y, H, sig2)
    Xc = Xh - Xh.mean(0)
    C = {"只用功率譜": np.diag(var).astype(complex), "共變異數，未收縮": raw, "共變異數，收縮": shr, "真共變異數": Xc.T @ Xc.conj() / n}
    A = {t: wiener(Y, H, mu, c, sig2) for t, c in C.items()}
    return X, iF(Y), A, [np.mean((a - X) ** 2) / np.mean((X - X.mean(0)) ** 2) for a in A.values()], k

print("   n   SNR  功率譜  未收縮  收縮  真共變異數  超過上緣的個數")
for j, (n, snr) in enumerate([(3000, .15), (3000, .4), (6000, .4)]):
    X, Yi, A, e, k = trial(n, snr)
    print(f"{n:5d}  {snr:.2f}  {e[0]:.3f}   {e[1]:.3f}   {e[2]:.3f}   {e[3]:.3f}      {k}")
    value(**{f"d{j}": e[0], f"r{j}": e[1], f"s{j}": e[2], f"t{j}": e[3], f"k{j}": k})
fig, ax = plt.subplots(3, 6, figsize=(11, 5.6))
for r in range(3):
    for c, (t, a) in enumerate([("乾淨影像", X), ("觀測", Yi)] + list(A.items())):
        show(ax[r, c], a[r], t if r == 0 else "")
save(fig, "cwf")
