"""資料密度不均時，圖權重怎麼改變拉普拉斯的特徵向量與回歸結果。"""
import numpy as np
from sklearn.manifold import SpectralEmbedding
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY

def diffusion(x, eps, alpha, r):
    """高斯核 → 除以 (ρ_i ρ_j)^α → 列隨機矩陣的前 r 個右特徵向量。"""
    K = np.exp(-(x[:, None] - x[None]) ** 2 / (2 * eps ** 2)); rho = K.sum(1)
    K = K / np.outer(rho, rho) ** alpha; d = K.sum(1)
    l, v = np.linalg.eigh(K / np.sqrt(np.outer(d, d)))           # 先解對稱形式，再乘 d^(−1/2) 換回
    return v[:, ::-1][:, :r] / np.sqrt(d)[:, None], K

def limit(p, alpha, r, h):
    """極限算子 ψ″ + 2(1−α)(log p)′ψ′ 的特徵函數（反射邊界，有限差分）。"""
    w = p ** (2 * (1 - alpha)); m = np.sqrt(w[1:] * w[:-1]); n = len(p); A = np.zeros((n, n)); i = np.arange(n - 1)
    A[i, i] += m; A[i + 1, i + 1] += m; A[i, i + 1] -= m; A[i + 1, i] -= m
    l, v = np.linalg.eigh(A / np.sqrt(np.outer(w, w)) / h ** 2); return v[:, :r] / np.sqrt(w)[:, None]

# hide
rng = np.random.default_rng(3); n, G = 1800, 400; g = (np.arange(G) + .5) / G; p = .12 + np.exp(-(g - .2) ** 2 / (2 * .07 ** 2)) + .6 * np.exp(-(g - .85) ** 2 / (2 * .06 ** 2)); p /= p.mean()
x = np.sort(rng.choice(g, n, p=p / G) + rng.uniform(-.5, .5, n) / G); nrm = lambda v, w: v / np.sqrt(np.sum(w * v ** 2) / np.sum(w)) * np.sign(v[-1])
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4)); ax[0].hist(x, 60, density=True, color="#cfdcef"); ax[0].plot(g, p, color=BLUE); ax[0].set_title("構形座標的密度"); ax[0].set_xlabel("構形座標")
f = lambda t: np.stack([np.cos(2 * np.pi * k * t * .5 + s) for k, s in zip((1, 2, 3, 4), (.3, 1.1, 2.0, .7))], 1) / 2; F = f(x); sg = 1.0; Yn = [F + sg * rng.normal(size=F.shape) for _ in range(20)]; r = 6; res = {}
for al, c in ((0, ORANGE), (.5, GREEN), (1, BLUE)):
    V, K = diffusion(x, .02, al, r); th = limit(p, al, 3, 1 / G); a = nrm(V[:, 1], np.ones(n)); at = np.interp(x, g, th[:, 1]); at = nrm(at, np.ones(n))
    cc = abs(np.corrcoef(a, at)[0, 1]); ax[1].plot(x, a, color=c, label=f"α = {al:g}"); ax[1].plot(x[::60], at[::60], "o", ms=4, color=c)
    Q = np.linalg.qr(V)[0]; bias = (F - Q @ (Q.T @ F)) ** 2; e = np.mean([(Q @ (Q.T @ y) - F) ** 2 for y in Yn], 0).mean(1); bins = np.linspace(0, 1, 13); b = np.digitize(x, bins) - 1
    ax[2].plot((bins[1:] + bins[:-1]) / 2, [e[b == i].mean() for i in range(12)], "o-", color=c); lo = np.interp(x, g, p) < .5
    print(f"α = {al:g}：第一個非常數特徵向量與極限特徵函數的相關 {cc:.4f}；稀疏區誤差 {e[lo].mean():.4f}，稠密區 {e[~lo].mean():.4f}"); value(**{f"c{int(al*10)}": cc, f"lo{int(al*10)}": e[lo].mean(), f"hi{int(al*10)}": e[~lo].mean()})
    if al == 0:
        s = SpectralEmbedding(1, affinity="precomputed", random_state=0).fit_transform(K)[:, 0]; k = abs(np.corrcoef(s, V[:, 1])[0, 1]); print(f"sklearn SpectralEmbedding 與自己算的相關 {k:.6f}"); value(sk=k)
ax[1].set_title("第一個非常數特徵向量（點：極限算子）"); ax[1].set_xlabel("構形座標"); ax[1].legend(fontsize=9); ax[2].set_title("用 6 個特徵向量回歸的誤差"); ax[2].set_xlabel("構形座標"); ax[2].set_yscale("log"); ax[2].set_yticks([.002, .005, .01, .02, .05], ["0.002", "0.005", "0.01", "0.02", "0.05"]); ax[2].minorticks_off(); save(fig, "density"); value(plo=float(np.mean(np.interp(x, g, p) < .5)))
