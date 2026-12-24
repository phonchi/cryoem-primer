"""有效維度與 Kronecker 維度：同一批乾淨投影影像，兩種座標各要幾維。"""
import logging; logging.disable()                # 關掉套件的進度訊息
import numpy as np
from aspire.source import Simulation
from aspire.volume import AsymmetricVolume
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _mpca import mpca

L, n = 32, 600
vol = AsymmetricVolume(L=L, C=1, K=24, seed=1, dtype=np.float64).generate()
def clean(angles, offsets):
    return Simulation(n=n, vols=vol, offsets=offsets, amplitudes=1, angles=angles, seed=3, dtype=np.float64).clean_images[:].asnumpy()

rng = np.random.default_rng(3)
one = np.tile([0.4, 0.9, 0.0], (n, 1)); spin = one.copy(); spin[:, 2] = rng.uniform(0, 2 * np.pi, n)
sets = {"只有位移": clean(one, rng.normal(scale=1.5, size=(n, 2))),
        "平面內旋轉": clean(spin, 0),
        "所有觀看方向": clean(None, 0)}

def dims(X, share=0.95):
    X = X - X.mean(0); lam = np.linalg.svd(X.reshape(n, -1), compute_uv=False) ** 2
    r = int(np.searchsorted(np.cumsum(lam) / lam.sum(), share) + 1)
    for k in range(1, L + 1):
        A, B = mpca(X, k, k)
        if np.sum((A.T @ X @ B) ** 2) >= share * lam.sum(): return r, k

# hide
res = {k: dims(X) for k, X in sets.items()}
fig, ax = plt.subplots(1, 4, figsize=(9.6, 2.7), gridspec_kw={"width_ratios": [1, 1, 1, 1.9]})
for a, (k, X) in zip(ax, sets.items()): show(a, X[5], k)
i = np.arange(3); d = L * L
par = [(r * (d - r), 2 * k * (L - k)) for r, k in res.values()]
ax[3].bar(i - .2, [a for a, _ in par], .4, color=ORANGE, label="PCA"); ax[3].bar(i + .2, [b for _, b in par], .4, color=BLUE, label="MPCA")
ax[3].set_yscale("log"); ax[3].set_xticks(i, ["位移", "旋轉", "所有方向"]); ax[3].set_ylabel("子空間的自由參數"); ax[3].set_ylim(1e2, 1e6); ax[3].legend(fontsize=9, ncol=2)
save(fig, "envelope")
print("保留 95% 變異            PCA 維度   MPCA (k,k)   k×k   參數 PCA / MPCA")
for (k, (r, m)), (a, b) in zip(res.items(), par): print(f"{k:　<8s}{r:12d}{m:10d}{m*m:9d}{a:10d} / {b}")
for t, (r, k) in zip(("shift", "spin", "view"), res.values()): value(**{"r_" + t: r, "k_" + t: k, "m_" + t: k * k, "ratio_" + t: r * (d - r) / (2 * k * (L - k))})
