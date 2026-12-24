"""已知密度、樣本與核密度估計出的能量，以及弦法求得的路徑。"""
import numpy as np
from sklearn.neighbors import KernelDensity
from _lab import plt, save, value, BLUE, RED, GRAY
from _land import A, B, C, energy, grad, sample, string_method, metrics

rng = np.random.default_rng(0)
z = sample(4000, rng)

def kde_energy(q, z, h):
    """二維高斯核密度，回傳 -log p。"""
    d2 = ((q[:, None] - z[None]) ** 2).sum(-1)
    return -np.log(np.exp(-d2 / (2 * h * h)).mean(1) / (2 * np.pi * h * h))

# 解析能量上的最低能量路徑：兩條不同的起始曲線
t = np.linspace(0, 1, 60)[:, None]
via = np.where(t < .5, A + 2 * t * (C - A), C + (2 * t - 1) * (B - C))
low = string_method(via, grad)
direct = A + t * (B - A)

# 同樣的弦法，改用樣本估計的能量；KDE 的梯度有封閉式
def kde_grad(q, h, z=z[:, None]):
    w = -((q - z) ** 2).sum(-1) / (2 * h * h); w = np.exp(w - w.max(0)); w /= w.sum(0)
    return (q - (w[..., None] * z).sum(0)) / h ** 2
paths = {h: string_method(via, lambda q: kde_grad(q, h), iters=250) for h in (.1, .2, .4)}
# hide
g = np.linspace(-1.5, 4.5, 90)
Q = np.stack(np.meshgrid(g, g), -1); q = Q.reshape(-1, 2)
h = .2
F0 = energy(Q)
F1 = kde_energy(q, z, h); F2 = -KernelDensity(bandwidth=h).fit(z).score_samples(q)
diff = np.abs(F1 - F2)[F2 < 12].max()
F1 = (F1 - F1.min()).reshape(F0.shape); F0c = F0 - F0.min()
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
ax[0].plot(*z.T, ".", ms=1.5, color=GRAY, alpha=.6); ax[0].set_title("4,000 個潛座標")
for a, F, s in ((ax[1], F0c, "解析能量"), (ax[2], F1, "由樣本估計")):
    im = a.contourf(g, g, np.minimum(F, 6), 18, cmap="viridis"); a.set_title(s)
ax[1].plot(*low.T, color=RED); ax[1].plot(*direct.T, "w--", lw=1.4)
for a in ax:
    a.set_xlim(-1.5, 4.5); a.set_ylim(-1.5, 4.5); a.set_aspect("equal"); a.set_xlabel("$z_1$")
    for p, s in ((A, "A"), (B, "B"), (C, "C")):
        a.text(p[0] - .12, p[1] + .32, s, color="black" if a is ax[0] else "white", weight="bold", size=13)
fig.colorbar(im, ax=ax[2], label="能量（kT）", shrink=.9)
save(fig, "surface")
eb, ed = energy(low), energy(direct)
from scipy.ndimage import label
levels = np.linspace(.5, 5, 451); ia = np.unravel_index(np.argmin(((Q - A) ** 2).sum(-1)), F0.shape); ib = np.unravel_index(np.argmin(((Q - B) ** 2).sum(-1)), F0.shape)
mm = next(l for l in levels if (lambda L: L[ia] == L[ib] and L[ia] > 0)(label(F0 <= l)[0]))
print(f"沿最低能量路徑的最高能量   {eb.max():.2f} kT")
print(f"沿直線的最高能量           {ed.max():.2f} kT")
print(f"格點上連通 A、B 的最低門檻 {mm:.2f} kT")
print(f"過渡態 C 的能量            {energy(C):.2f} kT")
print(f"自寫 KDE 與 scikit-learn 的最大差 {diff:.1e}")
truth = low[np.linspace(0, 59, 13).astype(int)]; v = {}
print("\n用 KDE 能量做弦法   過渡態距離  平均距離  最大距離  真實能量最高點  KDE 自己估的能障")
for k, (h, p) in enumerate(paths.items()):
    a, b, c = metrics(p, truth, C); e = kde_energy(p, z, h); bar = e.max() - e[0]
    print(f"帶寬 {h:.1f}\t{a:20.3f}{b:10.3f}{c:10.3f}{energy(p).max():12.2f}{bar:14.2f}"); v |= {f"t{k}": a, f"a{k}": b, f"w{k}": c, f"f{k}": energy(p).max(), f"b{k}": bar}
value(**v, low=eb.max(), direct=ed.max(), c=energy(C), dc=np.linalg.norm(low - C, axis=1).min(), mm=mm, ratio=np.exp(ed.max() - eb.max()))
