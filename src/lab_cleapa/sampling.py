"""重複抽樣：樣本數、邊的權重與路徑是否經過過渡態。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, PURPLE, GRAY, RED
from _land import A, B, C, energy, sample
from _path import knn, node_energy, fast_path, cleapa, euclid_path

def one(n, seed):
    rng = np.random.default_rng(seed)
    z2 = sample(n, rng)
    z = np.c_[z2, rng.normal(scale=.12, size=(n, 6))]              # 旋轉不影響距離，這裡省略
    s, t = (np.argmin(((z - np.r_[p, np.zeros(6)]) ** 2).sum(1)) for p in (A, B))
    dist, nbr = geo = knn(z)
    q, _, p1, _ = min(cleapa(z, s, t, geo=geo), key=lambda r: r[3])   # 自動選的門檻
    E3, _ = node_energy(dist, .3)
    p3, _ = fast_path(nbr, (E3[:, None] + E3[nbr]) / 2, s, t)          # 固定 q = 0.3
    E, _ = node_energy(dist, q)
    w = (E[:, None] + E[nbr]) / 2
    p2, _ = fast_path(nbr, w * dist, s, t)                         # 能量 × 邊長，近似線積分
    p0 = euclid_path(z, s, t, geo=(dist[:, :10], nbr[:, :10]))[1]
    return [(np.linalg.norm(z2[p] - C, axis=1).min(), energy(z2[p]).max()) for p in (p0, p1, p3, p2)], E, z2, q

ns = [1250, 2500, 5000, 10000]
runs = [[one(n, 10 + k) for k in range(12)] for n in ns]
R = np.array([[r[0] for r in row] for row in runs])  # (n, 重複, 方法, 2)
# hide
hit = (R[..., 0] < .6).mean(1)
_, E, z2, q = one(5000, 10)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(4)
for j, (l, c) in enumerate((("歐氏距離", ORANGE), ("能量，自動選 q", BLUE), ("能量，q = 0.3", PURPLE), ("能量 × 邊長，自動選 q", GREEN))):
    ax[0].plot(x, hit[:, j], "o-", color=c, label=l)
ax[0].set_xticks(x, [f"{n:,}" for n in ns]); ax[0].set_xlabel("樣本數"); ax[0].set_ylabel("經過 C 附近的比例"); ax[0].set_ylim(-.05, 1.5); ax[0].set_yticks(np.arange(0, 1.1, .2)); ax[0].legend(fontsize=8.5, ncol=2, loc="upper left")
ax[1].plot(energy(z2), E, ".", ms=2, color=BLUE, alpha=.4); u = np.linspace(0, 8, 9); ax[1].plot(u, u, color=GRAY, ls="--", lw=1.2)
ax[1].axhline(np.log(50), color=RED, lw=1.2); ax[1].text(4.6, np.log(50) + .15, "上限 log 50", color=RED); ax[1].set_ylim(-.1, 6); ax[1].set_xlim(-.2, 8)
ax[1].set_xlabel("真實能量（kT）"); ax[1].set_ylabel(f"計數估計的能量（q = {q:.1f}）")
save(fig, "sampling")
print("經過 C 附近（距離 < 0.6）的比例，12 次重複\n    n    歐氏   自動q  q=0.3  能量×長度")
for n, h in zip(ns, hit): print(f"{n:6d}" + "".join(f"{v:7.2f}" for v in h))
picked = [np.mean([abs(r[3] - .2) < .01 for r in row]) for row in runs]
print("自動選到 q = 0.2 的比例：" + "，".join(f"n={n} 時 {v:.0%}" for n, v in zip(ns, picked)))
m = R[..., 1].mean(1); print("路徑上最高真實能量的平均（kT）")
for n, h in zip(ns, m): print(f"{n:6d}" + "".join(f"{v:7.2f}" for v in h))
sat = np.mean(E > np.log(50) - 1e-9)
value(**{f"q_{n}": v for n, v in zip(ns, picked)}, **{f"h{j}_{n}": hit[i, j] for i, n in enumerate(ns) for j in range(4)}, **{f"m{j}_{n}": m[i, j] for i, n in enumerate(ns) for j in range(4)}, cap=np.log(50), emax=E.max(), sat=sat)
