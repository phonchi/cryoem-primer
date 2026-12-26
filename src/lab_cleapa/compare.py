"""同一批樣本上的路徑：歐氏距離、兩個門檻的能量權重、已知的最低能量路徑。"""
import numpy as np, networkx as nx
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _land import A, B, C, energy, grad, sample, string_method, metrics
from _path import knn, cleapa, euclid_path, heap_dijkstra, node_energy

rng = np.random.default_rng(0)
z2 = sample(5000, rng)                                       # 真正的二維座標
Q = np.linalg.qr(rng.normal(size=(8, 8)))[0]
z = np.c_[z2, rng.normal(scale=.12, size=(5000, 6))] @ Q      # 放進八維潛在空間
s, t = (np.argmin(((z - np.r_[p, np.zeros(6)] @ Q) ** 2).sum(1)) for p in (A, B))      # 離兩個中心最近的樣本

geo = knn(z)
runs = cleapa(z, s, t, geo=geo)
q, r0, path, _ = min(runs, key=lambda r: r[3])            # 程式自動選的門檻
p3 = runs[2][2]                                           # 另一個合格的門檻 q = 0.3
q_e, euc = euclid_path(z, s, t)

# 換兩個獨立的最短路徑程式核對總成本
dist, nbr = geo
E, _ = node_energy(dist, q); w = (E[:, None] + E[nbr]) / 2
cost = lambda p: sum((E[a] + E[b]) / 2 for a, b in zip(p[:-1], p[1:]))
own, c_own = heap_dijkstra(nbr, w, s, t)
G = nx.DiGraph(); G.add_weighted_edges_from((i, int(j), float(w[i, k])) for i in range(len(z)) for k, j in enumerate(nbr[i]))
c_nx = nx.dijkstra_path_length(G, s, t)
# hide
u = np.linspace(0, 1, 60)[:, None]
mep = string_method(np.where(u < .5, A + 2 * u * (C - A), C + (2 * u - 1) * (B - C)), grad)
truth = mep[np.linspace(0, 59, 13).astype(int)]
g = np.linspace(-1.5, 4.5, 120); F = energy(np.stack(np.meshgrid(g, g), -1)); F -= F.min()
fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
im = ax[0].contourf(g, g, np.minimum(F, 6), 18, cmap="Greys_r", alpha=.75)
for p, c, l, m in ((mep, RED, "弦法（解析能量）", None), (z2[euc], ORANGE, "歐氏距離最短路徑", "v"), (z2[path], BLUE, f"能量權重，q = {q:.1f}（自動選中）", "o"), (z2[p3], GREEN, "能量權重，q = 0.3", "s")):
    ax[0].plot(*p.T, color=c, marker=m, ms=5, label=l)
ax[0].set_aspect("equal"); ax[0].legend(fontsize=9, loc="upper left"); ax[0].set_xlabel("$z_1$"); ax[0].set_ylabel("$z_2$")
ax[0].set_ylim(-1.5, 6)
for p, c, l, m in ((mep, RED, "弦法", None), (z2[euc], ORANGE, "歐氏距離", "v"), (z2[path], BLUE, f"q = {q:.1f}", "o"), (z2[p3], GREEN, "q = 0.3", "s")):
    ell = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    ax[1].plot(ell / ell[-1], energy(p), color=c, marker=m, ms=5, label=l)
ax[1].set_xlabel("沿路徑的相對弧長"); ax[1].set_ylabel("真實能量（kT）"); ax[1].legend(fontsize=9, ncol=2); ax[1].set_ylim(-.4, 5)
save(fig, "compare")
print("  q   零能量比例   結果")
for a, b, p, m in runs: print(f"{a:.1f}   {b:7.4f}    " + ("比例不合，略過" if p is None else f"{len(p)} 個點，準則 {m:.4f}"))
print(f"\n選中 q = {q:.1f}（歐氏距離法 q = {q_e:.1f}）")
print("路徑            過渡態距離   平均距離   最大距離   最高能量")
for l, p in (("歐氏距離", euc), ("q = 0.2 ", path), ("q = 0.3 ", p3)):
    a, b, c = metrics(z2[p], truth, C); print(f"{l}      {a:8.3f} {b:10.3f} {c:10.3f} {energy(z2[p]).max():10.2f}")
print(f"\n總成本：自寫 {c_own:.4f}，SciPy {cost(path):.4f}，NetworkX {c_nx:.4f}")
me, mp = metrics(z2[euc], truth, C), metrics(z2[path], truth, C)
m3 = metrics(z2[p3], truth, C)
value(t3=m3[0], a3=m3[1], w3=m3[2], f3=energy(z2[p3]).max(), n3=len(p3) - 1, c0=runs[1][3], c3=runs[2][3], r3=runs[2][1], q=q, r0=r0, te=me[0], tp=mp[0], ae=me[1], ap=mp[1], we=me[2], wp=mp[2], fe=energy(z2[euc]).max(), fp=energy(z2[path]).max(), fm=energy(mep).max(), hops=len(path) - 1)
