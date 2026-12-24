"""資料點怎麼移動：兩群加上散落的雜訊點"""
import numpy as np
from sklearn.cluster import KMeans
from _lab import plt, save, steps, value, BLUE, ORANGE, GRAY, RED, GREEN
from _gsup import gamma_sup, groups

rng = np.random.default_rng(1)
A = rng.normal(size=(10, 2)); B = rng.normal(size=(10, 2)) + 2.355
out = rng.uniform(-7, 9, size=(400, 2))
far = np.minimum(np.linalg.norm(out, axis=1), np.linalg.norm(out - 2.355, axis=1)) > 3
N = out[far][:20]                                    # 20 個散落在外圍的點
X = np.vstack([A, B, N]); tau = 1.0
path = [X]; mu = gamma_sup(X, tau, trace=path); lab = groups(mu, 0.05)
K = lab.max() + 1
print(f"{len(path) - 1} 輪後停止，共 {K} 群，大小", np.sort(np.bincount(lab))[::-1])
true = np.array([A.mean(0), B.mean(0)])
cen = np.array([mu[lab == k][0] for k in range(K)])
err = [np.linalg.norm(cen - t, axis=1).min() for t in true]
print("兩個樣本平均到最近 γ-SUP 中心的距離", np.round(err, 2))
for k in (2, 3, 4):
    c = KMeans(k, n_init=20, random_state=0).fit(X).cluster_centers_
    e = [np.linalg.norm(c - t, axis=1).min() for t in true]; print(f"k-means K={k}：", np.round(e, 2)); value(**{f"km{k}": max(e)})
value(rounds=len(path) - 1, K=K, e=max(err), tau=tau)
# hide
col = np.r_[np.repeat(BLUE, 10), np.repeat(ORANGE, 10), np.repeat(GRAY, 20)]
pick = sorted({0, 1, 2, 3, 5, 8, len(path) - 1} & set(range(len(path)))); frames = []
for t in pick:
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    if t: ax.plot(np.stack([X[:, 0], path[t][:, 0]]), np.stack([X[:, 1], path[t][:, 1]]), color="#dfe4ec", lw=1, zorder=1)
    ax.scatter(*path[t].T, c=col, s=30, alpha=.75, zorder=3); ax.plot(*true.T, "+", color=RED, ms=12, mew=2, zorder=4)
    ax.set_xlim(-7.5, 9.5); ax.set_ylim(-7.5, 9.5); ax.set_aspect("equal"); ax.set_title(f"第 {t} 輪")
    u = groups(path[t], 0.05).max() + 1
    txt = ("開始時 40 個點各自是一群。藍、橘是兩個常態群，灰點是雜訊，紅色十字是兩群的樣本平均。" if t == 0 else
           f"每個點移到鄰居的加權平均。現在有 {u} 個不同的位置。" + ("位置不再改變，停在同一點的就是同一群。" if t == len(path) - 1 else ""))
    frames.append((fig, txt, [1] if t == 0 else ([6, 7] if t == len(path) - 1 else [3, 4, 5])))
steps("sup-steps", frames, """
    # gamma_SUP(x[1..n], s, tau)
    mu_i ← x_i / tau，i = 1..n
    repeat
      w_ij ← max(0, 1 - s |mu_i - mu_j|^2) ^ (1/s)，所有 i, j
      z_i ← sum_j w_ij mu_j / sum_j w_ij
      mu_i ← z_i，全部一起更新
    until 沒有點移動
    return tau * 不同的 mu 值；停在同一值的點為一群
    """)
