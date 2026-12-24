"""k-means 與高斯混合模型，使用 scikit-learn。"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.mixture import GaussianMixture
from _lab import plt, save, value, BLUE, ORANGE

rng = np.random.default_rng(5)
def data(kind, n=1200):
    if kind == "大小相同、球形": m, S, w = [[-2, 0], [2, 0]], [np.eye(2)] * 2, [.5, .5]
    elif kind == "一大一小": m, S, w = [[0, 0], [4, 0]], [np.eye(2) * 2.6, np.eye(2) * .12], [.85, .15]
    else: m, S, w = [[0, -1.3], [0, 1.3]], [np.diag([9, .3])] * 2, [.5, .5]
    z = rng.choice(2, n, p=w); return np.array([rng.multivariate_normal(m[k], S[k]) for k in z]), z
R = {}; data_z = []
for kind in ("大小相同、球形", "一大一小", "細長"):
    X, z = data(kind); a = KMeans(2, n_init=10, random_state=0).fit_predict(X); b = GaussianMixture(2, n_init=5, random_state=0).fit_predict(X)
    data_z.append(z); R[kind] = (X, a, b, ari(z, a), ari(z, b)); print(f"{kind}：k-means 一致度 {ari(z, a):.2f}，高斯混合 {ari(z, b):.2f}")
gm = lambda init: GaussianMixture(2, n_init=20, init_params=init, random_state=0).fit(X)              # X 仍是「細長」那一組
A, B = gm("kmeans"), gm("random_from_data"); print(f"細長，每筆平均對數概似：由 k-means 起始 {A.score(X):.3f}（一致度 {ari(z, A.predict(X)):.2f}），隨機起始 20 次取最高 {B.score(X):.3f}（一致度 {ari(z, B.predict(X)):.2f}）")
# hide
value(la=A.score(X), lb=B.score(X), gb=ari(z, B.predict(X)), **{f"k{i}": r[3] for i, r in enumerate(R.values())}, **{f"g{i}": r[4] for i, r in enumerate(R.values())}); fig, ax = plt.subplots(3, 3, figsize=(10, 6.6))
for j, (kind, r) in enumerate(R.items()):
    for i, l in enumerate(r[1:3]): ax[i, j].scatter(*r[0].T, s=4, c=np.array([BLUE, ORANGE])[l], alpha=.6); ax[i, j].set_aspect("equal"); ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); ax[i, j].set_title(f"{('k-means', '高斯混合，k-means 起始')[i]}：{r[3 + i]:.2f}", fontsize=10)
    ax[0, j].set_title(f"{kind}\nk-means：{r[3]:.2f}", fontsize=10)

for j, r in enumerate(R.values()):
    l = GaussianMixture(2, n_init=20, init_params="random_from_data", random_state=0).fit_predict(r[0]); ax[2, j].scatter(*r[0].T, s=4, c=np.array([BLUE, ORANGE])[l], alpha=.6); ax[2, j].set_aspect("equal"); ax[2, j].set_xticks([]); ax[2, j].set_yticks([]); ax[2, j].set_title(f"高斯混合，隨機起始：{ari(data_z[j], l):.2f}", fontsize=10)
save(fig, "mixture")
# show
